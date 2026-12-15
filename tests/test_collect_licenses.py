"""`tools/collect_licenses.py`'s crate-notice check, which a release build
runs under `--strict` to stop a bundle shipping a Rust extension without the
notices of the crates statically linked into it.

Default tier: synthetic site-packages directories, plus one check of the
checked-in notices against the installed `resvg_py` so an upgraded wheel
turns the suite red before it reaches a release build. Nothing here fetches.
"""

from __future__ import annotations

import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

import tools.collect_licenses as cl
from tools.collect_licenses import (
    NOTICES_DIR,
    collect,
    crate_notice_files,
    crate_notices_path,
    dev_only_distributions,
    regenerate_crate_notices,
    render_crate_notices,
    sbom_crates,
    unmet_licences,
)
from tools.qt_notices import BUNDLED_SUPPLEMENT

#: The tests holding the checked-in notices against the installed wheels run
#: where notices exist for that platform's wheels: Linux and Windows.
BUILT_WHEELS = pytest.mark.skipif(
    sys.platform not in ("linux", "win32"), reason="no notices for this platform's wheels"
)

MIT = b"Copyright (c) 2020 A\n\nPermission is hereby granted, free of charge, to any person\n"
APACHE = b"Apache License\nTERMS AND CONDITIONS FOR USE, REPRODUCTION,\n  AND DISTRIBUTION\n"
POINTER = b"Licensed under the Apache License, Version 2.0 or the MIT license, at your option.\n"


def _component(name: str, version: str, scope: str = "required", sha256="0" * 64) -> dict:
    return {
        "name": name,
        "version": version,
        "scope": scope,
        "purl": f"pkg:cargo/{name}@{version}",
        "licenses": [{"expression": "MIT OR Apache-2.0"}],
        "hashes": [{"alg": "SHA-256", "content": sha256}] if sha256 else [],
    }


def _wheel(
    site: Path, dist: str, version: str, components=None, requires=(), sbom_name=None
) -> Path:
    dist_info = site / f"{dist}-{version}.dist-info"
    (dist_info / "licenses").mkdir(parents=True)
    (dist_info / "licenses" / "LICENSE").write_text(f"{dist} licence\n")
    (dist_info / "METADATA").write_text(
        f"Name: {dist}\nVersion: {version}\n" + "".join(f"Requires-Dist: {r}\n" for r in requires)
    )
    if components is not None:
        (dist_info / "sboms").mkdir()
        (dist_info / "sboms" / (sbom_name or f"{dist}.cyclonedx.json")).write_text(
            json.dumps({"bomFormat": "CycloneDX", "components": components})
        )
    return dist_info


@pytest.fixture
def site(tmp_path):
    site = tmp_path / "site-packages"
    site.mkdir()
    return site


def test_build_only_non_cargo_and_non_cyclonedx_entries_need_no_notice(site):
    dist_info = _wheel(
        site,
        "rustext",
        "1.0",
        [
            _component("linked", "1.0"),
            _component("build-helper", "2.0", scope="excluded"),
            {"name": "pypkg", "version": "1", "purl": "pkg:pypi/pypkg@1"},
        ],
        sbom_name="rustext.cdx.json",
    )
    (dist_info / "sboms" / "spdx.json").write_text(
        json.dumps({"spdxVersion": "SPDX-2.3", "components": [_component("x", "1")]})
    )
    assert [c["name"] for c in sbom_crates(dist_info)] == ["linked"]


def test_notices_are_required_covering_and_copied(site, tmp_path):
    dist_info = _wheel(site, "rustext", "1.0", [_component("a", "1.0"), _component("b", "2.0")])
    notices_dir = tmp_path / "notices"
    out = tmp_path / "out"

    gaps = collect(site, out, notices_dir)
    assert len(gaps) == 1 and gaps[0].startswith("rustext links 2 crates not in")

    # A notices file left behind by an older wheel covers only part of it.
    crates = sbom_crates(dist_info)
    notices_dir.mkdir()
    path = crate_notices_path(dist_info, notices_dir)
    path.write_text(render_crate_notices("rustext", [(crates[0], [("LICENSE", MIT)])]))
    gaps = collect(site, out, notices_dir)
    assert len(gaps) == 1 and "links 1 crates" in gaps[0] and "first b 2.0" in gaps[0]
    assert not (out / path.name).exists()

    path.write_text(render_crate_notices("rustext", [(c, [("LICENSE", MIT)]) for c in crates]))
    assert collect(site, out, notices_dir) == []
    assert (out / path.name).read_text() == path.read_text()
    assert (out / "rustext-LICENSE").is_file()


def test_a_known_crate_linker_without_an_sbom_is_a_gap(site, tmp_path):
    _wheel(site, "rust_ext", "2.0")
    gaps = collect(site, tmp_path / "out", tmp_path / "notices", must_link=frozenset({"rust-ext"}))
    assert len(gaps) == 1 and "carries no CycloneDX SBOM" in gaps[0]


def test_only_dev_only_wheels_are_exempt(site, tmp_path):
    _wheel(site, "app_dep", "1.0", requires=["Rust-Ext (>=1)", "testkit; extra == 'test'"])
    _wheel(site, "rust_ext", "1.0", [_component("a", "1.0")])
    _wheel(site, "devtool", "1.0", [_component("unpublished", "0.0.1")])
    _wheel(site, "testkit", "1.0", [_component("t", "1.0")])
    _wheel(site, "hooked_in", "1.0", [_component("h", "1.0")])
    (tmp_path / "requirements.txt").write_text("# runtime\nApp.Dep\n")
    (tmp_path / "requirements-dev.txt").write_text("-r requirements.txt\ndevtool\napp_dep[test]\n")

    exempt = dev_only_distributions(site, tmp_path)
    assert exempt == {"devtool", "testkit"}
    gaps = collect(site, tmp_path / "out", tmp_path / "notices", exempt=exempt)
    assert sorted(g.split()[0] for g in gaps) == ["hooked_in", "rust_ext"]


@pytest.mark.parametrize(
    "licence, files, unmet",
    [
        ("MIT OR Apache-2.0", [("COPYING", POINTER)], ["MIT OR Apache-2.0"]),
        ("MIT OR Apache-2.0", [("LICENSE-APACHE", APACHE)], []),
        ("(MIT OR Apache-2.0) AND Unicode-3.0", [("LICENSE-MIT", MIT)], ["Unicode-3.0"]),
        ("Apache-2.0 WITH LLVM-exception", [("LICENSE", APACHE)], []),
        ("Made-Up-1.0", [("LICENSE", MIT)], ["Made-Up-1.0"]),
    ],
)
def test_a_licence_term_needs_a_full_text(licence, files, unmet):
    assert unmet_licences(licence, files) == unmet


def _crate_archive(name: str, version: str, files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for inner, data in files.items():
            info = tarfile.TarInfo(f"{name}-{version}/{inner}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def test_regeneration_refuses_a_pointer_until_a_text_is_supplied(site, tmp_path, monkeypatch):
    dist_info = _wheel(site, "rustext", "1.0", [_component("a", "1.0"), _component("p", "1.0")])
    archives = {
        "a": _crate_archive("a", "1.0", {"LICENSE-MIT": MIT}),
        "p": _crate_archive("p", "1.0", {"COPYING": POINTER}),
    }
    monkeypatch.setattr(cl, "_fetch_crate", lambda crate: archives[crate["name"]])
    notices_dir = tmp_path / "notices"
    path = crate_notices_path(dist_info, notices_dir)

    assert regenerate_crate_notices(site, notices_dir, frozenset()) == 1
    assert not path.exists()

    (notices_dir / "supplements" / "p-1.0").mkdir(parents=True)
    (notices_dir / "supplements" / "p-1.0" / "LICENSE-MIT").write_bytes(MIT)
    assert regenerate_crate_notices(site, notices_dir, frozenset()) == 0
    text = path.read_text()
    assert "---- LICENSE-MIT (supplied, not in the crates.io archive): identical to" in text
    assert collect(site, tmp_path / "out", notices_dir) == []


def test_a_download_without_an_sbom_hash_is_refused():
    with pytest.raises(ValueError, match="no SHA-256"):
        cl._fetch_crate({"name": "a", "version": "1.0", "sha256": ""})


def test_a_repeated_text_points_back_instead_of_repeating():
    a, b = _component("a", "1.0"), _component("b", "1.0")
    for crate in (a, b):
        crate["licence"] = "MIT"
    text = render_crate_notices(
        "x", [(a, [("LICENSE-MIT", b"same text\n")]), (b, [("LICENSE", b"same text\n")])]
    )
    assert text.count("same text") == 1
    assert "---- LICENSE: identical to a 1.0 LICENSE-MIT above ----" in text


def test_a_crate_archive_yields_only_its_notice_files():
    names = (
        "LICENSE-MIT",
        "NOTICE",
        "LICENSES/Apache-2.0.txt",
        "src/license.rs",
        "tests/LICENSE",
        "Cargo.toml",
    )
    archive = _crate_archive("c", "1.0", {n: n.encode() for n in names})
    found = crate_notice_files(archive, "c", "1.0")
    assert [path for path, _ in found] == ["LICENSE-MIT", "LICENSES/Apache-2.0.txt", "NOTICE"]


@BUILT_WHEELS
def test_the_checked_in_notices_cover_the_installed_resvg_py(tmp_path):
    import resvg_py

    site = Path(resvg_py.__file__).resolve().parent.parent
    (dist_info,) = site.glob("resvg_py-*.dist-info")
    assert sbom_crates(dist_info), "resvg_py's wheel no longer ships a cargo SBOM"
    exempt = {cl._normalise(cl._distribution_name(d)) for d in site.glob("*.dist-info")}
    exempt.discard("resvg-py")
    gaps = collect(site, tmp_path, NOTICES_DIR, exempt=exempt)
    assert gaps == [], "rerun tools/collect_licenses.py --regenerate-crate-notices"


def _qt_wheel(site: Path, notices_dir: Path, supplied_version: str) -> None:
    _wheel(site, "pyqt5_qt5", "5.15.19")
    directory = notices_dir / "supplements" / "wheels" / f"pyqt5_qt5-{supplied_version}"
    (directory / "extra").mkdir(parents=True)
    (directory / "QT-THIRD-PARTY.txt").write_text(
        "Repositories: icu (ICU 56.1, in ICU-56.1-license.html), qtbase\n"
    )
    (directory / "ICU-56.1-license.html").write_text("<html>ICU</html>")
    (directory / "extra" / "Apache-2.0.txt").write_text("generator input\n")


def test_a_supplemented_wheel_ships_its_version_directory(site, tmp_path):
    notices_dir = tmp_path / "notices"
    _qt_wheel(site, notices_dir, "5.15.19")
    out = tmp_path / "out"
    assert collect(site, out, notices_dir) == []
    assert sorted(p.name for p in out.iterdir()) == [
        "pyqt5_qt5-ICU-56.1-license.html",
        "pyqt5_qt5-LICENSE",
        "pyqt5_qt5-QT-THIRD-PARTY.txt",
    ]


def test_a_supplemented_wheel_without_a_directory_for_its_version_is_a_gap(site, tmp_path):
    notices_dir = tmp_path / "notices"
    _qt_wheel(site, notices_dir, "5.15.18")
    (gap,) = collect(site, tmp_path / "out", notices_dir)
    assert gap.startswith("pyqt5_qt5 5.15.19 ships third-party code")
    assert "tools/qt_notices.py --regenerate" in gap


def test_a_windows_qt_wheel_needs_no_icu_text_and_keys_its_directory_by_normalised_name(
    site, tmp_path
):
    """The Windows wheel's dist-info is capitalised and ships no ICU; its
    notices name no `icu`, so only the Qt notices are required."""
    notices_dir = tmp_path / "notices"
    dist_info = _wheel(site, "PyQt5_Qt5", "5.15.2")
    directory = notices_dir / "supplements" / "wheels" / "pyqt5_qt5-5.15.2"
    assert cl.wheel_supplement_dir(dist_info, notices_dir) == directory
    directory.mkdir(parents=True)
    (directory / "QT-THIRD-PARTY.txt").write_text(
        "Repositories: msvc-runtime (Microsoft's C++ runtime, in MSVC-RUNTIME.txt), qtbase\n"
    )
    out = tmp_path / "out"
    assert collect(site, out, notices_dir) == []
    assert sorted(p.name for p in out.iterdir()) == [
        "PyQt5_Qt5-LICENSE",
        "pyqt5_qt5-QT-THIRD-PARTY.txt",
    ]
    # The Qt check reads the bundle under that same name, on any platform.
    assert (out / BUNDLED_SUPPLEMENT).is_file()


def test_notices_naming_icu_still_require_its_text(site, tmp_path):
    notices_dir = tmp_path / "notices"
    _qt_wheel(site, notices_dir, "5.15.19")
    directory = notices_dir / "supplements" / "wheels" / "pyqt5_qt5-5.15.19"
    (directory / "ICU-56.1-license.html").unlink()
    (gap,) = collect(site, tmp_path / "out", notices_dir)
    assert "lacks ICU-56.1-license.html" in gap


def test_the_in_source_notices_extract_whole_with_their_copyright_lines():
    text, gaps = cl.in_source_notices()
    assert gaps == []
    decoded = text.decode()
    assert "Copyright (c) 2011 Ethan Schoonover" in decoded
    assert "Copyright (c) 2007, 2016 Zach Walker" in decoded
    assert decoded.count("Permission is hereby granted, free of charge") == 2
    assert "\n# " not in decoded, "comment markers must be stripped"


MIT_BLOCK = """x = 1
# Copyright (c) 2000 Someone
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software.
#
# USE OR OTHER DEALINGS IN THE SOFTWARE.
y = 2
"""


def test_a_notice_block_that_changed_shape_is_a_gap():
    first, last = "Copyright (c) 2000 Someone", "USE OR OTHER DEALINGS IN THE SOFTWARE."
    text, why = cl.extract_comment_block(MIT_BLOCK, first, last)
    assert text.splitlines()[0] == first and why == ""
    assert cl.extract_comment_block(MIT_BLOCK, "Copyright (c) 2001", last)[0] is None
    without_permission = MIT_BLOCK.replace("Permission is hereby granted, free", "Granted")
    assert "MIT permission" in cl.extract_comment_block(without_permission, first, last)[1]
    broken = MIT_BLOCK.replace("#\n# USE", "pass\n# USE")
    assert "not a comment" in cl.extract_comment_block(broken, first, last)[1]


def test_a_listed_notice_whose_block_is_gone_is_a_bundle_gap(monkeypatch, tmp_path):
    source = tmp_path / "daubed" / "a.py"
    source.parent.mkdir()
    source.write_text(MIT_BLOCK)
    entry = ("daubed/a.py", "A", "Copyright (c) 2000 Someone", "NOT IN THE FILE")
    monkeypatch.setattr(cl, "IN_SOURCE_NOTICES", (entry,))
    text, gaps = cl.in_source_notices(tmp_path)
    assert text is None
    assert gaps == [
        "the notice in daubed/a.py cannot be extracted: no line after"
        " 'Copyright (c) 2000 Someone' holds 'NOT IN THE FILE'"
    ]


def test_the_cpython_section_is_cut_at_its_heading_and_refused_without_it():
    rst = "Intro\n=====\n\nLicenses and Acknowledgements for Incorporated Software\n====\n\nexpat\n"
    section = cl.cpython_incorporated_section(rst, "3.11.9")
    assert "tag v3.11.9" in section
    assert section.endswith("====\n\nexpat\n") and "Intro" not in section
    with pytest.raises(ValueError, match="no 'Licenses and Acknowledgements"):
        cl.cpython_incorporated_section("Intro\n", "3.11.9")


def test_the_checked_in_cpython_notices_hold_the_section():
    (path,) = (cl.RUNTIME_CPYTHON_DIR).glob("cpython-*-incorporated-software.txt")
    text = path.read_text(encoding="utf-8")
    assert "Licenses and Acknowledgements for Incorporated Software" in text
    assert "expat" in text and "zlib" in text


def test_a_supplement_holding_only_generator_input_is_a_gap(site, tmp_path):
    notices_dir = tmp_path / "notices"
    _qt_wheel(site, notices_dir, "5.15.19")
    directory = notices_dir / "supplements" / "wheels" / "pyqt5_qt5-5.15.19"
    (directory / "QT-THIRD-PARTY.txt").unlink()
    (directory / "ICU-56.1-license.html").unlink()
    assert len(collect(site, tmp_path / "out", notices_dir)) == 1


@BUILT_WHEELS
def test_the_real_venv_has_no_pyqt5_gap():
    import PyQt5

    site = Path(PyQt5.__file__).resolve().parent.parent
    assert [g for g in cl.bundle_gaps(site) if "pyqt5" in g.lower()] == []


def test_same_named_licence_files_each_keep_a_name_of_their_own(site, tmp_path):
    dist_info = _wheel(site, "multi", "1.0")
    (dist_info / "licenses" / "LICENSE.txt").write_text("own\n")
    (dist_info / "licenses" / "sub" / "dir").mkdir(parents=True)
    (dist_info / "licenses" / "sub" / "dir" / "LICENSE.txt").write_text("vendored\n")
    out = tmp_path / "out"

    assert collect(site, out, tmp_path / "notices") == []
    assert (out / "multi-LICENSE.txt").read_text() == "own\n"
    assert (out / "multi-sub_dir_LICENSE.txt").read_text() == "vendored\n"
    assert sorted(p.name for p in out.iterdir()) == [
        "multi-LICENSE",
        "multi-LICENSE.txt",
        "multi-sub_dir_LICENSE.txt",
    ]


def test_two_texts_on_one_name_are_a_gap_unless_identical(site, tmp_path):
    # A pre-PEP-639 top-level LICENSE beside licenses/LICENSE.
    dist_info = _wheel(site, "clash", "1.0")
    (dist_info / "LICENSE").write_text("clash licence\n")
    assert collect(site, tmp_path / "out", tmp_path / "notices") == []

    (dist_info / "LICENSE").write_text("older layout\n")
    (gap,) = collect(site, tmp_path / "out", tmp_path / "notices")
    assert gap.endswith("written as clash-LICENSE")


def test_expected_files_are_what_collect_for_bundle_writes(site, tmp_path, monkeypatch):
    root = _bundle_root(tmp_path, site)
    notices_dir = tmp_path / "notices"
    notices_dir.mkdir()
    dist_info = site / "rust_ext-1.0.dist-info"
    crates = sbom_crates(dist_info)
    crate_notices_path(dist_info, notices_dir).write_text(
        render_crate_notices("rust_ext", [(c, [("LICENSE", MIT)]) for c in crates])
    )
    monkeypatch.setattr(cl, "NOTICES_DIR", notices_dir)
    out = tmp_path / "out"
    assert cl.collect_for_bundle(site, out, root) == []
    written = {p.name for p in out.iterdir()}
    assert "rust_ext-1.0-crates.txt" in written
    assert cl.expected_files(site, root) == written


def _bundle_root(tmp_path, site) -> Path:
    _wheel(site, "app_dep", "1.0", requires=["rust_ext"])
    _wheel(site, "rust_ext", "1.0", [_component("a", "1.0")])
    _wheel(site, "devtool", "1.0", [_component("unpublished", "0.0.1")])
    root = tmp_path / "root"
    root.mkdir()
    (root / "requirements.txt").write_text("app_dep\n")
    (root / "requirements-dev.txt").write_text("-r requirements.txt\ndevtool\n")
    return root


def test_bundle_gaps_match_collect_and_write_nothing(site, tmp_path):
    root = _bundle_root(tmp_path, site)
    before = sorted(tmp_path.rglob("*"))
    gaps = cl.bundle_gaps(site, root)
    assert sorted(tmp_path.rglob("*")) == before
    assert [g.split()[0] for g in gaps] == ["rust_ext"]
    assert gaps == cl.collect_for_bundle(site, tmp_path / "out", root)


def test_collect_for_bundle_exempts_only_dev_wheels(site, tmp_path):
    root = _bundle_root(tmp_path, site)
    gaps = cl.collect_for_bundle(site, tmp_path / "out", root)
    assert len(gaps) == 1 and gaps[0].startswith("rust_ext links 1 crates")
    assert not any(g.startswith("devtool") for g in gaps)
