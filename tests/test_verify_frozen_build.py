"""`tools/verify_frozen_build.py`'s checks that a bundle carries every
third-party licence text its wheels and its host libraries require it to
ship."""

from __future__ import annotations

import tools.verify_frozen_build as vfb
from tests.test_collect_licenses import _component, _wheel
from tools.collect_licenses import (
    IN_SOURCE_NOTICES_NAME,
    crate_notices_path,
    expected_files,
    render_crate_notices,
    sbom_crates,
)
from tools.host_licences import (
    MANIFEST_NAME,
    PYTHON_LICENCE_NAME,
    host_licence_errors,
    uncovered_binaries,
)
from tools.qt_notices import BUNDLED_SUPPLEMENT
from tools.verify_frozen_build import missing_licence_texts


def _fill(directory, names):
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).write_text(name)


def test_a_complete_directory_passes_and_extras_are_not_a_failure(tmp_path):
    third_party = tmp_path / "third-party"
    _fill(third_party, ["a-LICENSE", "b-LICENSE.txt", "stray.txt"])
    assert missing_licence_texts(third_party, {"a-LICENSE", "b-LICENSE.txt"}) == []


def test_each_missing_name_is_reported(tmp_path):
    third_party = tmp_path / "third-party"
    _fill(third_party, ["a-LICENSE"])
    assert missing_licence_texts(third_party, {"a-LICENSE", "b-LICENSE", "c-COPYING"}) == [
        "b-LICENSE",
        "c-COPYING",
    ]


def test_a_missing_directory_is_one_entry(tmp_path):
    (entry,) = missing_licence_texts(tmp_path / "third-party", {"a-LICENSE", "b-LICENSE"})
    assert entry.endswith("third-party (the whole directory)")


def test_a_wheels_own_licence_is_required_beside_its_crate_notices(tmp_path, monkeypatch):
    site = tmp_path / "site-packages"
    site.mkdir()
    dist_info = _wheel(site, "rustext", "1.0", [_component("a", "1.0")])
    notices_dir = tmp_path / "notices"
    notices_dir.mkdir()
    crates = sbom_crates(dist_info)
    crate_notices_path(dist_info, notices_dir).write_text(
        render_crate_notices("rustext", [(c, [("LICENSE", b"text\n")]) for c in crates])
    )
    monkeypatch.setattr("tools.collect_licenses.NOTICES_DIR", notices_dir)
    expected = expected_files(site, tmp_path)
    assert expected == {"rustext-LICENSE", "rustext-1.0-crates.txt", IN_SOURCE_NOTICES_NAME}

    # A prefix match on "rustext-" would pass this bundle; the exact names do not.
    third_party = tmp_path / "third-party"
    _fill(third_party, ["rustext-1.0-crates.txt", IN_SOURCE_NOTICES_NAME])
    assert missing_licence_texts(third_party, expected) == ["rustext-LICENSE"]


def test_a_gap_fails_even_when_every_expected_file_is_present(tmp_path, monkeypatch):
    # An uncovered crate drops its notices file from the expected set, so a
    # stale bundle from before the upgrade would otherwise pass.
    executable = tmp_path / "daubED" / "daubED"
    _fill(executable.parent / vfb.CONTENTS_DIR / "third-party", ["a-LICENSE"])
    monkeypatch.setattr(vfb, "expected_files", lambda site: {"a-LICENSE"})
    monkeypatch.setattr(vfb, "bundle_gaps", lambda site: [])
    assert vfb._check_licence_texts(executable) == 0
    monkeypatch.setattr(vfb, "bundle_gaps", lambda site: ["x links 1 crates not in x-crates.txt"])
    assert vfb._check_licence_texts(executable) == 1


def _host_bundle(tmp_path):
    """A contents directory with one wheel `.so`, a symlink to it, and one
    host `.so`, beside a site-packages whose RECORD lists the wheel's."""
    site = tmp_path / "site-packages"
    dist_info = site / "wheel-1.0.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "RECORD").write_text("wheel/./_core.so,sha256=x,1\nwheel/__init__.py,,\n")
    contents = tmp_path / "daubED" / vfb.CONTENTS_DIR
    (contents / "wheel").mkdir(parents=True)
    (contents / "wheel" / "_core.so").write_bytes(b"\x7fELF")
    (contents / "_core.so").symlink_to("wheel/_core.so")
    (contents / "libhost.so.1").write_bytes(b"\x7fELF")
    (contents / "daubed").mkdir()
    (contents / "daubed" / "own.so").write_bytes(b"\x7fELF")
    return contents, site


def test_wheel_content_and_symlinks_are_not_uncovered(tmp_path):
    contents, site = _host_bundle(tmp_path)
    assert uncovered_binaries(contents, site, platform="linux") == ["libhost.so.1"]


def test_host_licence_errors_name_each_missing_piece(tmp_path):
    contents, site = _host_bundle(tmp_path)
    third_party = contents / "third-party"
    uncovered = uncovered_binaries(contents, site, platform="linux")

    # A missing manifest is one entry beside the Python text, not a traceback.
    third_party.mkdir()
    assert host_licence_errors(third_party, uncovered) == [
        f"{third_party} lacks {PYTHON_LICENCE_NAME}",
        f"{third_party} lacks {MANIFEST_NAME}",
    ]

    (third_party / PYTHON_LICENCE_NAME).write_text("PSF")
    (third_party / MANIFEST_NAME).write_text(
        "# header\nnot-bundled.so\tpkg\tdebian-pkg-copyright\n"
    )
    assert host_licence_errors(third_party, uncovered) == [
        f"libhost.so.1 is in no wheel's RECORD and not in {MANIFEST_NAME}",
        f"{MANIFEST_NAME} names debian-pkg-copyright, which {third_party} lacks",
    ]

    (third_party / MANIFEST_NAME).write_text("libhost.so.1\tpkg\tdebian-pkg-copyright\n")
    (third_party / "debian-pkg-copyright").write_text("notice")
    assert host_licence_errors(third_party, uncovered) == []


def test_a_malformed_or_empty_manifest_line_is_an_error_not_a_traceback(tmp_path):
    third_party = tmp_path / "third-party"
    _fill(third_party, [PYTHON_LICENCE_NAME])
    (third_party / MANIFEST_NAME).write_text("libhost.so.1\tpkg\n")
    assert host_licence_errors(third_party, []) == [
        f"{MANIFEST_NAME} line 1 is not three tab-separated fields"
    ]
    (third_party / MANIFEST_NAME).write_text("libhost.so.1\tpkg\t\n")
    assert host_licence_errors(third_party, []) == [
        f"{MANIFEST_NAME} names no licence text for libhost.so.1"
    ]


def test_the_host_check_alone_fails_the_run(tmp_path, monkeypatch):
    contents, _ = _host_bundle(tmp_path)
    executable = contents.parent / "daubED"
    executable.write_bytes(b"")
    monkeypatch.setattr(vfb, "bundle_executable", lambda: executable)
    monkeypatch.setattr(vfb, "_run_mode", lambda exe, mode: 0)
    monkeypatch.setattr(vfb, "_check_licence_texts", lambda exe: 0)
    monkeypatch.setattr(vfb, "_check_qt_notices", lambda exe: 0)
    assert vfb.main() == 1
    monkeypatch.setattr(vfb, "_check_host_licence_texts", lambda exe: 0)
    assert vfb.main() == 0


def test_the_qt_check_alone_fails_the_run(tmp_path, monkeypatch):
    # The tmp bundle holds no Qt notices file, which the real check must fail.
    contents, _ = _host_bundle(tmp_path)
    executable = contents.parent / "daubED"
    executable.write_bytes(b"")
    monkeypatch.setattr(vfb, "bundle_executable", lambda: executable)
    monkeypatch.setattr(vfb, "_run_mode", lambda exe, mode: 0)
    monkeypatch.setattr(vfb, "_check_licence_texts", lambda exe: 0)
    monkeypatch.setattr(vfb, "_check_host_licence_texts", lambda exe: 0)
    assert vfb.main() == 1
    monkeypatch.setattr(vfb, "_check_qt_notices", lambda exe: 0)
    assert vfb.main() == 0


def test_the_qt_check_names_an_unmapped_binary(tmp_path, capsys):
    executable = tmp_path / "daubED" / "daubED"
    contents = executable.parent / vfb.CONTENTS_DIR
    _fill(contents / "third-party", [])
    (contents / "third-party" / BUNDLED_SUPPLEMENT).write_text("Repositories: qtbase\n")
    _fill(contents / "PyQt5" / "Qt5" / "lib", ["libQt5Core.so.5"])
    assert vfb._check_qt_notices(executable, platform="linux") == 0
    _fill(contents / "PyQt5" / "Qt5" / "plugins" / "sqldrivers", ["libqsqlite.so"])
    assert vfb._check_qt_notices(executable, platform="linux") == 1
    assert "plugins/sqldrivers/libqsqlite.so is bundled" in capsys.readouterr().out
