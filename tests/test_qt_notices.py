"""`tools/qt_notices.py`: the notices for ICU and the third-party code built
into the bundled Qt binaries, and the check that every bundled Qt binary comes
from a repository those notices cover.

Default tier: every fetch is a dict, plus two checks of the real tree (the
installed wheel and the checked-in notices) so a table edit without a
regenerate, or a wheel upgrade, turns the suite red before a release build.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import pytest

from tools.collect_licenses import KNOWN_SUPPLEMENTED, NOTICES_DIR, wheel_supplement_dir
from tools.qt_notices import (
    BUNDLED_ICU,
    BUNDLED_SUPPLEMENT,
    ICU_NAME,
    ICU_REPO,
    QT_ANCHOR,
    QT_BINARY_REPOS,
    SUPPLEMENT_NAME,
    Attribution,
    NoticeError,
    attribution_paths,
    bundled_qt_binaries,
    checked_in_repos,
    covered_repos,
    licence_paths,
    parse_attribution,
    qt_binary_gaps,
    qt_notice_errors,
    qt_toc_names,
    regenerate,
    render,
)

#: The checked-in notices describe the Linux wheels, so the tests holding them
#: against the installed one answer only on Linux.
LINUX_WHEELS = pytest.mark.skipif(
    sys.platform != "linux", reason="the checked-in notices are for the Linux wheels"
)

APACHE = b"Apache License\nTERMS AND CONDITIONS FOR USE, REPRODUCTION,\n  AND DISTRIBUTION\n"
POINTER = b"Licensed under the Apache License, Version 2.0; see the gradle LICENSE.\n"
MIT = b"Permission is hereby granted, free of charge, to any person\n"


def test_attribution_json_with_raw_newlines_and_a_lone_object_parses():
    raw = b'[{"Id": "a", "Copyright": "Copyright 1\nCopyright 2"}]'
    assert parse_attribution(raw)[0]["Copyright"] == "Copyright 1\nCopyright 2"
    assert parse_attribution(b'{"Id": "b"}') == [{"Id": "b"}]


def test_licence_paths_take_a_list_a_relative_path_or_nothing():
    assert licence_paths({"LicenseFiles": ["A", "B"]}, "src/3rdparty/libjpeg") == [
        "src/3rdparty/libjpeg/A",
        "src/3rdparty/libjpeg/B",
    ]
    assert licence_paths(
        {"LicenseFile": "../../3rdparty/freetype/LICENSE.txt"}, "src/gui/text"
    ) == ["src/3rdparty/freetype/LICENSE.txt"]
    assert licence_paths({"License": "Public Domain"}, "src/3rdparty/md5") == []


def _att(entry: dict, path="src/3rdparty/x/qt_attribution.json", repo="qtbase") -> Attribution:
    return Attribution(repo, path, entry)


def test_a_repeated_text_points_back_and_public_domain_prints_only_its_copyright():
    attributions = [
        _att({"Id": "a", "Name": "A", "LicenseFile": "LICENSE"}, "src/a/qt_attribution.json"),
        _att({"Id": "b", "Name": "B", "LicenseFile": "COPYING"}, "src/b/qt_attribution.json"),
        _att({"Id": "md5", "Name": "MD5", "License": "Public Domain", "Copyright": "by X"}),
    ]
    texts = {("qtbase", "src/a/LICENSE"): MIT, ("qtbase", "src/b/COPYING"): MIT}
    text = render("5.15.19", ["icu", "qtbase", "qtempty"], attributions, texts)
    assert text.count("Permission is hereby granted") == 1
    assert "---- src/b/COPYING: identical to qtbase/src/a/LICENSE above ----" in text
    assert "==== MD5 (md5) [qtbase/src/3rdparty/x] ====\nLicense: Public Domain" in text
    assert "Copyright: by X" in text
    assert covered_repos(text) == {"icu", "qtbase", "qtempty"}
    assert "qtempty (no third-party code)" in text


def _android(extra_entries=()):
    # The android case: an entry whose only file is a pointer, and a text-less
    # entry sharing its LicenseId.
    attributions = [
        _att({"Id": "android", "LicenseId": "Apache-2.0", "LicenseFile": "LICENSE"}),
        _att({"Id": "tika", "LicenseId": "Apache-2.0", "License": "Apache License 2.0"}),
        *extra_entries,
    ]
    return attributions, {("qtbase", "src/3rdparty/x/LICENSE"): POINTER}


def test_a_textless_licence_id_is_met_only_by_a_full_text_somewhere():
    attributions, texts = _android()
    with pytest.raises(NoticeError, match=r"tika.*no full text for Apache-2\.0"):
        render("5.15.19", ["qtbase"], attributions, texts)

    gradle = _att({"Id": "gradle", "LicenseFile": "gradle/LICENSE"})
    attributions, texts = _android([gradle])
    texts[("qtbase", "src/3rdparty/x/gradle/LICENSE")] = APACHE
    assert "the full Apache-2.0 text appears in this file" in render(
        "5.15.19", ["qtbase"], attributions, texts
    )

    attributions, texts = _android()
    text = render("5.15.19", ["qtbase"], attributions, texts, [("Apache-2.0.txt", APACHE)])
    assert "---- extra/Apache-2.0.txt (supplied, not in any Qt repository) ----" in text


@pytest.mark.parametrize("licence", ["BSD", "public domain", "Public Domain, see header"])
def test_an_entry_with_no_file_no_id_and_not_exactly_public_domain_is_refused(licence):
    with pytest.raises(NoticeError, match="no licence file, no LicenseId"):
        render("5.15.19", ["qtbase"], [_att({"Id": "x", "License": licence})], {})


def _tree(*paths):
    return json.dumps({"tree": [{"path": p, "type": "blob"} for p in paths]}).encode()


def test_tree_listing_failures_raise_and_an_empty_repository_is_an_answer():
    with pytest.raises(NoticeError, match="returned no tree: API rate limit"):
        attribution_paths("qtbase", "t", lambda url: b'{"message": "API rate limit exceeded"}')
    truncated = json.dumps({"tree": [], "truncated": True}).encode()
    with pytest.raises(NoticeError, match="truncated"):
        attribution_paths("qtbase", "t", lambda url: truncated)
    listing = _tree("README", "src/3rdparty/a/qt_attribution.json")
    assert attribution_paths("qtbase", "t", lambda url: listing) == [
        "src/3rdparty/a/qt_attribution.json"
    ]


def _site(tmp_path, qt=b"Qt 5.15.19 (x86_64", icu=b"\x0056.1\x00") -> Path:
    site = tmp_path / "site-packages"
    (site / "pyqt5_qt5-5.15.19.dist-info").mkdir(parents=True)
    (site / "pyqt5_qt5-5.15.19.dist-info" / "WHEEL").write_text(
        "Wheel-Version: 1.0\nTag: py3-none-manylinux2014_x86_64\n"
    )
    lib = site / "PyQt5" / "Qt5" / "lib"
    lib.mkdir(parents=True)
    (lib / "libQt5Core.so.5").write_bytes(b"\x7fELF" + qt)
    (lib / "libicuuc.so.56").write_bytes(b"\x7fELF" + icu)
    return site


def _fake_fetch(url: str) -> bytes:
    if "api.github.com" in url:
        return _tree("src/3rdparty/a/qt_attribution.json") if "/qtbase/" in url else _tree()
    if url.endswith("qt_attribution.json"):
        return b'{"Id": "a", "Name": "A", "LicenseFile": "LICENSE"}'
    if url.endswith("icu4c/license.html"):
        return b"<html>ICU</html>"
    return MIT


def test_regenerate_writes_both_files_for_the_installed_version(tmp_path):
    site = _site(tmp_path)
    assert regenerate(site, tmp_path / "notices", _fake_fetch) == 0
    directory = tmp_path / "notices" / "supplements" / "wheels" / "pyqt5_qt5-5.15.19"
    assert covered_repos((directory / SUPPLEMENT_NAME).read_text()) == set(QT_BINARY_REPOS.values())
    assert (directory / ICU_NAME).read_bytes() == b"<html>ICU</html>"


@pytest.mark.parametrize(
    "libs", [{"qt": b"Qt 5.15.18 (x86_64"}, {"icu": b"\x0056.10\x00"}], ids=["qt", "icu"]
)
def test_regenerate_refuses_a_wheel_its_sources_do_not_match(tmp_path, libs):
    site = _site(tmp_path, **libs)
    assert regenerate(site, tmp_path / "notices", _fake_fetch) == 1
    assert not (tmp_path / "notices").exists()


def test_a_refused_entry_writes_nothing(tmp_path):
    def fetch(url):
        if url.endswith("qt_attribution.json"):
            return b'{"Id": "x", "License": "BSD"}'
        return _fake_fetch(url)

    assert regenerate(_site(tmp_path), tmp_path / "notices", fetch) == 1
    assert not (tmp_path / "notices").exists()


def test_two_installed_copies_of_the_wheel_are_refused(tmp_path):
    site = _site(tmp_path)
    (site / "pyqt5_qt5-5.15.18.dist-info").mkdir()
    assert regenerate(site, tmp_path / "notices", _fake_fetch) == 1
    with pytest.raises(NoticeError, match="2 pyqt5_qt5 dist-info directories"):
        checked_in_repos(site, tmp_path / "notices")


def test_binary_gaps_name_an_unmapped_binary_and_an_uncovered_repository():
    known = "plugins/platforms/libqwebgl.so"
    names = [QT_ANCHOR, known, "plugins/sqldrivers/libqsqlite.so"]
    gaps = qt_binary_gaps(names, {"qtbase"}, platform="linux")
    assert len(gaps) == 2
    assert "libqwebgl.so comes from qtwebglplugin, which the Qt notices do not cover" in gaps[0]
    assert "libqsqlite.so is bundled but tools/qt_notices.py does not say" in gaps[1]
    assert qt_binary_gaps([QT_ANCHOR, known], {"qtbase", "qtwebglplugin"}, platform="linux") == []


def test_finding_no_qtcore_is_a_gap_not_a_pass():
    (gap,) = qt_binary_gaps([], {"qtbase"}, platform="linux")
    assert gap.startswith(f"no PyQt5/Qt5/{QT_ANCHOR} among the bundled files")


def _qt_bundle(contents: Path, names) -> None:
    for name in names:
        path = contents / "PyQt5" / "Qt5" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\x7fELF")


def test_bundled_binaries_skip_symlinks_and_other_files(tmp_path):
    _qt_bundle(tmp_path, ["lib/libQt5Core.so.5", "plugins/platforms/libqxcb.so"])
    root = tmp_path / "PyQt5" / "Qt5"
    (root / "lib" / "libQt5Core.so").symlink_to("libQt5Core.so.5")
    (root / "translations").mkdir()
    (root / "translations" / "qt_de.qm").write_bytes(b"")
    assert bundled_qt_binaries(tmp_path, platform="linux") == [
        "lib/libQt5Core.so.5",
        "plugins/platforms/libqxcb.so",
    ]


def test_toc_names_skip_root_symlinks_and_non_qt_entries():
    toc = [
        ("PyQt5/Qt5/lib/libQt5Core.so.5", "/site/PyQt5/Qt5/lib/libQt5Core.so.5", "BINARY"),
        ("libQt5Core.so.5", "PyQt5/Qt5/lib/libQt5Core.so.5", "SYMLINK"),
        ("PyQt5/QtCore.abi3.so", "/site/PyQt5/QtCore.abi3.so", "EXTENSION"),
    ]
    assert qt_toc_names(toc, platform="linux") == ["lib/libQt5Core.so.5"]


def test_a_bundle_without_its_notices_file_is_one_named_error(tmp_path):
    _qt_bundle(tmp_path, [QT_ANCHOR, "plugins/platforms/libqwebgl.so"])
    third_party = tmp_path / "third-party"
    errors = qt_notice_errors(tmp_path, platform="linux")
    assert errors[0] == f"{third_party} lacks {BUNDLED_SUPPLEMENT}"
    assert "libQt5Core.so.5 comes from qtbase" in errors[1]
    assert "libqwebgl.so comes from qtwebglplugin" in errors[2]

    third_party.mkdir()
    (third_party / BUNDLED_SUPPLEMENT).write_text("Repositories: qtbase, qtwebglplugin\n")
    assert qt_notice_errors(tmp_path, platform="linux") == []


def test_icu_counts_as_covered_only_with_its_licence_beside_the_notices(tmp_path):
    _qt_bundle(tmp_path, [QT_ANCHOR, "lib/libicuuc.so.56"])
    third_party = tmp_path / "third-party"
    third_party.mkdir()
    (third_party / BUNDLED_SUPPLEMENT).write_text(
        f"Repositories: icu (ICU 56.1, in {ICU_NAME}), qtbase\n"
    )
    errors = qt_notice_errors(tmp_path, platform="linux")
    assert errors[0] == f"{third_party} lacks {BUNDLED_ICU}"
    assert "libicuuc.so.56 comes from icu" in errors[1]
    (third_party / BUNDLED_ICU).write_text("<html>ICU</html>")
    assert qt_notice_errors(tmp_path, platform="linux") == []


def test_the_collector_requires_the_files_this_tool_writes():
    assert set(KNOWN_SUPPLEMENTED["pyqt5-qt5"]) == {SUPPLEMENT_NAME, ICU_NAME}


def _installed_qt_dist_info() -> Path:
    import PyQt5

    site = Path(PyQt5.__file__).resolve().parent.parent
    (dist_info,) = site.glob("pyqt5_qt5-*.dist-info")
    return dist_info


@LINUX_WHEELS
def test_every_mapped_binary_is_in_the_installed_wheel():
    with (_installed_qt_dist_info() / "RECORD").open(newline="", encoding="utf-8") as handle:
        recorded = {row[0] for row in csv.reader(handle) if row}
    missing = [n for n in QT_BINARY_REPOS if f"PyQt5/Qt5/{n}" not in recorded]
    assert missing == []


@LINUX_WHEELS
def test_the_checked_in_notices_cover_every_mapped_repository():
    directory = wheel_supplement_dir(_installed_qt_dist_info(), NOTICES_DIR)
    path = directory / SUPPLEMENT_NAME
    assert path.is_file(), "rerun tools/qt_notices.py --regenerate for the installed wheel"
    text = path.read_text(encoding="utf-8")
    assert covered_repos(text) == set(QT_BINARY_REPOS.values())
    assert (directory / ICU_NAME).is_file()
    # The Repositories line must match the entries, not merely the table.
    (line,) = [x for x in text.splitlines() if x.startswith("Repositories: ")]
    empty = {r for r in covered_repos(text) if f"{r} (no third-party code)" in line}
    for repo in covered_repos(text) - {ICU_REPO}:
        has_entries = re.search(rf"^==== .* \[{re.escape(repo)}/", text, re.M) is not None
        assert has_entries != (repo in empty), repo
