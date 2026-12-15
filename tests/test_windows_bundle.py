"""The Windows build's rules, run on any platform: every function takes the
platform as an argument, so a Windows-shaped tree or TOC is checked on Linux
too. A predicate that knew only Linux's names would find nothing in a Windows
bundle and pass it silently, which is the failure most of these guard."""

from __future__ import annotations

import csv
import io
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

import tools.verify_frozen_build as vfb
from tests.test_entry_frozen import _load_entry_frozen
from tests.test_qt_notices import _fake_fetch
from tools.collect_licenses import NOTICES_DIR, wheel_supplement_dir
from tools.gen_app_icon import ICO_SIZES, write_ico
from tools.host_licences import (
    MANIFEST_NAME,
    MSVC_RUNTIME_NAME,
    PYTHON_LICENCE_NAME,
    RUNTIME_PACKAGE,
    WINDOWS_LICENCE_HEADING,
    _runtime_collection,
    cpython_notices_name,
    msvc_runtime_errors,
    parse_manifest,
    uncovered_binaries,
)
from tools.host_runtime import without_host_provided
from tools.qt_notices import (
    BUNDLED_SUPPLEMENT,
    ICU_NAME,
    MSVC_REPO,
    QT_BINARY_REPOS_WIN32,
    SUPPLEMENT_NAME,
    covered_repos,
    qt_binary_gaps,
    qt_notice_errors,
    qt_tag,
    qt_toc_names,
    regenerate,
    wheel_platform,
)
from tools.win_version import file_version

ROOT = Path(__file__).resolve().parent.parent
VERSION = "3.11.9"


# Left-out files and the shared-object predicate.


def test_the_win32_filter_drops_gl_fallbacks_webgl_and_the_ucrt_and_keeps_qwindows():
    def entry(dest):
        return (dest, f"C:/src/{dest}", "BINARY")

    kept = [
        entry("PyQt5\\Qt5\\plugins\\platforms\\qwindows.dll"),
        entry("PyQt5/Qt5/bin/Qt5Core.dll"),
        entry("python311.dll"),
    ]
    dropped = [
        entry("PyQt5\\Qt5\\bin\\opengl32sw.dll"),
        entry("PyQt5/Qt5/plugins/platforms/qwebgl.dll"),
        entry("PyQt5/Qt5/bin/libEGL.dll"),
        entry("UCRTBASE.DLL"),
        entry("api-ms-win-crt-runtime-l1-1-0.dll"),
    ]
    assert without_host_provided(dropped[:2] + kept + dropped[2:], platform="win32") == kept
    # Linux's list is its own: the same TOC loses nothing there.
    assert len(without_host_provided(kept + dropped, platform="linux")) == 8


def _wheel_and_host_tree(tmp_path):
    site = tmp_path / "site-packages"
    dist_info = site / "numpy-2.4.6.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "RECORD").write_text("numpy/_core/_multiarray.cp311-win_amd64.pyd,,\n")
    contents = tmp_path / "daubED" / vfb.CONTENTS_DIR
    (contents / "numpy" / "_core").mkdir(parents=True)
    (contents / "numpy" / "_core" / "_multiarray.cp311-win_amd64.pyd").write_bytes(b"MZ")
    (contents / "python311.dll").write_bytes(b"MZ")
    (contents / "_SSL.PYD").write_bytes(b"MZ")
    (contents / "libhost.so.1").write_bytes(b"\x7fELF")
    return contents, site


def test_uncovered_binaries_finds_dlls_and_pyds_on_windows_and_sos_on_linux(tmp_path):
    contents, site = _wheel_and_host_tree(tmp_path)
    assert uncovered_binaries(contents, site, platform="win32") == ["_SSL.PYD", "python311.dll"]
    assert uncovered_binaries(contents, site, platform="linux") == ["libhost.so.1"]


def test_a_wheel_dll_bundled_under_its_importers_spelling_is_still_wheel_content(tmp_path):
    # PyInstaller names a dependency as the importing DLL spells it.
    site = tmp_path / "site-packages"
    dist_info = site / "PyQt5_Qt5-5.15.2.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "RECORD").write_text("PyQt5/Qt5/bin/msvcp140.dll,,\n")
    contents = tmp_path / "contents"
    (contents / "PyQt5" / "Qt5" / "bin").mkdir(parents=True)
    (contents / "PyQt5" / "Qt5" / "bin" / "MSVCP140.dll").write_bytes(b"MZ")
    assert uncovered_binaries(contents, site, platform="win32") == []


# Host licences from the python.org runtime table.


@pytest.fixture
def runtime(tmp_path):
    """A fake python.org install, its supplements and an empty site-packages."""
    base = tmp_path / "Python311"
    (base / "DLLs").mkdir(parents=True)
    (base / "LICENSE.txt").write_text(f"PSF\n{WINDOWS_LICENCE_HEADING}\nbzip2\n")
    supplements = tmp_path / "runtime-win32"
    supplements.mkdir()
    (supplements / cpython_notices_name(VERSION)).write_text("expat\n")
    (supplements / MSVC_RUNTIME_NAME).write_text("Microsoft\n")
    site = tmp_path / "site-packages"
    site.mkdir()
    return base, supplements, site


def _win_collect(runtime, binaries):
    base, supplements, site = runtime
    return _runtime_collection(binaries, site, base, VERSION, "win32", supplements, supplements)


def test_covered_runtime_files_land_in_the_manifest_with_their_texts(runtime):
    base = runtime[0]
    binaries = [
        ("python311.dll", str(base / "python311.dll"), "BINARY"),
        ("_ssl.pyd", str(base / "DLLs" / "_ssl.pyd"), "EXTENSION"),
        ("VCRUNTIME140.dll", str(base / "VCRUNTIME140.dll"), "BINARY"),
    ]
    files, gaps = _win_collect(runtime, binaries)
    assert gaps == []
    manifest = parse_manifest(files[MANIFEST_NAME].decode())
    cpython = cpython_notices_name(VERSION)
    assert manifest == {
        "VCRUNTIME140.dll": (RUNTIME_PACKAGE, [PYTHON_LICENCE_NAME, cpython, MSVC_RUNTIME_NAME]),
        "_ssl.pyd": (RUNTIME_PACKAGE, [PYTHON_LICENCE_NAME, cpython]),
        "python311.dll": (RUNTIME_PACKAGE, [PYTHON_LICENCE_NAME, cpython]),
    }
    assert {PYTHON_LICENCE_NAME, cpython, MSVC_RUNTIME_NAME} <= set(files)
    assert "python.org" in files[MANIFEST_NAME].decode()


def test_an_unknown_pyd_and_a_file_from_outside_the_install_are_gaps_by_name(runtime, tmp_path):
    base = runtime[0]
    binaries = [
        ("_mystery.pyd", str(base / "DLLs" / "_mystery.pyd"), "EXTENSION"),
        ("zlib1.dll", str(tmp_path / "elsewhere" / "zlib1.dll"), "BINARY"),
    ]
    _, gaps = _win_collect(runtime, binaries)
    assert len(gaps) == 2
    assert gaps[0].startswith("_mystery.pyd") and "WINDOWS_RUNTIME" in gaps[0]
    assert gaps[1].startswith("zlib1.dll") and "not from the Python install" in gaps[1]


def test_a_licence_text_without_the_windows_conditions_is_a_gap(runtime):
    (runtime[0] / "LICENSE.txt").write_text("PSF only, as Linux's Lib/LICENSE.txt\n")
    files, gaps = _win_collect(runtime, [])
    assert PYTHON_LICENCE_NAME not in files
    assert len(gaps) == 1 and WINDOWS_LICENCE_HEADING in gaps[0]


def test_the_incorporated_software_notices_are_required_for_the_exact_version(runtime):
    base, supplements, site = runtime
    files, gaps = _runtime_collection([], site, base, "3.11.10", "win32", supplements, supplements)
    assert len(gaps) == 1
    assert cpython_notices_name("3.11.10") in gaps[0]
    assert "--regenerate-cpython-notices 3.11.10" in gaps[0]


def test_a_wheel_copy_of_the_msvc_runtime_needs_the_statement(tmp_path):
    contents = tmp_path / "contents"
    (contents / "numpy.libs").mkdir(parents=True)
    (contents / "numpy.libs" / "msvcp140-abc.dll").write_bytes(b"MZ")
    (contents / "numpy.libs" / "libopenblas.dll").write_bytes(b"MZ")
    (errors,) = [msvc_runtime_errors(contents)]
    assert len(errors) == 1 and errors[0].startswith("numpy.libs/msvcp140-abc.dll")
    (contents / "third-party").mkdir()
    (contents / "third-party" / MSVC_RUNTIME_NAME).write_text("Microsoft\n")
    assert msvc_runtime_errors(contents) == []


# Qt notices for the Windows wheel.


@pytest.mark.parametrize(
    ("version", "tag"),
    [("5.15.2", "v5.15.2"), ("5.14.1", "v5.14.1"), ("5.15.3", "v5.15.3-lts-lgpl"),
     ("5.15.19", "v5.15.19-lts-lgpl")],
)  # fmt: skip
def test_the_tag_rule_splits_at_the_first_commercial_lts_release(version, tag):
    assert qt_tag(version) == tag


@pytest.mark.parametrize(
    ("tag", "platform"),
    [("py3-none-win_amd64", "win32"), ("py3-none-manylinux2014_x86_64", "linux")],
)
def test_the_wheel_platform_comes_from_its_tag(tmp_path, tag, platform):
    (tmp_path / "WHEEL").write_text(f"Wheel-Version: 1.0\nTag: {tag}\n")
    assert wheel_platform(tmp_path) == platform


def test_win32_toc_names_with_backslash_dests_are_recognised_and_the_anchor_found():
    toc = [
        ("PyQt5\\Qt5\\bin\\Qt5Core.dll", "C:/x", "BINARY"),
        ("PyQt5\\Qt5\\plugins\\platforms\\qwindows.dll", "C:/x", "BINARY"),
        ("PyQt5\\QtCore.pyd", "C:/x", "EXTENSION"),
    ]
    names = qt_toc_names(toc, platform="win32")
    assert names == ["bin/Qt5Core.dll", "plugins/platforms/qwindows.dll"]
    assert qt_binary_gaps(names, {"qtbase"}, platform="win32") == []


def test_an_unmapped_win32_dll_is_a_gap_and_a_missing_anchor_too():
    gaps = qt_binary_gaps(["bin/Qt5Core.dll", "bin/Qt5Sql.dll"], {"qtbase"}, platform="win32")
    assert len(gaps) == 1 and "bin/Qt5Sql.dll" in gaps[0]
    (gap,) = qt_binary_gaps(["plugins/platforms/qwindows.dll"], {"qtbase"}, platform="win32")
    assert "bin/Qt5Core.dll" in gap


def test_the_msvc_runtime_in_qts_bin_is_covered_only_with_the_statement(tmp_path):
    root = tmp_path / "PyQt5" / "Qt5" / "bin"
    root.mkdir(parents=True)
    for name in ("Qt5Core.dll", "msvcp140.dll"):
        (root / name).write_bytes(b"MZ")
    third_party = tmp_path / "third-party"
    third_party.mkdir()
    (third_party / BUNDLED_SUPPLEMENT).write_text(f"Repositories: {MSVC_REPO} (x), qtbase\n")
    errors = qt_notice_errors(tmp_path, platform="win32")
    assert any(MSVC_RUNTIME_NAME in e for e in errors)
    assert any("bin/msvcp140.dll" in e for e in errors)
    (third_party / MSVC_RUNTIME_NAME).write_text("Microsoft\n")
    assert qt_notice_errors(tmp_path, platform="win32") == []


def test_regenerate_from_the_capitalised_windows_wheel_writes_the_normalised_directory(tmp_path):
    site = tmp_path / "site-packages"
    dist_info = site / "PyQt5_Qt5-5.15.2.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "WHEEL").write_text("Wheel-Version: 1.0\nTag: py3-none-win_amd64\n")
    bin_dir = site / "PyQt5" / "Qt5" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "Qt5Core.dll").write_bytes(b"MZ Qt 5.15.2 (x86_64")
    fetched: list[str] = []

    def fetch(url):
        fetched.append(url)
        return _fake_fetch(url)

    assert regenerate(site, tmp_path / "notices", fetch) == 0
    directory = tmp_path / "notices" / "supplements" / "wheels" / "pyqt5_qt5-5.15.2"
    text = (directory / SUPPLEMENT_NAME).read_text()
    assert covered_repos(text) == set(QT_BINARY_REPOS_WIN32.values())
    assert "at tag v5.15.2," in text
    assert not (directory / ICU_NAME).exists()
    # A pseudo-repository is never fetched from qt/.
    assert not any(MSVC_REPO in url or "icu" in url for url in fetched)


WIN32_NOTICES = NOTICES_DIR / "supplements" / "wheels" / "pyqt5_qt5-5.15.2"


def test_the_checked_in_windows_notices_cover_every_mapped_repository():
    text = (WIN32_NOTICES / SUPPLEMENT_NAME).read_text(encoding="utf-8")
    assert covered_repos(text) == set(QT_BINARY_REPOS_WIN32.values())
    assert not (WIN32_NOTICES / ICU_NAME).exists()


def _installed_qt_dist_info() -> Path:
    import PyQt5

    site = Path(PyQt5.__file__).resolve().parent.parent
    (dist_info,) = site.glob("[Pp]y[Qq]t5_[Qq]t5-*.dist-info")
    return dist_info


# Defined only where it can run rather than skipped elsewhere, to keep the
# skip count fixed: only a Windows interpreter has the Windows wheel installed.
if sys.platform == "win32":

    def test_the_installed_windows_wheel_is_the_one_the_notices_describe():
        dist_info = _installed_qt_dist_info()
        assert wheel_supplement_dir(dist_info, NOTICES_DIR) == WIN32_NOTICES
        with (dist_info / "RECORD").open(newline="", encoding="utf-8") as handle:
            recorded = {row[0].lower() for row in csv.reader(handle) if row}
        missing = [n for n in QT_BINARY_REPOS_WIN32 if f"pyqt5/qt5/{n}".lower() not in recorded]
        assert missing == []


# The executable's icon and version resource.


def test_the_ico_holds_every_size_windows_picks_from(tmp_path):
    path = tmp_path / "daubED.ico"
    write_ico(path)
    with Image.open(path) as ico:
        assert ico.info["sizes"] == {(s, s) for s in ICO_SIZES}


@pytest.mark.parametrize(
    ("version", "fields"),
    [("0.1.0-dev", (0, 1, 0, 0)), ("1.0", (1, 0, 0, 0)), ("1.0.3", (1, 0, 3, 0))],
)
def test_the_file_version_is_the_leading_integers_padded_to_four(version, fields):
    assert file_version(version) == fields


@pytest.mark.parametrize("version", ["dev", "1.2.3.4.5", "70000.0"])
def test_a_version_windows_cannot_hold_is_refused(version):
    with pytest.raises(ValueError):
        file_version(version)


# Check output that survives a byte the code page cannot carry.


def test_the_check_modes_reconfigure_their_output_to_escape_what_they_cannot_encode(monkeypatch):
    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding="cp1252", errors="strict", newline="\n")
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(sys, "stderr", io.TextIOWrapper(io.BytesIO(), encoding="cp1252"))
    _load_entry_frozen().reconfigure_check_output()
    print("\u2713 \udcff")
    stream.flush()
    assert buffer.getvalue() == "\u2713 \\udcff\n".encode()


def test_run_mode_reports_a_child_writing_an_undecodable_byte(capsys):
    child = "-cimport sys; sys.stdout.buffer.write(b'ok \\xff'); sys.exit(3)"
    assert vfb._run_mode(Path(sys.executable), child) == 3
    assert "ok \\xff" in capsys.readouterr().out


# Line endings of the shell scripts Git Bash runs.


def test_every_tracked_shell_script_checks_out_with_lf():
    scripts = subprocess.run(
        ["git", "ls-files", "*.sh"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    assert "packaging/collect_release_windows.sh" in scripts
    attrs = subprocess.run(
        ["git", "check-attr", "eol", *scripts],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert attrs == [f"{s}: eol: lf" for s in scripts]
