"""The macOS build's rules, run on any platform: every function takes the
platform as an argument and the Mach-O reader works on bytes, so a
macOS-shaped tree, TOC or binary is checked on Linux too. A predicate that
knew only Linux's names would find nothing in a macOS bundle (a framework's
library has no suffix at all) and pass it silently."""

from __future__ import annotations

import plistlib
import struct
from pathlib import Path

import pytest
from PIL import Image, ImageChops

import tools.verify_frozen_build as vfb
from tests.test_qt_notices import _fake_fetch
from tools.collect_licenses import NOTICES_DIR, RUNTIME_CPYTHON_DIR
from tools.gen_app_icon import render, write_icns
from tools.host_licences import (
    CPYTHON_SUPPLEMENTS,
    MANIFEST_NAME,
    MSVC_RUNTIME_NAME,
    PYTHON_LICENCE_NAME,
    RUNTIME_PACKAGE,
    _runtime_collection,
    cpython_notices_name,
    parse_manifest,
    plan_host_licences,
    uncovered_binaries,
)
from tools.host_runtime import without_host_provided
from tools.macho import (
    CPU_ARCH_ABI64,
    CPU_TYPE_ARM,
    CPU_TYPE_X86,
    FAT_MAGIC,
    LC_BUILD_VERSION,
    LC_VERSION_MIN_MACOSX,
    MH_MAGIC_64,
    MachOError,
    floor,
    is_macho,
    minimums,
)
from tools.macho import main as macho_main
from tools.qt_notices import (
    QT_BINARY_REPOS,
    QT_BINARY_REPOS_DARWIN,
    SUPPLEMENT_NAME,
    bundled_qt_binaries,
    covered_repos,
    qt_binary_gaps,
    qt_toc_names,
    regenerate,
    wheel_platform,
)
from tools.shared_objects import bundled_shared_object, is_shared_object

ARM64 = CPU_TYPE_ARM | CPU_ARCH_ABI64
X86_64 = CPU_TYPE_X86 | CPU_ARCH_ABI64


def _packed(version: str) -> int:
    parts = [int(p) for p in version.split(".")] + [0, 0]
    return parts[0] << 16 | parts[1] << 8 | parts[2]


def thin(cputype: int = ARM64, minimum: str | None = "14.0", legacy: bool = False) -> bytes:
    """A 64-bit little-endian Mach-O header with one version load command."""
    commands = b""
    if minimum is not None:
        if legacy:
            commands = struct.pack("<4I", LC_VERSION_MIN_MACOSX, 16, _packed(minimum), 0)
        else:
            commands = struct.pack("<6I", LC_BUILD_VERSION, 24, 1, _packed(minimum), 0, 0)
    ncmds = 1 if commands else 0
    header = struct.pack("<8I", MH_MAGIC_64, cputype, 0, 6, ncmds, len(commands), 0, 0)
    return header + commands


def fat(*slices: bytes) -> bytes:
    offset = 4096
    table, body = b"", b""
    for data in slices:
        cputype = struct.unpack_from("<I", data, 4)[0]
        table += struct.pack(">5I", cputype, 0, offset + len(body), len(data), 12)
        body += data
    head = struct.pack(">II", FAT_MAGIC, len(slices)) + table
    return head + b"\0" * (offset - len(head)) + body


# The Mach-O reader.


def test_a_thin_binary_reports_its_build_version_minimum(tmp_path):
    path = tmp_path / "lib.so"
    path.write_bytes(thin(minimum="14.0"))
    assert minimums(path) == {"arm64": "14.0"}


def test_the_legacy_command_and_a_patch_level_are_read_too(tmp_path):
    path = tmp_path / "lib.so"
    path.write_bytes(thin(minimum="10.13.4", legacy=True))
    assert minimums(path) == {"arm64": "10.13.4"}


def test_a_fat_binary_reports_each_slice(tmp_path):
    path = tmp_path / "Python"
    path.write_bytes(fat(thin(X86_64, "10.9"), thin(ARM64, "11.0")))
    assert minimums(path) == {"x86_64": "10.9", "arm64": "11.0"}
    assert is_macho(path)


def test_the_floor_is_the_highest_arm64_minimum_and_other_slices_do_not_count(tmp_path):
    paths = []
    for name, data in {
        "a.so": thin(minimum="11.0"),
        "numpy.so": thin(minimum="14.0"),
        "fat": fat(thin(X86_64, "15.0"), thin(ARM64, "10.13")),
        "intel-only": thin(X86_64, "15.0"),
        "none.dylib": thin(minimum=None),
    }.items():
        (tmp_path / name).write_bytes(data)
        paths.append(tmp_path / name)
    best, lines = floor(paths)
    assert best == "14.0"
    assert any(line.startswith("no arm64") and "intel-only" in line for line in lines)
    assert any(line.strip().startswith("-") and "none.dylib" in line for line in lines)


def test_non_macho_files_are_refused_and_not_counted(tmp_path):
    elf = tmp_path / "x.so"
    elf.write_bytes(b"\x7fELF" + b"\0" * 60)
    java = tmp_path / "A.class"
    java.write_bytes(struct.pack(">II", FAT_MAGIC, 52) + b"\0" * 32)
    archive = tmp_path / "libstub.a"
    archive.write_bytes(fat(b"!<arch>\n" + b"\0" * 24))
    for path in (elf, java, archive):
        assert not is_macho(path)
    with pytest.raises(MachOError):
        minimums(elf)


@pytest.mark.parametrize(
    "data",
    [
        thin(minimum="14.0")[:-4],
        thin(minimum="14.0", legacy=True)[:-8],
        fat(thin(ARM64, "11.0"), thin(X86_64, "10.9"))[:20],
    ],
    ids=["build-version", "legacy", "fat-table"],
)
def test_a_truncated_file_is_a_macho_error_not_a_struct_error(tmp_path, data):
    path = tmp_path / "cut.dylib"
    path.write_bytes(data)
    with pytest.raises(MachOError):
        minimums(path)


def test_the_floor_cli_reads_a_bundle_tree_and_fails_on_one_with_no_floor(tmp_path, capsys):
    bundle = tmp_path / "_internal"
    (bundle / "numpy").mkdir(parents=True)
    (bundle / "numpy" / "core.so").write_bytes(thin(minimum="14.0"))
    (bundle / "Python").write_bytes(thin(minimum="11.0"))
    (bundle / "base_library.zip").write_bytes(b"PK")
    (bundle / "link").symlink_to("Python")
    assert macho_main([str(bundle)]) == 0
    out = capsys.readouterr().out
    assert out.endswith("floor: 14.0\n")
    assert "link" not in out and "base_library" not in out
    (tmp_path / "empty").mkdir()
    assert macho_main([str(tmp_path / "empty")]) == 1
    assert capsys.readouterr().out == "floor: none\n"


# The app icon.


def test_the_icns_holds_a_per_size_render_in_every_slot_up_to_1024(tmp_path):
    path = tmp_path / "daubED.icns"
    write_icns(path)
    with Image.open(path) as icns:
        slots = {(w * scale, scale) for w, _, scale in icns.info["sizes"]}
    assert (1024, 2) in slots and (32, 2) in slots
    # Each slot is that size's own render, never a resample of another.
    for pixels, scale in ((1024, 2), (32, 2)):
        with Image.open(path) as icns:
            icns.size = (pixels // scale, pixels // scale)
            icns.load(scale=scale)
            assert ImageChops.difference(icns.convert("RGBA"), render(pixels)).getbbox() is None


# The shared-object predicate and the bundle walks.


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("PyQt5/Qt5/lib/QtCore.framework/Versions/5/QtCore", True),
        ("Python.framework/Versions/3.11/Python", True),
        ("python3.11/lib-dynload/_ssl.cpython-311-darwin.so", True),
        ("libssl.3.dylib", True),
        ("PyQt5/Qt5/lib/QtCore.framework/Resources/Info.plist", False),
        ("PyQt5/Qt5/lib/QtCore.framework/Versions/5/Other", False),
        ("Python", False),
    ],
)
def test_darwin_names_a_framework_library_by_its_path(path, expected):
    assert is_shared_object(path, platform="darwin") is expected


def test_an_extensionless_macho_counts_on_darwin_only(tmp_path):
    path = tmp_path / "helper"
    path.write_bytes(thin())
    assert bundled_shared_object(path, "helper", platform="darwin")
    assert not bundled_shared_object(path, "helper", platform="linux")


def test_uncovered_binaries_finds_frameworks_dylibs_and_bare_machos_on_darwin(tmp_path):
    site = tmp_path / "site-packages"
    dist_info = site / "pillow-12.3.0.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "RECORD").write_text("PIL/.dylibs/libz.1.dylib,,\n")
    contents = tmp_path / "_internal"
    for relative in (
        "PIL/.dylibs/libz.1.dylib",
        "Python.framework/Versions/3.11/Python",
        "libssl.3.dylib",
        "python3.11/lib-dynload/_ssl.cpython-311-darwin.so",
        "oddly-named-helper",
    ):
        (contents / relative).parent.mkdir(parents=True, exist_ok=True)
        (contents / relative).write_bytes(thin())
    (contents / "Python").symlink_to("Python.framework/Versions/3.11/Python")
    (contents / "base_library.zip").write_bytes(b"PK")
    assert uncovered_binaries(contents, site, platform="darwin") == [
        "Python.framework/Versions/3.11/Python",
        "libssl.3.dylib",
        "oddly-named-helper",
        "python3.11/lib-dynload/_ssl.cpython-311-darwin.so",
    ]


def test_darwin_leaves_no_file_out():
    toc = [("PyQt5/Qt5/plugins/platforms/libqwebgl.dylib", "/x", "BINARY")]
    assert without_host_provided(toc, platform="darwin") == toc


# Host licences from the python.org framework build.

VERSION = "3.11.9"
DYNLOAD = "lib/python3.11/lib-dynload"


@pytest.fixture
def framework(tmp_path):
    """A fake python.org framework install, the notices and an empty site-packages."""
    base = tmp_path / "Python.framework" / "Versions" / "3.11"
    (base / DYNLOAD).mkdir(parents=True)
    # Bytes, not text: a Windows run would write CRLF and the copy is compared exactly.
    (base / "lib" / "python3.11" / "LICENSE.txt").write_bytes(b"PSF only\n")
    for relative in ("Python", "lib/libssl.3.dylib", "lib/libncursesw.5.dylib"):
        (base / relative).write_bytes(thin())
    (base / DYNLOAD / "_ssl.cpython-311-darwin.so").write_bytes(thin())
    notices = tmp_path / "runtime-cpython"
    notices.mkdir()
    (notices / cpython_notices_name(VERSION)).write_bytes(b"OpenSSL\n")
    site = tmp_path / "site-packages"
    site.mkdir()
    return base, notices, site


def _mac_collect(framework, binaries):
    base, notices, site = framework
    # A win32 directory that does not exist: macOS must not ask for it.
    return _runtime_collection(binaries, site, base, VERSION, "darwin", notices, notices / "absent")


def test_the_framework_runtime_lands_in_the_manifest_with_its_texts(framework):
    base = framework[0]
    binaries = [
        ("Python.framework/Versions/3.11/Python", str(base / "Python"), "BINARY"),
        ("Python", "Python.framework/Versions/3.11/Python", "SYMLINK"),
        ("libssl.3.dylib", str(base / "lib" / "libssl.3.dylib"), "BINARY"),
        (
            "python3.11/lib-dynload/_ssl.cpython-311-darwin.so",
            str(base / DYNLOAD / "_ssl.cpython-311-darwin.so"),
            "EXTENSION",
        ),
    ]
    files, gaps = _mac_collect(framework, binaries)
    assert gaps == []
    texts = [PYTHON_LICENCE_NAME, cpython_notices_name(VERSION)]
    assert parse_manifest(files[MANIFEST_NAME].decode()) == {
        "Python.framework/Versions/3.11/Python": (RUNTIME_PACKAGE, texts),
        "libssl.3.dylib": (RUNTIME_PACKAGE, texts),
        "python3.11/lib-dynload/_ssl.cpython-311-darwin.so": (RUNTIME_PACKAGE, texts),
    }
    assert files[PYTHON_LICENCE_NAME] == b"PSF only\n"
    assert MSVC_RUNTIME_NAME not in files
    assert "macOS framework build" in files[MANIFEST_NAME].decode()


def test_an_untabled_install_dylib_and_a_homebrew_library_are_gaps_by_name(framework, tmp_path):
    base = framework[0]
    brew = tmp_path / "opt" / "homebrew" / "lib" / "libssl.3.dylib"
    binaries = [
        ("libncursesw.5.dylib", str(base / "lib" / "libncursesw.5.dylib"), "BINARY"),
        ("libssl.3.dylib", str(brew), "BINARY"),
    ]
    files, gaps = _mac_collect(framework, binaries)
    assert len(gaps) == 2
    assert gaps[0].startswith("libncursesw.5.dylib") and "DARWIN_RUNTIME" in gaps[0]
    assert gaps[1].startswith("libssl.3.dylib") and "not from the Python install" in gaps[1]
    assert parse_manifest(files[MANIFEST_NAME].decode()) == {}


def test_only_the_install_lib_dynload_counts_as_the_standard_library(framework):
    # The same file name one directory up is not a CPython extension module.
    base = framework[0]
    stray = base / "lib" / "_ssl.cpython-311-darwin.so"
    stray.write_bytes(thin())
    _, gaps = _mac_collect(framework, [("_ssl.cpython-311-darwin.so", str(stray), "EXTENSION")])
    assert len(gaps) == 1 and "DARWIN_RUNTIME" in gaps[0]


def test_the_framework_licence_and_the_exact_version_notices_are_required(framework, tmp_path):
    _, notices, site = framework
    bare = tmp_path / "bare-install"
    bare.mkdir()
    files, gaps = _runtime_collection([], site, bare, "3.11.10", "darwin", notices, notices)
    assert PYTHON_LICENCE_NAME not in files
    assert len(gaps) == 2
    # The message names the path in the host's own separators.
    licence = str(Path("lib", "python3.11", "LICENSE.txt"))
    assert "no Python licence text" in gaps[0] and licence in gaps[0]
    assert "--regenerate-cpython-notices 3.11.10" in gaps[1]


def test_darwin_has_a_host_licence_rule():
    # Whatever this host's own install holds, darwin must not fall through
    # to the refusal an unknown platform gets.
    plan = plan_host_licences([], Path("/nonexistent-site"), platform="darwin")
    assert not [gap for gap in plan.gaps if "no host-licence rule" in gap]


def test_the_checked_in_cpython_notices_are_where_both_platforms_look():
    assert (CPYTHON_SUPPLEMENTS / cpython_notices_name(VERSION)).is_file()
    assert CPYTHON_SUPPLEMENTS == RUNTIME_CPYTHON_DIR


# Qt notices for the macOS wheel.


def test_the_wheel_platform_of_a_macos_wheel_is_darwin(tmp_path):
    (tmp_path / "WHEEL").write_text("Wheel-Version: 1.0\nTag: py3-none-macosx_11_0_arm64\n")
    assert wheel_platform(tmp_path) == "darwin"


def test_darwin_toc_names_skip_framework_symlinks_and_find_the_anchor():
    toc = [
        ("PyQt5/Qt5/lib/QtCore.framework/Versions/5/QtCore", "/x", "BINARY"),
        ("PyQt5/Qt5/lib/QtCore.framework/QtCore", "Versions/Current/QtCore", "SYMLINK"),
        ("PyQt5/Qt5/lib/QtCore.framework/Resources/Info.plist", "/x", "DATA"),
        ("PyQt5/Qt5/plugins/platforms/libqcocoa.dylib", "/x", "BINARY"),
    ]
    names = qt_toc_names(toc, platform="darwin")
    assert names == ["lib/QtCore.framework/Versions/5/QtCore", "plugins/platforms/libqcocoa.dylib"]
    assert qt_binary_gaps(names, {"qtbase"}, platform="darwin") == []


def test_an_unmapped_darwin_binary_is_a_gap_and_a_missing_anchor_too():
    names = ["lib/QtCore.framework/Versions/5/QtCore", "lib/QtSql.framework/Versions/5/QtSql"]
    gaps = qt_binary_gaps(names, {"qtbase"}, platform="darwin")
    assert len(gaps) == 1 and "QtSql" in gaps[0]
    (gap,) = qt_binary_gaps(["plugins/platforms/libqcocoa.dylib"], {"qtbase"}, platform="darwin")
    assert "QtCore.framework" in gap


def test_the_bundle_walk_finds_framework_libraries(tmp_path):
    root = tmp_path / "PyQt5" / "Qt5"
    library = root / "lib" / "QtCore.framework" / "Versions" / "5" / "QtCore"
    library.parent.mkdir(parents=True)
    library.write_bytes(thin())
    (root / "lib" / "QtCore.framework" / "QtCore").symlink_to("Versions/5/QtCore")
    assert bundled_qt_binaries(tmp_path, platform="darwin") == [
        "lib/QtCore.framework/Versions/5/QtCore"
    ]


def test_the_shared_linux_notices_cover_every_darwin_repository():
    directory = NOTICES_DIR / "supplements" / "wheels" / "pyqt5_qt5-5.15.19"
    text = (directory / SUPPLEMENT_NAME).read_text(encoding="utf-8")
    assert set(QT_BINARY_REPOS_DARWIN.values()) <= covered_repos(text)
    # Which is why regenerating from the Linux wheel alone keeps them covered.
    assert set(QT_BINARY_REPOS_DARWIN.values()) <= set(QT_BINARY_REPOS.values())


def test_regenerating_from_the_macos_wheel_is_refused(tmp_path, capsys):
    site = tmp_path / "site-packages"
    dist_info = site / "pyqt5_qt5-5.15.19.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "WHEEL").write_text("Wheel-Version: 1.0\nTag: py3-none-macosx_11_0_arm64\n")
    notices = tmp_path / "notices"
    assert regenerate(site, notices, _fake_fetch) == 1
    assert "regenerate from the linux wheel" in capsys.readouterr().out
    assert not notices.exists()


def test_every_darwin_entry_is_a_name_the_predicate_accepts():
    rejected = [n for n in QT_BINARY_REPOS_DARWIN if not is_shared_object(n, platform="darwin")]
    assert rejected == []


# verify_frozen_build's macOS checks: the .app against the onedir beside it.


def _write(root, relative, data=None):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(thin() if data is None else data)
    return path


ONEDIR_BINARIES = (
    "python3.11/lib-dynload/_ssl.cpython-311-darwin.so",
    "PIL/.dylibs/libz.1.dylib",
    "Python.framework/Versions/3.11/Python",
    "libssl.3.dylib",
)


@pytest.fixture
def bundles(tmp_path):
    """A fake onedir and the `.app` BUNDLE would make from it: dotted
    directories renamed under Frameworks, one binary living in Resources."""
    contents = tmp_path / "dist" / "daubED" / vfb.CONTENTS_DIR
    for relative in ONEDIR_BINARIES:
        _write(contents, relative, thin(minimum="11.0"))
    _write(contents, "base_library.zip", b"PK")
    executable = _write(contents.parent, "daubED", thin(minimum="11.0"))
    app = tmp_path / "dist" / vfb.APP_NAME
    frameworks = app / "Contents" / "Frameworks"
    _write(frameworks, "python3__dot__11/lib-dynload/_ssl.cpython-311-darwin.so")
    _write(frameworks, "PIL/__dot__dylibs/libz.1.dylib")
    _write(frameworks, "Python.framework/Versions/3.11/Python")
    _write(frameworks, "libssl.3.dylib")
    (app / "Contents" / "Resources").mkdir(parents=True, exist_ok=True)
    (app / "Contents" / "Resources" / "libssl.3.dylib").symlink_to("../Frameworks/libssl.3.dylib")
    (frameworks / "python3.11").symlink_to("python3__dot__11")
    _write(app / "Contents" / "MacOS", "daubED", thin(minimum="11.0"))
    with (app / "Contents" / "Info.plist").open("wb") as handle:
        plistlib.dump({"LSMinimumSystemVersion": "14.0"}, handle)
    return app, contents, executable


def test_an_app_holding_the_onedir_binaries_under_renamed_directories_matches(bundles):
    app, contents, _ = bundles
    assert vfb.app_binary_differences(app, contents) == []


def test_a_binary_on_one_side_only_is_named(bundles):
    app, contents, _ = bundles
    _write(contents, "numpy/_core/_umath.cpython-311-darwin.so")
    _write(app / "Contents" / "Frameworks", "stray.dylib")
    assert vfb.app_binary_differences(app, contents) == [
        "numpy/_core/_umath.cpython-311-darwin.so is in the onedir but not in daubED.app",
        "stray.dylib is in daubED.app but not in the onedir",
    ]


def test_the_plist_minimum_must_equal_the_bundled_floor(bundles):
    app, contents, executable = bundles
    assert vfb.floor_errors(app, contents, executable)[1] == [
        f"{app / 'Contents' / 'Info.plist'} declares macOS 14.0; the bundled binaries need 11.0"
    ]
    _write(contents, "numpy/_core/_umath.cpython-311-darwin.so", thin(minimum="14.0"))
    lines, errors = vfb.floor_errors(app, contents, executable)
    assert errors == [] and len(lines) == len(ONEDIR_BINARIES) + 2


def test_an_intel_only_binary_and_a_missing_plist_minimum_are_errors(bundles):
    app, contents, executable = bundles
    _write(contents, "numpy/core.so", thin(X86_64, "14.0"))
    with (app / "Contents" / "Info.plist").open("wb") as handle:
        plistlib.dump({}, handle)
    errors = vfb.floor_errors(app, contents, executable)[1]
    assert len(errors) == 2
    assert errors[0].endswith("core.so (x86_64) has no arm64 slice")
    assert "declares no LSMinimumSystemVersion" in errors[1]


def test_the_host_runtime_check_says_it_does_not_apply_on_darwin(tmp_path, capsys):
    assert vfb._check_host_runtime(tmp_path / "daubED", platform="darwin") == 0
    assert "not applicable on darwin" in capsys.readouterr().out
