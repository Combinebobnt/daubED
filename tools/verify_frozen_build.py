#!/usr/bin/env python3
"""Runs the frozen build's own two verification modes, checks the bundled
third-party licence texts for wheels, for host libraries and for the code
built into the bundled Qt binaries, checks the files the build leaves out
stayed out, and reports every result.

    .venv/bin/python3 -m PyInstaller packaging/daubed.spec --noconfirm
    .venv/bin/python3 tools/verify_frozen_build.py

**A frozen build that starts is not evidence of a correct build.** daubED's
licence viewer, help browser and addon loader all fail soft on a missing
path, so a bundle that lost its data files still opens a window and still
looks healthy; only the content is gone. `--self-check` asserts through the
program's own accessors instead, and `--smoke` builds a real window on top of
that to catch a Qt platform plugin that did not make it into the bundle.

The licence check compares the bundle's `_internal/third-party/` against
the file names `tools/collect_licenses.py` derives from this venv, by exact
name: a bundle missing any text a dependency requires to travel with it fails,
and so does any gap in this venv (a crate notices file out of date, say).

The host licence check reads the bundle rather than the build's TOC, so it
also catches a binary the collector never attributed: every shared object no
wheel's `RECORD` lists must have a line in `third-party/HOST-LIBRARIES.txt`
(see `tools/host_licences.py`), every text that file names must exist, and so
must `python-LICENSE.txt`, for the bundled standard library.

The Qt licence coverage check also reads the bundle: every shared object under
`PyQt5/Qt5/` must be one `tools/qt_notices.py` maps to a Qt repository, and
that repository must be on the `Repositories:` line of the bundle's own
`pyqt5_qt5-QT-THIRD-PARTY.txt`.

The host-runtime check fails on any file `tools/host_runtime.py` leaves out
found in the bundle. On Linux one that slipped back in raises the glibc floor
silently: the build still runs on the machine that made it. On Windows the
left-out files are Qt's OpenGL fallbacks and the Universal CRT.

On Windows a seventh check requires `third-party/MSVC-RUNTIME.txt` wherever
the bundle carries a Microsoft C++ runtime file, wheel content included.

Every platform-dependent check takes the platform as an argument, so each is
tested on Linux against a Windows-shaped tree too.

All the checks run even when an earlier one fails, so one invocation shows
every result rather than hiding the later ones behind the first.
"""

from __future__ import annotations

import subprocess
import sys
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.collect_licenses import bundle_gaps, expected_files  # noqa: E402
from tools.host_licences import (  # noqa: E402
    host_licence_errors,
    msvc_runtime_errors,
    uncovered_binaries,
)
from tools.host_runtime import bundled_host_provided  # noqa: E402
from tools.qt_notices import bundled_qt_binaries, qt_notice_errors  # noqa: E402

#: The onedir's contents directory, as the spec leaves PyInstaller's default.
CONTENTS_DIR = "_internal"
BUILD_COMMAND = ".venv/bin/python3 -m PyInstaller packaging/daubed.spec --noconfirm"


def bundle_executable() -> Path:
    if sys.platform == "win32":
        return ROOT / "dist" / "daubED" / "daubED.exe"
    return ROOT / "dist" / "daubED" / "daubED"


def _run_mode(executable: Path, mode: str) -> int:
    print(f"=== {mode} ===")
    # A frozen Windows exe writes its pipe in the ANSI code page; a byte the
    # decoder cannot read must not crash the check instead of failing it.
    result = subprocess.run(
        [str(executable), mode],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="backslashreplace",
    )
    print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    verdict = "PASSED" if result.returncode == 0 else f"FAILED (exit {result.returncode})"
    print(f"verify_frozen_build: {mode} {verdict}")
    return result.returncode


def missing_licence_texts(third_party: Path, expected: set[str]) -> list[str]:
    """Each expected file name absent from `third_party`; a missing directory
    is one entry. Extra files are not a failure."""
    if not third_party.is_dir():
        return [f"{third_party} (the whole directory)"]
    return [name for name in sorted(expected) if not (third_party / name).is_file()]


def _check_licence_texts(executable: Path) -> int:
    print("=== third-party licence texts ===")
    third_party = executable.parent / CONTENTS_DIR / "third-party"
    site_packages = Path(sysconfig.get_paths()["purelib"])
    # A gap drops its file from the expected set, so it must fail here too
    # or a stale bundle from before the gap would pass.
    gaps = bundle_gaps(site_packages)
    expected = expected_files(site_packages)
    missing = missing_licence_texts(third_party, expected)
    for gap in gaps:
        print(f"GAP  {gap}")
    for name in missing:
        print(f"MISSING  {name}")
    failed = bool(gaps or missing)
    if not failed:
        print(f"OK  third-party licence texts: {len(expected)} files")
    print(f"verify_frozen_build: licence texts {'FAILED' if failed else 'PASSED'}")
    return 1 if failed else 0


def _check_host_licence_texts(executable: Path, platform: str = sys.platform) -> int:
    print("=== host licence texts ===")
    contents = executable.parent / CONTENTS_DIR
    purelib = Path(sysconfig.get_paths()["purelib"])
    uncovered = uncovered_binaries(contents, purelib, platform)
    errors = host_licence_errors(contents / "third-party", uncovered)
    for error in errors:
        print(f"MISSING  {error}")
    if not errors:
        print(f"OK  host licence texts: {len(uncovered)} binaries covered")
    print(f"verify_frozen_build: host licence texts {'FAILED' if errors else 'PASSED'}")
    return 1 if errors else 0


def _check_qt_notices(executable: Path, platform: str = sys.platform) -> int:
    print("=== qt licence coverage ===")
    contents = executable.parent / CONTENTS_DIR
    errors = qt_notice_errors(contents, platform)
    for error in errors:
        print(f"MISSING  {error}")
    if not errors:
        count = len(bundled_qt_binaries(contents, platform))
        print(f"OK  qt licence coverage: {count} binaries covered")
    print(f"verify_frozen_build: qt licence coverage {'FAILED' if errors else 'PASSED'}")
    return 1 if errors else 0


def _check_host_runtime(executable: Path, platform: str = sys.platform) -> int:
    windows = platform == "win32"
    print("=== files left out ===" if windows else "=== libraries left to the host ===")
    bundled = bundled_host_provided(executable.parent / CONTENTS_DIR, platform)
    for name in bundled:
        print(f"BUNDLED  {name}")
    if not bundled:
        what = "files left out" if windows else "host-provided libraries"
        print(f"OK  none of the {what} is bundled")
    label = "left-out files" if windows else "host runtime"
    print(f"verify_frozen_build: {label} {'FAILED' if bundled else 'PASSED'}")
    return 1 if bundled else 0


def _check_msvc_runtime(executable: Path) -> int:
    print("=== microsoft c++ runtime notice ===")
    errors = msvc_runtime_errors(executable.parent / CONTENTS_DIR)
    for error in errors:
        print(f"MISSING  {error}")
    if not errors:
        print("OK  every Microsoft C++ runtime file is covered")
    print(f"verify_frozen_build: msvc runtime {'FAILED' if errors else 'PASSED'}")
    return 1 if errors else 0


def main() -> int:
    executable = bundle_executable()
    if not executable.is_file():
        print(f"No frozen build at {executable}. Build it first:", file=sys.stderr)
        print(f"  {BUILD_COMMAND}", file=sys.stderr)
        return 1

    self_check = _run_mode(executable, "--self-check")
    smoke = _run_mode(executable, "--smoke")
    licences = _check_licence_texts(executable)
    host_licences = _check_host_licence_texts(executable)
    qt_notices = _check_qt_notices(executable)
    host_runtime = _check_host_runtime(executable)
    msvc_runtime = _check_msvc_runtime(executable) if sys.platform == "win32" else 0

    total = sum(f.stat().st_size for f in executable.parent.rglob("*") if f.is_file())
    print(f"Bundle size: {total / (1024 * 1024):.1f} MiB ({executable.parent})")

    failed = (self_check, smoke, licences, host_licences, qt_notices, host_runtime, msvc_runtime)
    return 1 if any(failed) else 0


if __name__ == "__main__":
    raise SystemExit(main())
