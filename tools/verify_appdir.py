#!/usr/bin/env python3
"""Structural verification of a staged AppImage AppDir.

    .venv/bin/python3 tools/verify_appdir.py build/AppDir

Purely structural on purpose: it reads files and never executes anything, so
it needs no executable bit and runs in an environment that cannot set one.
`packaging/build_appimage.sh` calls it after staging and before invoking
appimagetool, which is the last point at which a mis-staged AppDir is cheap to
fix rather than something to discover after shipping.

What it checks: every path in the layout table exists; AppRun execs a real
file inside the AppDir; the desktop entry parses and carries the keys a
launcher needs; all three icon copies are byte-identical 256x256 RGBA PNGs;
the documentation directory holds LICENSE and is not empty; its
`third-party/` is a byte-identical copy of the bundled onedir's licence
texts, of which there is at least one; every shared object in the bundled
onedir that no wheel's `RECORD` lists has a line in `HOST-LIBRARIES.txt`
whose texts are present, beside `python-LICENSE.txt`, so an AppDir staged
from an onedir built before host licence texts were collected fails; every
shared object under the onedir's `PyQt5/Qt5/` comes from a Qt repository
its `pyqt5_qt5-QT-THIRD-PARTY.txt` covers (see `tools/qt_notices.py`); none
of the libraries `tools/host_runtime.py` leaves to the host is in the onedir,
so an AppDir staged from an onedir built before they were left out fails; and
neither the developer's own `addons/` directory of user units nor any private
planning directory was swept in.

The `RECORD` files come from the running interpreter's site-packages, so run
it with the venv the onedir was built from: any other interpreter reports
every wheel's shared objects as uncovered.
"""

from __future__ import annotations

import configparser
import filecmp
import re
import sys
import sysconfig
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.host_licences import host_licence_errors, uncovered_binaries  # noqa: E402
from tools.host_runtime import bundled_host_provided  # noqa: E402
from tools.qt_notices import qt_notice_errors  # noqa: E402

REQUIRED_PATHS = [
    "AppRun",
    "daubED.desktop",
    "daubED.png",
    ".DirIcon",
    "usr/bin/daubED/daubED",
    "usr/share/applications/daubED.desktop",
    "usr/share/icons/hicolor/256x256/apps/daubED.png",
    "usr/share/doc/daubED/LICENSE",
]

REQUIRED_DESKTOP_KEYS = ["Type", "Name", "Exec", "Icon", "Categories"]

ICON_PATHS = [
    ".DirIcon",
    "daubED.png",
    "usr/share/icons/hicolor/256x256/apps/daubED.png",
]

ICON_SIZE = (256, 256)

#: Directory names that must never reach a shipped artifact: the user's own
#: addon units, and the private planning repository. A name match on a
#: *directory*, deliberately, because `daubed/addons.py` is the loader and
#: belongs in the bundle.
FORBIDDEN_DIRECTORY_NAMES = ("addons", "maintainer")


def _missing_paths(appdir: Path) -> list[str]:
    return [name for name in REQUIRED_PATHS if not (appdir / name).is_file()]


def _apprun_error(appdir: Path) -> str | None:
    text = (appdir / "AppRun").read_text()
    match = re.search(r'exec\s+"\$HERE/([^"]+)"', text)
    if match is None:
        return "AppRun does not exec a $HERE-relative path"
    if not (appdir / match.group(1)).is_file():
        return f"AppRun execs {match.group(1)}, which does not exist under {appdir}"
    return None


def _desktop_errors(appdir: Path) -> list[str]:
    parser = configparser.ConfigParser(strict=False, interpolation=None)
    try:
        parser.read(appdir / "daubED.desktop")
    except configparser.Error as error:
        return [f"daubED.desktop failed to parse: {error}"]
    if "Desktop Entry" not in parser:
        return ["daubED.desktop has no [Desktop Entry] section"]
    section = parser["Desktop Entry"]
    return [
        f"daubED.desktop is missing key {key!r}"
        for key in REQUIRED_DESKTOP_KEYS
        if not section.get(key, "").strip()
    ]


def _icon_errors(appdir: Path) -> list[str]:
    errors: list[str] = []
    contents: dict[str, bytes] = {}
    for relative in ICON_PATHS:
        path = appdir / relative
        if not path.is_file():
            continue
        with Image.open(path) as image:
            image.load()
            if image.mode != "RGBA":
                errors.append(f"{relative}: expected RGBA, got {image.mode}")
            if image.size != ICON_SIZE:
                errors.append(f"{relative}: expected {ICON_SIZE}, got {image.size}")
        contents[relative] = path.read_bytes()
    if len(set(contents.values())) > 1:
        errors.append(f"icon copies are not byte-identical: {sorted(contents)}")
    return errors


def third_party_errors(bundled: Path, documented: Path) -> list[str]:
    """`documented` must be a byte-identical copy of `bundled`, the onedir's
    own texts, and `bundled` must not be empty."""
    names = {p.name for p in bundled.iterdir() if p.is_file()} if bundled.is_dir() else set()
    if not names:
        return [f"no third-party licence texts in {bundled}"]
    shipped = (
        {p.name for p in documented.iterdir() if p.is_file()} if documented.is_dir() else set()
    )
    return (
        [f"{documented} lacks {name}" for name in sorted(names - shipped)]
        + [
            f"{documented} has {name}, which the bundle does not"
            for name in sorted(shipped - names)
        ]
        + [
            f"{documented / name} differs from the bundle's copy"
            for name in sorted(names & shipped)
            if not filecmp.cmp(bundled / name, documented / name, shallow=False)
        ]
    )


def host_errors(contents: Path, site_packages: Path) -> list[str]:
    """`verify_frozen_build`'s host licence check, against the onedir copy."""
    return host_licence_errors(
        contents / "third-party", uncovered_binaries(contents, site_packages, "linux")
    )


def qt_errors(contents: Path) -> list[str]:
    """`verify_frozen_build`'s Qt licence coverage check, against the onedir copy."""
    return qt_notice_errors(contents, "linux")


def host_runtime_errors(contents: Path) -> list[str]:
    """`verify_frozen_build`'s host runtime check, against the onedir copy."""
    return [
        f"{contents / name} is bundled, which raises the glibc floor"
        for name in bundled_host_provided(contents, "linux")
    ]


def _leaked_directories(appdir: Path) -> list[str]:
    return [
        str(path.relative_to(appdir))
        for path in appdir.rglob("*")
        if path.is_dir() and path.name in FORBIDDEN_DIRECTORY_NAMES
    ]


def verify(appdir: Path) -> list[str]:
    missing = _missing_paths(appdir)
    if missing:
        # Everything below assumes these exist, so stop here rather than
        # cascade a pile of unrelated failures out of one bad staging run.
        return [f"missing required path: {name}" for name in missing]

    errors: list[str] = []
    apprun = _apprun_error(appdir)
    if apprun is not None:
        errors.append(apprun)
    errors += _desktop_errors(appdir)
    errors += _icon_errors(appdir)

    doc_dir = appdir / "usr" / "share" / "doc" / "daubED"
    if not any(doc_dir.iterdir()):
        errors.append(f"{doc_dir} is empty")
    contents = appdir / "usr" / "bin" / "daubED" / "_internal"
    errors += third_party_errors(contents / "third-party", doc_dir / "third-party")
    errors += host_errors(contents, Path(sysconfig.get_paths()["purelib"]))
    errors += qt_errors(contents)
    errors += host_runtime_errors(contents)

    errors += [f"leaked directory in the AppDir: {name}" for name in _leaked_directories(appdir)]
    return errors


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: verify_appdir.py <appdir>", file=sys.stderr)
        return 2
    appdir = Path(sys.argv[1])
    if not appdir.is_dir():
        print(f"no such directory: {appdir}", file=sys.stderr)
        return 2

    errors = verify(appdir)
    if errors:
        for error in errors:
            print(f"verify_appdir: {error}", file=sys.stderr)
        return 1
    print(f"verify_appdir: {appdir} OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
