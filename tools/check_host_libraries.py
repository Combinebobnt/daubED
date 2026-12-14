#!/usr/bin/env python3
"""Compares the host libraries a frozen Linux bundle carries against the
checked-in list of what a correct one carries, by exact set.

    .venv/bin/python3 tools/check_host_libraries.py              # compare
    .venv/bin/python3 tools/check_host_libraries.py --packages   # for apt
    .venv/bin/python3 tools/check_host_libraries.py --update     # accept

**Why a second check beside `tools/verify_frozen_build.py`.** That one proves
every host library in a bundle has its licence text; it cannot tell that a
library is absent. PyInstaller copies a system library only when it finds it
on the build host, so a host that lacks one (a container image with a short
package list, say) produces a bundle that passes every licence check and then
fails on a user's machine. The reverse matters as well: a library nobody
expected is one whose licence nobody has read.

`packaging/host-libraries.expected` is that list, the first two columns of a
verified bundle's `HOST-LIBRARIES.txt`: the path inside the bundle's contents
directory and the Debian package it came from. Its package column is also the
single source of what the container build installs, which is what `--packages`
prints. When a build legitimately gains or loses a library (a new standard
library extension module, usually), run `--update` on a verified bundle and
commit the result, so the change is read in a diff rather than discovered on
the next hosted build.

`--update` works on Debian 12 only, the release build's system. The package
column is that system's naming (another distribution calls `libssl3`
`libssl3t64`), so a list accepted elsewhere would send the container build
after packages Debian 12 does not have.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.host_licences import MANIFEST_NAME, ManifestError, parse_manifest  # noqa: E402

EXPECTED = ROOT / "packaging" / "host-libraries.expected"
DEFAULT_MANIFEST = ROOT / "dist" / "daubED" / "_internal" / "third-party" / MANIFEST_NAME
#: Where Debian states its release: `12.15` on the release build's system.
DEBIAN_VERSION = Path("/etc/debian_version")

_HEADER = """\
# The host libraries a correct Linux bundle carries: the path inside the
# bundle's contents directory, a tab, and the Debian 12 package it comes from.
# tools/check_host_libraries.py compares every build against this list, and
# the container build installs exactly the packages named here. Regenerate
# with `tools/check_host_libraries.py --update`, never by hand.
"""


class ExpectedError(ValueError):
    pass


def parse_expected(text: str) -> dict[str, str]:
    entries: dict[str, str] = {}
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) != 2 or not all(fields):
            raise ExpectedError(f"{EXPECTED.name} line {number} is not two tab-separated fields")
        if fields[0] in entries:
            raise ExpectedError(f"{EXPECTED.name} line {number} repeats {fields[0]}")
        entries[fields[0]] = fields[1]
    return entries


def bundled(manifest_text: str) -> dict[str, str]:
    """A bundle manifest reduced to path and package."""
    return {dest: package for dest, (package, _) in parse_manifest(manifest_text).items()}


def differences(expected: dict[str, str], found: dict[str, str]) -> list[str]:
    """One line per library missing from the bundle, extra in it, or taken
    from another package than expected. Empty when the two agree."""
    lines: list[str] = []
    for path in sorted(expected.keys() | found.keys()):
        want, have = expected.get(path), found.get(path)
        if have is None:
            lines.append(f"MISSING  {path} ({want}): expected, not in this bundle")
        elif want is None:
            lines.append(f"EXTRA  {path} ({have}): in this bundle, not expected")
        elif want != have:
            lines.append(f"MOVED  {path}: expected from {want}, this bundle's is from {have}")
    return lines


def packages(expected: dict[str, str]) -> list[str]:
    return sorted(set(expected.values()))


def render_expected(found: dict[str, str]) -> str:
    return _HEADER + "".join(f"{path}\t{package}\n" for path, package in sorted(found.items()))


def on_debian_12() -> bool:
    try:
        return DEBIAN_VERSION.read_text(encoding="utf-8").startswith("12.")
    except OSError:
        return False


def _replace(path: Path, text: str) -> None:
    # Never truncate the checked-in list in place: write beside it, then swap.
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temp, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument(
        "manifest",
        nargs="?",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=f"a bundle's {MANIFEST_NAME} (default: the one under dist/daubED)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--packages",
        action="store_true",
        help="print each expected Debian package once and exit; reads no bundle",
    )
    mode.add_argument(
        "--update",
        action="store_true",
        help=f"rewrite packaging/{EXPECTED.name} from the manifest (Debian 12 only)",
    )
    args = parser.parse_args(argv)

    try:
        if args.packages:
            print("\n".join(packages(parse_expected(EXPECTED.read_text(encoding="utf-8")))))
            return 0
        if not args.manifest.is_file():
            print(f"check_host_libraries: no manifest at {args.manifest}", file=sys.stderr)
            return 1
        found = bundled(args.manifest.read_text(encoding="utf-8"))
        if args.update:
            if not on_debian_12():
                print(
                    "check_host_libraries: --update refused, this system is not Debian 12."
                    f" packaging/{EXPECTED.name} names Debian 12 packages; regenerate it"
                    " from a bundle built there (packaging/build_linux_container.sh).",
                    file=sys.stderr,
                )
                return 1
            _replace(EXPECTED, render_expected(found))
            print(f"check_host_libraries: wrote {len(found)} libraries to {EXPECTED}")
            return 0
        expected = parse_expected(EXPECTED.read_text(encoding="utf-8"))
    except (ExpectedError, ManifestError, OSError) as error:
        print(f"check_host_libraries: {error}", file=sys.stderr)
        return 1

    lines = differences(expected, found)
    for line in lines:
        print(line)
    if lines:
        print(
            f"check_host_libraries: FAILED, {len(lines)} differences from"
            f" packaging/{EXPECTED.name}. Either this build host is not Debian 12 or is"
            " missing a package, or the bundle's contents changed. For the second only,"
            " and only on Debian 12, read the new list and accept it with --update."
        )
        return 1
    print(
        f"check_host_libraries: PASSED, {len(found)} libraries"
        f" from {len(packages(expected))} packages"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
