#!/usr/bin/env python3
"""Prints the GitHub release body for a tag: that version's `CHANGELOG.md`
section, then a footer saying where the corresponding source is. The release
workflow writes the output to a file and makes the draft release from it.

    python3 tools/release_notes.py v0.1 [--artifacts DIR]

With `--artifacts`, the footer describes the macOS app only when DIR holds
its zip: the macOS leg is optional for a release, and a body must not
describe a file the release lacks.

The changelog readers live here rather than in `daubed/` because
`CHANGELOG.md` is a repository document that no bundle carries, so nothing
the program imports may read it. Every function takes the changelog's text,
so the tests pass their own instead of depending on the live file.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHANGELOG = ROOT / "CHANGELOG.md"

#: GitHub refuses a release body longer than this many characters.
BODY_LIMIT = 125_000

_HEADING_RE = re.compile(r"^## \[(?P<version>[^\]]+)\]")

_FOOTER = """\
---

**Corresponding source:** the source of this release is the "Source code" \
archive GitHub attaches to this tag. The Python wheels inside the Linux and \
Windows bundles are the versions pinned in `constraints.txt` at this tag, \
each installable from PyPI; on Windows that includes Qt itself, the \
PyQt5-Qt5 5.15.2 wheel pinned for that platform. The libraries the Linux \
bundles carry from the build system come from the Debian packages, at the \
versions, listed in their `.build-info.txt` file. The Windows bundle's Python \
runtime is the python.org build named in its own `.build-info.txt` file. \
Every bundle holds the licence texts for all of these in its `third-party` \
directory.\
"""
_MACOS_FOOTER = """The macOS app's Python runtime is the python.org framework build, and its \
Qt the PyQt5-Qt5 wheel pinned for every platform but Windows, both named in \
its own `.build-info.txt` file, which also lists the oldest macOS each \
bundled binary declares.\
"""
MACOS_ZIP_GLOB = "*-macos-arm64.zip"


def headings(changelog: str) -> list[str]:
    """Every `## [x]` heading's text, in file order."""
    found = (_HEADING_RE.match(line) for line in changelog.splitlines())
    return [match.group("version") for match in found if match is not None]


def newest_released_version(changelog: str) -> str | None:
    return next((name for name in headings(changelog) if name != "Unreleased"), None)


def section_for(version: str, changelog: str) -> str:
    """The lines under `version`'s heading, up to the next version heading.
    Raises ValueError when the changelog has no such heading."""
    body: list[str] | None = None
    for line in changelog.splitlines():
        match = _HEADING_RE.match(line)
        if match is not None:
            if body is not None:
                break
            if match.group("version") == version:
                body = []
        elif body is not None:
            body.append(line)
    if body is None:
        raise ValueError(f"CHANGELOG.md has no section for version {version!r}")
    return "\n".join(body).strip()


def render(version: str, changelog: str, macos: bool = True) -> str:
    """The release body for `version`, its footer describing the macOS app
    when `macos`. Raises ValueError on an unknown version, an empty section
    or a body GitHub would refuse. The default is the longest body, which is
    what the tag check must fit."""
    section = section_for(version, changelog)
    if not section:
        raise ValueError(f"CHANGELOG.md's section for version {version!r} is empty")
    footer = f"{_FOOTER}\n\n{_MACOS_FOOTER}" if macos else _FOOTER
    body = f"{section}\n\n{footer}\n"
    if len(body) > BODY_LIMIT:
        raise ValueError(
            f"the release body for {version!r} is {len(body)} characters, over GitHub's"
            f" limit of {BODY_LIMIT}; shorten that CHANGELOG.md section"
        )
    return body


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) not in (1, 3) or (len(args) == 3 and args[1] != "--artifacts"):
        print("usage: release_notes.py <tag> [--artifacts DIR]", file=sys.stderr)
        return 2
    macos = len(args) == 1 or any(Path(args[2]).glob(MACOS_ZIP_GLOB))
    try:
        changelog = CHANGELOG.read_text(encoding="utf-8")
        body = render(args[0].removeprefix("v"), changelog, macos)
    except ValueError as error:
        print(f"release_notes: {error}", file=sys.stderr)
        return 1
    print(body, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
