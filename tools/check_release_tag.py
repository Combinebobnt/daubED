#!/usr/bin/env python3
"""Stops a release build whose tag does not name the version the tree would
ship. The release workflow runs it first, so a mistyped or premature tag
fails before any build minutes are spent.

    python3 tools/check_release_tag.py v0.1

A tag is consistent when it is `v` plus `daubed.__version__`, that version is
not a `-dev` one, `CHANGELOG.md`'s newest heading is the same version, and
the release body made from that heading's section is neither empty nor longer
than GitHub accepts. `import daubed` needs neither Qt nor numpy, so this runs
on a bare interpreter.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.release_notes import (  # noqa: E402
    CHANGELOG,
    headings,
    newest_released_version,
    render,
)

#: A version still carrying this suffix is work in progress, never a release.
DEV_SUFFIX = "-dev"


def check(tag: str, package_version: str, changelog: str) -> str | None:
    """Why `tag` cannot be released from this tree, or None when it can."""
    if not tag.startswith("v"):
        return f"tag {tag!r} does not start with 'v'"
    version = tag.removeprefix("v")

    if version != package_version:
        return f"tag {tag!r} does not match daubed.__version__ {package_version!r}"

    if version.endswith(DEV_SUFFIX):
        return (
            f"version {version!r} is a development version; set daubed.__version__"
            " and the CHANGELOG.md heading to the release version before tagging"
        )

    if version not in headings(changelog):
        return f"CHANGELOG.md has no section for version {version!r}"

    newest = newest_released_version(changelog)
    if version != newest:
        return f"tag {tag!r} does not match CHANGELOG.md's newest heading {newest!r}"

    # The body is built here, long before the release job writes it, so a
    # section that is empty or too long for GitHub stops the tag at once.
    try:
        render(version, changelog)
    except ValueError as error:
        return str(error)

    return None


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: check_release_tag.py <tag>", file=sys.stderr)
        return 2

    import daubed

    error = check(args[0], daubed.__version__, CHANGELOG.read_text(encoding="utf-8"))
    if error is not None:
        print(f"check_release_tag: {error}", file=sys.stderr)
        return 1
    print(f"check_release_tag: {args[0]} is consistent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
