"""Drift guard: `daubed.__version__` and `CHANGELOG.md`'s newest heading are
two statements of the same fact, and nothing else notices when they disagree.

**The changelog is read inside each function, never at import time.** The
frozen build's `--self-check` imports every `daubed.*` module, and
`CHANGELOG.md` is deliberately not bundled (it is a repository document, not
program data), so a module-level read here would be a module-level read there
too and would break the check it is meant to support.
"""

from __future__ import annotations

import re
from pathlib import Path

import daubed

ROOT = Path(__file__).resolve().parent.parent
_HEADING_RE = re.compile(r"^## \[(?P<version>[^\]]+)\]")


def _headings() -> list[str]:
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    return [
        match.group("version")
        for match in (_HEADING_RE.match(line) for line in text.splitlines())
        if match is not None
    ]


def test_the_changelog_has_a_released_version_heading():
    headings = [name for name in _headings() if name != "Unreleased"]
    assert headings, "CHANGELOG.md has no `## [x.y]` heading"


def test_the_version_matches_the_newest_changelog_heading():
    newest = next(name for name in _headings() if name != "Unreleased")
    assert daubed.__version__ == newest


def test_the_window_reports_the_package_version():
    """Help > About reads `main_window.VERSION`, which is this same string
    under another name. Pinned because the About box is the one place a user
    can read the version, so a stale second copy there is invisible until a
    bug report quotes the wrong build."""
    from daubed.ui import main_window

    assert main_window.VERSION == daubed.__version__
