"""Help Contents: the topic pages shipped at `daubed/help/*.md`, discovered
rather than declared in one hand-written list.

**Qt-free, like `command_registry.py`**: this module decides what pages
exist, what they are titled, how each splits into `## ` sections and their
slugs, and which images it references, so it is testable with no
`QApplication` and no widget, and the browser dialog (`ui/help_browser.py`)
only ever renders what this hands it.

**Discovery is a `sorted(help_directory().iterdir())` filtered on `.md`, not
`.glob("*.md")`.** `importlib.resources.files("daubed")` happens to return a
real `pathlib.Path` on this checkout, but `importlib.resources.Traversable`
(the type the protocol actually promises) has no `glob` method, so `iterdir`
is the form that stays correct on a checkout where it does not. Lexical
sort over each file's numeric prefix (`01-getting-started.md`, ...) is the
declared order: a `_tool_commands`-style generated list would let discovery
decide order by accident, and `command_registry.CYCLE_GROUPS`'s own
"write it out, order is a decision" argument applies here just as much.

**`daubed/help/` is the package's first non-`.py` content.** There is no
`pyproject.toml`/`setup.py` in this repo yet to declare package data in, so
whenever packaging arrives, `daubed/help/*.md` needs to be added to it or a
built distribution will ship with no help pages at all.
"""

from __future__ import annotations

import re
import unicodedata
from importlib.resources import files
from pathlib import Path
from typing import NamedTuple


class HelpPage(NamedTuple):
    """One rendered topic: its filename stem, a title, and its Markdown body."""

    slug: str
    title: str
    body: str


class HelpSection(NamedTuple):
    """One `## ` section of a page: its heading slug, its title as the topic
    tree shows it, and its Markdown body, own heading line included."""

    slug: str
    title: str
    body: str


_HEADING = re.compile(r"^(#{1,6}) +(.*?)(?:\s+#+)?\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_INLINE_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")

#: `![alt](path)` or `![alt](path "title")`.
_IMAGE = re.compile(r'!\[([^\]]*)\]\(\s*([^)\s]+)(?:\s+"[^"]*")?\s*\)')


def heading_title(text: str) -> str:
    """A heading's text as the topic tree shows it: a link reduced to its
    text and code spans without their backticks. Emphasis markup is left
    alone: no shipped heading carries any, and a test keeps it that way,
    since GitHub slugs the rendered text and would drop it."""
    return _INLINE_LINK.sub(r"\1", text).replace("`", "").strip()


def _slug_keeps(char: str) -> bool:
    return unicodedata.category(char)[0] in "LMN" or char in "_- "


def heading_slug(title: str) -> str:
    """The anchor GitHub gives a heading, before any repeat suffix, so a
    `page.md#slug` link works the same here and read on a forge: lowercase,
    everything but letters (combining marks included), digits, `_`, spaces
    and hyphens dropped, then each space a hyphen (not collapsed, so "Hue /
    Saturation" keeps two)."""
    lowered = heading_title(title).lower()
    return "".join(c for c in lowered if _slug_keeps(c)).replace(" ", "-")


def _unfenced_lines(body: str):
    """`(line index, line)` for every line outside a fenced block."""
    fenced = False
    for index, line in enumerate(body.splitlines(keepends=True)):
        if _FENCE.match(line):
            fenced = not fenced
            continue
        if not fenced:
            yield index, line


def _headings(body: str):
    """`(line index, level, text)` for every heading outside a fenced block."""
    for index, line in _unfenced_lines(body):
        match = _HEADING.match(line.rstrip("\r\n"))
        if match:
            yield index, len(match.group(1)), match.group(2)


def sections_of(page: HelpPage) -> tuple[str, tuple[HelpSection, ...]]:
    """`page`'s intro (everything before its first `## `) and its `## `
    sections in order; joined back together they are the body exactly.

    Slugs are unique per page the way GitHub's slugger makes them: counted
    across every heading level, the `# ` title included, a repeat takes the
    next `-N` suffix not already taken, so `Foo`, `Foo`, `Foo 1` give `foo`,
    `foo-1`, `foo-1-1`. `### ` and deeper stay inside their section."""
    lines = page.body.splitlines(keepends=True)
    occurrences: dict[str, int] = {}
    starts: list[tuple[int, str, str]] = []
    for index, level, text in _headings(page.body):
        base = slug = heading_slug(text)
        while slug in occurrences:
            occurrences[base] += 1
            slug = f"{base}-{occurrences[base]}"
        occurrences[slug] = 0
        if level == 2:
            starts.append((index, slug, heading_title(text)))
    if not starts:
        return page.body, ()
    intro = "".join(lines[: starts[0][0]])
    sections = []
    for position, (index, slug, title) in enumerate(starts):
        end = starts[position + 1][0] if position + 1 < len(starts) else len(lines)
        sections.append(HelpSection(slug, title, "".join(lines[index:end])))
    return intro, tuple(sections)


def image_references(page: HelpPage) -> list[tuple[str, str]]:
    """Every `![alt](path)` in `page` outside a fenced block, as
    `(alt, path)` in page order."""
    return [
        match
        for _index, line in _unfenced_lines(page.body)
        for match in _IMAGE.findall(line)
    ]


#: Shown in place of a page's own title when its file has no `# ` heading -
#: a page always has a name to click on, even a malformed one.
_UNTITLED_FALLBACK = "(untitled)"

#: Shown as the sole page when the help directory itself is missing, so a
#: stripped or partial checkout degrades to a sentence rather than raising.
_MISSING_DIRECTORY_PAGE = HelpPage(
    slug="missing",
    title="Help Unavailable",
    body=(
        "# Help Unavailable\n\n"
        "This build's help pages could not be found "
        "(`daubed/help/` is missing). Nothing else is broken; only the "
        "in-app help content is unavailable."
    ),
)


def help_directory() -> Path:
    """Where the shipped Markdown pages live. A plain function, not a
    constant, so `tests/test_help_pages.py` can monkeypatch it to point at a
    directory that does not exist without touching the real package."""
    return Path(str(files("daubed"))) / "help"


def title_of(text: str, fallback: str) -> str:
    """The first `# ` heading in `text`, or `fallback` with underscores and
    hyphens turned into spaces and any leading digits/punctuation stripped.

    The body keeps its own heading either way: this only decides what shows
    in the topic tree, so a rendered page is titled once, not twice.
    """
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            heading = stripped[2:].strip()
            if heading:
                return heading
            break
    cleaned = fallback.lstrip("0123456789-_. ")
    cleaned = cleaned.replace("-", " ").replace("_", " ").strip()
    return cleaned or _UNTITLED_FALLBACK


def load_pages() -> tuple[HelpPage, ...]:
    """Every shipped page, in filename order.

    **A missing directory yields one fallback page, not an exception.** An
    **unreadable file is reported in place of its own body** (`OSError` and
    `UnicodeDecodeError` caught per file), so one bad file cannot take out
    the whole topic tree.
    """
    directory = help_directory()
    if not directory.is_dir():
        return (_MISSING_DIRECTORY_PAGE,)

    pages: list[HelpPage] = []
    for path in sorted(directory.iterdir()):
        if path.suffix != ".md":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as error:
            pages.append(
                HelpPage(
                    slug=path.stem,
                    title=title_of("", path.stem),
                    body=f"This page could not be read: {error}",
                )
            )
            continue
        pages.append(
            HelpPage(slug=path.stem, title=title_of(text, path.stem), body=text)
        )
    return tuple(pages)


__all__ = [
    "HelpPage",
    "HelpSection",
    "heading_slug",
    "heading_title",
    "help_directory",
    "image_references",
    "load_pages",
    "sections_of",
    "title_of",
]
