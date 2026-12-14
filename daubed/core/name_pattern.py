"""File names built from a pattern, for saving a set of images at once.

A pattern is literal text with brace tokens in it:

- `{n}` a number counter, `{n:3}` the same zero-padded to width 3 (1 to 9);
- `{A}` / `{a}` a letter counter, upper or lower case, A to Z only;
- `{name}` the image's own current file stem;
- `{{` and `}}` literal braces.

Braces were chosen over `###`-style counters because `#` and `@` are legal in
lump and file names, while no Doom name uses a brace.

**Letters stop at Z.** Doom's sprite frames past `Z` are `[`, `\\` and `]`, and
a backslash is not a portable file-name character, so there is no honest
continuation: a batch that would run past `Z` is blocked rather than wrapped.

Qt-free and filesystem-free: `plan_batch` takes every outside fact (what the
folder holds, which paths other open images and document groups own) as a
plain set of already-normalised keys, so the whole decision table is testable
without a window or a disk.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

#: Characters refused in a name on every platform, so a set written on Linux
#: still opens on Windows.
UNPORTABLE_CHARACTERS = '/\\:*?"<>|'

#: Windows device names, refused with or without an extension, in any case.
RESERVED_NAMES = frozenset(
    ["CON", "PRN", "AUX", "NUL"]
    + [f"COM{i}" for i in range(1, 10)]
    + [f"LPT{i}" for i in range(1, 10)]
)

#: A WAD lump name holds at most this many characters.
LUMP_NAME_LIMIT = 8

NOTE_IN_PLACE = "saved in place"
NOTE_REPLACES = "replaces an existing file"
NOTE_LONG = f"longer than {LUMP_NAME_LIMIT} characters, too long for a WAD lump name"


class PatternError(ValueError):
    """A pattern that cannot be expanded. The message is the readout sentence."""


@dataclass(frozen=True)
class _Number:
    width: int


@dataclass(frozen=True)
class _Letter:
    lower: bool


@dataclass(frozen=True)
class _Name:
    pass


@dataclass(frozen=True)
class NamePattern:
    """A parsed pattern: literal strings and tokens, in order."""

    parts: tuple = ()

    @property
    def has_counter(self) -> bool:
        return any(isinstance(part, (_Number, _Letter)) for part in self.parts)

    @property
    def uses_letters(self) -> bool:
        return any(isinstance(part, _Letter) for part in self.parts)

    def letters_needed(self, count: int, letter_start: str) -> int:
        """How many letters past `Z` a run of `count` images from
        `letter_start` would need, 0 when it fits or uses no letter."""
        if not self.uses_letters or count <= 0:
            return 0
        available = len(LETTERS) - _letter_index(letter_start)
        return max(0, count - available)

    def expand(self, index: int, stem: str, number_start: int, letter_start: str) -> str:
        """The name for the image at position `index` of the batch. Raises
        `PatternError` when the letter counter has run past `Z`."""
        out = []
        for part in self.parts:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, _Number):
                out.append(str(number_start + index).zfill(part.width))
            elif isinstance(part, _Letter):
                position = _letter_index(letter_start) + index
                if position >= len(LETTERS):
                    raise PatternError("Letters run out at Z")
                letter = LETTERS[position]
                out.append(letter.lower() if part.lower else letter)
            else:
                out.append(stem)
        return "".join(out)


def _letter_index(letter: str) -> int:
    letter = (letter or "A")[:1].upper()
    return LETTERS.index(letter) if letter in LETTERS else 0


def parse(pattern: str) -> NamePattern:
    """`pattern` as a `NamePattern`, or `PatternError` naming what is wrong."""
    parts: list = []
    literal: list[str] = []
    i = 0
    while i < len(pattern):
        char = pattern[i]
        if char == "{":
            if pattern.startswith("{{", i):
                literal.append("{")
                i += 2
                continue
            close = pattern.find("}", i)
            nested = pattern.find("{", i + 1)
            if close < 0 or (0 <= nested < close):
                raise PatternError("Unclosed {")
            token = pattern[i + 1 : close]
            if literal:
                parts.append("".join(literal))
                literal = []
            parts.append(_token(token))
            i = close + 1
            continue
        if char == "}":
            if pattern.startswith("}}", i):
                literal.append("}")
                i += 2
                continue
            raise PatternError("A lone } must be written }}")
        literal.append(char)
        i += 1
    if literal:
        parts.append("".join(literal))
    return NamePattern(tuple(parts))


def _token(token: str):
    if token == "n":
        return _Number(1)
    if token.startswith("n:"):
        width = token[2:]
        if not (width.isdigit() and len(width) == 1 and width != "0"):
            raise PatternError(f"A width must be 1 to 9: {{{token}}}")
        return _Number(int(width))
    if token == "A":
        return _Letter(lower=False)
    if token == "a":
        return _Letter(lower=True)
    if token == "name":
        return _Name()
    raise PatternError(f"Unknown token {{{token}}}")


def name_problem(name: str) -> str | None:
    """Why `name` cannot be a portable file name, or `None` when it can."""
    if not name:
        return "The name is empty"
    bad = sorted({c for c in name if c in UNPORTABLE_CHARACTERS or ord(c) < 32})
    if bad:
        shown = " ".join(repr(c)[1:-1] for c in bad)
        return f"{name} holds a character file names cannot: {shown}"
    if name[-1] in ". ":
        return f"{name} ends in a dot or a space"
    if name.split(".", 1)[0].upper() in RESERVED_NAMES:
        return f"{name} is a name Windows reserves for a device"
    return None


@dataclass(frozen=True)
class BatchSource:
    """One image in the batch, as the planner needs it.

    `current` is the image's own resolved path, exactly as spelled on disk,
    or `None` for an untitled image; `stem` is what `{name}` expands to.
    """

    label: str
    stem: str
    current: str | None = None


@dataclass(frozen=True)
class PlannedRow:
    source_label: str
    target: Path | None
    block: str | None = None
    notes: tuple[str, ...] = ()

    @property
    def in_place(self) -> bool:
        return NOTE_IN_PLACE in self.notes

    @property
    def replaces(self) -> bool:
        return NOTE_REPLACES in self.notes


@dataclass(frozen=True)
class BatchPlan:
    rows: tuple[PlannedRow, ...] = ()
    blocked_reason: str | None = None

    @property
    def replace_count(self) -> int:
        return sum(row.replaces for row in self.rows)

    @property
    def ok(self) -> bool:
        return self.blocked_reason is None and bool(self.rows)


@dataclass(frozen=True)
class FolderListing:
    """What the batch folder holds, read once by the caller: its resolved
    path, the names in it, each symbolic link's resolved target by name, and
    why it could not be read, if it could not."""

    folder: Path
    names: frozenset = frozenset()
    links: Mapping[str, str] = field(default_factory=dict)
    problem: str | None = None


def path_key(path: Path | str) -> str:
    """The comparison key for an already-resolved path: case-folded, since
    Windows and macOS default filesystems fold case."""
    return str(path).casefold()


def plan_batch(
    rows: Sequence[BatchSource],
    pattern: str,
    folder: Path,
    ext_for: Callable[[BatchSource], str],
    *,
    number_start: int = 1,
    letter_start: str = "A",
    existing_names: Iterable[str] = (),
    links: Mapping[str, str] | None = None,
    folder_problem: str | None = None,
    other_entry_paths: Iterable[str] = (),
    group_member_paths: Iterable[str] = (),
) -> BatchPlan:
    """Where each of `rows` would be written, and whether the batch may run.

    `folder` must already be resolved; `existing_names` is the folder's
    listing; `links` maps each case-folded name in it that is a symbolic link
    to the resolved path it points at, since a save writes through a link;
    `folder_problem` is why the folder cannot be listed, which blocks.
    `other_entry_paths` holds the `path_key` of every open image's current
    path, batch images included, and `group_member_paths` every
    document-group member's. A row may always target its own current path (a
    plain Save, even with a second copy of the file open), and never another
    open image's or a group member's: writing it would replace a file another
    entry still names before that entry is itself saved.

    **"Its own path" is exact, everything else is case-folded.** On a
    case-sensitive filesystem `TROOA1.png` and `trooa1.png` are two files, so
    a folded match must never count as a plain Save; on a folding one they
    are one file, so every blocking check folds. A row whose target differs
    from its own path only in case is therefore blocked, the safe answer on
    both.
    """
    rows = list(rows)
    try:
        parsed = parse(pattern)
    except PatternError as exc:
        return BatchPlan(
            tuple(PlannedRow(row.label, None) for row in rows),
            blocked_reason=str(exc),
        )

    existing = {name.casefold() for name in existing_names}
    links = {name.casefold(): str(target) for name, target in (links or {}).items()}
    others = set(other_entry_paths)
    members = set(group_member_paths)
    shortfall = parsed.letters_needed(len(rows), letter_start)
    shortfall_sentence = None
    if shortfall:
        start = LETTERS[_letter_index(letter_start)]
        images = "image" if len(rows) == 1 else "images"
        shortfall_sentence = (
            f"Letters run out at Z: {len(rows)} {images} from {start} "
            f"need {shortfall} more"
        )

    drafts: list[tuple[BatchSource, str | None, str | None, str | None]] = []
    for index, row in enumerate(rows):
        try:
            expanded = parsed.expand(index, row.stem, number_start, letter_start)
        except PatternError:
            drafts.append((row, None, None, None))
            continue
        name = expanded + ext_for(row)
        # Where the bytes land: a link in the folder is written through.
        exact = links.get(name.casefold(), str(folder / name))
        drafts.append((row, expanded, name, exact))

    counts = Counter(path_key(exact) for *_, exact in drafts if exact is not None)

    planned: list[PlannedRow] = []
    for row, expanded, name, exact in drafts:
        if name is None:
            planned.append(PlannedRow(row.label, None, shortfall_sentence))
            continue
        target = folder / name
        key = path_key(exact)
        block = None
        notes: tuple[str, ...] = ()
        in_place = row.current is not None and exact == row.current
        own_key = path_key(row.current) if row.current is not None else None
        if (problem := name_problem(expanded) or name_problem(name)) is not None:
            block = problem
        elif counts[key] > 1:
            verb = "both" if counts[key] == 2 else "all"
            block = f"{counts[key]} images would {verb} be {name}: add {{n}} or {{A}}"
        elif not in_place and key == own_key:
            block = f"{name} differs from this image's own file name only in case"
        elif not in_place and key in others:
            block = f"{name} is open as another image"
        elif not in_place and key in members:
            block = f"{name} belongs to a document group"
        if in_place:
            notes = (NOTE_IN_PLACE,)
        else:
            if name.casefold() in existing:
                notes += (NOTE_REPLACES,)
            if len(expanded) > LUMP_NAME_LIMIT:
                notes += (NOTE_LONG,)
        planned.append(PlannedRow(row.label, target, block, notes))

    blocked = next((row.block for row in planned if row.block), None)
    if folder_problem is not None:
        blocked = folder_problem
    elif not planned:
        blocked = "No images to save"
    return BatchPlan(tuple(planned), blocked_reason=blocked)


__all__ = [
    "BatchPlan",
    "BatchSource",
    "FolderListing",
    "LETTERS",
    "LUMP_NAME_LIMIT",
    "NOTE_IN_PLACE",
    "NOTE_LONG",
    "NOTE_REPLACES",
    "NamePattern",
    "PatternError",
    "PlannedRow",
    "RESERVED_NAMES",
    "name_problem",
    "parse",
    "path_key",
    "plan_batch",
]
