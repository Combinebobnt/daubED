"""Theme files: one `.json` file per imported theme, in a folder under the user
data directory, and the same format for an exported theme anywhere else.

A theme file carries colours an author would set and nothing derived. Bevels,
Disabled colours and placeholder text are always worked out from these, so
editing `button` in an exported theme cannot leave stale grey bevels behind.
Alphas are program constants, so a colour here is `#rrggbb`.

**A file may be partial.** `window` is the one colour it must hold, and what
fills the gaps lives in `ui/themes.py`, since it needs the Light and Dark
palettes. This module knows files, not colours, so it stays Qt-free.

**A file is refused whole only when it is not a theme at all.** Over the size
cap, not UTF-8, not JSON, the wrong `format` or `version`, no usable `window`.
Anything less (an unknown key at any level, a bad colour, a `canvas` that is not
an object) is skipped and reported in `ThemeFile.problems`, so a user who has
edited one colour wrongly is told which rather than losing the file: in the
import summary, or in the session log for a file edited in the folder. Nothing
is clamped or guessed: a colour either parses or is reported.

**The size is checked before the bytes are read**, because this is a file the
user picked from anywhere and nothing about it is known yet.

**`save` writes the validated values, never the user's bytes**, so what sits in
the folder is always what was shown in the import summary.

The name lives in the file and the stem is only where it is kept, one name is
one theme, and the folder layout, env override and creation on first save all
follow `preset_store.py`. A copy made by hand can repeat a name: both list, each
under its own stem, and a re-import replaces the first.
"""

from __future__ import annotations

import json
import os
import re
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daubed.addons import user_data_dir
from daubed.io import atomic
from daubed.ops.macro import FALLBACK_NAME as MACRO_FALLBACK_NAME
from daubed.ops.macro import slugify, unique_name

ENV_THEME_PATH = "DAUBED_THEME_PATH"

#: The `format` every theme file declares, and the only `version` understood.
FORMAT = "daubED theme"
VERSION = 1

SUFFIX = ".json"
#: What an export is named by default. Import takes any file.
EXPORT_SUFFIX = ".daubed-theme.json"

MAX_FILE_BYTES = 64 * 1024
MAX_NAME_LENGTH = 64
#: A value echoed back in a message is cut to this. It came from a file.
MAX_ECHO_LENGTH = 40

COLOUR_KEYS = (
    "window",
    "window_text",
    "base",
    "alternate_base",
    "text",
    "button",
    "button_text",
    "highlight",
    "highlighted_text",
    "tooltip_base",
    "tooltip_text",
    "link",
    "link_visited",
)
CANVAS_KEYS = (
    "backdrop",
    "checker_light",
    "checker_dark",
    "pixel_grid",
    "extent_outline",
)

#: The one colour a file cannot do without: the gaps are filled by whether
#: this is light or dark.
REQUIRED_COLOUR = "window"

_TOP_LEVEL_KEYS = ("format", "version", "name", "colours", "canvas")
_HEX_COLOUR = re.compile(r"#[0-9a-fA-F]{6}")

#: The name of a file whose own name and stem are both unusable.
FALLBACK_NAME = "Imported theme"


def is_hex_colour(value: Any) -> bool:
    """Whether `value` is a colour as a theme file holds one: `#rrggbb`."""
    return isinstance(value, str) and _HEX_COLOUR.fullmatch(value) is not None


class ThemeError(ValueError):
    """A file is not a theme this build can read. `theme_name` is the name it
    gave itself, if it got that far."""

    def __init__(self, message: str, theme_name: str = "") -> None:
        super().__init__(message)
        self.theme_name = theme_name


@dataclass(frozen=True)
class ThemeFile:
    """One theme file as read. `colours` and `canvas` hold only the keys it
    held, lowercased; `problems` says what was skipped."""

    name: str
    stem: str
    path: Path
    colours: dict
    canvas: dict
    problems: tuple[str, ...] = ()


@dataclass(frozen=True)
class ThemeLoadFailure:
    """One file in the themes folder that did not load, and why. `name` is the
    one the file gave itself, or its stem if it got no further."""

    name: str
    path: str
    reason: str


def theme_root(env: Mapping[str, str] | None = None) -> Path:
    """The themes directory: `DAUBED_THEME_PATH` if set, otherwise `themes/`
    under the per-user data directory. Not created here."""
    environ = os.environ if env is None else env
    override = environ.get(ENV_THEME_PATH, "")
    if override:
        return Path(override)
    return user_data_dir(environ) / "themes"


def slug(name: str) -> str:
    """`name` as a portable file stem. `slugify` is ASCII only, and what it
    falls back to for a name in another script is a macro's word."""
    stem = slugify(name)
    return slugify(FALLBACK_NAME) if stem == MACRO_FALLBACK_NAME else stem


def _echo(value: Any) -> str:
    """`value` as a message can quote it: bounded, and on one line."""
    try:
        text = repr(value)
    except (ValueError, RecursionError):
        # An over-long integer or a deeply nested list.
        return "an unprintable value"
    if len(text) > MAX_ECHO_LENGTH:
        return f"{text[:MAX_ECHO_LENGTH]}..."
    return text


def _usable_name(name: Any) -> bool:
    """Non-blank text that fits. `isprintable` also refuses a lone surrogate,
    which JSON can spell and UTF-8 cannot write back."""
    return (
        isinstance(name, str)
        and bool(name.strip())
        and len(name.strip()) <= MAX_NAME_LENGTH
        and name.isprintable()
    )


def _name_from_path(path: Path) -> str:
    """What a file with no usable name is called: its stem, without the
    export suffix, cut to fit."""
    name = path.name
    if name.endswith(EXPORT_SUFFIX):
        stem = name[: -len(EXPORT_SUFFIX)]
    else:
        stem = path.stem
    stem = stem[:MAX_NAME_LENGTH]
    return stem.strip() if _usable_name(stem) else FALLBACK_NAME


def _bytes_of(path: Path) -> bytes:
    """`path`'s bytes, checking the size first and capping the read as well,
    since the file can grow between the two. Raises `ThemeError` or `OSError`."""
    info = os.stat(path)
    if not stat.S_ISREG(info.st_mode):
        raise ThemeError("not a file")
    too_large = f"over the {MAX_FILE_BYTES // 1024} KiB a theme file may be"
    if info.st_size > MAX_FILE_BYTES:
        raise ThemeError(too_large)
    with open(path, "rb") as file:
        data = file.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise ThemeError(too_large)
    return data


def _colours_from(
    raw: dict, keys: tuple[str, ...], where: str, problems: list[str]
) -> dict:
    """Each key of `raw` in `keys` holding a `#rrggbb` colour, lowercased. Any
    other key, or any other value, goes in `problems`."""
    colours = {}
    for key, value in raw.items():
        if key not in keys:
            problems.append(f"Unknown key {_echo(key)} in {where}")
        elif is_hex_colour(value):
            colours[key] = value.lower()
        else:
            problems.append(f"{key}: {_echo(value)} is not a #rrggbb colour")
    return colours


def read(path: str | os.PathLike) -> ThemeFile:
    """The theme in `path`, or `ThemeError` saying why it is not one.
    `OSError` if it cannot be read."""
    path = Path(path)
    data = _bytes_of(path)
    try:
        # `-sig` because this file is edited by hand, and some editors add a BOM.
        document = json.loads(data.decode("utf-8-sig"))
    except UnicodeDecodeError as exc:
        raise ThemeError(f"not UTF-8 text: {exc}") from exc
    except (ValueError, RecursionError) as exc:
        # ValueError covers JSONDecodeError and an over-long integer.
        raise ThemeError("not readable as JSON") from exc
    return from_document(document, origin_name=_name_from_path(path), path=path)


def from_document(document: Any, *, origin_name: str, path: Path) -> ThemeFile:
    """The theme an already-parsed JSON value describes, under every rule
    `read` applies after parsing, or `ThemeError`.

    `origin_name` is what the theme is called when its own name cannot be
    used. `path` is where the value came from, kept on the result as `read`
    keeps it; a theme embedded in a settings file passes that file's path.
    """
    if not isinstance(document, dict):
        raise ThemeError(f"a theme file holds an object, not a {type(document).__name__}")
    if document.get("format") != FORMAT:
        raise ThemeError(f"not a theme file: 'format' is {_echo(document.get('format'))}")
    version = document.get("version")
    if isinstance(version, bool) or version != VERSION:
        raise ThemeError(
            f"theme file version {_echo(version)} is not one this build reads "
            f"(it reads version {VERSION})"
        )

    problems: list[str] = [
        f"Unknown key {_echo(key)}" for key in document if key not in _TOP_LEVEL_KEYS
    ]
    raw_name = document.get("name")
    if _usable_name(raw_name):
        name = raw_name.strip()
    else:
        name = origin_name
        if raw_name is not None:
            problems.append(f"Name {_echo(raw_name)} cannot be used, so it is {name!r}")

    raw_colours = document.get("colours")
    if not isinstance(raw_colours, dict):
        raise ThemeError("a theme file needs a 'colours' object", name)
    colours = _colours_from(raw_colours, COLOUR_KEYS, "colours", problems)
    if REQUIRED_COLOUR not in colours:
        raise ThemeError(f"a theme file needs a usable {REQUIRED_COLOUR!r} colour", name)

    raw_canvas = document.get("canvas", {})
    if isinstance(raw_canvas, dict):
        canvas = _colours_from(raw_canvas, CANVAS_KEYS, "canvas", problems)
    else:
        canvas = {}
        problems.append(f"canvas: {_echo(raw_canvas)} is not an object")

    return ThemeFile(
        name=name,
        stem=path.stem,
        path=path,
        colours=colours,
        canvas=canvas,
        problems=tuple(problems),
    )


def _candidates(path: Path) -> list[Path]:
    """Every theme file directly in `path`. Dotfiles are skipped, which also
    keeps a save's temp file out of the list."""
    if not path.is_dir():
        return []
    return sorted(
        entry
        for entry in path.iterdir()
        if entry.suffix == SUFFIX and not entry.name.startswith(".") and entry.is_file()
    )


def load_all(root: Path) -> tuple[list[ThemeFile], list[ThemeLoadFailure]]:
    """Every theme under `root` that loads, sorted by case-folded name, and a
    failure for every file that does not, in file order. A missing folder is
    no themes, and is not created.

    Catches `OSError` from the scan as well as from each file: this runs
    before the window exists, where nothing above it could report one."""
    themes: list[ThemeFile] = []
    failures: list[ThemeLoadFailure] = []
    root = Path(root)
    try:
        paths = _candidates(root)
    except OSError as exc:
        return [], [ThemeLoadFailure(root.name, str(root), str(exc))]
    for path in paths:
        try:
            themes.append(read(path))
        except (OSError, ThemeError) as exc:
            name = getattr(exc, "theme_name", "") or path.stem
            failures.append(ThemeLoadFailure(name=name, path=str(path), reason=str(exc)))
    themes.sort(key=lambda theme: (theme.name.casefold(), theme.stem))
    return themes, failures


def find(themes: Iterable[ThemeFile], name: str) -> ThemeFile | None:
    """The theme called `name`, compared case-folded, or None."""
    wanted = name.strip().casefold()
    return next((theme for theme in themes if theme.name.casefold() == wanted), None)


def _document(name: str, colours: Mapping[str, str], canvas: Mapping[str, str]) -> dict:
    return {
        "format": FORMAT,
        "version": VERSION,
        "name": name,
        "colours": dict(colours),
        "canvas": dict(canvas),
    }


def to_document(theme: ThemeFile) -> dict:
    """`theme` as the JSON object a theme file holds, the inverse of
    `from_document`."""
    return _document(theme.name, theme.colours, theme.canvas)


def _encoded(name: str, colours: Mapping[str, str], canvas: Mapping[str, str]) -> bytes:
    data = _document(name, colours, canvas)
    return (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def save(theme: ThemeFile, root: Path, *, known: Iterable[ThemeFile]) -> ThemeFile:
    """Keep `theme` in the folder as its name, replacing the file of an
    existing theme with that name, and return it as kept. Creates the folder
    on first save. Raises `OSError` if the write fails.

    `known` is what the caller holds as the folder's themes, since it is the
    one that knows what name each goes by."""
    root = Path(root)
    existing = find(known, theme.name)
    if existing is not None:
        stem = existing.stem
    else:
        stem = unique_name(slug(theme.name), (entry.stem for entry in _candidates(root)))
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{stem}{SUFFIX}"
    atomic.write_bytes(target, _encoded(theme.name, theme.colours, theme.canvas))
    return ThemeFile(
        name=theme.name,
        stem=stem,
        path=target,
        colours=dict(theme.colours),
        canvas=dict(theme.canvas),
    )


def write_export(
    path: str | os.PathLike,
    name: str,
    colours: Mapping[str, str],
    canvas: Mapping[str, str],
) -> None:
    """Write a theme to exactly `path`. Raises `OSError` if the write fails.

    Never adds a suffix: the save dialog has already asked about overwriting
    the path it returned, and a name changed after that could replace a file
    nobody was asked about."""
    atomic.write_bytes(path, _encoded(name, colours, canvas))


def delete(path: str | os.PathLike) -> bool:
    """Remove a theme's file. Returns whether there was one to remove."""
    try:
        Path(path).unlink()
    except FileNotFoundError:
        return False
    return True


__all__ = [
    "CANVAS_KEYS",
    "COLOUR_KEYS",
    "ENV_THEME_PATH",
    "EXPORT_SUFFIX",
    "FALLBACK_NAME",
    "FORMAT",
    "MAX_ECHO_LENGTH",
    "MAX_FILE_BYTES",
    "MAX_NAME_LENGTH",
    "REQUIRED_COLOUR",
    "SUFFIX",
    "VERSION",
    "ThemeError",
    "ThemeFile",
    "ThemeLoadFailure",
    "delete",
    "find",
    "from_document",
    "is_hex_colour",
    "load_all",
    "read",
    "save",
    "slug",
    "theme_root",
    "to_document",
    "write_export",
]
