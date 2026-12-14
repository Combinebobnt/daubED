"""Where macros live on disk: one `.json` file per macro, in a user directory.

**Always the per-user data directory, never a folder beside the launcher**,
which is where `addon_root` looks. An addon is something a user installs; a
macro is something the program writes, and writing into a source checkout or
a read-only bundle would be wrong in both cases. `DAUBED_MACRO_PATH` replaces
the default outright, the way `DAUBED_ADDON_PATH` does for addons.

**The directory is created on first save, and only then.** `addon_root` never
creates its directory because nothing writes there; this store does, and a
directory appearing merely because the program looked for macros would be a
claim that some exist.

**A file that cannot be read is a `MacroLoadFailure`, never an exception.** One
malformed macro must not stop the others loading, and must not stop the
program starting: the failure is reported beside the macros that did load, the
way `AddonReport` reports an addon that failed.

Writes go through `io/atomic.py`, so a crash mid-save leaves the previous file
intact. Stdlib only and Qt-free: nothing here needs an application object.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from daubed.addons import user_data_dir
from daubed.io import atomic
from daubed.ops.macro import Macro, MacroError, unique_name, valid_name

ENV_MACRO_PATH = "DAUBED_MACRO_PATH"

#: The extension every macro file carries. Anything else in the directory is
#: not looked at.
SUFFIX = ".json"


@dataclass(frozen=True)
class MacroLoadFailure:
    """One file in the macros directory that did not load, and why."""

    name: str
    path: str
    reason: str


def macro_root(env: Mapping[str, str] | None = None) -> Path:
    """The macros directory: `DAUBED_MACRO_PATH` if set, otherwise `macros/`
    under the per-user data directory. Not created here."""
    environ = os.environ if env is None else env
    override = environ.get(ENV_MACRO_PATH, "")
    if override:
        return Path(override)
    return user_data_dir(environ) / "macros"


def _path_for(name: str, root: Path) -> Path:
    if not valid_name(name):
        raise MacroError(f"{name!r} cannot name a macro file")
    return Path(root) / f"{name}{SUFFIX}"


def _candidates(root: Path) -> list[Path]:
    """Every macro file directly in `root`, by name. Dotfiles are skipped,
    which also keeps a save's temp file out of the list."""
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(
        path
        for path in root.iterdir()
        if path.suffix == SUFFIX and not path.name.startswith(".") and path.is_file()
    )


def load_all(root: Path) -> tuple[list[Macro], list[MacroLoadFailure]]:
    """Every macro in `root` that loads, and a failure record for every file
    that does not, both in file-name order. A missing `root` is no macros."""
    macros: list[Macro] = []
    failures: list[MacroLoadFailure] = []
    for path in _candidates(root):
        try:
            data = json.loads(path.read_bytes().decode("utf-8"))
            macros.append(Macro.from_json_ready(data, path.stem))
        except (OSError, ValueError, RecursionError, MacroError) as exc:
            # ValueError covers UnicodeDecodeError, JSONDecodeError and an over-long integer.
            failures.append(MacroLoadFailure(name=path.stem, path=str(path), reason=str(exc)))
    return macros, failures


def existing_names(root: Path) -> list[str]:
    """The stem of every macro file in `root`, loadable or not: a new macro
    must not take the name of a broken one either."""
    return [path.stem for path in _candidates(root)]


def new_name(title: str, root: Path) -> str:
    """A stem for a new macro titled `title` that no file in `root` has."""
    return unique_name(title, existing_names(root))


def title_key(title: str) -> str:
    """What two macro titles are compared by: trimmed and case-folded, so
    "Outline" and " outline " name the same macro as far as a user can tell."""
    return title.strip().casefold()


#: The title a new macro is offered: the first `DEFAULT_TITLE.format(n)`, n
#: from 1, that no existing macro has.
DEFAULT_TITLE = "Macro {}"


def default_title(titles: Iterable[str]) -> str:
    """The first "Macro N", N from 1, that none of `titles` already is."""
    taken = {title_key(title) for title in titles}
    number = 1
    while title_key(DEFAULT_TITLE.format(number)) in taken:
        number += 1
    return DEFAULT_TITLE.format(number)


def find_by_title(
    title: str, macros: Iterable[Macro], *, exclude: str | None = None
) -> Macro | None:
    """The first of `macros` whose title matches `title` (by `title_key`),
    skipping the one whose file stem is `exclude`. None when no other has it."""
    key = title_key(title)
    for macro in macros:
        if macro.name != exclude and title_key(macro.title) == key:
            return macro
    return None


def save(macro: Macro, root: Path) -> Path:
    """Write `macro` to `root`, replacing any file of the same name, and
    return the path written. Creates `root` if it does not exist yet."""
    path = _path_for(macro.name, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(macro.to_json_ready(), indent=2, ensure_ascii=False, allow_nan=False)
    atomic.write_bytes(path, (text + "\n").encode("utf-8"))
    return path


def delete(name: str, root: Path) -> bool:
    """Remove the macro file called `name` from `root`. Returns whether there
    was one to remove."""
    path = _path_for(name, root)
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True


__all__ = [
    "DEFAULT_TITLE",
    "ENV_MACRO_PATH",
    "SUFFIX",
    "MacroLoadFailure",
    "default_title",
    "delete",
    "existing_names",
    "find_by_title",
    "load_all",
    "macro_root",
    "new_name",
    "save",
    "title_key",
]
