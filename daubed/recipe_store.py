"""Where recolour recipes live on disk: one `.json` file per recipe, in a user
directory beside the macros.

**The macro store's arrangement, for the macro store's reasons**
(`macro_store.py` has them at length): always the per-user data directory,
`DAUBED_RECIPE_PATH` replacing it outright; the directory created on first
save and only then; a file that cannot be read reported as a
`RecipeLoadFailure` beside the recipes that did load, never raised and never
dropped silently; writes through `io/atomic.py`.

**A recipe is not a macro and is not stored as one.** A macro's steps run on
the image as the steps before them left it; a recipe's regions are measured
on the starting image, which no step list can say. Keeping the two in their
own folders and formats means neither reader has to refuse the other's files
one by one.

Stdlib only and Qt-free: nothing here needs an application object.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from daubed.addons import user_data_dir
from daubed.core.recolour_regions import Recipe, RecipeError, valid_name
from daubed.io import atomic
from daubed.macro_store import find_by_title, title_key
from daubed.ops.macro import unique_name
from daubed.ops.recolour_chain import recipe_from_json

ENV_RECIPE_PATH = "DAUBED_RECIPE_PATH"

#: The extension every recipe file carries. Anything else in the directory is
#: not looked at.
SUFFIX = ".json"

#: The title a new recipe is offered: the first `DEFAULT_TITLE.format(n)`, n
#: from 1, that no existing recipe has.
DEFAULT_TITLE = "Recipe {}"


@dataclass(frozen=True)
class RecipeLoadFailure:
    """One file in the recipes directory that did not load, and why."""

    name: str
    path: str
    reason: str


def recipe_root(env: Mapping[str, str] | None = None) -> Path:
    """The recipes directory: `DAUBED_RECIPE_PATH` if set, otherwise
    `recolour-recipes/` under the per-user data directory. Not created here."""
    environ = os.environ if env is None else env
    override = environ.get(ENV_RECIPE_PATH, "")
    if override:
        return Path(override)
    return user_data_dir(environ) / "recolour-recipes"


def _path_for(name: str, root: Path) -> Path:
    if not valid_name(name):
        raise RecipeError(f"{name!r} cannot name a recipe file")
    return Path(root) / f"{name}{SUFFIX}"


def _candidates(root: Path) -> list[Path]:
    """Every recipe file directly in `root`, by name. Dotfiles are skipped,
    which also keeps a save's temp file out of the list."""
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(
        path
        for path in root.iterdir()
        if path.suffix == SUFFIX and not path.name.startswith(".") and path.is_file()
    )


def load_all(root: Path) -> tuple[list[Recipe], list[RecipeLoadFailure]]:
    """Every recipe in `root` that loads, and a failure record for every file
    that does not, both in file-name order. A missing `root` is no recipes."""
    recipes: list[Recipe] = []
    failures: list[RecipeLoadFailure] = []
    for path in _candidates(root):
        try:
            data = json.loads(path.read_bytes().decode("utf-8"))
            recipes.append(recipe_from_json(data, path.stem))
        except (OSError, ValueError, RecursionError) as exc:
            # ValueError covers RecipeError, a bad step, bad UTF-8 and bad JSON.
            failures.append(RecipeLoadFailure(name=path.stem, path=str(path), reason=str(exc)))
    return recipes, failures


def existing_names(root: Path) -> list[str]:
    """The stem of every recipe file in `root`, loadable or not: a new recipe
    must not take the name of a broken one either."""
    return [path.stem for path in _candidates(root)]


def new_name(title: str, root: Path) -> str:
    """A stem for a new recipe titled `title` that no file in `root` has."""
    return unique_name(title, existing_names(root))


def default_title(titles: Iterable[str]) -> str:
    """The first "Recipe N", N from 1, that none of `titles` already is."""
    taken = {title_key(title) for title in titles}
    number = 1
    while title_key(DEFAULT_TITLE.format(number)) in taken:
        number += 1
    return DEFAULT_TITLE.format(number)


def save(recipe: Recipe, root: Path) -> Path:
    """Write `recipe` to `root`, replacing any file of the same name, and
    return the path written. Creates `root` if it does not exist yet."""
    path = _path_for(recipe.name, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(recipe.to_json_ready(), indent=2, ensure_ascii=False, allow_nan=False)
    atomic.write_bytes(path, (text + "\n").encode("utf-8"))
    return path


def delete(name: str, root: Path) -> bool:
    """Remove the recipe file called `name` from `root`. Returns whether there
    was one to remove."""
    path = _path_for(name, root)
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True


__all__ = [
    "DEFAULT_TITLE",
    "ENV_RECIPE_PATH",
    "SUFFIX",
    "RecipeLoadFailure",
    "default_title",
    "delete",
    "existing_names",
    "find_by_title",
    "load_all",
    "new_name",
    "recipe_root",
    "save",
    "title_key",
]
