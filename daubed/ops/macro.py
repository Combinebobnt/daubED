"""Macros: a named, ordered list of steps, and its on-disk shape.

A step is a registered operation plus its values, one of the closed set
of document-local navigation and selection commands, or a recolour recipe.
Whole-image geometry and image switching are not steps, and a macro cannot
call another macro.

**A recipe step holds a copy of the recipe, never a reference to its file.**
The copy is what runs, so a recording can hold a recipe that was never saved
and a replay cannot find the file gone. `source` names the saved recipe it
was copied from, a label only: the macro editor compares against it to show
drift and re-copy. A recipe is not a macro, so it holds no recipe step.

**The name is the file stem, never a field in the file**, so two macros cannot
claim one identity. `title` is what a menu row reads and may repeat.

**Loading refuses a malformed file, never an unknown operation or command.**
An operation name this build does not know may belong to an addon that is not
loaded yet, and values are judged against the running build's schema when
the macro runs, not here. What is refused here is a file whose shape is wrong.

**Replay degrades what it can and refuses what it cannot, before any step
runs.** An unknown value key is dropped, a missing one takes its default and
an out-of-range number clamps, the way every `Option.clamp` treats a value an
older build wrote. Text where a number belongs, or anything but true or false
for an on/off option, refuses the whole macro up front, so a bad file never
half-runs. Past that point a step that is unavailable or raises rolls the
document back to where the replay started.

**One replay is one undo entry per document by default.** Each edit pushes its
own history item as it runs, exactly as when run by hand, and the run folds
them into one afterwards. Layer navigation is view state, not an undo item.
A cancelled run folds the edits it kept the same way. A caller that groups
several runs itself can leave those items separate with `fold=False`.

**Values are canonicalised on construction**: every list becomes a tuple, all
the way down. JSON hands back lists where the options produced tuples (a
`ColourOption`'s RGBA, a `CurveOption`'s point pairs), so without this a macro
read back from its own file compares unequal to the one that was saved.

Qt-free, like the rest of `ops/`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from copy import copy
from dataclasses import dataclass, field, replace
from numbers import Integral
from typing import Any

from daubed.core import recolour_regions
from daubed.core.geometry import Rect
from daubed.core.gradient_map import validate_stops
from daubed.core.options import (
    BoolOption,
    ChoiceOption,
    ColourOption,
    ColourStatsOption,
    FloatOption,
    GradientOption,
    PoolOption,
    RemapOption,
    RgbListOption,
    TextOption,
    validate_pool,
)
from daubed.core.progress import NULL_PROGRESS, Cancelled, Progress
from daubed.core.recolour_regions import Recipe, RecipeError, RecipeVersionError
from daubed.core.selection import COMBINE_OPTION, Selection, SelectionMode
from daubed.ops import OPERATIONS
from daubed.ops.base import OperationRefused
from daubed.ops.macro_commands import MACRO_COMMANDS, MacroCommand, nothing_left

#: Operation-only macros retain version 1, value-less command macros version
#: 2 and macros without a recipe step version 3, so an older build keeps
#: reading what it always could.
FORMAT = "daubED macro"
VERSION = 4
READABLE_VERSIONS = (1, 2, 3, 4)

#: What a recipe step's recipe is named when it has no `source`.
UNSAVED_RECIPE_NAME = "recipe"

#: Why a recipe whose only enabled region is Whole image, with no steps, does not run.
NO_ADJUSTMENTS = "No enabled adjustments in this recipe."

#: The stem a title with no usable characters falls back to.
FALLBACK_NAME = "macro"

#: How many changed values `short_description` lists before "and N more".
SHORT_VALUES = 3


class MacroError(ValueError):
    """A macro, or a file claiming to hold one, is not a shape this build can
    read. Raised at load, never while a macro runs."""


def _canonical(value: Any, where: str) -> Any:
    """`value` as plain JSON-native data with every list turned into a tuple,
    or `MacroError` naming `where` if it holds anything JSON cannot."""
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise MacroError(f"{where} is {value!r}, which a macro file cannot hold")
        return value
    if isinstance(value, (list, tuple)):
        return tuple(_canonical(item, where) for item in value)
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise MacroError(f"{where} has a non-text key {key!r}")
            result[key] = _canonical(item, f"{where}.{key}")
        return result
    raise MacroError(f"{where} holds a {type(value).__name__}, which a macro file cannot hold")


def _json_ready(value: Any) -> Any:
    """The inverse of `_canonical`'s tuple step: tuples back to lists."""
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    return value


def valid_name(name: Any) -> bool:
    """Whether `name` can be a macro's file stem: non-empty text naming a
    file directly inside the macros directory, never a path out of it."""
    return (
        isinstance(name, str)
        and bool(name.strip())
        and name not in (".", "..")
        and not name.startswith(".")
        and "/" not in name
        and "\\" not in name
        and "\0" not in name
    )


@dataclass(frozen=True)
class MacroStep:
    """One operation to run, by registry name, and the values to run it with.

    `values` is stored as given, after canonicalisation: keys the operation
    does not declare and keys it lacks are the replay's business, since only
    the running build knows the operation's schema.
    """

    operation: str
    values: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.operation, str) or not self.operation.strip():
            raise MacroError(f"a step's operation must be a non-empty name, not {self.operation!r}")
        if not isinstance(self.values, Mapping):
            raise MacroError(
                f"step {self.operation!r} has values of type "
                f"{type(self.values).__name__}, not an object"
            )
        object.__setattr__(self, "values", _canonical(self.values, f"{self.operation} values"))

    def to_json_ready(self) -> dict:
        return {"operation": self.operation, "values": _json_ready(self.values)}


@dataclass(frozen=True)
class MacroCommandStep:
    """One document-local command, with no document-specific arguments.

    `values` holds a region command's settings (a colour and its tolerance,
    an index range, a radius), canonicalised as `MacroStep`'s are and judged
    against the command's schema at replay. Never a point: a coordinate
    names a pixel of the recording image.
    """

    command: str
    values: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.command, str) or not self.command.strip():
            raise MacroError("a step's command must be a non-empty name")
        if not isinstance(self.values, Mapping):
            raise MacroError(
                f"command {self.command!r} has values of type "
                f"{type(self.values).__name__}, not an object"
            )
        values = _canonical(self.values, f"{self.command} values")
        known = MACRO_COMMANDS.get(self.command)
        if known is not None and not known.options:
            # Replay would drop them, and keeping them would force version 3.
            values = {}
        object.__setattr__(self, "values", values)

    def to_json_ready(self) -> dict:
        if not self.values:
            return {"command": self.command}
        return {"command": self.command, "values": _json_ready(self.values)}


@dataclass(frozen=True)
class MacroRecipeStep:
    """A recolour recipe to run, held as a copy, and the stem of the saved
    recipe it was copied from, or None when it never was saved.

    The recipe's own name is set to `source` (else `UNSAVED_RECIPE_NAME`), as
    a recipe file's name is its stem: the name a wizard recipe carried is
    not in the JSON, so keeping it would make a step unequal to itself read
    back.
    """

    recipe: Recipe
    source: str | None = None

    def __post_init__(self):
        if not isinstance(self.recipe, Recipe):
            raise MacroError(f"a recipe step holds a {type(self.recipe).__name__}, not a recipe")
        if self.source is not None and not recolour_regions.valid_name(self.source):
            raise MacroError(f"{self.source!r} cannot name a saved recipe")
        name = self.source or UNSAVED_RECIPE_NAME
        if self.recipe.name != name:
            object.__setattr__(self, "recipe", replace(self.recipe, name=name))

    def to_json_ready(self) -> dict:
        data: dict[str, Any] = {"recipe": self.recipe.to_json_ready()}
        if self.source is not None:
            data["source"] = self.source
        return data


#: Every kind of step a macro can hold.
STEP_TYPES = (MacroStep, MacroCommandStep, MacroRecipeStep)


@dataclass(frozen=True)
class Macro:
    """A named, titled, non-empty sequence of steps."""

    name: str
    title: str
    steps: tuple[MacroStep | MacroCommandStep | MacroRecipeStep, ...]

    def __post_init__(self):
        if not valid_name(self.name):
            raise MacroError(f"{self.name!r} cannot name a macro file")
        if not isinstance(self.title, str) or not self.title.strip():
            raise MacroError(f"macro {self.name!r} needs a non-empty title")
        steps = tuple(self.steps)
        if not steps:
            raise MacroError(f"macro {self.name!r} has no steps")
        for step in steps:
            if not isinstance(step, STEP_TYPES):
                raise MacroError(f"macro {self.name!r} holds a {type(step).__name__}, not a step")
        object.__setattr__(self, "steps", steps)

    def to_json_ready(self) -> dict:
        """Plain dicts, lists and scalars, for the store to serialise. The
        name is left out: it is the file's stem."""
        return {
            "format": FORMAT,
            "version": self.version,
            "title": self.title,
            "steps": [step.to_json_ready() for step in self.steps],
        }

    @property
    def version(self) -> int:
        """The lowest file version that can hold these steps: 4 for a recipe
        step, 3 for a command step with values, 2 for any other command step,
        else 1."""
        if any(isinstance(s, MacroRecipeStep) for s in self.steps):
            return 4
        commands = [s for s in self.steps if isinstance(s, MacroCommandStep)]
        if any(s.values for s in commands):
            return 3
        return 2 if commands else 1

    @classmethod
    def from_json_ready(cls, data: Any, name: str) -> Macro:
        """The inverse of `to_json_ready`, with `name` supplied by whoever
        knows the file stem. Raises `MacroError` on any malformed shape."""
        if not isinstance(data, dict):
            raise MacroError(f"a macro file holds an object, not a {type(data).__name__}")
        if data.get("format") != FORMAT:
            raise MacroError(f"not a macro file: 'format' is {data.get('format')!r}")
        version = data.get("version")
        # JSON has one number type, so a whole `1.0` is version 1; a bool is not.
        if isinstance(version, float) and version.is_integer():
            version = int(version)
        if (
            not isinstance(version, int)
            or isinstance(version, bool)
            or version not in READABLE_VERSIONS
        ):
            raise MacroError(
                f"macro file version {version!r} is not one this build reads "
                f"(it reads versions {', '.join(map(str, READABLE_VERSIONS))})"
            )
        title = data.get("title")
        if not isinstance(title, str):
            raise MacroError("a macro file needs a text 'title'")
        steps = data.get("steps")
        if not isinstance(steps, list):
            raise MacroError("a macro file needs a 'steps' list")
        parsed = [parse_step(entry, index, version) for index, entry in enumerate(steps, start=1)]
        return cls(name=name, title=title, steps=tuple(parsed))


def parse_step(
    entry: Any, index: int, version: int = VERSION
) -> MacroStep | MacroCommandStep | MacroRecipeStep:
    """One step from its JSON, `index` numbering it from 1 in any error and
    `version` being the file's: a command step needs 2, values on one 3 and
    a recipe step 4. Raises `MacroError` on a malformed shape. Public because
    a recolour recipe's steps are written the same way (`parse_region_step`)."""
    if not isinstance(entry, dict):
        raise MacroError(f"step {index} is a {type(entry).__name__}, not an object")
    if sum(key in entry for key in ("operation", "command", "recipe")) != 1:
        raise MacroError(f"step {index} needs exactly one of 'operation', 'command' or 'recipe'")
    if "recipe" in entry:
        if version < 4:
            raise MacroError(f"step {index}: recipe steps need version 4")
        return _parse_recipe_step(entry, index)
    if "command" in entry:
        if version == 1:
            raise MacroError(f"step {index}: command steps need version 2")
        if "values" in entry and version < 3:
            raise MacroError(f"step {index}: command values need version 3")
        return MacroCommandStep(entry["command"], entry.get("values", {}))
    return MacroStep(operation=entry.get("operation"), values=entry.get("values", {}))


def _parse_recipe_step(entry: dict, index: int) -> MacroRecipeStep:
    source = entry.get("source")
    if "source" in entry and not recolour_regions.valid_name(source):
        raise MacroError(f"step {index}: {source!r} cannot name a saved recipe")
    try:
        recipe = Recipe.from_json_ready(
            entry["recipe"], source or UNSAVED_RECIPE_NAME, parse_region_step
        )
    except RecipeVersionError as exc:
        # Worded for the step: there is no recipe file to name.
        raise MacroError(
            f"step {index}: its recolour recipe is version {exc.version!r}, "
            "which this build does not read"
        ) from exc
    except RecipeError as exc:
        raise MacroError(f"step {index}: {exc}") from exc
    return MacroRecipeStep(recipe, source)


def parse_region_step(entry: Any, number: int) -> MacroStep:
    """One recipe region's step from its JSON: a macro operation step. A
    command step is refused, since a region is a colour criterion and nothing
    navigates, and so is a recipe step, since a recipe holds no recipe."""
    if isinstance(entry, dict) and "command" in entry:
        raise RecipeError(f"step {number} is a command, which a recolour recipe cannot hold")
    if isinstance(entry, dict) and "recipe" in entry:
        raise RecipeError(
            f"step {number} is a recolour recipe, which a recolour recipe cannot hold"
        )
    return parse_step(entry, number)


def is_long_running(step, operations=OPERATIONS) -> bool:
    """Whether running `step` wants a progress dialog. A recipe step never
    does: the wizard gathers no long-running operation."""
    if isinstance(step, MacroRecipeStep):
        return False
    if isinstance(step, MacroCommandStep):
        holder = MACRO_COMMANDS.get(step.command)
    else:
        holder = operations.get(step.operation)
    return bool(getattr(holder, "long_running", False))


@dataclass(frozen=True)
class MacroOutcome:
    """What one replay did.

    `refused_at` is the 0-based index of the step that stopped the run, or
    None when every step ran. `cancelled` tells the two kinds of stop apart:
    a refusal leaves the document as it was before the replay, a cancel
    keeps every step that finished before it. `reason` is user-worded and
    empty when the run completed.
    """

    applied: int
    no_ops: int
    refused_at: int | None = None
    reason: str = ""
    cancelled: bool = False
    moved: int = 0

    @property
    def completed(self) -> bool:
        return self.refused_at is None


def _step_label(index: int, step: MacroStep | MacroCommandStep, operations) -> str:
    """ "Step 2 (Blur)", numbered from 1 for a reader, or with the raw name
    when this build has no such operation."""
    if isinstance(step, MacroRecipeStep):
        return f"Step {index + 1} ({_step_title(step, operations)})"
    if isinstance(step, MacroCommandStep):
        command = MACRO_COMMANDS.get(step.command)
        return f"Step {index + 1} ({command.title if command else step.command})"
    cls = operations.get(step.operation)
    title = str(getattr(cls, "title", "") or "").strip().rstrip(".").strip()
    return f"Step {index + 1} ({title or step.operation})"


def _is_rgba(raw: Any) -> bool:
    """Whether `raw` is four whole-number components, the only shape a
    colour is written in. A bool is refused although Python counts it as one."""
    return (
        isinstance(raw, (list, tuple))
        and len(raw) == 4
        and all(isinstance(part, Integral) and not isinstance(part, bool) for part in raw)
    )


def resolve_value(option, raw: Any, where: str) -> tuple[Any, str]:
    """`(value, "")` with `raw` resolved through `option.clamp`, or
    `(None, reason)` for a value the option cannot take.

    Out-of-range numbers still clamp; what refuses is text that is not a
    number, a non-finite float, anything but a real bool for a `BoolOption`,
    whose own `clamp` would read the text "false" as on, and a `ChoiceOption`
    value no longer on its list, which `clamp` would quietly run as the
    default. A `GradientOption` value that is not a usable stop list refuses
    for the same reason: its `clamp` would quietly run black to white, and a
    `PoolOption` value that is not a usable pool likewise. So
    does a `ColourOption` value that is not a list of four whole numbers
    (text such as "red", three components, a true or false, or a fraction),
    which its `clamp` would quietly run as the default colour; a component
    outside 0..255 still clamps. An RGB list, colour statistics, text and an
    index table refuse anything their `clamp` refuses, since none has a safe
    repair; an index table must arrive as a list, never a numpy array.

    Public because a preset file holds option values too, and must refuse
    exactly what a macro step refuses.
    """
    if isinstance(option, RgbListOption):
        try:
            return option.clamp(raw), ""
        except ValueError as exc:
            return None, f"{where}: {option.label!r} is not a usable RGB list, {exc}"
    if isinstance(option, ColourStatsOption):
        try:
            return option.clamp(raw), ""
        except ValueError as exc:
            return None, f"{where}: {option.label!r} is not usable colour statistics, {exc}"
    if isinstance(option, TextOption):
        try:
            return option.clamp(raw), ""
        except ValueError as exc:
            return None, f"{where}: {option.label!r} is not usable text, {exc}"
    if isinstance(option, RemapOption):
        try:
            return option.clamp(raw), ""
        except ValueError as exc:
            return None, f"{where}: {option.label!r} is not a usable index table, {exc}"
    refusal = f"{where}: {option.label!r} cannot be {raw!r}"
    if isinstance(option, BoolOption) and not isinstance(raw, bool):
        return None, f"{refusal}, it must be true or false"
    if isinstance(option, ChoiceOption) and not any(
        raw == choice for choice, _label in option.choices
    ):
        offered = ", ".join(repr(choice) for choice, _label in option.choices)
        return None, f"{refusal}, this program offers {offered}"
    if isinstance(option, ColourOption) and not _is_rgba(raw):
        return None, f"{refusal}, it must be four whole numbers: red, green, blue and alpha"
    if isinstance(option, GradientOption):
        problem = validate_stops(raw, alpha=option.alpha, midpoints=option.midpoints)
        if problem is None and not option.min_stops <= len(raw) <= option.max_stops:
            problem = f"it holds {len(raw)} stops"
        if problem is not None:
            return None, f"{where}: {option.label!r} is not a usable gradient, {problem}"
    if isinstance(option, PoolOption):
        problem = validate_pool(raw)
        if problem is not None:
            return None, f"{where}: {option.label!r} is not a usable pool, {problem}"
    try:
        value = option.clamp(raw)
    except (TypeError, ValueError, OverflowError):
        return None, f"{refusal}, it must be a number"
    if isinstance(option, FloatOption) and not math.isfinite(value):
        return None, f"{refusal}, it must be a finite number"
    return value, ""


def _saved_values(step: MacroStep | MacroCommandStep, operation) -> Mapping[str, Any]:
    if isinstance(step, MacroCommandStep):
        return step.values
    return getattr(operation, "upgrade_values", dict)(step.values)


def _resolve(raw: Mapping[str, Any], operation, where: str) -> tuple[dict[str, Any] | None, str]:
    """`(values, "")` with every declared option resolved through
    `resolve_value`, or `(None, reason)` for the first value an option cannot
    take. `operation` is an operation or a `MacroCommand`, either of which
    answers `options_schema()`.

    Walks the schema rather than the step, so a key the operation does not
    declare is dropped and a missing one takes the default. Keys the step
    leaves out then follow the ones it gave, through `follow_edit`, which a
    command does not have.
    """
    resolved = {}
    for option in operation.options_schema():
        if option.name not in raw:
            resolved[option.name] = option.default
            continue
        value, reason = resolve_value(option, raw[option.name], where)
        if reason:
            return None, reason
        resolved[option.name] = value
    if isinstance(operation, MacroCommand):
        return resolved, ""
    # A key the step left out follows the ones it gave, as the dialog's
    # values would: Metallize's Material without a Gradient runs that
    # material's stops, not the default's. A key the step gave is kept.
    for name in [option.name for option in operation.options_schema()]:
        if name not in raw:
            continue
        followed = operation.follow_edit(dict(resolved), name)
        for other, value in followed.items():
            if other not in raw and other in resolved:
                resolved[other] = operation.find_option(other).clamp(value)
    return resolved, ""


class _RecipeRun:
    """A recipe step as `prepare` hands it on: the recipe, checked up front
    and run on each document through `recolour_chain.run_recipe`.

    `recolour_chain` is imported per call, never at the top: it imports this
    module, and the recipe store imports both.
    """

    def __init__(self, recipe: Recipe, operations):
        self.recipe = recipe
        self._operations = operations

    def _regions(self):
        """`(where, compiled steps)` for each enabled region."""
        from daubed.ops.recolour_chain import compile_steps

        return [
            (f"Region {number} ({region.label})", region, compile_steps(region))
            for number, region in enumerate(self.recipe.regions, start=1)
            if region.enabled
        ]

    def prepare(self) -> str:
        """Why the recipe cannot run anywhere: an ineligible step, or a
        value its option cannot take. "" when nothing stops it yet."""
        from daubed.ops.recolour_chain import as_macro, plain_chain, step_refusal

        if plain_chain(self.recipe) == ():
            return NO_ADJUSTMENTS
        for where, _region, steps in self._regions():
            for number, step in enumerate(steps, start=1):
                reason = step_refusal(step, self._operations)
                if reason:
                    return f"{where}: Step {number}: {reason}"
            if steps:
                prepared, _index, reason = prepare(as_macro(steps), self._operations)
                if prepared is None:
                    return f"{where}: {reason}"
        return ""

    def refusal(self, document) -> str:
        """`check`'s cheap probe: what a region refuses on `document` by its
        kind alone, or a plain chain's steps' `can_run`. Nothing is run."""
        from daubed.ops.palette_space import SELECTION_ON_INDEXED_REASON
        from daubed.ops.recolour_chain import NEEDS_INDEXED, as_macro, plain_chain

        indexed = document.palette is not None
        for where, region, _steps in self._regions():
            if region.kind == recolour_regions.KIND_INDICES and not indexed:
                return f"{where}: {NEEDS_INDEXED}"
            selected = document.selection is not None
            if region.kind != recolour_regions.KIND_WHOLE and indexed and selected:
                return f"{where}: {SELECTION_ON_INDEXED_REASON}"
        steps = plain_chain(self.recipe)
        if steps:
            prepared, _index, reason = prepare(as_macro(steps), self._operations)
            if prepared is None:
                return reason
            for index, (operation, values) in enumerate(prepared):
                availability = operation.can_run(document, values)
                if not availability.enabled:
                    where = _step_label(index, steps[index], self._operations)
                    return f"{where}: {availability.reason}"
        return ""

    def run(self, document, progress: Progress) -> MacroOutcome:
        from daubed.ops.recolour_chain import run_recipe

        return run_recipe(document, self.recipe, self._operations, progress, fold=False)


def prepare(macro: Macro, operations) -> tuple[list | None, int | None, str]:
    """Every step as `(operation_or_command, values)` ready to run, or
    `(None, index, reason)` for an unknown step or an unusable option value.
    A command carries its resolved values, empty for most. Nothing touches a
    document here.

    Each step gets a fresh instance holding the resolved values, so a replay
    never rewrites the window's own instance and an `availability` that reads
    the instance's options judges the step's values rather than the defaults.
    """
    prepared = []
    for index, step in enumerate(macro.steps):
        where = _step_label(index, step, operations)
        if isinstance(step, MacroRecipeStep):
            run = _RecipeRun(step.recipe, operations)
            reason = run.prepare()
            if reason:
                return None, index, f"{where}: {reason}"
            prepared.append((run, {}))
            continue
        if isinstance(step, MacroCommandStep):
            command = MACRO_COMMANDS.get(step.command)
            if command is None:
                return None, index, f"{where} uses a command this program does not have"
            values, reason = _resolve(step.values, command, where)
            if values is None:
                return None, index, reason
            prepared.append((command, values))
            continue
        cls = operations.get(step.operation)
        if cls is None:
            return None, index, f"{where} uses an operation this program does not have"
        operation = cls()
        values, reason = _resolve(_saved_values(step, operation), operation, where)
        if values is None:
            return None, index, reason
        for option in operation.options_schema():
            if option.is_built:
                operation.set_option(option.name, values[option.name])
        prepared.append((operation, values))
    return prepared, None, ""


#: Combine modes that leave nothing when nothing was selected before.
_EMPTY_FROM_NOTHING = (SelectionMode.SUBTRACT.value, SelectionMode.INTERSECT.value)


def check(macro: Macro, document, operations=OPERATIONS) -> str:
    """Why `macro` cannot run on `document`, or "" if nothing stops it yet.

    Layer moves are simulated on a shallow copy, never the live document,
    and so are selections, cheaply: Select All selects the whole image, every
    other selection command one pixel at its centre (never the whole image,
    which Smart Fill refuses for a reason the real region would not give),
    Deselect nothing. An operation whose `selects_at` answers True for
    its values counts as a selection command here. That is enough for a later
    step's refusal of any selection, such as an indexed palette adjustment's,
    to show in advance.
    No region is computed, so an empty one is found only by `replay`, save
    a Subtract or Intersect with nothing selected, which is empty by mode.
    Other changes are not simulated: Quantize can make a document indexed,
    which Blur then refuses. `replay` re-checks every step, so this is menu
    greying, not a proof.
    """
    prepared, _index, reason = prepare(macro, operations)
    if prepared is None:
        return reason
    probe = copy(document)
    for index, (operation, values) in enumerate(prepared):
        where = _step_label(index, macro.steps[index], operations)
        if isinstance(operation, _RecipeRun):
            # A recipe changes no selection or layer, so nothing to simulate.
            refusal = operation.refusal(probe)
            if refusal:
                return f"{where}: {refusal}"
            continue
        if isinstance(operation, MacroCommand):
            refusal = operation.refusal(probe, values)
            if refusal:
                return f"{where}: {refusal}"
            if operation.moves_layer:
                operation.run(probe, values)
            elif macro.steps[index].command == "edit-select-all":
                probe.selection = Selection.from_rect(probe.rect)
            elif operation.sets_selection:
                if probe.selection is None and values.get(COMBINE_OPTION) in _EMPTY_FROM_NOTHING:
                    return f"{where}: {nothing_left(operation.title)}"
                probe.selection = _centre_pixel(probe)
            elif macro.steps[index].command == "edit-deselect":
                probe.selection = None
            continue
        availability = operation.can_run(probe, values)
        if not availability.enabled:
            return f"{where}: {availability.reason}"
        if operation.selects_at(values):
            probe.selection = _centre_pixel(probe)
    return ""


def _centre_pixel(document) -> Selection:
    """`check`'s stand-in for a region it does not compute."""
    size = document.size
    return Selection.from_rect(Rect(size.w // 2, size.h // 2, 1, 1))


def roll_back(document, mark) -> None:
    """Undo everything pushed since `mark`, an item identity rather than a
    count: a full stack evicts its oldest item on every push, so its length
    never rises and a count would roll back nothing. The undone items are
    then dropped from redo, where one redo would re-apply half a macro. If
    nothing was pushed, any redo items already belonged to the document.

    A `mark` no longer on the stack undoes everything left. Public because a
    script run backs out the same way; it checks the mark first."""
    history = document.history
    if not history.can_undo or history.undo_items()[-1] is mark:
        return
    while history.can_undo and history.undo_items()[-1] is not mark:
        history.undo(document)
    history.discard_redo()


def _fold(document, mark, macro: Macro, description: str | None = None) -> None:
    """Fold everything pushed since `mark` into one undo entry named
    `description`, or after the macro as the status bar names it. Nothing
    pushed, nothing folded."""
    document.history.group_since(mark, description or f'Macro "{macro.title}"')


def replay(
    macro: Macro,
    document,
    operations=OPERATIONS,
    progress: Progress = NULL_PROGRESS,
    description: str | None = None,
    *,
    fold: bool = True,
) -> MacroOutcome:
    """Run every step of `macro` on `document`, each through the operation's
    own `apply`, then fold what the steps pushed into one undo entry, named
    `description` when given (a transfer of another image's steps names its
    source rather than a macro that was never saved).

    A file carrying a value its option cannot take, or an unknown operation,
    is refused before any step runs. A step that is unavailable or raises
    rolls back every step before it. A `Cancelled` from a long-running step
    stops the run and keeps the finished steps, folded the same way. A step
    returning False is a no-op and the run continues.

    `fold=False` leaves each edit's own item and provenance intact for a
    caller-owned group. Refusal and exception rollback still apply; a cancel
    keeps the finished items separate. Navigation never creates an undo item,
    and only a refusal or exception restores the starting active layer.
    """
    # Here rather than at the top: `provenance` imports this module.
    from daubed.ops.provenance import apply_tagged

    prepared, index, reason = prepare(macro, operations)
    if prepared is None:
        return MacroOutcome(applied=0, no_ops=0, refused_at=index, reason=reason)

    items = document.history.undo_items()
    mark = items[-1] if items else None
    active_before = document.active_index

    def undo_steps() -> None:
        roll_back(document, mark)
        document.active_group = None
        document.active_index = min(active_before, len(document.layers) - 1)

    applied = no_ops = moved = 0
    for index, (operation, values) in enumerate(prepared):
        where = _step_label(index, macro.steps[index], operations)
        try:
            if isinstance(operation, _RecipeRun):
                outcome = operation.run(document, progress)
                if not outcome.completed:
                    # Never cancelled today: the wizard gathers no long-running
                    # operation. One would be a failure, rolled back like any.
                    undo_steps()
                    return MacroOutcome(0, 0, index, f"{where}: {outcome.reason}")
                if outcome.applied:
                    applied += 1
                else:
                    no_ops += 1
                continue
            if isinstance(operation, MacroCommand):
                refusal = operation.refusal(document, values)
                if refusal:
                    undo_steps()
                    return MacroOutcome(0, 0, index, f"{where}: {refusal}")
                changed = operation.run(document, dict(values), progress)
                if operation.moves_layer:
                    if changed:
                        moved += 1
                    else:
                        no_ops += 1
                    continue
            else:
                availability = operation.can_run(document, values)
                if not availability.enabled:
                    undo_steps()
                    return MacroOutcome(0, 0, index, f"{where}: {availability.reason}")
                changed = apply_tagged(operation, document, dict(values), progress)
        except OperationRefused as refused:
            undo_steps()
            return MacroOutcome(0, 0, index, f"{where}: {refused.reason}")
        except Cancelled:
            # Caught before the generic arm, which would roll back and hide it.
            if fold:
                _fold(document, mark, macro, description)
            return MacroOutcome(
                applied, no_ops, index, f"{where} was cancelled", cancelled=True, moved=moved
            )
        except Exception as error:
            undo_steps()
            return MacroOutcome(0, 0, index, f"{where} failed: {error}")
        if changed:
            applied += 1
        else:
            no_ops += 1
    if fold:
        _fold(document, mark, macro, description)
    return MacroOutcome(applied, no_ops, moved=moved)


def _steps(count: int) -> str:
    return "1 step" if count == 1 else f"{count} steps"


def outcome_text(outcome: MacroOutcome) -> str:
    """What one replay did, in a few words, for a summary line."""
    if outcome.cancelled:
        kept = f", {_steps(outcome.applied)} before it kept" if outcome.applied else ""
        unchanged = f" ({outcome.no_ops} changed nothing)" if outcome.no_ops else ""
        return f"cancelled at step {outcome.refused_at + 1}{kept}{unchanged}"
    if not outcome.completed:
        return f"refused, nothing changed. {outcome.reason}"
    if not outcome.applied:
        if outcome.moved:
            return "moved the active layer only"
        return "ran, but changed nothing"
    unchanged = f" ({outcome.no_ops} changed nothing)" if outcome.no_ops else ""
    return f"{_steps(outcome.applied)} applied{unchanged}"


def summarise_run(
    title: str,
    results: list[tuple[str, MacroOutcome]],
    *,
    members: int | None = None,
    not_open: int = 0,
    heading: str | None = None,
) -> tuple[str, list[str]]:
    """`(short, lines)` for a run of the macro `title` over `results`, each a
    document's display name and its outcome. `short` fits a status bar,
    `lines` holds one line per document.

    `members` is the group's size when the run was over a group, and
    `not_open` how many of them were closed and so never run on: a group
    lists files, and only an open one can be edited in place.

    `heading` names the run in `short` in place of `Macro "<title>"`, for a
    run that is not a saved macro's (a transfer is headed by its undo entry).
    """
    head = heading if heading is not None else f'Macro "{title}"'
    lines = [f"{name}: {outcome_text(outcome)}" for name, outcome in results]
    if members is not None:
        closed = f", {not_open} not open" if not_open else ""
        where = f"{members - not_open} of {members} group members{closed}"
    else:
        where = "1 image" if len(results) == 1 else f"{len(results)} images"
    if not results:
        return f"{head} ran on nothing: {where}", lines
    if len(results) == 1 and members is None:
        return f"{head}: {outcome_text(results[0][1])}", lines
    changed = sum(1 for _, o in results if o.completed and o.applied)
    refused = sum(1 for _, o in results if not o.completed and not o.cancelled)
    cancelled = any(o.cancelled for _, o in results)
    parts = [f"{changed} changed"]
    if refused:
        parts.append(f"{refused} refused")
    if cancelled:
        parts.append("cancelled")
    return f'{head} ran on {where}: {", ".join(parts)}', lines


def _format_value(value: Any, option=None) -> str:
    if isinstance(option, ChoiceOption):
        for choice, label in option.choices:
            if choice == value:
                return label
    if isinstance(option, RgbListOption):
        if not isinstance(value, (list, tuple)):
            return "invalid RGB list"
        count = len(value)
        return f"{count} {'colour' if count == 1 else 'colours'}"
    if isinstance(option, ColourStatsOption):
        # Nine numbers of covariance are noise in a one-line summary.
        return "stored" if isinstance(value, (list, tuple)) and value else "none"
    if isinstance(option, RemapOption):
        return "row of 256" if isinstance(value, (list, tuple)) else "invalid index table"
    if isinstance(option, TextOption):
        # A translation can run to dozens of clauses; its first one names it.
        if not isinstance(value, str):
            return "invalid text"
        text = " ".join(value.split())
        depth = 0
        for position, char in enumerate(text):
            depth += {"[": 1, "]": -1}.get(char, 0)
            if char == "," and depth == 0:
                return text[:position] + ", ..."
        return text or '""'
    if (
        isinstance(value, dict)
        and set(value) == {"indices", "colours"}
        and all(isinstance(half, (list, tuple)) for half in value.values())
    ):
        # A pool can hold 128 entries; a count reads better than all of them.
        indices, colours = len(value["indices"]), len(value["colours"])
        return (
            f"{indices} {'index' if indices == 1 else 'indices'}, "
            f"{colours} {'colour' if colours == 1 else 'colours'}"
        )
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, tuple):
        return "(" + ", ".join(_format_value(item) for item in value) + ")"
    return str(value)


def describe_steps(macro: Macro, operations=OPERATIONS) -> list[str]:
    """One line per step for a reader: its title and the values a replay
    would actually use, each resolved the way `replay` resolves it.

    A value the step does not carry reads as its default, marked so, which
    is how a misspelt key in a hand-edited file becomes visible. A step that
    cannot run says why instead of listing values.
    """
    return [
        _describe(step, _step_label(index, step, operations), operations)
        for index, step in enumerate(macro.steps)
    ]


def describe_step(step: MacroStep | MacroCommandStep, operations=OPERATIONS) -> str:
    """`describe_steps`' line for one step on its own, led by the
    operation's title rather than a step number."""
    return _describe(step, _step_title(step, operations), operations)


def describe_step_changes(
    step: MacroStep | MacroCommandStep, operations=OPERATIONS
) -> tuple[str, tuple[tuple[str, str], ...], int]:
    """`describe_step` kept in pieces and cut to what the step changes, for
    a reader that shows each value on a line of its own:
    `(heading, ((label, value), ...), at_default)`.

    Only values other than their option's declared default are listed;
    `at_default` counts the ones left out. Every option has a default to
    compare with, since `OptionHolder` cannot be built without one. The
    heading is the operation's title, or the reason the step cannot run, in
    which case there are no values.
    """
    if isinstance(step, MacroRecipeStep):
        return _step_title(step, operations), _recipe_rows(step, operations), 0
    heading, rows = _step_values(step, _step_title(step, operations), operations)
    changed = tuple(
        (option.label, _format_value(value, option))
        for option, value, _given in rows
        if value != option.default
    )
    return heading, changed, len(rows) - len(changed)


def short_description(
    step: MacroStep | MacroCommandStep, operations=OPERATIONS, *, refusal: bool = True
) -> str:
    """A one-line list row for `step`: its title and the values it changes
    from their defaults, at most `SHORT_VALUES` of them (Hue / Saturation
    alone has 45). A command reads as its title; a step this build cannot
    use reads as its name and the reason. A value that refuses reads as the
    reason too, unless `refusal` is False, for a list that shows the reason
    beside the row already. `describe_step` is the full line."""
    title = _step_title(step, operations)
    if isinstance(step, MacroRecipeStep):
        count = sum(region.enabled for region in step.recipe.regions)
        return f"{title}: {count} {'region' if count == 1 else 'regions'}"
    if isinstance(step, MacroCommandStep):
        command = MACRO_COMMANDS.get(step.command)
        if command is None:
            return f"{title}: not a command this program has"
        if not command.options:
            return title
        holder = command
    else:
        cls = operations.get(step.operation)
        if cls is None:
            return f"{title}: not an operation this program has"
        holder = cls()
    schema = holder.options_schema()
    raw = _saved_values(step, holder)
    _values, reason = _resolve(raw, holder, title)
    if reason and refusal:
        return reason
    changed = [
        f"{option.label} {_format_value(raw[option.name], option)}"
        for option in schema
        if option.name in raw and raw[option.name] != option.default
    ]
    if not changed:
        return f"{title}: defaults" if schema else title
    more = len(changed) - SHORT_VALUES
    shown = ", ".join(changed[:SHORT_VALUES])
    return f"{title}: {shown}" + (f", and {more} more" if more > 0 else "")


def step_from(name: str, remembered: dict, edited: dict, operations=OPERATIONS) -> MacroStep:
    """The step for operation `name` holding `remembered` (the values a
    dialog opened with) overlaid by `edited` (its `values()`).

    **The full options are stored, never `edited` alone**: a dialog leaves a
    greyed field out of its values, and a step missing that key would run the
    option's default on replay where the user saw another value. A fresh
    instance holds them, so the caller's own instance never moves.
    """
    operation = operations[name]()
    for source in (remembered, edited):
        for option in operation.options_schema():
            if option.is_built and option.name in source:
                operation.set_option(option.name, source[option.name])
    return MacroStep(name, operation.options)


def _step_title(step, operations) -> str:
    if isinstance(step, MacroRecipeStep):
        return f'Recolour Recipe "{step.recipe.title}"'
    if isinstance(step, MacroCommandStep):
        command = MACRO_COMMANDS.get(step.command)
        return command.title if command else step.command
    cls = operations.get(step.operation)
    title = str(getattr(cls, "title", "") or "").strip().rstrip(".").strip()
    return title or step.operation


def _recipe_rows(step: MacroRecipeStep, operations) -> tuple[tuple[str, str], ...]:
    """`(region label, its steps' short descriptions)` per enabled region."""
    from daubed.ops.recolour_chain import compile_steps

    rows = []
    for number, region in enumerate(step.recipe.regions, start=1):
        if not region.enabled:
            continue
        texts = [short_description(s, operations) for s in compile_steps(region)]
        rows.append((f"Region {number} ({region.label})", "; ".join(texts) or "no adjustments"))
    return tuple(rows)


def _describe(step, where: str, operations) -> str:
    if isinstance(step, MacroRecipeStep):
        rows = _recipe_rows(step, operations)
        if not rows:
            return f"{where}: no enabled regions"
        return f"{where}: " + " | ".join(f"{label}: {text}" for label, text in rows)
    heading, rows = _step_values(step, where, operations)
    if not rows:
        return heading
    parts = (f"{label} {value}" for label, value in (_value_part(*row) for row in rows))
    return f"{heading}: {', '.join(parts)}"


def _value_part(option, value: Any, given: bool) -> tuple[str, str]:
    """`(label, text)` for one value; one the step did not carry is marked
    "(default)"."""
    text = _format_value(value, option)
    return option.label, text if given else f"{text} (default)"


def _step_values(
    step: MacroStep | MacroCommandStep, where: str, operations
) -> tuple[str, tuple[tuple[Any, Any, bool], ...]]:
    """`(heading, ((option, resolved value, given by the step), ...))`, or
    the reason the step cannot run as the heading with no values."""
    if isinstance(step, MacroCommandStep):
        operation = MACRO_COMMANDS.get(step.command)
        if operation is None:
            return f"{where}: not a command this program has", ()
    else:
        cls = operations.get(step.operation)
        if cls is None:
            return f"{where}: not an operation this program has", ()
        operation = cls()
    raw = _saved_values(step, operation)
    values, reason = _resolve(raw, operation, where)
    if values is None:
        return reason, ()
    return where, tuple(
        (option, values[option.name], option.name in raw)
        for option in operation.options_schema()
    )


def slugify(title: str) -> str:
    """`title` lowercased, every run of other characters turned into a single
    `-`, trimmed of `-` at either end, or `FALLBACK_NAME` if nothing is left.

    ASCII letters and digits only, so the stem is a portable file name on
    every platform the program ships for.
    """
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return slug or FALLBACK_NAME


def unique_name(title: str, taken: Iterable[str]) -> str:
    """A stem for a new macro titled `title`, distinct from every stem in
    `taken`: the slug itself, or the slug with `-2`, `-3` and so on appended.

    Compared case-insensitively, since two stems differing only in case are
    one file on the default Windows and macOS filesystems.
    """
    used = {stem.casefold() for stem in taken}
    base = slugify(title)
    candidate = base
    suffix = 2
    while candidate.casefold() in used:
        candidate = f"{base}-{suffix}"
        suffix += 1
    return candidate


__all__ = [
    "FALLBACK_NAME",
    "FORMAT",
    "NO_ADJUSTMENTS",
    "VERSION",
    "READABLE_VERSIONS",
    "SHORT_VALUES",
    "STEP_TYPES",
    "UNSAVED_RECIPE_NAME",
    "Macro",
    "MacroCommandStep",
    "MacroError",
    "MacroOutcome",
    "MacroRecipeStep",
    "MacroStep",
    "check",
    "describe_step",
    "describe_step_changes",
    "describe_steps",
    "is_long_running",
    "outcome_text",
    "parse_region_step",
    "parse_step",
    "prepare",
    "replay",
    "resolve_value",
    "roll_back",
    "short_description",
    "step_from",
    "summarise_run",
    "slugify",
    "unique_name",
    "valid_name",
]
