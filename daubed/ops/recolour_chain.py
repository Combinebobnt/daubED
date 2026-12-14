"""The Recolour Wizard's model: a recipe of regions, each an ordered chain of
colour adjustments, run on a stand-in for the document, so the whole recipe
can be previewed and re-tweaked before any of it is committed.

**Two layers.** `ChainRunner` runs one chain on a stand-in. `RegionRunner`
runs a recipe: one `ChainRunner` per region, each narrowed to the colours its
region reaches (`core/recolour_regions.py` measures them on the starting
image) and started from the state the region above it left.

**Not an `Operation` and never registered.** A recipe whose only enabled
region is Whole image is exactly a chain (`plain_chain`), and its commit is a
macro replay (`as_macro` then `ops/macro.py`'s `replay`), so it inherits the
refusal-before-any-step check, rollback on a raising step, provenance tagging
and one folded undo entry instead of growing its own copies of them. Any
other recipe commits through `commit_recipe`, which writes the stand-in's
final state as one undo entry: a macro cannot hold a region, so there is no
per-step provenance on that path.

**What it gathers is judged, not listed**: every registered Adjustments
operation in the Colour or Tone submenu that is not long-running, so an addon
filed there joins. A step is also refused when the layers it would write name
anything but the active layer, so an addon that writes elsewhere cannot run
on a stand-in that shares every other layer with the real document.

**The stand-in is a shallow copy with its own active layer, palette, layer
list and history.** The shallow copy shares the real `history` and `layers`
objects, so both are replaced rather than edited: a step run on a copy that
kept them would push onto the user's undo stack, or swap a layer in the real
document's list. Its history holds one item, so each step's snapshot evicts
the last; that is also why a refused or raising step discards the stand-in
rather than rolling it back, since the mark it would roll back to is gone.

**Every step runs through `replay`**, one step at a time, never through a loop
of its own: values then go through the same resolution (dropped unknown keys,
defaults, clamping, canonical tuples) the commit applies, so the preview is
the commit's own result rather than an approximation of it.

**Checkpoints are kept after every step, up to a byte cap.** A five-step
chain at 5000x5000 truecolour measured about 5 s to replay in full and 1 s
from its third step, so an edit replays forward only from the nearest kept
state before it. The cap is checked after every step, not once a run ends, so
a long rerun never holds more than it, and it counts indexed states too: each
holds its own copy of the index layer even when only the palette changed. A
stored state is never written again: the canvas renders previews from them on
a worker thread.

Qt-free, like the rest of `ops/`.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from daubed.core.history import commands
from daubed.core.history.stack import HistoryStack
from daubed.core.palette import Palette
from daubed.core.progress import NULL_PROGRESS, Progress
from daubed.core.recolour_regions import (
    KIND_INDICES,
    KIND_REST,
    KIND_WHOLE,
    PixelMeasure,
    Quick,
    Recipe,
    Region,
    entry_weights,
    measure_pixels,
    pixel_coverage,
    remainder,
)
from daubed.core.selection import Selection
from daubed.ops import OPERATIONS
from daubed.ops.base import CATEGORY_COLOUR, CATEGORY_TONE, MENU_ADJUSTMENTS
from daubed.ops.macro import (
    NO_ADJUSTMENTS,
    Macro,
    MacroOutcome,
    MacroRecipeStep,
    MacroStep,
    _step_label,
    parse_region_step,
    prepare,
    replay,
    step_from,
)
from daubed.ops.palette_space import SELECTION_ON_INDEXED_REASON

#: The undo entry and macro title a wizard commit carries.
TITLE = "Recolour Wizard"

#: The submenus whose operations the wizard gathers, compared ignoring case.
CATEGORIES = (CATEGORY_COLOUR, CATEGORY_TONE)

#: How many bytes of intermediate truecolour states to keep. Four checkpoints
#: of a 5000x5000 RGBA layer, beside a history budget of 512 MiB.
CHECKPOINT_BYTES = 400 * 2**20


def eligible(operation_cls) -> bool:
    """Whether the wizard offers `operation_cls` as a step."""
    category = str(getattr(operation_cls, "category", "") or "").strip().casefold()
    return (
        getattr(operation_cls, "menu", "") == MENU_ADJUSTMENTS
        and category in {label.casefold() for label in CATEGORIES}
        and not getattr(operation_cls, "long_running", False)
    )


def eligible_names(operations=OPERATIONS) -> tuple[str, ...]:
    """Every eligible operation's name, in Adjustments menu order: the
    submenus alphabetically, registration order inside each."""
    names = [name for name, cls in operations.items() if eligible(cls)]
    order = sorted(label.casefold() for label in CATEGORIES)
    return tuple(
        sorted(
            names,
            key=lambda name: order.index(
                str(operations[name].category).strip().casefold()
            ),
        )
    )


def step_refusal(step: MacroStep, operations=OPERATIONS) -> str:
    """Why `step` cannot be a wizard step at all, or "" when it can. Judged
    by kind alone; whether it runs on this document is `ChainRunner`'s."""
    if isinstance(step, MacroRecipeStep):
        return "a recolour recipe step, which the wizard cannot load as one step"
    if not isinstance(step, MacroStep):
        return "a navigation or selection command is not a colour adjustment"
    cls = operations.get(step.operation)
    if cls is None:
        return f"{step.operation} is not an operation this program has"
    if not eligible(cls):
        title = str(getattr(cls, "title", "") or step.operation).strip().rstrip(".").strip()
        return f"{title} is not a colour or tone adjustment"
    return ""


def as_macro(steps: Sequence[MacroStep], title: str = TITLE) -> Macro:
    """`steps` as the macro a commit replays. Raises `MacroError` when empty."""
    return Macro(name="recolour-wizard", title=title, steps=tuple(steps))


def view(document, layer, palette):
    """A read-only stand-in for `document` whose active layer is `layer` and
    whose palette is `palette`. Shares `layer` itself: nothing may write it."""
    stand_in = copy(document)
    layers = list(document.layers)
    layers[document.active_index] = layer
    stand_in.layers = layers
    stand_in.palette = palette
    stand_in.history = HistoryStack(max_items=1)
    return stand_in


def scratch(document):
    """A writable stand-in for `document`: its active layer a deep copy that
    keeps the uid, revision, lock and visibility, everything else shared."""
    return view(document, document.active_layer.clone_content(), document.palette)


@dataclass(frozen=True)
class StepResult:
    """What one step did on the stand-in: `refused` is the reason it could
    not run (user-worded, "" when it ran), `changed` whether it changed
    anything."""

    changed: bool = False
    refused: str = ""


@dataclass(frozen=True)
class _State:
    layer: object
    palette: object


class ChainRunner:
    """Runs a chain of steps on stand-ins for `document`, keeping the state
    after each so an edit replays only what follows it."""

    def __init__(
        self,
        document,
        *,
        operations=OPERATIONS,
        byte_cap: int = CHECKPOINT_BYTES,
        step_check=None,
    ):
        self._document = document
        self._operations = operations
        self._byte_cap = byte_cap
        #: `step_check(working)` after each step that ran: why its result
        #: cannot be kept, or "". A region's runner refuses a written index.
        self._step_check = step_check
        self._chain: tuple[MacroStep, ...] = ()
        #: `_states[i]` is the state after the first `i` steps, or None once
        #: dropped for the byte cap. Never shorter than 1: state 0 is the
        #: document's own active layer and palette.
        self._states: list[_State | None] = [
            _State(document.active_layer, document.palette)
        ]
        self.results: list[StepResult] = []

    @property
    def chain(self) -> tuple[MacroStep, ...]:
        return self._chain

    @property
    def reached(self) -> int:
        """How many steps ran: the index of the last state there is."""
        return len(self._states) - 1

    @property
    def refusal(self) -> str:
        """The first step's refusal, numbered, or "" when every step ran."""
        return self.refusal_numbered(lambda index: index)

    def refusal_numbered(self, row_of) -> str:
        """`refusal`, numbered `row_of(index)` instead: the wizard's list
        also holds unticked rows, which the chain leaves out."""
        for index, result in enumerate(self.results):
            if result.refused:
                label = _step_label(row_of(index), self._chain[index], self._operations)
                return f"{label}: {result.refused}"
        return ""

    def run(self, chain: Sequence[MacroStep]) -> list[StepResult]:
        """Bring the stand-ins in line with `chain`, replaying from the
        nearest kept state before the first step that differs. A step that
        refuses stops the run there; the steps after it have no result."""
        chain = tuple(chain)
        common = 0
        for old, new in zip(self._chain, chain):
            if old != new:
                break
            common += 1
        # A refused step left no state after it, so it is always rerun.
        common = min(common, len(self.results), len(self._states) - 1)
        self._chain = chain
        del self._states[common + 1 :]
        del self.results[common:]
        start = max(i for i, state in enumerate(self._states) if state is not None)
        self._replay_from(start)
        return self.results

    def state_before(self, index: int):
        """A read-only stand-in in the state step `index` (0-based, at most
        `reached`) starts from, replayed forward if the byte cap dropped it."""
        state = self._states[index]
        if state is None:
            start = max(i for i in range(index) if self._states[i] is not None)
            state = self._replay_to(start, index)
        return view(self._document, state.layer, state.palette)

    def final(self):
        """A read-only stand-in in the state the last step that ran leaves."""
        return self.state_before(len(self._states) - 1)

    @property
    def result(self) -> _State:
        """The layer and palette the last step that ran leaves. Never dropped."""
        return self._states[-1]

    def trim_to(self, byte_cap: int) -> None:
        """Take `byte_cap` as the cap from here on and drop down to it."""
        self._byte_cap = byte_cap
        self._trim()

    def _run_step(self, working, index: int) -> StepResult:
        step = self._chain[index]
        refusal = step_refusal(step, self._operations)
        if refusal:
            return StepResult(refused=refusal)
        prepared, _index, reason = prepare(as_macro((step,)), self._operations)
        if prepared is None:
            return StepResult(refused=self._unlabelled(reason, step))
        operation, values = prepared[0]
        active = working.active_layer.uid
        if any(layer.uid != active for layer in operation.written_layers(working, values)):
            return StepResult(refused="it writes a layer other than the active one")
        outcome = replay(as_macro((step,)), working, self._operations, fold=False)
        if not outcome.completed:
            return StepResult(refused=self._unlabelled(outcome.reason, step))
        if self._step_check is not None:
            refusal = self._step_check(working)
            if refusal:
                return StepResult(refused=refusal)
        return StepResult(changed=outcome.applied > 0)

    def _unlabelled(self, reason: str, step: MacroStep) -> str:
        """`reason` without the one-step macro's "Step 1 (Title)" prefix,
        since the wizard numbers its own rows."""
        label = _step_label(0, step, self._operations)
        if reason.startswith(label):
            reason = reason[len(label) :].lstrip(":").strip()
        return reason

    def _working(self, state: _State):
        return scratch(view(self._document, state.layer, state.palette))

    def _replay_from(self, start: int) -> None:
        if start >= len(self._chain):
            return
        working = self._working(self._states[start])
        for index in range(start, len(self._chain)):
            result = self._run_step(working, index)
            if index < len(self.results):
                self.results[index] = result
            else:
                self.results.append(result)
            if result.refused:
                del self._states[index + 1 :]
                return
            # The working layer becomes the state; the next step gets a copy.
            state = _State(working.active_layer, working.palette)
            if index + 1 < len(self._states):
                self._states[index + 1] = state
            else:
                self._states.append(state)
            # Trimmed per step, not after the loop, so a long rerun never holds more.
            self._trim()
            if index + 1 < len(self._chain):
                working = self._working(state)

    def _replay_to(self, start: int, end: int) -> _State:
        """The state after `end` steps, rebuilt from kept state `start`
        without disturbing the results. Kept, since it was asked for, unless
        that alone would break the byte cap."""
        working = self._working(self._states[start])
        state = self._states[start]
        for index in range(start, end):
            self._run_step(working, index)
            state = _State(working.active_layer, working.palette)
            if index + 1 < end:
                working = self._working(state)
        self._states[end] = state
        self._trim(keep=end)
        return state

    def held_bytes(self) -> int:
        """The bytes the kept intermediate states hold: what the cap bounds."""
        return sum(self._states[i].layer.pixels.nbytes for i in self._intermediates())

    def _intermediates(self) -> list[int]:
        # State 0 is the document's own and the last is the result.
        last = len(self._states) - 1
        return [i for i in range(1, last) if self._states[i] is not None]

    def _trim(self, keep: int | None = None) -> None:
        """Drop the oldest intermediate states until the kept layers fit the
        byte cap, `keep` last of all. Neither state 0 nor the last counts or
        goes."""
        held = self._intermediates()
        if keep in held:
            held.remove(keep)
            held.append(keep)
        total = self.held_bytes()
        for index in held:
            if total <= self._byte_cap:
                break
            total -= self._states[index].layer.pixels.nbytes
            self._states[index] = None


# ----------------------------------------------------------------------
# Regions
# ----------------------------------------------------------------------

#: The operation for the quick hue, saturation and lightness sliders.
QUICK_OPERATION = "hue_saturation"

#: Why a region with nothing in it did nothing. On its row, not an error.
NO_PIXELS = "no pixels in this region"

NEEDS_INDEXED = "Palette indices regions need an indexed image"

WROTE_INDICES = "it changes the image's indices, which a region cannot blend"


def recipe_step(entry, number: int) -> MacroStep:
    """One recipe step from its JSON, read as a macro's recipe step reads
    its regions' steps (`parse_region_step`)."""
    return parse_region_step(entry, number)


def recipe_from_json(data, name: str) -> Recipe:
    """`Recipe.from_json_ready` with steps read as macro steps."""
    return Recipe.from_json_ready(data, name, recipe_step)


def as_recipe(steps: Sequence[MacroStep], title: str = TITLE) -> Recipe:
    """`steps` as the one-region recipe that runs them on the whole image."""
    return Recipe("recolour-wizard", title, (Region(KIND_WHOLE, steps=tuple(steps)),))


def quick_steps(quick: Quick) -> tuple[MacroStep, ...]:
    """The non-zero quick groups in replay order. Only their slider values
    are set, so other options use schema defaults, not remembered settings."""
    steps = []
    for operation, knobs in (
        (QUICK_OPERATION, ("hue", "saturation", "lightness")),
        ("brightness_contrast", ("brightness", "contrast")),
    ):
        values = {knob: getattr(quick, knob) for knob in knobs}
        if any(values.values()):
            steps.append(MacroStep(operation, values))
    return tuple(steps)


def compile_steps(region: Region) -> tuple[MacroStep, ...]:
    """The chain a region runs: its quick adjustments, then its own steps."""
    return quick_steps(region.quick) + region.steps


def plain_chain(recipe: Recipe) -> tuple[MacroStep, ...] | None:
    """The steps of a recipe whose only enabled region is Whole image, which
    is exactly a chain and commits as a macro replay. None for any other."""
    enabled = [region for region in recipe.regions if region.enabled]
    if len(enabled) == 1 and enabled[0].kind == KIND_WHOLE:
        return compile_steps(enabled[0])
    return None


def blend_entries(before, after, weights: np.ndarray):
    """`before`'s palette with each entry's RGB moved toward `after`'s by its
    weight (0..1), rounded. Alpha, the tRNS length and the entry count are
    `before`'s own, so a transparent index stays transparent. `before`
    itself when no entry moves."""
    old = np.asarray(before.entries)[:, :3].astype(np.float64)
    new = np.asarray(after.entries)[:, :3].astype(np.float64)
    mixed = np.rint(old + (new - old) * np.asarray(weights, dtype=np.float64)[:, None])
    entries = np.array(before.entries, dtype=np.uint8, copy=True)
    entries[:, :3] = np.clip(mixed, 0, 255)
    if np.array_equal(entries, before.entries):
        return before
    return before.with_rgb_from(Palette(entries=entries, trns_length=before.trns_length))


@dataclass(frozen=True)
class RegionResult:
    """What one enabled region did on the stand-in. `skipped` is why it did
    nothing at all (it reaches no pixel), `refused` the user-worded reason
    the run stopped in it, and `steps` its compiled chain's results as far as
    they ran, with any quick steps first."""

    steps: tuple[StepResult, ...] = ()
    skipped: str = ""
    refused: str = ""


class _Slot:
    """One enabled region's place in a run."""

    def __init__(self, row: int, region: Region, steps, key):
        self.row = row
        self.region = region
        self.steps = steps
        #: What its weights depend on: its criterion, or for Everything else
        #: every colour-defined region's.
        self.key = key
        self.chain: ChainRunner | None = None
        #: The state after the region, or None once dropped for the byte cap.
        self.state: _State | None = None
        self.result: RegionResult | None = None
        #: Whether `state.layer` is a layer this region made.
        self.owns_layer = False


class RegionRunner:
    """Runs a recipe's regions in order on stand-ins for `document`, each
    region's chain narrowed to what the region reaches and started from the
    state the region above it left.

    **Weights come from the starting image**, measured once and cached per
    criterion, so a region never reads what an earlier region did.

    **Truecolour narrows by selection.** The region's weight, times the
    user's own selection when there is one, is a coverage selection on the
    region's stand-in, so every step blends exactly as it does under a
    feathered selection and a step that reads the image reads the region.
    The selection sits on the stand-in the region's `ChainRunner` is built
    over, so every step's working copy carries it, not only the first.

    **Indexed blends per entry.** A whole-palette adjustment refuses any
    selection, so the chain runs on the whole palette with none and each
    entry then moves toward the result by its weight. Indices never change:
    a step that writes one is refused.

    **One byte budget covers the recipe.** Cached coverage, every region's
    kept intermediates and every region's final state but the last count
    against it, and the oldest go first. A dropped state is rebuilt on demand.
    """

    def __init__(
        self,
        document,
        *,
        operations=OPERATIONS,
        byte_cap: int = CHECKPOINT_BYTES,
        refuse_index_edits: bool = False,
    ):
        self._document = document
        self._operations = operations
        self._byte_cap = byte_cap
        #: Refuse an index edit even in a plain chain: `commit_recipe`'s rule.
        self._refuse_index_edits = refuse_index_edits
        self._indexed = document.palette is not None
        self._start = _State(document.active_layer, document.palette)
        self._measure: PixelMeasure | None = None
        self._weights: dict = {}
        self._slots: list[_Slot] = []
        self._strict = False
        self._rows = 0

    # Results

    @property
    def results(self) -> list[RegionResult | None]:
        """One entry per region of the recipe last run, in its order: None
        for a region that is off or that the run never reached."""
        results: list[RegionResult | None] = [None] * self._rows
        for slot in self._slots:
            results[slot.row] = slot.result
        return results

    @property
    def refusal(self) -> str:
        """The refusal that stopped the run, naming its region, or ""."""
        for slot in self._slots:
            if slot.result is not None and slot.result.refused:
                return f"Region {slot.row + 1} ({slot.region.label}): {slot.result.refused}"
        return ""

    @property
    def refused_step(self) -> int | None:
        """The 0-based place, counting every enabled region's compiled steps
        in order, of the step the run stopped at. None when it completed."""
        before = 0
        for slot in self._slots:
            if slot.result is not None and slot.result.refused:
                return before + max(0, len(slot.result.steps) - 1)
            before += len(slot.steps)
        return None

    def chain(self, row: int) -> ChainRunner | None:
        """The chain runner of the recipe's region `row`, rebuilt if the
        byte cap dropped it, or None when that region did not run."""
        for index, slot in enumerate(self._slots):
            if slot.row == row and slot.result is not None and not slot.result.skipped:
                if slot.chain is None:
                    self._execute(index)
                return slot.chain
        return None

    def weights(self, row: int) -> np.ndarray | None:
        """What region `row` reaches on the starting image: uint8 coverage
        `(h, w)` on truecolour, float `(N,)` per entry on indexed, before the
        user's own selection. None for Whole image or a region that is off."""
        for slot in self._slots:
            if slot.row == row:
                return self._weights_of(slot)
        return None

    def final_state(self) -> _State:
        """The layer and palette the last region that ran leaves."""
        for index in range(len(self._slots) - 1, -1, -1):
            result = self._slots[index].result
            if result is not None and not result.refused:
                return self._state_after(index)
        return self._start

    def final(self):
        """A read-only stand-in for the document in that state, carrying the
        document's own selection, not a region's."""
        state = self.final_state()
        return view(self._document, state.layer, state.palette)

    # Running

    def run(self, recipe: Recipe) -> list[RegionResult | None]:
        """Bring the stand-ins in line with `recipe`, rerunning from the
        first region whose reach or steps differ. A change to any
        colour-defined region changes what Everything else reaches, so the
        rerun then starts no later than it. A region that refuses stops the
        run; the regions after it have no result."""
        enabled = [(row, region) for row, region in enumerate(recipe.regions) if region.enabled]
        rest_key = (
            KIND_REST,
            tuple(region.criterion for _row, region in enabled if region.is_colour_defined),
        )
        slots = [
            _Slot(
                row,
                region,
                compile_steps(region),
                rest_key if region.kind == KIND_REST else region.criterion,
            )
            for row, region in enabled
        ]
        strict = self._indexed and (self._refuse_index_edits or plain_chain(recipe) is None)
        common = 0
        if strict == self._strict:
            for old, new in zip(self._slots, slots):
                if old.key != new.key or old.result is None or old.result.refused:
                    break
                if old.steps != new.steps:
                    # Same base and reach: its chain replays from the changed step.
                    new.chain = old.chain
                    break
                common += 1
        self._strict = strict
        self._rows = len(recipe.regions)
        for old, new in zip(self._slots[:common], slots):
            old.row, old.region = new.row, new.region
        self._slots = self._slots[:common] + slots[common:]
        keys = {slot.key for slot in self._slots}
        self._weights = {key: held for key, held in self._weights.items() if key in keys}
        for index in range(common, len(self._slots)):
            self._execute(index)
            self._trim(index)
            if self._slots[index].result.refused:
                break
        return self.results

    def _state_after(self, index: int) -> _State:
        """The state after slot `index`, rebuilt if the byte cap dropped it."""
        if index < 0:
            return self._start
        slot = self._slots[index]
        if slot.state is None:
            self._execute(index)
        return slot.state

    def _measured(self) -> PixelMeasure:
        if self._measure is None:
            self._measure = measure_pixels(self._start.layer.pixels)
        return self._measure

    def reach_of(self, region: Region) -> np.ndarray | None:
        """What `region` reaches on the starting image, in the form
        `weights(row)` gives for a recipe row holding it, without that
        region being in the recipe: a candidate the wizard has yet to add.
        Everything else reads the colour-defined regions of the recipe last
        run. Nothing is cached for a region the recipe lacks."""
        if region.kind == KIND_WHOLE or (region.kind == KIND_INDICES and not self._indexed):
            return None
        for slot in self._slots:
            if region.kind != KIND_REST and slot.key == region.criterion:
                return self._weights_of(slot)
        return self._measure_reach(region)

    def _weights_of(self, slot: _Slot) -> np.ndarray | None:
        region = slot.region
        if region.kind == KIND_WHOLE:
            return None
        if region.kind == KIND_INDICES and not self._indexed:
            return None
        held = self._weights.get(slot.key)
        if held is None:
            held = self._measure_reach(region)
            self._weights[slot.key] = held
        return held

    def _measure_reach(self, region: Region) -> np.ndarray:
        if region.kind == KIND_REST:
            others = [
                self._weights_of(other)
                for other in self._slots
                if other.region.is_colour_defined
            ]
            others = [weights for weights in others if weights is not None]
            # What cannot be seen is no colour's remainder: a transparent
            # entry keeps its RGB, as it does under every colour region.
            if self._indexed:
                entries = np.asarray(self._start.palette.entries)
                held = remainder(others, (len(entries),)) * (entries[:, 3] > 0)
            else:
                pixels = self._start.layer.pixels
                held = remainder(others, pixels.shape[:2], np.uint8)
                held = held * (pixels[:, :, 3] > 0).astype(np.uint8)
        elif self._indexed:
            held = entry_weights(region, self._start.palette)
        else:
            held = pixel_coverage(region, self._measured())
        return held

    def _check_indices(self, working) -> str:
        """Why an indexed step's result cannot be kept: only the palette's
        colours may differ from the region's starting state."""
        if not np.array_equal(working.active_layer.pixels, self._start.layer.pixels) or len(
            working.palette
        ) != len(self._start.palette):
            return WROTE_INDICES
        return ""

    def _execute(self, index: int) -> None:
        """Run slot `index` from the state before it, setting its state and
        chain, and its result unless it already has one (a rebuild)."""
        slot = self._slots[index]
        before = self._state_after(index - 1)
        result, state = self._run_region(slot, before)
        slot.state = state
        slot.owns_layer = state is not None and state.layer is not before.layer
        if slot.result is None or slot.result.refused or result.refused:
            slot.result = result

    def _run_region(self, slot: _Slot, before: _State) -> tuple[RegionResult, _State | None]:
        region = slot.region
        document = self._document
        base = view(document, before.layer, before.palette)
        weights = None
        if region.kind != KIND_WHOLE:
            if region.kind == KIND_INDICES and not self._indexed:
                return RegionResult(refused=NEEDS_INDEXED), None
            if self._indexed and document.selection is not None:
                return RegionResult(refused=SELECTION_ON_INDEXED_REASON), None
            weights = self._weights_of(slot)
            if self._indexed:
                base.selection = None
                reached = bool(weights.any())
            else:
                coverage = weights
                if document.selection is not None:
                    chosen = document.selection.filled_coverage_window(document.rect)
                    coverage = (
                        (coverage.astype(np.uint16) * chosen + 127) // 255
                    ).astype(np.uint8)
                base.selection = Selection.from_coverage(document.rect, coverage)
                reached = not base.selection.bounds.is_empty
            if not reached:
                slot.chain = None
                return RegionResult(skipped=NO_PIXELS), before
        held = self.held_bytes() - (slot.chain.held_bytes() if slot.chain is not None else 0)
        cap = max(0, self._byte_cap - held)
        if slot.chain is None:
            slot.chain = ChainRunner(
                base,
                operations=self._operations,
                byte_cap=cap,
                step_check=self._check_indices if self._strict else None,
            )
        else:
            slot.chain.trim_to(cap)
        chain = slot.chain
        steps = tuple(chain.run(slot.steps))
        if chain.refusal:
            return RegionResult(steps=steps, refused=self._step_refusal(slot)), None
        state = chain.result
        if weights is not None and self._indexed:
            state = _State(before.layer, blend_entries(before.palette, state.palette, weights))
        elif chain.reached == 0:
            state = before
        return RegionResult(steps=steps), state

    def _step_refusal(self, slot: _Slot) -> str:
        """The chain's refusal numbered as the region's own steps are: the
        quick steps are not numbered and are named instead."""
        quick = len(slot.steps) - len(slot.region.steps)
        chain = slot.chain
        if len(chain.results) <= quick:
            return f"Quick adjust: {chain.results[-1].refused}"
        return chain.refusal_numbered(lambda step: step - quick)

    # The byte budget

    def held_bytes(self) -> int:
        """The bytes the budget bounds: cached weights, every region's kept
        intermediates, and every region's own final layer but the last's."""
        total = sum(held.nbytes for held in self._weights.values())
        last = len(self._slots) - 1
        for index, slot in enumerate(self._slots):
            if slot.chain is not None:
                total += slot.chain.held_bytes()
            if index < last:
                total += self._final_bytes(slot)
        return total

    @staticmethod
    def _final_bytes(slot: _Slot) -> int:
        """The bytes held for the layer `slot`'s region ends on: its chain's
        last state while the chain is kept (an indexed region's is a copy of
        the index layer it never uses), else its own final layer."""
        if slot.chain is not None and slot.chain.reached > 0:
            return slot.chain.result.layer.pixels.nbytes
        if slot.state is not None and slot.owns_layer:
            return slot.state.layer.pixels.nbytes
        return 0

    def _trim(self, current: int) -> None:
        """Drop the oldest kept states until the budget fits: each region's
        intermediates first, then its final state, which also takes the next
        region's chain since that holds it as its start. Never `current`'s
        own final state, which the next region starts from."""
        for index in range(current):
            if self.held_bytes() <= self._byte_cap:
                return
            slot = self._slots[index]
            if slot.chain is not None:
                slot.chain.trim_to(0)
            if self.held_bytes() <= self._byte_cap:
                return
            if slot.owns_layer:
                slot.state = None
                self._slots[index + 1].chain = None
            slot.chain = None
        if self._slots and self._slots[current].chain is not None:
            over = self.held_bytes() - self._byte_cap
            if over > 0:
                chain = self._slots[current].chain
                chain.trim_to(max(0, chain.held_bytes() - over))


def commit_recipe(document, recipe: Recipe, operations=OPERATIONS) -> MacroOutcome:
    """Run `recipe` on `document` and write the result as one undo entry
    named `TITLE`: the active layer's pixels on truecolour, the palette on
    indexed.

    All or nothing: a region or step that refuses, a locked layer included,
    leaves `document` untouched and the outcome names it. The weights come
    from `document` itself, so one recipe fits each image it is run on. The
    caller invalidates the display afterwards; nothing here does.

    On indexed only the palette is written, so a step that edits indices is
    refused here even in a plain chain, which a preview lets through because
    its commit is a macro replay. Dropping the edit and reporting success
    would be the alternative.
    """
    runner = RegionRunner(
        document, operations=operations, byte_cap=0, refuse_index_edits=True
    )
    results = runner.run(recipe)
    if runner.refusal:
        return MacroOutcome(0, 0, refused_at=runner.refused_step, reason=runner.refusal)
    steps = [step for result in results if result is not None for step in result.steps]
    state = runner.final_state()
    if document.palette is not None:
        changed = state.palette is not document.palette and commands.set_palette(
            document, state.palette, description=TITLE
        )
    else:
        changed = state.layer is not document.active_layer and commands.replace_layer_pixels(
            document, document.active_index, state.layer.pixels, description=TITLE
        )
    if not changed:
        return MacroOutcome(0, len(steps))
    applied = sum(step.changed for step in steps)
    return MacroOutcome(applied, len(steps) - applied)


def run_recipe(
    document,
    recipe: Recipe,
    operations=OPERATIONS,
    progress: Progress = NULL_PROGRESS,
    *,
    fold: bool,
    description: str | None = None,
) -> MacroOutcome:
    """Run `recipe` on `document` as the Apply Recolour Recipe rows, the
    wizard's OK and a macro's recipe step all do: a plain chain as a macro
    replay (folded into one entry named `description` when `fold`), any
    other recipe through `commit_recipe`. One seam, so the three cannot
    diverge.

    A plain chain with no steps, or a step the wizard would not gather,
    refuses in the outcome; the window refuses both before any target runs,
    a macro replay only here.
    """
    steps = plain_chain(recipe)
    if steps is None:
        return commit_recipe(document, recipe, operations)
    if not steps:
        return MacroOutcome(0, 0, refused_at=0, reason=NO_ADJUSTMENTS)
    for index, step in enumerate(steps):
        if reason := step_refusal(step, operations):
            return MacroOutcome(0, 0, refused_at=index, reason=f"Step {index + 1}: {reason}")
    return replay(
        as_macro(steps), document, operations, progress, description=description, fold=fold
    )


__all__ = [
    "CATEGORIES",
    "CHECKPOINT_BYTES",
    "ChainRunner",
    "NEEDS_INDEXED",
    "NO_PIXELS",
    "QUICK_OPERATION",
    "RegionResult",
    "RegionRunner",
    "StepResult",
    "TITLE",
    "WROTE_INDICES",
    "as_macro",
    "as_recipe",
    "blend_entries",
    "commit_recipe",
    "compile_steps",
    "eligible",
    "eligible_names",
    "plain_chain",
    "quick_steps",
    "recipe_from_json",
    "recipe_step",
    "run_recipe",
    "scratch",
    "step_from",
    "step_refusal",
    "view",
]
