"""Shift to Target: aim a region's average (or median) hue, saturation or
lightness at a value, by solving Hue / Saturation's Master amounts.

The target is what is stored, not an amount, so a preset, macro step,
Recolour Wizard step, Repeat or run over several selected layers measures
each image (or layer) afresh and lands it on the target. The amounts are
found by `core/target_solve.py` against `palette_ops.hsl_shift_rgb`, the
transform then applied, so the search and the result cannot disagree.

What is measured is what is rewritten: the active layer's visible pixels
within the selection (coverage as weight) on a truecolour image, and the
palette entries in use, weighted by pixel count, on an indexed one, since the
palette edit recolours every layer at once. An indexed image therefore aims
the whole palette and refuses a selection, as every palette-space adjustment
does.
"""

from __future__ import annotations

import weakref
from functools import partial

from daubed.core import target_solve
from daubed.core.options import BoolOption, ChoiceOption, IntOption
from daubed.core.palette_ops import DEFAULT_METHOD, hsl_shift_rgb
from daubed.ops.base import (
    CATEGORY_COLOUR,
    MENU_ADJUSTMENTS,
    WRITES_PALETTE_ON_INDEXED,
    Availability,
    Operation,
)
from daubed.ops.hue_saturation import METHOD_CHOICES, METHOD_TIP, method_of
from daubed.ops.layer_memo import Same, indexed_key, memoised, truecolour_key
from daubed.ops.palette_space import apply_rgb_transform, refuse_indexed_selection, unchanged

DESCRIPTION = "Shift to Target"
NOTHING_TO_MEASURE_REASON = "There are no visible pixels here to measure."

#: `(match option, value option)` per figure, in the order the solver aims them.
TARGETS = (
    ("match_hue", "hue"),
    ("match_saturation", "saturation"),
    ("match_lightness", "lightness"),
)
_FOLLOWS = {value: match for match, value in TARGETS}

MEASURE_CHOICES = ((target_solve.MEAN, "Average"), (target_solve.MEDIAN, "Median"))
LIGHTNESS_BY_CHOICES = (("lightness", "Lightness"), ("midtones", "Midtones"))

# Derived data, not operation state, keyed on what each was computed from.
# Separate dicts: see `ops/layer_memo.py`.
_GATHER_MEMO: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_SOLVE_MEMO: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _memo_slot(document):
    """`(layer the memo hangs on, key of what the samples come from)`, or
    None for a document with no layer."""
    if document.palette is not None:
        if not document.layers:
            return None
        return document.layers[0], indexed_key(document)
    return document.active_layer, truecolour_key(document)


def samples_of(document) -> target_solve.Samples:
    """What Shift to Target measures and rewrites, memoised per layer."""
    slot = _memo_slot(document)
    if slot is None:
        return target_solve.EMPTY
    layer, key = slot
    return memoised(_GATHER_MEMO, layer, key, lambda: target_solve.gather(document))


def target_of(values) -> target_solve.Target:
    """The `Target` `values` aim at; an unticked figure is not aimed."""
    measure = str(values.get("measure", target_solve.MEAN))
    if measure not in dict(MEASURE_CHOICES):
        measure = target_solve.MEAN
    aimed = {
        name: float(values.get(name, _DEFAULTS[name])) if values.get(match, False) else None
        for match, name in TARGETS
    }
    return target_solve.Target(measure, **aimed)


def _lightness_by(values) -> str:
    knob = str(values.get("lightness_by", "lightness"))
    return knob if knob in dict(LIGHTNESS_BY_CHOICES) else "lightness"


def _strength(values) -> int:
    return max(0, min(100, int(values.get("strength", 100))))


_DEFAULTS = {"hue": 0, "saturation": 50, "lightness": 50}
_COLOUR_NOTES = (target_solve.NO_HUE_NOTE, target_solve.SPREAD_NOTE)


class ShiftToTargetOperation(Operation):
    name = "shift_to_target"
    icon = "adjust-shift-to-target"
    title = "Shift to Target..."
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_COLOUR
    writes = WRITES_PALETTE_ON_INDEXED
    dialog = "shift_to_target"
    help_page = "09-changing-the-whole-image"
    presets = True
    status_tip = (
        "Shift hue, saturation or lightness so the region's average or median lands on a value. "
        "Recolours the whole palette on an indexed image."
    )

    schema = (
        ChoiceOption("measure", "Measure", MEASURE_CHOICES, target_solve.MEAN, tip=(
            "Aim the average of the region, or its median: the middle value, "
            "which a few outlying colours cannot pull."
        )),
        BoolOption("match_hue", "Match hue", False,
                   tip="Turn the colours so their hue lands on the target. Greys have no say."),
        IntOption("hue", "Hue", 0, 359, _DEFAULTS["hue"], suffix=" deg", slider=True,
                  gradient="hue-absolute", tip="The hue to aim at. Editing it ticks Match hue."),
        BoolOption("match_saturation", "Match saturation", False,
                   tip="Scale the colours' saturation so it lands on the target."),
        IntOption("saturation", "Saturation", 0, 100, _DEFAULTS["saturation"], suffix=" %",
                  slider=True, tip=(
                      "The saturation to aim at: how far a colour is from grey, 0 for grey. "
                      "Editing it ticks Match saturation."
                  )),
        BoolOption("match_lightness", "Match lightness", False,
                   tip="Lighten or darken the colours so their lightness lands on the target."),
        IntOption("lightness", "Lightness", 0, 100, _DEFAULTS["lightness"], suffix=" %",
                  slider=True, tip=(
                      "The lightness to aim at, 0 black and 100 white. "
                      "Editing it ticks Match lightness."
                  )),
        ChoiceOption("lightness_by", "Lightness by", LIGHTNESS_BY_CHOICES, "lightness", tip=(
            "How lightness is moved. Lightness blends toward white or black; "
            "Midtones curves the middle tones and leaves black and white where they are."
        )),
        ChoiceOption("method", "Method", METHOD_CHOICES, DEFAULT_METHOD, tip=METHOD_TIP),
        IntOption("strength", "Strength", 0, 100, 100, suffix=" %", slider=True,
                  tip="How much of the shift to apply. 0% leaves the image unchanged."),
    )

    def options_schema(self):
        return self.schema

    def availability(self, document):
        return refuse_indexed_selection(document)

    def can_open(self, document):
        return super().can_run(document, {})

    def can_run(self, document, values=None):
        values = self.options if values is None else values
        ready = super().can_run(document, values)
        if not ready.enabled:
            return ready
        # A cheap scan, never `gather`: this is asked again after every edit.
        if not target_of(values).is_empty and not target_solve.has_visible(document):
            return Availability(False, NOTHING_TO_MEASURE_REASON)
        return ready

    def follow_edit(self, values, name):
        """Editing a target ticks its box."""
        match = _FOLLOWS.get(name)
        if match is None:
            return values
        return {**values, match: True}

    def _shift(self, values):
        return partial(hsl_shift_rgb, method=method_of(values))

    def solution(self, values, document) -> target_solve.Solution:
        """The amounts that land the active layer (or palette) on the target
        at full strength, memoised per layer."""
        target = target_of(values)
        samples = samples_of(document)
        if target.is_empty or samples.is_empty:
            return target_solve.solve(samples, target, self._shift(values))
        slot = _memo_slot(document)
        layer, key = slot
        knob = _lightness_by(values)
        key = (*key, Same(samples), target, method_of(values), knob)
        return memoised(
            _SOLVE_MEMO, layer, key,
            lambda: target_solve.solve(samples, target, self._shift(values), lightness_knob=knob),
        )

    def applied_amounts(self, values, document) -> dict:
        """The amounts a run applies: the solution's, scaled by Strength."""
        amounts = self.solution(values, document).amounts
        scale = _strength(values) / 100.0
        return {name: amount * scale for name, amount in amounts.items()}

    def after(self, values, document) -> target_solve.Stats:
        """The figures after a run at `values`, Strength included."""
        solution = self.solution(values, document)
        if _strength(values) == 100 or solution.after is None:
            return solution.after
        amounts = self.applied_amounts(values, document)
        samples = samples_of(document)
        if not any(amounts.values()):
            return solution.before
        shifted = self._shift(values)(samples.rgb, **amounts)
        return target_solve.statistics(
            target_solve.Samples(shifted, samples.weights), target_of(values).kind
        )

    def _transform(self, values, document):
        if target_of(values).is_empty or _strength(values) == 0:
            return unchanged
        amounts = self.applied_amounts(values, document)
        if not any(amounts.values()):
            return unchanged
        return partial(self._shift(values), **amounts)

    def preview_transform(self, values, document):
        return self._transform(values, document)

    def notes(self, values, document) -> tuple[str, ...]:
        """The solution's notes that hold at `values`' Strength: a "reached"
        figure is judged at full strength, so below it only the notes about
        the colours themselves are kept."""
        strength = _strength(values)
        if target_of(values).is_empty or strength == 0:
            return ()
        notes = self.solution(values, document).notes
        if strength == 100:
            return notes
        return tuple(note for note in notes if note in _COLOUR_NOTES)

    def run_report(self, document, values, layers=None) -> str:
        if layers is not None and len(layers) > 1:
            return ""
        return " ".join(self.notes(values, document))

    def no_op_report(self, document, values) -> str:
        """Why a run changed nothing, when the notes say: a grey region with
        only Hue aimed is the case they exist for."""
        return self.run_report(document, values)

    def apply(self, document, values) -> bool:
        if not self.can_run(document, values).enabled:
            return False
        transform = self._transform(values, document)
        if transform is unchanged:
            return False
        return apply_rgb_transform(document, transform, description=DESCRIPTION)


__all__ = [
    "NOTHING_TO_MEASURE_REASON",
    "ShiftToTargetOperation",
    "samples_of",
    "target_of",
]
