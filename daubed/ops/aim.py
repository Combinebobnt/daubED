"""Aim rows: solve the sliders of Hue / Saturation or Recolour Entries' Shift
by so a region's average or median hue, saturation or lightness lands on a
target, for the dialogs to set as one edit.

Unlike Shift to Target, nothing here is stored: the dialog takes the solved
slider values, so a preset, macro step or Repeat replays amounts, not the
target. The figures are `core/target_solve.py`'s, so a target typed here
reads the same as Shift to Target's and as the range bars beside it.

**Hue / Saturation aims through the whole edit.** The search runs
`hsl_shift_ranges_rgb` with Master and every range at their current values,
varying only the showing section's knobs from where they stand, so aiming
Reds after a Master edit lands Reds where the result will show it. The
knobs are searched as floats, never through the operation's `int()` reads,
which would make each one a step function the secant cannot follow; the
solver then lands each on a whole number, as the sliders are.

**The region is what the showing section reaches**: all of the samples on
All, and on a range the samples weighted by that range's hue bounds and
bands at their original colour, which is what the range edits. On an
indexed image the samples are the palette weighted by use, so a range is the
one way to aim part of it.

**The Recolour Wizard's Quick adjust aims through the region's run**, its
soft edge included. A region reaches most colours only partly (a picked
band, a falloff, Everything else), and the run blends each toward its
result by that reach: once per palette entry after the whole chain on an
indexed image, through the coverage after every step on truecolour. The
search models exactly that, Hue / Saturation then Brightness / Contrast at
their schema defaults as `quick_steps` builds them, so a colour at reach 0.5
is not counted as landing where a fully reached one does. Each sample
carries its reach, and the figure aimed is the average weighted by use
times reach. The region's own steps after Quick adjust are not modelled.

**A recolour goal solves through the same run** (`goal_aim`), plus the one
step a goal may add (Colorize, Hue / Saturation's Midtones or Tint), which
goes first among the region's steps so it runs straight after Quick adjust:
appended after the user's own steps it could not be solved. The goal's route
is taken from the figures the pre-goal Quick values leave, so a changed goal
replaces the earlier one instead of measuring from its effect.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from daubed.core import recolour_goals, target_solve
from daubed.core.palette_ops import (
    ANY_BAND,
    DEFAULT_RANGE_BOUNDS,
    RANGE_NAMES,
    BandBounds,
    HueRangeBounds,
    HueRangeEdit,
    hsl_shift_ranges_rgb,
    hsl_shift_rgb,
    index_counts,
    measure_colours,
    range_weights,
)
from daubed.core.recolour_regions import Quick
from daubed.ops import brightness_contrast, colorize, tint
from daubed.ops import hue_saturation as hue_saturation_op
from daubed.ops.hue_saturation import (
    BAND_KNOBS,
    BOUNDS_KNOBS,
    DELTA_KNOBS,
    HUE_RANGE,
    LIGHTNESS_RANGE,
    SATURATION_RANGE,
    band_option_name,
    method_of,
    option_name,
)
from daubed.ops.macro import MacroStep

MASTER = "master"
EMPTY_RANGE = "Nothing in this range to measure."
EMPTY_REGION = "This region reaches nothing to measure, so the goal sets nothing up."
UNUSED_NOTE = "None of these entries are in use, so each counts once."

#: The knob each figure is aimed with, and the slider range it is clamped to.
_LIMITS = {"hue": HUE_RANGE, "saturation": SATURATION_RANGE, "lightness": LIGHTNESS_RANGE}


def _name(section: str, knob: str) -> str:
    return knob if section == MASTER else option_name(section, knob)


def _value(values, name: str, default=0) -> float:
    return float(values.get(name, default))


def _bounds(values, section: str) -> HueRangeBounds:
    default = DEFAULT_RANGE_BOUNDS[section]
    return HueRangeBounds(*(
        _value(values, option_name(section, knob), getattr(default, knob))
        for knob in BOUNDS_KNOBS
    ))


def _band(values, section: str, band: str) -> BandBounds:
    return BandBounds(*(
        _value(values, band_option_name(section, band, knob), getattr(ANY_BAND, knob))
        for knob in BAND_KNOBS
    ))


def _range_edit(values, section: str) -> HueRangeEdit:
    return HueRangeEdit(
        _bounds(values, section),
        **{knob: _value(values, option_name(section, knob)) for knob in DELTA_KNOBS},
        saturation_band=_band(values, section, "saturation"),
        lightness_band=_band(values, section, "lightness"),
    )


def _start(values, section: str) -> dict:
    """The showing section's four knobs as they stand."""
    return {knob: _value(values, _name(section, knob)) for knob in DELTA_KNOBS}


def _hue_saturation_shift(values, section: str):
    """The whole edit at `values` with the showing section's knobs left as
    the closure's arguments, floats allowed."""
    method = method_of(values)
    master = {knob: _value(values, knob) for knob in DELTA_KNOBS}
    edits = {name: _range_edit(values, name) for name in RANGE_NAMES}

    def shift(rgb, hue=0.0, saturation=0.0, lightness=0.0, midtones=0.0):
        knobs = {"hue": hue, "saturation": saturation, "lightness": lightness,
                 "midtones": midtones}
        if section == MASTER:
            return hsl_shift_ranges_rgb(rgb, **knobs, ranges=tuple(edits.values()), method=method)
        ranges = tuple(
            replace(edit, **knobs) if name == section else edit for name, edit in edits.items()
        )
        return hsl_shift_ranges_rgb(rgb, **master, ranges=ranges, method=method)

    return shift


def hue_saturation_region(values, section: str, samples) -> target_solve.Samples:
    """`samples` weighted by what the showing section reaches."""
    if section == MASTER or samples.is_empty:
        return samples
    hue, chroma, lightness = measure_colours(samples.rgb)
    weights = range_weights(
        hue, chroma, lightness, _bounds(values, section),
        _band(values, section, "saturation"), _band(values, section, "lightness"),
    )
    return target_solve.Samples(samples.rgb, samples.weights * weights)


def _changed(amounts: dict, start: dict, section: str) -> dict:
    """The aimed knobs that moved, as option names and slider values."""
    changed = {}
    for knob, (minimum, maximum) in _LIMITS.items():
        if knob in amounts and amounts[knob] != start.get(knob, 0.0):
            value = max(minimum, min(maximum, int(round(amounts[knob]))))
            changed[_name(section, knob)] = value
    return changed


def hue_saturation_aim(values, section: str, samples, target):
    """`(changed option values, Solution)` landing the showing section's
    region on `target`. Only the section's own knobs move; Midtones is held."""
    region = hue_saturation_region(values, section, samples)
    start = _start(values, section)
    solution = target_solve.solve(
        region, target, _hue_saturation_shift(values, section), start=start, integer=True,
        hue_search="seed" if section == MASTER else "bracket",
    )
    return _changed(solution.amounts, start, section), solution


def hue_saturation_now(values, section: str, samples, kind: str) -> target_solve.Stats:
    """The showing section's region as the current edit leaves it."""
    region = hue_saturation_region(values, section, samples)
    if region.is_empty:
        return target_solve.statistics(region, kind)
    shifted = _hue_saturation_shift(values, section)(region.rgb, **_start(values, section))
    return target_solve.statistics(target_solve.Samples(shifted, region.weights), kind)


def entries_region(palette, indices, counts):
    """`(Samples, note)` for the marked entries: their colours weighted by
    use, transparent ones left out. When none is in use each counts once,
    and `note` says so; otherwise `note` is empty."""
    opaque = [int(i) for i in indices if 0 <= int(i) < len(palette) and palette.opaque_lut[int(i)]]
    if not opaque:
        return target_solve.EMPTY, ""
    rgb = np.asarray(palette.entries)[opaque, :3].astype(np.uint8)
    counts = np.asarray(counts)
    weights = np.array(
        [float(counts[i]) if i < len(counts) else 0.0 for i in opaque], dtype=np.float64
    )
    if not weights.sum() > 0.0:
        return target_solve.Samples(rgb, np.ones(len(opaque))), UNUSED_NOTE
    keep = weights > 0.0
    return target_solve.Samples(rgb[keep], weights[keep]), ""


def _entries_shift(rgb, hue=0.0, saturation=0.0, lightness=0.0, midtones=0.0):
    # `shifted_entries`' transform: the default (Perceptual) method, no Midtones.
    return hsl_shift_rgb(rgb, hue=hue, saturation=saturation, lightness=lightness)


def entries_aim(samples, start: dict, target):
    """`(changed Shift by values, Solution)` by knob name: `hue`,
    `saturation`, `lightness`, from the three sliders in `start`."""
    start = {knob: float(start.get(knob, 0)) for knob in _LIMITS}
    solution = target_solve.solve(samples, target, _entries_shift, start=start, integer=True)
    return _changed(solution.amounts, start, MASTER), solution


def entries_now(samples, start: dict, kind: str) -> target_solve.Stats:
    """The marked entries' figures under the Shift by sliders in `start`."""
    if samples.is_empty:
        return target_solve.statistics(samples, kind)
    shifted = _entries_shift(samples.rgb, **{knob: float(start.get(knob, 0)) for knob in _LIMITS})
    return target_solve.statistics(target_solve.Samples(shifted, samples.weights), kind)


#: Search passes for a region's run. Through a soft edge the three figures
#: pull on each other harder than on a hard-edged one: dark reds aimed at a
#: lighter blue still missed hue by 6 deg after the default 3 passes, and
#: kept the same landing from 9 passes on. A settled search stops early.
REGION_PASSES = 10

#: The Quick adjust knobs an Aim moves; Brightness and Contrast are held.
QUICK_KNOBS = ("hue", "saturation", "lightness")


@dataclass(frozen=True)
class QuickRegion:
    """What a region's Quick adjust rewrites: `samples` weighted by use times
    reach, each sample's `reach` (0..1), and whether the image is `indexed`,
    which decides how the run blends."""

    samples: target_solve.Samples
    reach: np.ndarray
    indexed: bool

    @property
    def is_empty(self) -> bool:
        return self.samples.is_empty


def quick_region(view, weights=None) -> QuickRegion:
    """The colours a region's Quick adjust rewrites, `view` being the state
    the region starts from (`ChainRunner.state_before(0)`).

    Indexed: the opaque palette entries in use that the region reaches,
    `weights` per entry (None, for Whole image, is all ones), counted across
    every layer. Not `plot_samples`, whose rows skip transparent entries and
    so no longer line up with `weights`. Truecolour: `weights` is not read,
    since the view's selection is already the region's coverage times the
    user's own; each distinct (colour, coverage) pair is one sample."""
    if view.palette is None:
        samples, reach = target_solve.gather_reached(view)
        return QuickRegion(samples, reach, False)
    entries = np.asarray(view.palette.entries)
    count = len(entries)
    counts = np.zeros(count)
    used = index_counts(view)[:count]
    counts[: len(used)] = used
    reach = np.ones(count) if weights is None else np.asarray(weights, dtype=np.float64)[:count]
    keep = (entries[:, 3] > 0) & (counts > 0) & (reach > 0)
    samples = target_solve.Samples(
        entries[keep, :3].astype(np.uint8), counts[keep] * reach[keep]
    )
    return QuickRegion(samples, reach[keep], True)


def _hs_method() -> str:
    return hue_saturation_op.HueSaturationOperation().find_option("method").default


def _run_model(region: QuickRegion):
    """`run(rgb, transforms)`: the region's chain of RGB transforms, blended
    as the run blends it. Truecolour blends through the coverage after every
    step; indexed runs the whole chain then blends each entry once."""
    reach = region.reach
    t = reach.astype(np.float32)[:, None]

    def through_coverage(before, after):
        # `blend_through`'s arithmetic for an opaque pixel, in float32 as it is.
        src = after.astype(np.float32) / 255.0
        mixed = src * t + (before.astype(np.float32) / 255.0) * (1.0 - t)
        return np.rint(np.clip(mixed, 0.0, 1.0) * 255.0).astype(np.uint8)

    def run(rgb, transforms):
        out = rgb
        for transform in transforms:
            stepped = transform(out)
            out = stepped if region.indexed else through_coverage(out, stepped)
        if region.indexed and out is not rgb:
            # `blend_entries`: once per entry, after the whole chain.
            old = rgb.astype(np.float64)
            out = np.clip(np.rint(old + (out.astype(np.float64) - old) * reach[:, None]), 0, 255)
            out = out.astype(np.uint8)
        return out

    return run


def _quick_transforms(hue, saturation, lightness, brightness, contrast, hs_method, bc_method):
    """The Quick steps `quick_steps` builds, as transforms: an all-zero group
    is no step."""
    transforms = []
    if hue or saturation or lightness:
        transforms.append(lambda rgb: hue_saturation_op.adjust(
            rgb, hue, saturation, lightness, method=hs_method))
    if brightness or contrast:
        transforms.append(lambda rgb: brightness_contrast.adjust(
            rgb, brightness, contrast, bc_method))
    return transforms


def _quick_shift(region: QuickRegion, quick):
    """The region's run of its Quick steps with Brightness / Contrast held at
    `quick`'s values and the three Hue / Saturation knobs left as the
    closure's arguments, floats allowed. Each operation's Method is its
    schema default, as `quick_steps` leaves it, never a remembered one."""
    hs_method = _hs_method()
    bc_method = brightness_contrast.BrightnessContrastOperation().find_option("method").default
    brightness, contrast = quick.brightness, quick.contrast
    run = _run_model(region)

    def shift(rgb, hue=0.0, saturation=0.0, lightness=0.0, midtones=0.0):
        return run(rgb, _quick_transforms(
            hue, saturation, lightness, brightness, contrast, hs_method, bc_method))

    return shift


def _quick_start(quick) -> dict:
    return {knob: float(getattr(quick, knob)) for knob in QUICK_KNOBS}


def quick_aim(region: QuickRegion, quick, target):
    """`(changed Quick values, Solution)` by knob name (`hue`, `saturation`,
    `lightness`), searched from `quick`'s own values with its Brightness and
    Contrast held. A region that reaches any colour only partly turns those
    colours only partly, so its hue is searched as a hue range's is."""
    start = _quick_start(quick)
    partial = bool(np.any(region.reach < 1.0))
    solution = target_solve.solve(
        region.samples, target, _quick_shift(region, quick), start=start, integer=True,
        hue_search="bracket" if partial else "seed", passes=REGION_PASSES,
    )
    return _changed(solution.amounts, start, MASTER), solution


def quick_now(region: QuickRegion, quick, kind: str) -> target_solve.Stats:
    """The region's figures as its run under `quick` leaves them."""
    if region.is_empty:
        return target_solve.statistics(region.samples, kind)
    shifted = _quick_shift(region, quick)(region.samples.rgb, **_quick_start(quick))
    return target_solve.statistics(target_solve.Samples(shifted, region.samples.weights), kind)


@dataclass(frozen=True)
class GoalAim:
    """A goal solved on one region: the Quick values to set, the goal's own
    step to put first among the region's steps (None when it needs none),
    the region's figures before (under the pre-goal Quick values) and after,
    and the route's and the solver's notes."""

    quick: Quick
    step: MacroStep | None
    before: target_solve.Stats
    after: target_solve.Stats
    notes: tuple[str, ...] = ()


def _goal_step(operation: str, values, hs_method):
    """The goal step's RGB transform, as its operation runs it, or None for
    a step that would change nothing (its `apply` records no edit then).
    Searched knobs arrive as floats; the operations' `int()` reads would make
    each a step function the search cannot follow."""
    if operation == "colorize":
        hue, saturation = values["hue"], max(0.0, min(100.0, float(values["saturation"])))
        return lambda rgb: colorize.adjust(rgb, hue, saturation)
    if operation == "hue_saturation":
        midtones = float(values.get("midtones", 0))
        if not midtones:
            return None
        return lambda rgb: hue_saturation_op.adjust(rgb, 0, 0, 0, midtones=midtones,
                                                    method=hs_method)
    if operation == "tint":
        if not values["amount"]:
            return None
        return lambda rgb: tint.adjust(rgb, values["colour"], values["amount"])
    raise ValueError(f"a goal has no step for {operation!r}")


def _step_value(operation: str, value: float) -> int:
    low = 0 if operation == "colorize" else -100
    return int(max(low, min(100, round(value))))


def goal_aim(region: QuickRegion, base: Quick, goal, kind: str = target_solve.MEAN) -> GoalAim:
    """`goal` (`core/recolour_goals.py`) solved on `region` from its
    pre-goal Quick values `base`, its route taken from the figures `base`
    leaves: the knobs the route names are searched through Quick then the
    goal's step, blended as `quick_aim` blends them. The region's own steps
    are not modelled; the goal's step goes first among them, so it runs
    straight after Quick."""
    before = quick_now(region, base, kind)
    if region.is_empty:
        # A step solved on nothing would still run on the next image the recipe meets.
        return GoalAim(base, None, before, before, (EMPTY_REGION,))
    route = recolour_goals.route(goal, before, base)
    hs_method = _hs_method()
    bc_method = brightness_contrast.BrightnessContrastOperation().find_option("method").default
    quick = replace(base, **route.quick)
    operation, step_values = (route.step[0], dict(route.step[1])) if route.step else (None, None)
    step_knob = route.step_knob
    run = _run_model(region)

    def shift(rgb, hue=0.0, saturation=0.0, lightness=0.0, midtones=0.0):
        knobs = {"hue": hue, "saturation": saturation, "lightness": lightness,
                 "midtones": midtones}
        held = {knob: float(getattr(quick, knob)) for knob in QUICK_KNOBS}
        held.update({knob: knobs[knob] for knob in route.quick_knobs})
        transforms = _quick_transforms(held["hue"], held["saturation"], held["lightness"],
                                       quick.brightness, quick.contrast, hs_method, bc_method)
        if operation is not None:
            values = dict(step_values)
            if step_knob is not None:
                values[step_knob] = knobs[step_knob]
            step = _goal_step(operation, values, hs_method)
            if step is not None:
                transforms.append(step)
        return run(rgb, transforms)

    start = {**_quick_start(quick), "midtones": 0.0}
    if step_knob is not None:
        start[step_knob] = float(step_values[step_knob])

    def figures(amounts):
        if region.is_empty:
            return target_solve.statistics(region.samples, kind)
        shifted = shift(region.samples.rgb, **amounts)
        return target_solve.statistics(target_solve.Samples(shifted, region.samples.weights), kind)

    notes = tuple(route.notes)
    amounts = start
    target = replace(route.target, kind=kind)
    if not target.is_empty and not region.is_empty:
        solution = target_solve.solve(
            region.samples, target, shift, start=start, integer=True,
            lightness_knob=route.lightness_knob,
            hue_search="bracket" if bool(np.any(region.reach < 1.0)) else "seed",
            passes=REGION_PASSES,
        )
        amounts = solution.amounts
        notes += solution.notes
    quick = replace(quick, **{knob: amounts[knob] for knob in route.quick_knobs})
    step = None
    if operation is not None:
        if step_knob is not None:
            step_values[step_knob] = _step_value(operation, amounts[step_knob])
        if _goal_step(operation, step_values, hs_method) is not None:
            step = MacroStep(operation, step_values)
    landed = {**_quick_start(quick), "midtones": 0.0}
    if step_knob is not None:
        landed[step_knob] = float(step_values[step_knob])
    return GoalAim(quick, step, before, figures(landed), notes)


__all__ = [
    "EMPTY_RANGE",
    "EMPTY_REGION",
    "MASTER",
    "QUICK_KNOBS",
    "REGION_PASSES",
    "UNUSED_NOTE",
    "GoalAim",
    "QuickRegion",
    "entries_aim",
    "entries_now",
    "entries_region",
    "goal_aim",
    "hue_saturation_aim",
    "hue_saturation_now",
    "hue_saturation_region",
    "quick_aim",
    "quick_now",
    "quick_region",
]
