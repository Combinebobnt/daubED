"""Hue / Saturation: rotate hue, shift saturation and lightness, and shape
midtones across the whole image (Master) or six hue ranges, Reds to Magentas.

Palette space on an indexed document (256 colour evaluations at most, one
per palette entry), pixel space on a truecolour one: see
`palette_space.apply_rgb_transform`, which this only supplies the RGB
transform for. Alpha is untouched either way, since `apply_rgb_transform`
never hands the transform an alpha column to begin with.

**This is the one Adjustment in the program that refuses under a selection
on an indexed document.** Every other current adjustment does too, but for a
different reason each time this note matters: Hue/Saturation genuinely
rewrites the palette, which a selection cannot narrow, so
`refuse_indexed_selection` is correct here.

The maths is `core.palette_ops.hsl_shift_ranges_rgb`, whose Master path is
`hsl_shift_rgb`, shared with `shifted_entries` (Recolour Entries' "Shift by"
mode) rather than duplicated, so under the default Perceptual method the two
surfaces mean the same thing by the same hue/saturation/lightness knobs.

**Method, then one hundred flat options**: the Method choice (Perceptual
or HSL, read the same way by Master and every range), the four Master knobs,
then `{range}_{knob}` for each range's four
deltas and four bounds, then `{range}_{band}_{knob}` for its saturation and
lightness bands (low, high and a falloff below and above each). Flat
rather than one compound option because macro replay drops an unknown key
silently: a compound-only schema would turn every saved `{"hue": 37}` into
a no-op, where flat Master names keep it replaying (byte for byte for hue;
saturation and lightness replay at the strength the current methods give
them). A macro or preset with no `method` reads as Perceptual, and with no
Midtones as 0. The rest follows `ops/levels.py`: `set_option` is the only
clamping seam, `apply` stays drivable with a literal dict, and operation
options are never persisted.

Bounds are two core angles (0..359) and two falloff widths (0..180), so no
combination of individually clamped values can put the markers out of
order. A range whose deltas are all 0 is no edit, whatever its bounds or
bands say. A band's names carry a suffix the delta names never have
(`reds_saturation_low` beside `reds_saturation`), so the two cannot collide.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from daubed.core.options import ChoiceOption, IntOption
from daubed.core.palette_ops import (
    ANY_BAND,
    DEFAULT_METHOD,
    DEFAULT_RANGE_BOUNDS,
    METHOD_HSL,
    METHOD_PERCEPTUAL,
    RANGE_NAMES,
    BandBounds,
    HueRangeBounds,
    HueRangeEdit,
    hsl_shift_ranges_rgb,
)
from daubed.ops.base import (
    CATEGORY_COLOUR,
    MENU_ADJUSTMENTS,
    PRESET_HELP,
    WRITES_PALETTE_ON_INDEXED,
    Availability,
    HelpEntry,
    Operation,
)
from daubed.ops.palette_space import (
    apply_rgb_transform,
    refuse_indexed_selection,
    unchanged,
)

DESCRIPTION = "Hue / Saturation"

HUE_RANGE = (-180, 180)
SATURATION_RANGE = (-100, 100)
LIGHTNESS_RANGE = (-100, 100)
MIDTONES_RANGE = (-100, 100)
ANGLE_RANGE = (0, 359)
FALLOFF_RANGE = (0, 180)

#: The delta knobs, Master's names as they are and each range's as a suffix.
DELTA_KNOBS = ("hue", "saturation", "lightness", "midtones")

#: The bounds knobs, in `HueRangeBounds` field order.
BOUNDS_KNOBS = ("core_start", "core_end", "falloff_left", "falloff_right")

#: The bands each range carries, as option names spell them.
BAND_NAMES = ("saturation", "lightness")

#: A band's knobs, in `BandBounds` field order.
BAND_KNOBS = ("low", "high", "falloff_low", "falloff_high")

BAND_RANGE = (0, 100)

#: How each range is named in a label.
RANGE_LABELS = {name: name.capitalize() for name in RANGE_NAMES}

#: `(value, label)` per method, in the order the Method combo lists them.
METHOD_CHOICES = (
    (METHOD_PERCEPTUAL, "Perceptual"),
    (METHOD_HSL, "HSL"),
)

METHOD_TIP = (
    "How Saturation and Lightness are measured. Perceptual scales colour "
    "around each pixel's perceived brightness, so -100 gives the grey of the "
    "same brightness, and Lightness blends all the way to white or black "
    "(matches Paint.NET). HSL scales HSL saturation, and Lightness goes half "
    "way to white or black at 100 (matches GIMP). Hue turns the same way "
    "under both."
)


def method_of(values) -> str:
    """The method `values` names, a missing or unknown one reading as the
    default, so a literal dict passed to `apply` cannot raise mid-transform."""
    method = str(values.get("method", DEFAULT_METHOD))
    return method if method in dict(METHOD_CHOICES) else DEFAULT_METHOD


_DELTA_SPECS = {
    "hue": ("Hue", HUE_RANGE, " deg", "hue-delta"),
    "saturation": ("Saturation", SATURATION_RANGE, " %", "saturation-delta"),
    "lightness": ("Lightness", LIGHTNESS_RANGE, " %", "lightness-delta"),
    "midtones": ("Midtones", MIDTONES_RANGE, "", "midtones-delta"),
}

_BOUNDS_SPECS = {
    "core_start": ("core start", ANGLE_RANGE),
    "core_end": ("core end", ANGLE_RANGE),
    "falloff_left": ("falloff left", FALLOFF_RANGE),
    "falloff_right": ("falloff right", FALLOFF_RANGE),
}


def option_name(range_name: str, knob: str) -> str:
    """The flat option name for one knob on one range."""
    return f"{range_name}_{knob}"


def band_option_name(range_name: str, band: str, knob: str) -> str:
    """The flat option name for one knob of one band on one range."""
    return f"{range_name}_{band}_{knob}"


_BAND_KNOB_WORDS = {
    "low": "low",
    "high": "high",
    "falloff_low": "falloff below",
    "falloff_high": "falloff above",
}


def _band_option(range_name: str, band: str, knob: str) -> IntOption:
    return IntOption(
        name=band_option_name(range_name, band, knob),
        label=f"{RANGE_LABELS[range_name]} {band} band {_BAND_KNOB_WORDS[knob]}",
        minimum=BAND_RANGE[0],
        maximum=BAND_RANGE[1],
        default=int(getattr(ANY_BAND, knob)),
        suffix=" %",
    )


def _delta_option(name: str, knob: str, label: str) -> IntOption:
    _, (minimum, maximum), suffix, gradient = _DELTA_SPECS[knob]
    return IntOption(
        name=name,
        label=label,
        minimum=minimum,
        maximum=maximum,
        default=0,
        suffix=suffix,
        slider=True,
        gradient=gradient,
    )


def _bounds_option(range_name: str, knob: str) -> IntOption:
    words, (minimum, maximum) = _BOUNDS_SPECS[knob]
    return IntOption(
        name=option_name(range_name, knob),
        label=f"{RANGE_LABELS[range_name]} {words}",
        minimum=minimum,
        maximum=maximum,
        default=int(getattr(DEFAULT_RANGE_BOUNDS[range_name], knob)),
        suffix=" deg",
    )


def _range_edits(values) -> tuple[HueRangeEdit, ...]:
    """The six ranges' edits from `values`, a missing key reading as its
    default, so `apply(document, {})` sees Photoshop's bounds, no deltas and
    no band limits."""
    edits = []
    for range_name in RANGE_NAMES:
        default = DEFAULT_RANGE_BOUNDS[range_name]
        bounds = HueRangeBounds(
            *(
                int(values.get(option_name(range_name, knob), getattr(default, knob)))
                for knob in BOUNDS_KNOBS
            )
        )
        deltas = {knob: int(values.get(option_name(range_name, knob), 0)) for knob in DELTA_KNOBS}
        bands = {
            f"{band}_band": BandBounds(
                *(
                    int(
                        values.get(
                            band_option_name(range_name, band, knob), getattr(ANY_BAND, knob)
                        )
                    )
                    for knob in BAND_KNOBS
                )
            )
            for band in BAND_NAMES
        }
        edits.append(HueRangeEdit(bounds, **deltas, **bands))
    return tuple(edits)


def adjust(
    rgb: np.ndarray,
    hue: int,
    saturation: int,
    lightness: int,
    *,
    midtones: int = 0,
    ranges: tuple[HueRangeEdit, ...] = (),
    method: str = DEFAULT_METHOD,
) -> np.ndarray:
    """The RGB transform `apply_rgb_transform` runs: a thin keyword-matched
    wrapper over the shared HSL routine, so under the default Perceptual
    method this operation's Master knobs mean the same thing
    `shifted_entries`' own hue/saturation/lightness keywords do."""
    return hsl_shift_ranges_rgb(
        rgb,
        hue=hue,
        saturation=saturation,
        lightness=lightness,
        midtones=midtones,
        ranges=ranges,
        method=method,
    )


class HueSaturationOperation(Operation):
    name = "hue_saturation"
    writes = WRITES_PALETTE_ON_INDEXED
    title = "Hue / Saturation..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_COLOUR
    icon = "adjust-hue-saturation"
    dialog = "hue_saturation"
    presets = True
    status_tip = (
        "Rotate hue and adjust saturation, lightness and midtones across the whole "
        "image or within chosen hue ranges. Recolours the palette on an indexed image."
    )

    #: A preset saved before Method existed reads as Perceptual, not as
    #: whatever the combo happens to show when it is applied, and one saved
    #: before bands or Midtones existed has no band limits and zero Midtones.
    legacy_preset_defaults = {
        "method": METHOD_PERCEPTUAL,
        "midtones": 0,
        **{option_name(range_name, "midtones"): 0 for range_name in RANGE_NAMES},
        **{
            band_option_name(range_name, band, knob): int(getattr(ANY_BAND, knob))
            for range_name in RANGE_NAMES
            for band in BAND_NAMES
            for knob in BAND_KNOBS
        },
    }

    def options_schema(self) -> tuple[ChoiceOption | IntOption, ...]:
        method = ChoiceOption(
            name="method",
            label="Method",
            choices=METHOD_CHOICES,
            default=DEFAULT_METHOD,
            tip=METHOD_TIP,
        )
        master = tuple(_delta_option(knob, knob, _DELTA_SPECS[knob][0]) for knob in DELTA_KNOBS)
        ranges = tuple(
            option
            for range_name in RANGE_NAMES
            for option in (
                *(
                    _delta_option(
                        option_name(range_name, knob),
                        knob,
                        f"{RANGE_LABELS[range_name]} {_DELTA_SPECS[knob][0].lower()}",
                    )
                    for knob in DELTA_KNOBS
                ),
                *(_bounds_option(range_name, knob) for knob in BOUNDS_KNOBS),
                *(
                    _band_option(range_name, band, knob)
                    for band in BAND_NAMES
                    for knob in BAND_KNOBS
                ),
            )
        )
        return (method, *master, *ranges)

    def help_entries(self) -> tuple[HelpEntry, ...]:
        """The dialog's own controls: Method, then one set of four sliders
        re-pointed by Range, so the one hundred range and Master options would
        be the wrong unit here."""
        schema = {option.name: option for option in self.options_schema()}
        return (
            HelpEntry(
                "Preset",
                PRESET_HELP + " A preset here holds Method, All and every one of the six ranges.",
            ),
            HelpEntry(
                "Method",
                "How Saturation and Lightness are measured, for All and every "
                "range at once. Perceptual scales colour around each pixel's "
                "perceived brightness and blends Lightness all the way to white "
                "or black (matches Paint.NET). HSL scales HSL saturation and "
                "takes Lightness half way to white or black (matches GIMP).",
                option=schema["method"],
            ),
            HelpEntry(
                "Range",
                "What the four sliders change. All is the whole image; each of "
                "the six hue ranges changes only colours of that hue, and keeps "
                "its own values. A range with a slider off zero is marked * here, "
                "and all of them apply together.",
            ),
            HelpEntry(
                "Hue",
                "Rotates each colour round the colour wheel, keeping the "
                "differences between colours.",
                option=schema["hue"],
            ),
            HelpEntry(
                "Saturation",
                "Above 0 makes colours more vivid, below 0 greyer, and -100 is "
                "greyscale. Greys stay grey, on All too, under either method. "
                "Perceptual's +100 is four times the colour; HSL's doubles HSL "
                "saturation.",
                option=schema["saturation"],
            ),
            HelpEntry(
                "Lightness",
                "Above 0 moves colours towards white, below 0 towards black. "
                "Perceptual: +100 is white and -100 black, each step blending "
                "a further 1% of the way. HSL: +100 goes half way to white and "
                "-100 half way to black.",
                option=schema["lightness"],
            ),
            HelpEntry(
                "Midtones",
                "Above 0 lightens the middle tones, and below 0 darkens them. "
                "Black and white stay put, so you can lift reds to pink without "
                "washing out the shading. Under either method, +50 is a gamma of "
                "0.5 on HSL lightness, +100 is 0.25, -50 is 2 and -100 is 4. "
                "Midtones runs before the Lightness blend.",
                option=schema["midtones"],
            ),
            HelpEntry(
                "Hue bar",
                "Shown for a hue range, centred on it. The solid core is changed "
                "in full: its start is the [ bracket and its end the ] bracket. "
                "Drag either to widen or narrow the core, or its middle to move "
                "the whole range; drag one past the other and they swap, so a "
                "range can be set round red from either side. Either side, the "
                "change fades out over a falloff: drag a falloff's marker on "
                "the strip below the bar to soften or harden that edge. Hover "
                "over any part for its value.",
            ),
            HelpEntry(
                "Result strip",
                "Shown for a hue range: the spectrum after every setting, All and "
                "all six ranges, so you can see where the change lands. With a "
                "band set, both strips show the hues at a saturation and "
                "lightness inside the bands.",
            ),
            HelpEntry(
                "Saturation band",
                "Shown for a hue range: limits it to colours this vivid, where "
                "grey is 0 and the purest colour 100. Set it the way the hue "
                "core is set, with a falloff either side. Full width (0 to 100) "
                "is no limit.",
            ),
            HelpEntry(
                "Lightness band",
                "Shown for a hue range: limits it to colours this light, black "
                "0 and white 100, so a range can change only the dark reds, say. "
                "Full width is no limit.",
            ),
            HelpEntry(
                "Range in words",
                "Shown for a hue range: its hue core and falloffs and both bands "
                "as numbers, updated as you drag.",
            ),
            HelpEntry(
                "Aim",
                "Aim at a target: drag or type the Hue, Saturation or Lightness "
                "the region's average (or median) should have, which ticks it, "
                "or fill them with Use Current or Pick from Image, then press Aim "
                "to set the showing sliders that get it there, as one edit. The "
                "targets start at what the region measures. On All the "
                "region is the whole edit's: the selection, or on an indexed "
                "image the palette weighted by use; on a range it is the colours "
                "that range reaches. "
                "The sliders are what is kept, so a preset or macro replays the "
                "amounts: Shift to Target aims each image afresh. Over several "
                "selected layers it measures the active one.",
            ),
        )

    def availability(self, document) -> Availability:
        return refuse_indexed_selection(document)

    def preview_transform(self, values, document):
        """The same transform `apply` runs, or `unchanged` when Master and every
        range have zero deltas, where `apply` records nothing. Bounds and bands
        alone never make an edit: they only say where a delta would land, and nor
        does Method, since every knob at 0 is the identity under both."""
        hue = int(values.get("hue", 0))
        saturation = int(values.get("saturation", 0))
        lightness = int(values.get("lightness", 0))
        midtones = int(values.get("midtones", 0))
        edits = tuple(edit for edit in _range_edits(values) if not edit.is_identity)
        if hue == saturation == lightness == midtones == 0 and not edits:
            return unchanged
        return partial(
            adjust,
            hue=hue,
            saturation=saturation,
            lightness=lightness,
            midtones=midtones,
            ranges=edits,
            method=method_of(values),
        )

    def apply(self, document, values) -> bool:
        transform = self.preview_transform(values, document)
        if transform is unchanged:
            # Recording a no-op would put an undo step in front of the user
            # that appears to do nothing when they take it.
            return False
        return apply_rgb_transform(document, transform, description=DESCRIPTION)


__all__ = [
    "BAND_KNOBS",
    "BAND_NAMES",
    "HueSaturationOperation",
    "METHOD_CHOICES",
    "adjust",
    "band_option_name",
    "method_of",
    "option_name",
]
