"""Greyscale Mix: a chosen grey with a slider per hue range.

A second operation rather than options on Greyscale, because the window
opens a dialog for any operation that declares options, and Greyscale's
one-click path (`Ctrl+Shift+G`) must stay one click.

**The six sliders are signed offsets from the method's grey, not absolute
weights.** Rec.601's equivalent per-hue weights are 29.9, 88.6, 58.7, 70.1,
11.4 and 41.3 percent, none of them whole numbers, and a slider takes whole
numbers only. Offsets make all-zero exactly the method's plain grey by
construction (under Rec.601 luma, exactly Greyscale), and match Hue /
Saturation's per-range deltas. The maths, and why it is written as a
correction on top of the grey rather than as a weighted sum of its own, is in
`core.palette_ops.hue_weighted_luma_rgb`.

**Two methods.** Rec.601 luma weights the encoded values, as Greyscale does.
Luminance weights linear light (`core.greyscale`), so saturated colours keep
more brightness: pure green is 220 rather than 149. The offsets carry over
unchanged because the decomposition holds for any weights summing to 1; under
Luminance the widths are measured in linear light. The method is an option
here rather than a stored preference on Greyscale, so a macro, preset or chain
step records which grey it made.

No tint option: Colorize after this is the tint, since Colorize works from
HSL lightness and a grey's lightness is its own value.
"""

from __future__ import annotations

from functools import partial

from daubed.core.greyscale import hue_weighted_luminance_rgb
from daubed.core.options import ChoiceOption, IntOption
from daubed.core.palette_ops import RANGE_NAMES, hue_weighted_luma_rgb
from daubed.ops.base import (
    CATEGORY_COLOUR,
    MENU_ADJUSTMENTS,
    WRITES_PALETTE_ON_INDEXED,
    Availability,
    Operation,
)
from daubed.ops.palette_space import apply_rgb_transform, refuse_indexed_selection

DESCRIPTION = "Greyscale Mix"

METHOD_REC601_LUMA = "rec601_luma"
METHOD_LUMINANCE = "luminance"
DEFAULT_METHOD = METHOD_REC601_LUMA

#: `(value, label)` per method, in the order the Method combo lists them.
METHOD_CHOICES = (
    (METHOD_REC601_LUMA, "Rec.601 luma"),
    (METHOD_LUMINANCE, "Luminance"),
)

METHOD_TIP = (
    "How the grey is measured. Rec.601 luma weights the stored colour values "
    "and matches Greyscale. Luminance weights linear light, so saturated "
    "colours, green most, come out lighter. The sliders work the same way "
    "under both."
)

_METHOD_OPTION = ChoiceOption(
    name="method",
    label="Method",
    choices=METHOD_CHOICES,
    default=DEFAULT_METHOD,
    tip=METHOD_TIP,
)


def method_of(values) -> str:
    """The method `values` names, a missing or unknown one reading as the
    default, so a literal dict passed to `apply` cannot raise mid-transform."""
    method = str(values.get("method", DEFAULT_METHOD))
    return method if method in dict(METHOD_CHOICES) else DEFAULT_METHOD


def _offset_option(range_name: str) -> IntOption:
    colour = range_name[:-1]
    return IntOption(
        range_name, range_name.capitalize(), -200, 200, 0, suffix=" %", slider=True,
        tip=(f"Brighten (positive) or darken (negative) the {colour}s in the grey "
             "result. Greys are unaffected."),
    )


_OFFSETS = tuple(_offset_option(name) for name in RANGE_NAMES)
_OPTIONS = (_METHOD_OPTION, *_OFFSETS)


class BlackAndWhiteMixOperation(Operation):
    name = "black_and_white_mix"
    writes = WRITES_PALETTE_ON_INDEXED
    title = "Greyscale Mix..."
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_COLOUR
    icon = "adjust-black-and-white-mix"
    help_page = "03-indexed-images-and-palettes"
    presets = True
    status_tip = (
        "Convert to grey, brightening or darkening each hue range from the "
        "chosen method's grey. Recolours the palette on an indexed image."
    )

    #: A preset saved before Method existed reads as Rec.601 luma, not as
    #: whatever the combo happens to show when it is applied.
    legacy_preset_defaults = {"method": METHOD_REC601_LUMA}

    def options_schema(self):
        return _OPTIONS

    def availability(self, document) -> Availability:
        return refuse_indexed_selection(document)

    def preview_transform(self, values, document):
        offsets = tuple(
            option.clamp(values.get(option.name, option.default)) for option in _OFFSETS
        )
        if method_of(values) == METHOD_LUMINANCE:
            return partial(hue_weighted_luminance_rgb, offsets=offsets)
        return partial(hue_weighted_luma_rgb, offsets=offsets)

    def apply(self, document, values) -> bool:
        if not self.can_run(document, values).enabled:
            return False
        return apply_rgb_transform(
            document, self.preview_transform(values, document), description=DESCRIPTION
        )


__all__ = [
    "DEFAULT_METHOD",
    "METHOD_CHOICES",
    "METHOD_LUMINANCE",
    "METHOD_REC601_LUMA",
    "BlackAndWhiteMixOperation",
    "method_of",
]
