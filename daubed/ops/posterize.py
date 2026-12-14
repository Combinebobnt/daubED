"""Posterize: reduce each channel, or the brightness, to a few flat levels.

The arithmetic is in `core/posterize.py`; this module is the operation shell.

**Two modes.** Per channel (the default, and what Paint.NET, GIMP and Krita
do) bands red, green and blue separately, each to its own count, which moves
the channels independently and so shifts hue. Luminance bands the Rec.601
luma alone and rescales each colour onto its band, which holds hue; pure red
has luma 76, so at 2 levels it goes black there where Per channel keeps it
red. A saturated colour too bright for its band clamps, so its luma can
fall short of its band and its hue shift. Curves' Luminosity mode pulls
such a colour toward grey instead, but here that would turn the whole top
band (luma 255) white.

**Red, green and blue are linked by default**, Paint.NET's shape: while
Linked is ticked an edit to any one moves all three, and ticking it brings
green and blue to red. That rule is `follow_edit`'s, so the dialog only shows
it. The options each mode does not read stay editable and keep their values,
so switching mode and back loses nothing.

**Why a builtin rather than a `.json` LUT addon.** A `"lut"` addon can hold
one fixed per-channel step table exactly, but has no parameters, so every
level count would be its own file, and it cannot express Luminance mode at
all, since that reads every channel to write each one.

Palette space on an indexed document and pixel space on a truecolour one,
honouring the selection, through `palette_space.apply_rgb_transform`. Alpha
is never touched, and on an indexed document no index moves.
"""

from __future__ import annotations

from functools import partial
from typing import Any

from daubed.core.options import BoolOption, ChoiceOption, IntOption
from daubed.core.posterize import LEVELS_RANGE, luminance_posterize, posterize_luts
from daubed.ops.base import (
    CATEGORY_TONE,
    MENU_ADJUSTMENTS,
    WRITES_PALETTE_ON_INDEXED,
    Availability,
    Operation,
)
from daubed.ops.palette_space import (
    apply_rgb_transform,
    lut_transform,
    refuse_indexed_selection,
)

DESCRIPTION = "Posterize"

MODE_PER_CHANNEL = "per_channel"
MODE_LUMINANCE = "luminance"
MODE_CHOICES = ((MODE_PER_CHANNEL, "Per channel"), (MODE_LUMINANCE, "Luminance"))

DEFAULT_CHANNEL_LEVELS = 16
DEFAULT_LUMINANCE_LEVELS = 4

#: The counts Per channel reads; Luminance reads its own count instead.
CHANNEL_OPTIONS = ("red", "green", "blue")


def _count(values: dict[str, Any], name: str, default: int) -> int:
    """A level count from `values`, clamped: a macro step bypasses the
    dialog's spin box, and fewer than 2 levels is no banding at all."""
    minimum, maximum = LEVELS_RANGE
    return max(minimum, min(maximum, int(values.get(name, default))))


def _levels(name: str, label: str, default: int, tip: str) -> IntOption:
    minimum, maximum = LEVELS_RANGE
    return IntOption(
        name=name,
        label=label,
        minimum=minimum,
        maximum=maximum,
        default=default,
        tip=tip,
        slider=True,
    )


class PosterizeOperation(Operation):
    name = "posterize"
    writes = WRITES_PALETTE_ON_INDEXED
    title = "Posterize..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_TONE
    icon = "adjust-posterize"
    presets = True
    status_tip = (
        "Reduce each channel, or the brightness alone, to a few flat levels. "
        "Alpha and the palette length are untouched."
    )

    def options_schema(self) -> tuple:
        return (
            ChoiceOption(
                name="mode",
                label="Mode",
                choices=MODE_CHOICES,
                default=MODE_PER_CHANNEL,
                tip=(
                    "Per channel bands red, green and blue separately. Luminance "
                    "bands brightness alone and keeps each colour's hue."
                ),
            ),
            _levels("red", "Red", DEFAULT_CHANNEL_LEVELS, "How many levels red keeps."),
            _levels("green", "Green", DEFAULT_CHANNEL_LEVELS, "How many levels green keeps."),
            _levels("blue", "Blue", DEFAULT_CHANNEL_LEVELS, "How many levels blue keeps."),
            BoolOption(
                name="linked",
                label="Linked",
                default=True,
                tip="Move red, green and blue together.",
            ),
            _levels(
                "luminance_levels",
                "Luminance levels",
                DEFAULT_LUMINANCE_LEVELS,
                "How many levels of brightness Luminance mode keeps.",
            ),
        )

    def follow_edit(self, values: dict[str, Any], name: str) -> dict[str, Any]:
        """While Linked, an edit to one channel's count moves all three, and
        ticking Linked brings green and blue to red."""
        if not values.get("linked", True):
            return values
        if name in CHANNEL_OPTIONS:
            count = values[name]
            return {**values, **{channel: count for channel in CHANNEL_OPTIONS}}
        if name == "linked":
            red = values.get("red", DEFAULT_CHANNEL_LEVELS)
            return {**values, "green": red, "blue": red}
        return values

    def availability(self, document) -> Availability:
        return refuse_indexed_selection(document)

    def preview_transform(self, values: dict[str, Any], document):
        """The same transform `apply` runs, built through the same call."""
        if values.get("mode", MODE_PER_CHANNEL) == MODE_LUMINANCE:
            count = _count(values, "luminance_levels", DEFAULT_LUMINANCE_LEVELS)
            return partial(luminance_posterize, n=count)
        counts = (_count(values, channel, DEFAULT_CHANNEL_LEVELS) for channel in CHANNEL_OPTIONS)
        return lut_transform(posterize_luts(*counts))

    def apply(self, document, values) -> bool:
        transform = self.preview_transform(values, document)
        return apply_rgb_transform(document, transform, description=DESCRIPTION)


__all__ = ["PosterizeOperation"]
