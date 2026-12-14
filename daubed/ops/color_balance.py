"""Color Balance: push one tonal range towards red, green or blue (or away,
towards cyan, magenta or yellow), or shift every tone at once.

Palette space on an indexed document, pixel space on a truecolour one: see
`palette_space.apply_rgb_transform`, which this only supplies the RGB
transform for. Alpha is untouched either way.

**Two methods.** Tonal ranges, the default, is ported from GIMP
(`core.color_balance.color_balance_rgb`). Simple matches BoltBait's Color
Balance script for Paint.NET (`core.color_balance_simple`), a flat per-channel
offset that ignores Range and Preserve luminosity. Those two stay live under
Simple, as every builtin field another option's value leaves unused does, so a
user can set them up before switching back.

**One range per run.** The core takes all nine values (three axes by three
ranges) at once; this operation exposes a Range choice and three sliders,
fills the chosen range's slot and leaves the other two at 0. Balancing the
shadows and the highlights differently is two runs.

**All three sliders at 0 records nothing, whatever the method or Preserve
Luminosity is set to.** Preserve Luminosity alone is an HSL round trip,
which is not an edit the user asked for, so it must never count as one even
if that round trip were ever to move a value by a step. Under Simple, equal
even sliders cancel to no offset at all and record nothing the same way.
"""

from __future__ import annotations

from functools import partial

from daubed.core.color_balance import color_balance_rgb
from daubed.core.color_balance_simple import channel_offsets, color_balance_simple_rgb
from daubed.core.options import BoolOption, ChoiceOption, IntOption
from daubed.ops.base import (
    CATEGORY_COLOUR,
    MENU_ADJUSTMENTS,
    WRITES_PALETTE_ON_INDEXED,
    Availability,
    Operation,
)
from daubed.ops.palette_space import (
    apply_rgb_transform,
    refuse_indexed_selection,
    unchanged,
)

DESCRIPTION = "Color Balance"

METHOD_TONAL = "tonal"
METHOD_SIMPLE = "simple"
#: `(value, label)` per method, in the order the Method combo lists them.
METHOD_CHOICES = (
    (METHOD_TONAL, "Tonal ranges"),
    (METHOD_SIMPLE, "Simple"),
)
DEFAULT_METHOD = METHOD_TONAL

#: `(value, label)` per range, in the order the Range combo lists them.
RANGE_CHOICES = (
    ("shadows", "Shadows"),
    ("midtones", "Midtones"),
    ("highlights", "Highlights"),
)
#: Each range's weights over the core's `(shadows, midtones, highlights)`
#: triples, so a range covering several masks is one more row here.
RANGE_MASKS = {
    "shadows": (1.0, 0.0, 0.0),
    "midtones": (0.0, 1.0, 0.0),
    "highlights": (0.0, 0.0, 1.0),
}

DEFAULT_RANGE = "midtones"
DEFAULT_PRESERVE_LUMINOSITY = True

#: Every slider shares this range, divided by 100 on the way to the Tonal
#: ranges core; Simple takes it as levels.
SLIDER_RANGE = (-100, 100)

#: `(option name, label, tip, gradient)` per slider, in the core's axis order.
_SLIDERS = (
    (
        "cyan_red",
        "Cyan / Red",
        "Negative moves towards cyan, positive towards red.",
        "color-balance-cyan-red",
    ),
    (
        "magenta_green",
        "Magenta / Green",
        "Negative moves towards magenta, positive towards green.",
        "color-balance-magenta-green",
    ),
    (
        "yellow_blue",
        "Yellow / Blue",
        "Negative moves towards yellow, positive towards blue.",
        "color-balance-yellow-blue",
    ),
)
_SLIDER_NAMES = tuple(name for name, *_rest in _SLIDERS)

#: Appended to the tips of the options Simple does not read.
TONAL_ONLY_TIP = " Tonal ranges only: Simple ignores it."


def transform(values):
    """The RGB transform these option values describe, or `unchanged` with
    every slider at 0.

    Module level so the operation and its slider gradient bars share one
    path for the method, the range mask, the /100 and the Preserve
    luminosity flag.
    """
    amounts = [int(values.get(name, 0)) for name in _SLIDER_NAMES]
    if not any(amounts):
        return unchanged
    if str(values.get("method", DEFAULT_METHOD)) == METHOD_SIMPLE:
        # Equal even sliders cancel out exactly, so they are no edit either.
        if channel_offsets(*amounts) == (0, 0, 0):
            return unchanged
        return partial(color_balance_simple_rgb, **dict(zip(_SLIDER_NAMES, amounts)))
    mask = RANGE_MASKS[str(values.get("range", DEFAULT_RANGE))]
    axes = {
        name: tuple(weight * amount / 100.0 for weight in mask)
        for (name, *_rest), amount in zip(_SLIDERS, amounts)
    }
    preserve = bool(values.get("preserve_luminosity", DEFAULT_PRESERVE_LUMINOSITY))
    return partial(color_balance_rgb, preserve_luminosity=preserve, **axes)


class ColorBalanceOperation(Operation):
    name = "color_balance"
    writes = WRITES_PALETTE_ON_INDEXED
    title = "Color Balance..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_COLOUR
    icon = "adjust-color-balance"
    presets = True
    status_tip = (
        "Shift the shadows, midtones or highlights, or every tone at once, "
        "towards red, green or blue. "
        "Recolours the palette on an indexed image."
    )

    def options_schema(self):
        minimum, maximum = SLIDER_RANGE
        return (
            ChoiceOption(
                name="method",
                label="Method",
                choices=METHOD_CHOICES,
                default=DEFAULT_METHOD,
                tip=(
                    "Tonal ranges moves one range of tones, as GIMP does. Simple "
                    "shifts every tone by the same amount, as BoltBait's Color "
                    "Balance script for Paint.NET does."
                ),
            ),
            ChoiceOption(
                name="range",
                label="Range",
                choices=RANGE_CHOICES,
                default=DEFAULT_RANGE,
                tip="Which tones the sliders move. One range per run." + TONAL_ONLY_TIP,
            ),
            *(
                IntOption(
                    name=name,
                    label=label,
                    minimum=minimum,
                    maximum=maximum,
                    default=0,
                    tip=tip,
                    slider=True,
                    gradient=gradient,
                )
                for name, label, tip, gradient in _SLIDERS
            ),
            BoolOption(
                name="preserve_luminosity",
                label="Preserve luminosity",
                default=DEFAULT_PRESERVE_LUMINOSITY,
                tip=(
                    "Keep each colour's lightness, so only its tint changes."
                    + TONAL_ONLY_TIP
                ),
            ),
        )

    def availability(self, document) -> Availability:
        return refuse_indexed_selection(document)

    def preview_transform(self, values, document):
        """The same transform `apply` runs, or `unchanged` with every slider
        at 0, where `apply` declines to record anything."""
        return transform(values)

    def apply(self, document, values) -> bool:
        rgb_transform = self.preview_transform(values, document)
        if rgb_transform is unchanged:
            # Recording a no-op would put an undo step in front of the user
            # that appears to do nothing when they take it.
            return False
        return apply_rgb_transform(document, rgb_transform, description=DESCRIPTION)


__all__ = ["ColorBalanceOperation", "transform"]
