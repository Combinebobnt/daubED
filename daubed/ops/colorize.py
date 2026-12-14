"""Colorize: set one absolute hue and saturation across the image, keeping
each colour's own lightness.

Palette space on an indexed document, pixel space on a truecolour one: see
`palette_space.apply_rgb_transform`, which this only supplies the RGB
transform for. Alpha is untouched either way.

**Absolute, which is what separates this from Hue / Saturation.** That
operation adds a delta to whatever hue a colour already has, so it rotates
each pixel's own hue and preserves the differences between them; this one
collapses every hue onto the single hue chosen here, which is what recolours
a sprite to one tone. The maths is `core.palette_ops.colorize_rgb`.

**Saturation 0 is deliberately not a no-op**, so it declares no guard
against it: it desaturates to the HSL lightness, which is a real edit and a
different answer from Greyscale's Rec.601 luma.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from daubed.core.options import IntOption
from daubed.core.palette_ops import colorize_rgb
from daubed.ops.base import (
    CATEGORY_COLOUR,
    MENU_ADJUSTMENTS,
    WRITES_PALETTE_ON_INDEXED,
    Availability,
    Operation,
)
from daubed.ops.palette_space import apply_rgb_transform, refuse_indexed_selection

DESCRIPTION = "Colorize"

HUE_RANGE = (0, 359)
SATURATION_RANGE = (0, 100)

DEFAULT_HUE = 0
DEFAULT_SATURATION = 50


def adjust(rgb: np.ndarray, hue: int, saturation: int) -> np.ndarray:
    """The RGB transform `apply_rgb_transform` runs: a thin keyword-matched
    wrapper over the shared routine, so this operation and the Recolour
    Entries dialog's Colorize mode mean the same thing by the same knobs."""
    return colorize_rgb(rgb, hue=hue, saturation=saturation)


class ColorizeOperation(Operation):
    name = "colorize"
    writes = WRITES_PALETTE_ON_INDEXED
    title = "Colorize..."
    help_page = "03-indexed-images-and-palettes"
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_COLOUR
    icon = "adjust-colorize"
    presets = True
    status_tip = (
        "Set one hue and saturation across the whole image, keeping each "
        "colour's lightness. Recolours the palette on an indexed image."
    )

    def options_schema(self) -> tuple[IntOption, ...]:
        hue_min, hue_max = HUE_RANGE
        sat_min, sat_max = SATURATION_RANGE
        return (
            IntOption(
                name="hue",
                label="Hue",
                minimum=hue_min,
                maximum=hue_max,
                default=DEFAULT_HUE,
                suffix=" deg",
                tip="The single hue every colour is set to.",
                slider=True,
                gradient="hue-absolute",
            ),
            IntOption(
                name="saturation",
                label="Saturation",
                minimum=sat_min,
                maximum=sat_max,
                default=DEFAULT_SATURATION,
                suffix=" %",
                tip="How strongly that hue is applied. 0 leaves a grey image.",
                slider=True,
                gradient="saturation-absolute",
            ),
        )

    def availability(self, document) -> Availability:
        return refuse_indexed_selection(document)

    def preview_transform(self, values, document):
        """The same transform `apply` runs, built here for both."""
        hue = int(values.get("hue", DEFAULT_HUE))
        saturation = int(values.get("saturation", DEFAULT_SATURATION))
        return partial(adjust, hue=hue, saturation=saturation)

    def apply(self, document, values) -> bool:
        transform = self.preview_transform(values, document)
        return apply_rgb_transform(document, transform, description=DESCRIPTION)


__all__ = ["ColorizeOperation", "adjust"]
