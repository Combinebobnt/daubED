"""Tint: blend every colour toward one chosen colour.

Palette space on an indexed document, pixel space on a truecolour one: see
`palette_space.apply_rgb_transform`, which this only supplies the RGB
transform for.

**A linear blend, deliberately not HSL maths.** It washes contrast out toward
the chosen colour rather than preserving the ramp the way Colorize does, and
that difference is the reason both exist rather than one covering both.

**Only the RGB components of `colour` are read.** Alpha is meaningless here
because `apply_rgb_transform` never hands a transform an alpha column, so
this declares a plain `ColourOption` and ignores its fourth component rather
than inventing an alpha-free option type.

**No `IndexOption` counterpart and no `option_state` override**, unlike
Outline. Outline *fills* with a colour, and a fill on an indexed document has
to name an index; Tint blends and rewrites palette RGB, so an arbitrary RGB
target is correct on both document kinds. Greying this option on indexed
documents would disable Tint's only useful control on exactly the images this
program is for.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from daubed.core.options import ColourOption, IntOption
from daubed.core.palette_ops import tint_rgb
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

DESCRIPTION = "Tint"

AMOUNT_RANGE = (0, 100)

DEFAULT_COLOUR = (255, 160, 64, 255)
DEFAULT_AMOUNT = 50


def adjust(rgb: np.ndarray, colour, amount: int) -> np.ndarray:
    """The RGB transform `apply_rgb_transform` runs, dropping `colour`'s
    alpha on the way into the shared routine."""
    return tint_rgb(rgb, colour=tuple(colour)[:3], amount=amount)


class TintOperation(Operation):
    name = "tint"
    writes = WRITES_PALETTE_ON_INDEXED
    title = "Tint..."
    help_page = "03-indexed-images-and-palettes"
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_COLOUR
    icon = "adjust-tint"
    presets = True
    status_tip = (
        "Blend every colour toward one chosen colour. Recolours the palette "
        "on an indexed image."
    )

    def options_schema(self) -> tuple:
        amount_min, amount_max = AMOUNT_RANGE
        return (
            ColourOption(
                name="colour",
                label="Tint colour",
                default=DEFAULT_COLOUR,
                tip="The colour every colour is blended toward. Alpha is ignored.",
            ),
            IntOption(
                name="amount",
                label="Amount",
                minimum=amount_min,
                maximum=amount_max,
                default=DEFAULT_AMOUNT,
                suffix=" %",
                tip="How far toward that colour each colour moves.",
                slider=True,
                gradient="tint-amount",
            ),
        )

    def availability(self, document) -> Availability:
        return refuse_indexed_selection(document)

    def preview_transform(self, values, document):
        """The same transform `apply` runs, or `unchanged` at amount 0,
        where `apply` declines to record anything."""
        amount = int(values.get("amount", DEFAULT_AMOUNT))
        if amount == 0:
            return unchanged
        colour = values.get("colour", DEFAULT_COLOUR)
        return partial(adjust, colour=colour, amount=amount)

    def apply(self, document, values) -> bool:
        transform = self.preview_transform(values, document)
        if transform is unchanged:
            # Recording a no-op would put an undo step in front of the user
            # that appears to do nothing when they take it.
            return False
        return apply_rgb_transform(document, transform, description=DESCRIPTION)


__all__ = ["TintOperation", "adjust"]
