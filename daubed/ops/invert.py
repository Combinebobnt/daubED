"""Invert Colours: negate every colour's RGB. No parameters.

Palette space on an indexed document, pixel space on a truecolour one,
honouring the selection either way: see `palette_space.apply_rgb_transform`,
which this only supplies the RGB transform for.
"""

from __future__ import annotations

import numpy as np

from daubed.ops.base import (
    CATEGORY_COLOUR,
    MENU_ADJUSTMENTS,
    WRITES_PALETTE_ON_INDEXED,
    Availability,
    Operation,
)
from daubed.ops.palette_space import apply_rgb_transform, refuse_indexed_selection

DESCRIPTION = "Invert Colours"


def invert(rgb: np.ndarray) -> np.ndarray:
    """255 minus every channel. `int16` is wide enough for `255 - uint8` and
    avoids uint8's own wraparound on the subtraction itself."""
    return (255 - rgb.astype(np.int16)).astype(np.uint8)


class InvertOperation(Operation):
    name = "invert"
    writes = WRITES_PALETTE_ON_INDEXED
    title = "Invert Colours"
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_COLOUR
    icon = "adjust-invert"
    status_tip = (
        "Negate every colour. Indices, alpha and the palette length are "
        "untouched."
    )

    def availability(self, document) -> Availability:
        return refuse_indexed_selection(document)

    def preview_transform(self, values, document):
        return invert

    def apply(self, document, values) -> bool:
        return apply_rgb_transform(
            document, self.preview_transform(values, document), description=DESCRIPTION
        )


__all__ = ["InvertOperation", "invert"]
