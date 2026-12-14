"""Auto Contrast: stretch all three colour channels together between the 0.5
and 99.5 percentile levels of their pooled samples. No parameters.

Auto Level's sibling, built the same way: `core/histogram.py`'s
`channel_histograms` counts what the adjustment rewrites, and
`core/levels.py`'s `auto_contrast_values` turns it into Levels values. The
difference is that those values set only the RGB master, so every channel
gets the same table and the image keeps its colour: Auto Level removes a
cast, Auto Contrast keeps a tint.

A recorded macro step re-derives its points from the document it lands on,
as Auto Level's does. Palette space on an indexed document and pixel space on
a truecolour one, honouring the selection; alpha is never touched, and a
selection on an indexed document is refused.
"""

from __future__ import annotations

import numpy as np

from daubed.core.histogram import channel_histograms
from daubed.core.levels import IDENTITY_LUTS, auto_contrast_values, luts_from_values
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

DESCRIPTION = "Auto Contrast"


def auto_contrast_luts(document) -> np.ndarray:
    """The `(3, 256)` tables Auto Contrast applies to `document`, one table
    three times over."""
    return luts_from_values(auto_contrast_values(channel_histograms(document)))


class AutoContrastOperation(Operation):
    name = "auto_contrast"
    writes = WRITES_PALETTE_ON_INDEXED
    title = "Auto Contrast"
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_TONE
    icon = "adjust-auto-contrast"
    status_tip = (
        "Stretch the image to the full range with one table for all three "
        "channels, keeping its colour, ignoring the faintest 0.5 % at each "
        "end. Alpha and the palette length are untouched."
    )

    def availability(self, document) -> Availability:
        return refuse_indexed_selection(document)

    def preview_transform(self, values, document):
        """The same transform `apply` runs, so Auto Contrast previews and
        records like every other pointwise adjustment."""
        return lut_transform(auto_contrast_luts(document))

    def apply(self, document, values) -> bool:
        luts = auto_contrast_luts(document)
        if np.array_equal(luts, IDENTITY_LUTS):
            return False
        return apply_rgb_transform(document, lut_transform(luts), description=DESCRIPTION)


__all__ = ["AutoContrastOperation", "auto_contrast_luts"]
