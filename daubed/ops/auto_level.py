"""Auto Level: stretch each channel between its 0.5 and 99.5 percentile
levels. No parameters.

"Derive a Levels values dict, then run the Levels maths": the histogram is
`core/histogram.py`'s `channel_histograms`, which already counts what an
adjustment rewrites (palette entries weighted by use on indexed, the active
layer narrowed to the selection on truecolour) and leaves out fully
transparent samples; the points are `core/levels.py`'s `auto_values`. So Auto
Level on a truecolour selection is computed from that region and changes only
that region.

**A recorded macro step re-derives its points** from whatever document it
lands on. That is the meaning of the step ("auto-level this"), not
non-determinism: it never meant "apply these particular points".

Palette space on an indexed document and pixel space on a truecolour one,
honouring the selection, through `palette_space.apply_rgb_transform`. Alpha
is never touched, and a selection on an indexed document is refused, as for
every whole-palette adjustment.

**Auto Level and Midtones is the second class here**: the same stretch, then
each channel's gamma set so its mean level lands on middle grey
(`auto_values(..., midtones=True)`). A separate one-click command rather than
an option on Auto Level, since an option would give Auto Level a dialog, and
its macro step re-derives the gammas per document as Auto Level's does its
points. Balancing every channel's mean to grey also takes out the image's
overall tint, harder than the stretch alone.
"""

from __future__ import annotations

import numpy as np

from daubed.core.histogram import channel_histograms
from daubed.core.levels import IDENTITY_LUTS, auto_values, luts_from_values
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

DESCRIPTION = "Auto Level"
MIDTONES_DESCRIPTION = "Auto Level and Midtones"


def auto_luts(document, midtones: bool = False) -> np.ndarray:
    """The `(3, 256)` tables Auto Level applies to `document`, or with
    `midtones` the ones Auto Level and Midtones does."""
    return luts_from_values(auto_values(channel_histograms(document), midtones=midtones))


class AutoLevelOperation(Operation):
    name = "auto_level"
    writes = WRITES_PALETTE_ON_INDEXED
    title = "Auto Level"
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_TONE
    icon = "adjust-auto-level"
    status_tip = (
        "Stretch each colour channel to the full range, ignoring the faintest "
        "0.5 % at each end. Alpha and the palette length are untouched."
    )

    def availability(self, document) -> Availability:
        return refuse_indexed_selection(document)

    def preview_transform(self, values, document):
        """The same transform `apply` runs. With no options there is no
        dialog to call it today; it is here so Auto Level previews and
        records like every other pointwise adjustment."""
        return lut_transform(auto_luts(document))

    def apply(self, document, values) -> bool:
        luts = auto_luts(document)
        if np.array_equal(luts, IDENTITY_LUTS):
            return False
        return apply_rgb_transform(document, lut_transform(luts), description=DESCRIPTION)


class AutoLevelMidtonesOperation(Operation):
    name = "auto_level_midtones"
    writes = WRITES_PALETTE_ON_INDEXED
    title = "Auto Level and Midtones"
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_TONE
    icon = "adjust-auto-level-midtones"
    status_tip = (
        "Stretch each colour channel like Auto Level, then move each channel's "
        "midtones so its average lands on middle grey. This also neutralises "
        "the overall colour. Alpha and the palette length are untouched."
    )

    def availability(self, document) -> Availability:
        return refuse_indexed_selection(document)

    def preview_transform(self, values, document):
        """The same transform `apply` runs, as for Auto Level."""
        return lut_transform(auto_luts(document, midtones=True))

    def apply(self, document, values) -> bool:
        luts = auto_luts(document, midtones=True)
        if np.array_equal(luts, IDENTITY_LUTS):
            return False
        return apply_rgb_transform(
            document, lut_transform(luts), description=MIDTONES_DESCRIPTION
        )


__all__ = ["AutoLevelMidtonesOperation", "AutoLevelOperation", "auto_luts"]
