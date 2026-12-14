"""Hard alpha threshold: snap soft alpha to binary 0 or 255.

The missing step in front of Convert to Indexed. That conversion is
exact-match only and refuses with a count of the offending pixels, so art
arriving through a soft-alpha door (ORA, WebP, a PNG from another editor)
simply cannot be converted today: its anti-aliased fringe is neither the
transparent index nor any palette colour. Snapping alpha first turns that
fringe into a decision the user makes once, with a visible threshold, rather
than into a refusal they have no tool to answer.

The second consumer of `alpha_space.py`, and the one that gives the seam its
reason to exist. Set All Alpha to Max never lowers an alpha value; this one
does, which is the whole difference between them and why they are two rows
rather than one row with a mode.

**`threshold` is the alpha at which a pixel survives**, so a pixel is opaque
when `alpha >= threshold` and transparent below it. Stated that way round in
the label as well as here: "everything this faint disappears" is the question
being asked, and a boundary that reads `>` in the code while the tip says
"at least" is the shape of a defect nobody sees.

**On an indexed document this can leave a second fully transparent entry**,
where a partial-alpha entry falls below the threshold. That is a state this
program already supports rather than an accident: real sprite sets hold
files with several transparent indices, and `trns_length` is carried
across verbatim so the tRNS chunk still covers them.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from daubed.core.options import IntOption
from daubed.ops.alpha_space import (
    apply_alpha_transform,
    refuse_indexed_selection_for_alpha,
)
from daubed.ops.base import (
    CATEGORY_ALPHA,
    MENU_ADJUSTMENTS,
    WRITES_PALETTE_ON_INDEXED,
    Availability,
    Operation,
)

DESCRIPTION = "Alpha Threshold"

THRESHOLD_RANGE = (1, 255)
DEFAULT_THRESHOLD = 128


def threshold_alpha(alpha: np.ndarray, threshold: int) -> np.ndarray:
    """The alpha transform `apply_alpha_transform` runs."""
    return np.where(alpha >= threshold, np.uint8(255), np.uint8(0)).astype(np.uint8)


class AlphaThresholdOperation(Operation):
    name = "alpha_threshold"
    writes = WRITES_PALETTE_ON_INDEXED
    title = "Alpha Threshold..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_ALPHA
    icon = "adjust-alpha-threshold"
    status_tip = (
        "Snap every alpha value to fully opaque or fully transparent, so the "
        "image can be converted to indexed exactly."
    )

    def options_schema(self) -> tuple:
        low, high = THRESHOLD_RANGE
        return (
            IntOption(
                name="threshold",
                label="Keep alpha of at least",
                minimum=low,
                maximum=high,
                default=DEFAULT_THRESHOLD,
                tip=(
                    "A pixel this opaque or more becomes fully opaque; "
                    "anything fainter becomes fully transparent."
                ),
                slider=True,
            ),
        )

    def availability(self, document) -> Availability:
        return refuse_indexed_selection_for_alpha(document)

    def preview_alpha_transform(self, values, document):
        """The same alpha transform `apply` runs, built here for both."""
        threshold = int(values.get("threshold", DEFAULT_THRESHOLD))
        return partial(threshold_alpha, threshold=threshold)

    def apply(self, document, values) -> bool:
        transform = self.preview_alpha_transform(values, document)
        return apply_alpha_transform(document, transform, description=DESCRIPTION)


__all__ = ["AlphaThresholdOperation", "threshold_alpha"]
