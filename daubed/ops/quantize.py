"""Quantize: snap every colour to the nearest entry of the document's own
former palette. No parameters.

**A different operation from Paint.NET's effect of the same name, on
purpose.** Paint.NET's `Effects > Color > Quantize` *derives* a new palette
from the image's own RGB (Median Cut or Octree): exactly the step that
destroys a Doom asset by throwing its original indices away. This one never
invents a palette - it only ever quantises onto a palette the document
already carries, so it cannot rewrite what a sprite's colours mean.

**Truecolour only, and only with a `former_palette`.** An indexed document's
pixels are already indices of its own palette by construction, so there is
nothing for this to snap onto: `availability` refuses it, named, rather than
running a silent no-op. A truecolour document with no `former_palette` (one
that was never converted from an indexed source) has no palette here either,
for the same reason - see `core/document.py`'s own `former_palette` field for
why it exists and travels with a live in-session conversion.

Reuses `palette_space.apply_rgb_transform` for the truecolour write path
(selection scoping, the undo record, the no-op guard) rather than
duplicating it; the indexed half of that function is unreachable here, since
`availability` never lets `apply` run on an indexed document.
"""

from __future__ import annotations

import numpy as np

from daubed.core.palette import Palette
from daubed.ops.base import CATEGORY_STYLIZE, MENU_EFFECTS, Availability, Operation
from daubed.ops.palette_space import RgbTransform, apply_rgb_transform

DESCRIPTION = "Quantize"

QUANTIZE_INDEXED_REASON = (
    "This document is already indexed: every stored pixel is already a "
    "legal entry of its own palette, so there is nothing to quantise onto."
)

QUANTIZE_NO_PALETTE_REASON = (
    "This document has no palette to quantise onto: it was never converted "
    "from an indexed source. Convert an indexed document to truecolour "
    "first, open one that already carries a former palette, or use Convert "
    "to Indexed's Nearest colour."
)


def _snap_to_palette(palette: Palette) -> RgbTransform:
    """An `RgbTransform` closing over `palette`: every colour becomes the
    RGB of its nearest eligible entry. The transparent index (and any
    duplicate of it by alpha) is excluded by `nearest_indices`' own default,
    the exact "index 247" hazard this operation exists to avoid."""

    def transform(rgb: np.ndarray) -> np.ndarray:
        indices = palette.nearest_indices(rgb)
        return palette.entries[indices, :3]

    return transform


class QuantizeOperation(Operation):
    name = "quantize"
    title = "Quantize"
    menu = MENU_EFFECTS
    category = CATEGORY_STYLIZE
    icon = "effect-quantize"
    status_tip = (
        "Snap every colour to the nearest entry of the document's own "
        "former palette."
    )

    def availability(self, document) -> Availability:
        if document.palette is not None:
            return Availability(False, QUANTIZE_INDEXED_REASON)
        if document.former_palette is None:
            return Availability(False, QUANTIZE_NO_PALETTE_REASON)
        return Availability(True)

    def preview_transform(self, values, document):
        """The snap `apply` runs, or None wherever `availability` refuses."""
        if document.palette is not None or document.former_palette is None:
            return None
        return _snap_to_palette(document.former_palette)

    def apply(self, document, values) -> bool:
        transform = _snap_to_palette(document.former_palette)
        return apply_rgb_transform(document, transform, description=DESCRIPTION)


__all__ = [
    "QUANTIZE_INDEXED_REASON",
    "QUANTIZE_NO_PALETTE_REASON",
    "QuantizeOperation",
]
