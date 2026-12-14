"""Bleed Edges: extrude edge colour outward into transparent pixels.

A texture-atlas job rather than a painting one, and it is why the result is
invisible on screen: nothing about the image's appearance changes, because
every pixel it writes has alpha 0 and stays there. What changes is the colour
*stored* under those holes, which is what a GPU samples when it filters across
a sprite's edge or an atlas cell's border. Without a bleed, that filter pulls
in whatever the transparent pixels happened to hold (usually black) and the
sprite gets a dark fringe in-engine that no image editor shows. So the
dialog's preview, and only the preview, can show the bled band forced opaque
(`PREVIEW_REVEAL`): the one place in the program where a preview deliberately
differs from what OK commits.

Morphology Dilate and this operation are the same fill: for each transparent
pixel, the colour of the nearest opaque neighbour by Chebyshev distance, from
`morphology.nearest_opaque_fill`. Dilate then makes those pixels opaque, and
this one leaves alpha exactly as it found it. That single difference is the
whole operation, so the fill is shared rather than copied.

**Truecolour only**, refused on an indexed document with a reason, the way
`ops/blur.py` refuses. An indexed pixel has no colour-plus-transparent state
to hold a bled colour in: it is either the transparent index or a colour,
never both, so there is nowhere for the bleed to go.
"""

from __future__ import annotations

import numpy as np

from daubed.core.options import IntOption
from daubed.ops.base import (
    CATEGORY_EDGES,
    MENU_EFFECTS,
    PREVIEW_REVEAL,
    Availability,
    Operation,
)
from daubed.ops.kernel import EdgeBehaviour, apply_kernel, kernel_preview, tiled, unplaced
from daubed.ops.morphology import nearest_opaque_fill

DESCRIPTION = "Bleed Edges"

DISTANCE_RANGE = (1, 32)
DEFAULT_DISTANCE = 4

#: Matches Morphology Dilate's, which runs the identical fill over a window
#: of the same shape. Measured there, reused here rather than re-measured.
BLEED_TILE = 256

INDEXED_UNAVAILABLE_REASON = (
    "Not available on an indexed image: a pixel is either the transparent "
    "index or a colour, so there is nowhere to store a bled colour under a "
    "transparent pixel."
)


def bleed_kernel(distance: int, *, reveal: bool = False):
    """The whole operation as one position-blind kernel.

    Position-blind, unlike Morphology's: that one needs absolute coordinates
    to tell a canvas edge from a tile seam, because a cell outside the canvas
    must not count as an opaque neighbour. Here it does not matter which way
    that goes. A cell outside the canvas is read by `EdgeBehaviour.CLAMP`, so
    it repeats a real edge pixel with that pixel's own alpha, and the only
    pixels it could contribute a colour to are ones the write rect crops away
    anyway.

    `reveal` is for the preview only: the transparent pixels the bleed
    reached come back opaque, so the band it wrote can be seen.
    """
    size = 2 * distance + 1

    def _kernel(window: np.ndarray) -> np.ndarray:
        opaque = window[:, :, 3] != 0
        if not opaque.any():
            # Nothing to bleed from. Returned unchanged rather than filled
            # with zeros: `apply_kernel`'s no-op check then records nothing.
            return window
        filled = nearest_opaque_fill(window, opaque, width=size, height=size)
        result = window.copy()
        # RGB only. Writing column 3 as well is exactly what would turn this
        # into Dilate, and the mistake would be invisible on screen.
        result[~opaque, :3] = filled[~opaque, :3]
        if reveal:
            # The fill keeps a cell's own (zero) alpha where nothing is in reach.
            result[~opaque & (filled[:, :, 3] != 0), 3] = 255
        return result

    return _kernel


class BleedEdgesOperation(Operation):
    name = "bleed_edges"
    title = "Bleed Edges..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_EDGES
    icon = "effect-bleed-edges"
    status_tip = (
        "Extrude edge colour into the surrounding transparent pixels, so a "
        "texture filter has no dark fringe to pull in. Nothing on screen "
        "changes: the pixels stay transparent."
    )
    dialog_note = (
        "Changes only the colour stored under transparent pixels, so the image "
        "looks the same afterwards. Game engines that filter textures read that "
        "colour at a sprite's edge. Show bled colour displays it while this "
        "dialog is open."
    )
    preview_reveal = (
        "Show bled colour",
        "Preview only: shows the colour carried under the transparent pixels "
        "as if they were opaque. OK still leaves them transparent.",
    )

    def options_schema(self) -> tuple:
        low, high = DISTANCE_RANGE
        return (
            IntOption(
                name="distance",
                label="Distance",
                minimum=low,
                maximum=high,
                default=DEFAULT_DISTANCE,
                suffix=" px",
                tip="How far out from the opaque edge the colour is carried.",
                slider=True,
            ),
        )

    def availability(self, document) -> Availability:
        if document.palette is not None:
            return Availability(False, INDEXED_UNAVAILABLE_REASON)
        # A pixel edit a selection genuinely narrows, exactly like
        # Morphology: this must not call refuse_indexed_selection.
        return Availability(True)

    def _kernel(self, values, document, *, reveal: bool = False):
        """`(kernel, radius, edge)` for the seam, or None on an indexed
        document. The one builder both `apply` and the preview run."""
        if document.palette is not None:
            return None
        distance = int(values.get("distance", DEFAULT_DISTANCE))
        kernel = unplaced(bleed_kernel(distance, reveal=reveal))
        return (
            tiled(kernel, radius=distance, edge=EdgeBehaviour.CLAMP, tile=BLEED_TILE),
            distance,
            EdgeBehaviour.CLAMP,
        )

    def preview_window(self, values, document):
        built = self._kernel(values, document, reveal=bool(values.get(PREVIEW_REVEAL)))
        if built is None:
            return None
        kernel, radius, edge = built
        return kernel_preview(document, kernel, radius=radius, edge=edge)

    def apply(self, document, values) -> bool:
        built = self._kernel(values, document)
        if built is None:
            return False
        kernel, radius, edge = built
        return apply_kernel(document, kernel, radius=radius, edge=edge, description=DESCRIPTION)


__all__ = [
    "INDEXED_UNAVAILABLE_REASON",
    "BleedEdgesOperation",
    "bleed_kernel",
]
