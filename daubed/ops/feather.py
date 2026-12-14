"""Feather Alpha: soften the edge of the opaque region by fading its alpha inward.

Paint.NET's sense of the word, after Pinta's Feather Object: each pixel's
alpha is scaled by how far it sits from the nearest fully transparent pixel.
Softening a selection's edge, Photoshop's sense, is `feather_selection`
below: a Gaussian blur of the selection's coverage, living here rather than
in `core/` because the blur it runs is in `ops/`.

**A distance ramp, not a blur.** With `d` the Euclidean distance from a
pixel's centre to the nearest alpha-0 pixel's centre, alpha is multiplied by
`t = clip((d - 0.5) / radius, 0, 1)`: the pixel on the edge keeps
`0.5 / radius` of its alpha and the fade reaches 1 exactly `radius` pixels
in. Any symmetric blur is about 50% on a hard edge itself, so the
blur-then-minimum this replaced left the outermost opaque pixel at roughly
half alpha whatever the radius (141 of 255 at radius 8, 134 at 16), which
reads as a dimmed outline rather than a fade. The `- 0.5` measures from the
boundary between the two pixels rather than from the transparent pixel's
centre; Pinta's plain `d / radius` leaves the edge pixel untouched at
radius 1.

**Inward only**: `t` never exceeds 1, so alpha never rises anywhere. That is
what keeps RGB out of it entirely. An outward or symmetric feather would
have to invent colour for pixels that were transparent, and the
straight-alpha trap `ops/blur.py` documents (mixing a transparent pixel's
stored colour into an opaque one) cannot fire here at all, because no
transparent pixel ever becomes visible. Morphology Dilate followed by
Feather is the two-step route to an outward one.

**The real alpha channel is multiplied, not replaced**, which is where this
diverges from Drop Shadow. A shadow is a coverage field computed from a
silhouette, so starting from a boolean is right there. Feather is asked to
soften an edge that may already be soft: only alpha 0 counts as background
(alpha 1 is still object), and the ramp scales whatever partial alpha is
already there, so a second run softens further. Writing
`minimum(alpha, 255 * t)` instead would discard that partial alpha and make
a second run do nothing.

**The canvas border is not an edge.** The seam reads past it with
`EdgeBehaviour.CLAMP`, so a cell outside the canvas repeats a real edge
pixel and can never be nearer to background than that pixel itself. The
distance transform counts cells past its own window as not background,
which gives the same answer.

**Truecolour only.** Partial alpha is the entire output, and an indexed pixel
is either the transparent index or a colour: it cannot hold a fraction.
"""

from __future__ import annotations

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.options import IntOption
from daubed.core.progress import NULL_PROGRESS, Progress
from daubed.core.selection import Selection
from daubed.ops.base import CATEGORY_EDGES, MENU_EFFECTS, Availability, Operation
from daubed.ops.blur import gaussian_weights
from daubed.ops.distance_field import distance_to_background
from daubed.ops.kernel import (
    EdgeBehaviour,
    apply_kernel,
    kernel_preview,
    separable,
    tiled,
    unplaced,
)

DESCRIPTION = "Feather Alpha"

RADIUS_RANGE = (1, 50)
DEFAULT_RADIUS = 4

#: Blur's tile. The distance transform's horizontal pass is `radius` shifted
#: passes per tile, the same order of work as a separable blur's taps, and
#: measured on a 5000x5000 disc it ran in 0.94x the Gaussian's time at radius
#: 4 and 0.33x at 50, so the tile it replaced still fits.
FEATHER_TILE = 256

INDEXED_UNAVAILABLE_REASON = (
    "This document is indexed: feathering produces partial alpha, and an "
    "indexed pixel is either the transparent index or a colour, never a "
    "fraction of one. Use Image > Convert to Truecolour first."
)


def feather_kernel(radius: int):
    """Multiply alpha by `clip((d - 0.5) / radius, 0, 1)`, `d` the distance to
    the nearest alpha-0 pixel, rounding half up. RGB is copied through.

    The reach is `radius` on each axis, so `radius` is also the seam's halo.
    Position-blind: the output at a pixel depends only on its neighbourhood,
    with no dither pattern and no validity mask to anchor, so it goes through
    `unplaced` like Blur's rather than being a `PlacedKernel` like Drop
    Shadow's.
    """

    def _kernel(window: np.ndarray) -> np.ndarray:
        alpha = window[:, :, 3]
        background = alpha == 0
        result = window.copy()
        if not background.any():
            return result
        distance = distance_to_background(background, radius)
        # The upper clip keeps this inward: a factor of at most 1 can never
        # lift alpha, and alpha 0 stays 0 whatever it is multiplied by, so no
        # colour stored under a transparent pixel ever shows.
        t = np.clip((distance - 0.5) / radius, 0.0, 1.0)
        result[:, :, 3] = np.floor(alpha * t + 0.5).astype(np.uint8)
        return result

    return _kernel


def feather_selection(
    selection: Selection,
    radius: int,
    document_rect: Rect,
    *,
    progress: Progress = NULL_PROGRESS,
) -> Selection:
    """`selection` with its coverage blurred by `gaussian_weights(radius)`.

    Symmetric, so the 50% contour stays on the original edge while the bounds
    grow by `radius`. **The working window stops at the document edge**, and
    `separable` clamps reads past its own edge, so a side lying on the
    document edge replicates its own coverage and stays solid while every
    other side replicates zeros. That is what makes a feathered Select All a
    no-op. An already feathered selection is blurred again.

    Can return a selection with nothing at or above 50% (a large radius on a
    small shape): `pixel_count` 0, no ants, and still not `is_empty`. A tiny
    enough shape rounds to nothing at all and comes back `is_empty`, which a
    caller has to refuse rather than record, since recording it would deselect.

    **Untiled, so slow at a large radius on a big selection**: radius 50 on
    a 3750 px square in a 5000x5000 image measured about 1.1 s, nearly all
    of it the blur. So the blur reports to `progress` once per tap per row
    strip (about 20,000 reports there; `2 * (2 * radius + 1)` on a window
    of one strip a pass)
    and a `Cancelled` from it propagates with nothing built.
    """
    if radius < 1:
        raise ValueError(f"feather radius must be at least 1, got {radius}")
    if selection == Selection.from_rect(document_rect):
        # Every side is a document edge, so the blur would hand it back as is.
        return selection
    work = selection.bounds.expanded(radius).intersect(document_rect)
    blur = separable(gaussian_weights(radius), progress=progress)
    blurred = blur(selection.filled_coverage_window(work))
    return Selection.from_coverage(work, blurred).clipped_to(document_rect)


class FeatherOperation(Operation):
    name = "feather"
    title = "Feather Alpha..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_EDGES
    icon = "effect-feather"
    status_tip = (
        "Changes pixels: softens the edge of the opaque region by fading its "
        "alpha inward. Not Edit > Feather Selection, which softens only the "
        "selection. "
        "Truecolour only: an indexed pixel cannot hold a partial alpha."
    )

    def options_schema(self) -> tuple:
        low, high = RADIUS_RANGE
        return (
            IntOption(
                name="radius",
                label="Radius",
                minimum=low,
                maximum=high,
                default=DEFAULT_RADIUS,
                suffix=" px",
                tip="How far in from the edge the fade reaches.",
                slider=True,
            ),
        )

    def availability(self, document) -> Availability:
        if document.palette is not None:
            return Availability(False, INDEXED_UNAVAILABLE_REASON)
        # A pixel edit a selection genuinely narrows, exactly like
        # Morphology: this must not call refuse_indexed_selection.
        return Availability(True)

    def _kernel(self, values, document):
        """`(kernel, radius, edge)` for the seam, or None on an indexed
        document. The one builder both `apply` and the preview run."""
        if document.palette is not None:
            return None
        radius = int(values.get("radius", DEFAULT_RADIUS))
        kernel = unplaced(feather_kernel(radius))
        return (
            tiled(kernel, radius=radius, edge=EdgeBehaviour.CLAMP, tile=FEATHER_TILE),
            radius,
            EdgeBehaviour.CLAMP,
        )

    def preview_window(self, values, document):
        built = self._kernel(values, document)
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
    "FeatherOperation",
    "feather_kernel",
    "feather_selection",
]
