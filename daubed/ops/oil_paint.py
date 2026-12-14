"""Classic Kuwahara smoothing over four overlapping, alpha-weighted quadrants.

The least-varying quadrant supplies the colour, rather than a blur across the
entire window. Variance is summed across stored RGB: luma alone mistakes a
transition between equally bright hues for a flat patch. Alpha weights both
the mean and the score, and more visible support wins an exact score tie.
"""

from __future__ import annotations

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.noise import clamp_round
from daubed.core.options import IntOption
from daubed.ops.base import CATEGORY_STYLIZE, MENU_EFFECTS, Availability, Operation
from daubed.ops.kernel import (
    CommitProgress,
    EdgeBehaviour,
    Kernel,
    apply_kernel,
    kernel_preview,
    read_window,
    tiled,
    unplaced,
)

_EDGE = EdgeBehaviour.CLAMP
# Eight concurrent 256px tiles exceeded the 2048-square memory budget.
TILE = 128
_SCHEMA = (
    IntOption(
        name="radius",
        label="Brush radius",
        minimum=1,
        maximum=12,
        default=3,
        suffix=" px",
        slider=True,
        tip="Larger radii make broader patches. The source window extends this far on each side.",
    ),
    IntOption(
        name="strength",
        label="Strength",
        minimum=0,
        maximum=100,
        default=100,
        suffix=" %",
        slider=True,
        tip="How much the filtered colour replaces the original. 0 changes nothing.",
    ),
)
INDEXED_UNAVAILABLE_REASON = (
    "This document is indexed: Oil Paint creates colours between palette entries. "
    "Use Image > Convert to Truecolour first."
)


def oil_paint_kernel(radius: int, strength: int) -> Kernel:
    """Build a clamped RGBA kernel. Strength is a whole percentage."""
    side = radius + 1

    def paint(window: np.ndarray) -> np.ndarray:
        out = window.copy()
        visible = window[..., 3] != 0
        if strength == 0 or not visible.any():
            return out

        h, w = visible.shape
        padded = read_window(window, Rect(-radius, -radius, w + 2 * radius, h + 2 * radius), _EDGE)
        # One summed-area plane per moment: W, three S channels, and Q.
        integral = np.zeros((5, h + 2 * radius + 1, w + 2 * radius + 1), dtype=np.int64)
        moments = integral[:, 1:, 1:]
        alpha = moments[0]
        alpha[:] = padded[..., 3]
        for c in range(3):
            np.multiply(alpha, padded[..., c], out=moments[c + 1])
            moments[4] += moments[c + 1] * padded[..., c]
        np.cumsum(integral, axis=2, out=integral)
        np.cumsum(integral, axis=1, out=integral)

        best_score = np.full((h, w), np.inf)
        best = np.zeros((4, h, w), dtype=np.int64)
        for y, x in ((0, 0), (0, radius), (radius, 0), (radius, radius)):
            sums = integral[:, y + side:y + side + h, x + side:x + side + w] - integral[
                :, y:y + h, x + side:x + side + w
            ]
            sums -= integral[:, y + side:y + side + h, x:x + w]
            sums += integral[:, y:y + h, x:x + w]
            weight, red, green, blue, square = sums
            # Subtract in int64 before dividing: constant colour scores zero exactly.
            numerator = weight * square - red * red - green * green - blue * blue
            score = np.full((h, w), np.inf)
            np.divide(numerator, weight * weight, out=score, where=weight != 0)
            better = (score < best_score) | ((score == best_score) & (weight > best[0]))
            np.copyto(best_score, score, where=better)
            np.copyto(best, sums[:4], where=better)

        # One division, so an exact half-byte is still a tie after mixing.
        weight = np.maximum(best[0], 1)
        original = np.moveaxis(window[..., :3], -1, 0) * weight
        mixed = ((100 - strength) * original + strength * best[1:]) / (100 * weight)
        np.copyto(out[..., :3], np.moveaxis(clamp_round(mixed), 0, -1), where=visible[..., None])
        return out

    return paint


class OilPaintOperation(Operation):
    name = "oil_paint"
    title = "Oil Paint..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_STYLIZE
    icon = "effect-oil-paint"
    long_running = True
    presets = True
    status_tip = "Smooth texture into broad patches while preserving strong colour edges."

    def options_schema(self):
        return _SCHEMA

    def availability(self, document) -> Availability:
        if document.palette is not None:
            return Availability(False, INDEXED_UNAVAILABLE_REASON)
        return Availability(True)

    def _kernel(self, values, document, progress=None):
        if document.palette is not None:
            return None
        radius, strength = (opt.clamp(values.get(opt.name, opt.default)) for opt in _SCHEMA)
        kernel = unplaced(oil_paint_kernel(radius, strength))
        if strength == 0:
            return kernel, 0
        return tiled(kernel, radius=radius, edge=_EDGE, tile=TILE, progress=progress), radius

    def preview_window(self, values, document):
        built = self._kernel(values, document)
        if built is None:
            return None
        kernel, radius = built
        return kernel_preview(document, kernel, radius=radius, edge=_EDGE)

    def apply(self, document, values, progress) -> bool:
        checkpoint = CommitProgress(progress)
        built = self._kernel(values, document, checkpoint)
        if built is None or built[1] == 0:
            return False
        kernel, radius = built
        return apply_kernel(
            document, kernel, radius=radius, edge=_EDGE, description="Oil Paint",
            before_write=checkpoint.before_write,
        )


OIL_PAINT = OilPaintOperation()

__all__ = ["OIL_PAINT", "OilPaintOperation", "oil_paint_kernel"]
