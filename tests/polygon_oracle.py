"""A brute-force reference for polygon area coverage, written from the definition.

A sample is in the solid when an even-odd ray test says so, and survives the
erosion when no edge meets the max-norm square of half-width `width` around
it (clipped segment against box, Liang-Barsky). Nothing here is shared with
the rasteriser's interval arithmetic, so the two agreeing is evidence.
"""

from __future__ import annotations

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.rasterise import ELLIPSE_SUBROWS


def _edges(points):
    p = np.asarray(points, dtype=np.float64)
    q = np.roll(p, -1, axis=0)
    return p[:, 0], p[:, 1], q[:, 0], q[:, 1]


def square_meets_segment(px, py, half, x0, y0, x1, y1):
    """Whether the closed square of half-width `half` around each `(px, py)`
    meets the segment `(x0, y0)-(x1, y1)`: the clip interval is non-empty."""
    t_lo = np.zeros(np.broadcast(px, py).shape)
    t_hi = np.ones_like(t_lo)
    meets = np.ones(t_lo.shape, dtype=bool)
    for centre, start, delta in ((px, x0, x1 - x0), (py, y0, y1 - y0)):
        if delta == 0:
            meets &= np.abs(start - centre) <= half
            continue
        a = (centre - half - start) / delta
        b = (centre + half - start) / delta
        t_lo = np.maximum(t_lo, np.minimum(a, b))
        t_hi = np.minimum(t_hi, np.maximum(a, b))
    return meets & (t_lo <= t_hi)


def reference_polygon_coverage(points, window: Rect, width: int, *, xsamples=64):
    """`(solid, ring)` in 0..1 over `window`, at the rasteriser's own sub-rows
    and `xsamples` columns per pixel. Edges are pruned per row to those that
    can reach it, which is what keeps the heart's 256 edges affordable."""
    x0, y0, x1, y1 = _edges(points)
    lo, hi = np.minimum(y0, y1), np.maximum(y0, y1)
    xs = window.x + (np.arange(window.w * xsamples) + 0.5) / xsamples
    fractions = (np.arange(ELLIPSE_SUBROWS) + 0.5) / ELLIPSE_SUBROWS
    solid = np.zeros((window.h, window.w))
    ring = np.zeros((window.h, window.w))
    for row in range(window.h):
        ys = window.y + row + fractions
        inside = np.zeros((ys.size, xs.size), dtype=bool)
        for i in np.flatnonzero((hi > ys[0]) & (lo <= ys[-1]) & (y0 != y1)):
            crosses = (y0[i] > ys) != (y1[i] > ys)
            at = x0[i] + (ys - y0[i]) * (x1[i] - x0[i]) / (y1[i] - y0[i])
            inside ^= crosses[:, None] & (xs[None, :] < at[:, None])
        blocked = np.zeros_like(inside)
        if width:
            near = (hi >= ys[0] - width) & (lo <= ys[-1] + width)
            for i in np.flatnonzero(near):
                blocked |= square_meets_segment(
                    xs[None, :], ys[:, None], width, x0[i], y0[i], x1[i], y1[i]
                )
        eroded = inside & ~blocked

        def down(mask):
            return mask.reshape(ys.size, window.w, xsamples).mean(axis=(0, 2))

        solid[row] = down(inside)
        if width:
            ring[row] = down(inside & ~eroded)
    return solid, ring
