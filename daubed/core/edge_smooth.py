"""Direction-aware edge smoothing: average each edge pixel along its edge.

Scale3x reads a 3x3 neighbourhood, so it softens 1:1 and 2:1 stair-steps and
leaves the long shallow runs of a 4:1 or 6:1 diagonal untouched. This method
reaches further by averaging *along* the edge rather than around it:

1. **Edge strength and direction.** A Sobel gradient per channel of `key`,
   keeping, per pixel, the channel with the largest `|gx| + |gy|`, so an edge
   between two colours of equal brightness still counts. That sum divided by
   4 (Sobel's gain on a unit step) is the edge strength in channel steps,
   which is what makes it comparable to a Tolerance limit. At or below the
   limit the pixel is left alone.
2. **Tangent.** Perpendicular to the gradient, quantised to the nearest of
   0, 45, 90 and 135 degrees.
3. **Thin-feature guard.** If the two neighbours one step along the tangent
   match each other (within the limit) and both differ from the centre
   (beyond it), the centre is a one-pixel feature crossing the tangent, such
   as a line's end: left alone.
4. **Smooth.** A tent-weighted average of `window` along the tangent, over
   offsets `-reach..reach` with weights `reach + 1 - |k|`.

The shapes Stair-steps leaves alone stay put here too, and for a reason
rather than by tuning: a one-pixel line's own pixels and an isolated pixel
have no Sobel response (their two sides cancel), the pixels beside a line have
their tangent running parallel to it, so they average only their own colour,
and the guard holds a line's end. That covers 45-degree lines as well as
horizontal and vertical ones, but only a 45-degree line whose ends both lie
inside the array: where one runs into the edge, the clamp repeats its last
pixel and turns a neighbour's tangent toward the line, which then moves.

The reach of the whole method is `reach` pixels: Sobel and the guard read
only distance 1. Neighbours past the array's edge are read clamped, the same
answer `core/scale3x.py`'s `shift` and `ops/kernel.py`'s `EdgeBehaviour.CLAMP`
give, through one edge-padded copy sliced per offset.

Qt-free, like the rest of `core/`.
"""

from __future__ import annotations

import math

import numpy as np

from daubed.core.scale3x import channels_match

#: The four tangent directions as `(dx, dy)` with y pointing down: 0, 45, 90
#: and 135 degrees.
DIRECTIONS = ((1, 0), (1, 1), (0, 1), (1, -1))

_TAN_22_5 = math.tan(math.pi / 8)
_TAN_67_5 = 1.0 / _TAN_22_5


class _Clamped:
    """`array` padded once by `pad` with its edge pixels, so every offset
    within `pad` is a slice rather than a fresh gather."""

    def __init__(self, array: np.ndarray, pad: int):
        self.pad = pad
        self.height, self.width = array.shape[0], array.shape[1]
        self.padded = np.pad(array, ((pad, pad), (pad, pad), (0, 0)), mode="edge")

    def at(self, dx: int, dy: int) -> np.ndarray:
        """The array sampled at `(x + dx, y + dy)`, as a view."""
        top, left = self.pad + dy, self.pad + dx
        return self.padded[top : top + self.height, left : left + self.width]


def edge_directions(key: np.ndarray, limit: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """`(edge, direction)`, both `(h, w)`: whether each pixel's edge strength
    is above `limit`, and the index into `DIRECTIONS` of its tangent.

    `direction` is meaningful only where `edge` holds.
    """
    near = _Clamped(key.astype(np.int32), 1)
    a, b, c = near.at(-1, -1), near.at(0, -1), near.at(1, -1)
    d, f = near.at(-1, 0), near.at(1, 0)
    g, h, i = near.at(-1, 1), near.at(0, 1), near.at(1, 1)
    gx = (c + 2 * f + i) - (a + 2 * d + g)
    gy = (g + 2 * h + i) - (a + 2 * b + c)

    magnitude = np.abs(gx) + np.abs(gy)
    strongest = np.argmax(magnitude, axis=2)[:, :, None]
    gx = np.take_along_axis(gx, strongest, axis=2)[:, :, 0]
    gy = np.take_along_axis(gy, strongest, axis=2)[:, :, 0]
    # Strength is the sum over 4; comparing the sum against 4 * limit keeps
    # the test in integers.
    edge = np.take_along_axis(magnitude, strongest, axis=2)[:, :, 0] > 4 * limit

    # The tangent is (-gy, gx), turned to point right (or straight down).
    tx, ty = -gy, gx
    flip = (tx < 0) | ((tx == 0) & (ty < 0))
    tx = np.where(flip, -tx, tx)
    ty = np.where(flip, -ty, ty)
    rise = np.abs(ty)
    direction = np.where(ty > 0, 1, 3)
    direction = np.where(rise <= _TAN_22_5 * tx, 0, direction)
    direction = np.where(rise >= _TAN_67_5 * tx, 2, direction)
    return edge, direction


def edge_smooth_average(
    window: np.ndarray,
    *,
    key: np.ndarray | None = None,
    limit: int = 0,
    reach: int = 2,
) -> np.ndarray:
    """`window` with every edge pixel replaced by its tent-weighted average
    along the tangent, as float64 of `window`'s shape. Every other pixel is
    its own value exactly.

    `key` is what the edge, direction and guard tests read (default
    `window`); it must share `window`'s height and width. The average is
    always of `window`.
    """
    key = window if key is None else key
    edge, direction = edge_directions(key, limit)

    near_key = _Clamped(key, 1)
    centre_key = near_key.at(0, 0)
    guard = np.zeros(edge.shape, dtype=bool)
    for index, (dx, dy) in enumerate(DIRECTIONS):
        ahead, behind = near_key.at(dx, dy), near_key.at(-dx, -dy)
        thin = (
            channels_match(ahead, behind, limit)
            & ~channels_match(ahead, centre_key, limit)
            & ~channels_match(behind, centre_key, limit)
        )
        guard |= thin & (direction == index)
    moves = edge & ~guard

    original = window.astype(np.float64)
    if not moves.any():
        return original
    far = _Clamped(window.astype(np.int32), reach)
    sums = []
    for dx, dy in DIRECTIONS:
        total = np.zeros(window.shape, dtype=np.int32)
        for k in range(-reach, reach + 1):
            total += (reach + 1 - abs(k)) * far.at(k * dx, k * dy)
        sums.append(total)
    chosen = np.select([direction[:, :, None] == index for index in range(4)], sums)
    average = chosen / float((reach + 1) ** 2)
    return np.where(moves[:, :, None], average, original)


__all__ = ["DIRECTIONS", "edge_directions", "edge_smooth_average"]
