"""Capped Euclidean distance to a background mask, in pixel-centre units."""

from __future__ import annotations

import numpy as np


def distance_to_background(background: np.ndarray, cap: int) -> np.ndarray:
    """Euclidean distance from each cell's centre to the nearest `background`
    cell's centre, float64: exact wherever the true distance is below
    `cap + 0.5`, and between `cap + 0.5` and `cap + 1` everywhere else. Cells
    past the array's edge are not background.

    A separable exact transform, capped, instead of scipy's
    `distance_transform_edt`: scipy is not a dependency, and one effect does
    not justify adding it. The vertical pass finds each cell's nearest
    background row in its own column from two cumulative scans, capped at
    `cap + 1`; the horizontal pass takes the least `dx**2` plus a column's
    squared vertical distance over every column offset `|dx| <= cap`.
    Searching `cap` offsets on each axis is enough because anything the ramp
    changes has `d < cap + 0.5`, so its nearest background lies within `cap`
    on both axes, and it keeps the reach equal to the seam's halo.
    """
    height = background.shape[0]
    none = cap + 1
    rows = np.arange(height, dtype=np.int32)[:, None]
    # The sentinels sit `none` past either end, so a column with no background
    # on that side reads as at least `none` away.
    above = np.maximum.accumulate(np.where(background, rows, np.int32(-none)), axis=0)
    below = np.where(background, rows, np.int32(height - 1 + none))
    below = np.minimum.accumulate(below[::-1], axis=0)[::-1]
    nearest_row = np.minimum(np.minimum(rows - above, below - rows), none)
    column = nearest_row * nearest_row
    squared = column.copy()
    for dx in range(1, cap + 1):
        step = dx * dx
        np.minimum(squared[:, dx:], column[:, :-dx] + step, out=squared[:, dx:])
        np.minimum(squared[:, :-dx], column[:, dx:] + step, out=squared[:, :-dx])
    return np.minimum(np.sqrt(squared), float(none))
