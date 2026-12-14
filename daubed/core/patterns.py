"""Binary patterns sampled at absolute document pixel coordinates.

Each mask answers only for the requested samples, including at a preview
stride. The maze assigns each cell a parent to its left or above, so it can
render any window without generating and walking a whole-canvas graph.
"""

from __future__ import annotations

import math

import numpy as np

from daubed.core.geometry import Rect, Size
from daubed.core.noise import hash32, hash32_grid

_ANGLE_UNIT = 1 << 24

# Local to the maze. The stream IDs are part of its saved-seed behaviour.
_MAZE_PARENT = 0x500
_MAZE_WRAP_ROW = 0x600
_MAZE_WRAP_COL = 0x700


def _axes(rect: Rect, step: int) -> tuple[np.ndarray, np.ndarray]:
    return (
        rect.x + np.arange(0, rect.w, step, dtype=np.int64),
        rect.y + np.arange(0, rect.h, step, dtype=np.int64),
    )


def grid_mask(rect: Rect, step: int, *, cell_width: int, cell_height: int,
              line_width: int, offset_x: int, offset_y: int, divisions: int) -> np.ndarray:
    """True on either axis's major or minor line, false between marks."""
    def lines(axis: np.ndarray, size: int, offset: int) -> np.ndarray:
        phase = (axis - offset) % size
        marked = phase < min(line_width, size)
        count = min(divisions, size)
        for k in range(1, count):
            marked |= phase == k * size // count
        return marked

    x, y = _axes(rect, step)
    return lines(y, cell_height, offset_y)[:, None] | lines(x, cell_width, offset_x)


def checkerboard_mask(rect: Rect, step: int, *, cell_width: int,
                      cell_height: int) -> np.ndarray:
    """True in the origin cell and all other cells of the same parity."""
    x, y = _axes(rect, step)
    return (x // cell_width % 2) == (y // cell_height % 2)[:, None]


def stripes_mask(rect: Rect, step: int, *, angle: int, width_a: int,
                 width_b: int) -> np.ndarray:
    """True in band A, using a signed Q24 distance across the stripes."""
    x, y = _axes(rect, step)
    if angle == 0:
        return np.broadcast_to(y[:, None] % (width_a + width_b) < width_a, (y.size, x.size))
    if angle == 90:
        return np.broadcast_to(x % (width_a + width_b) < width_a, (y.size, x.size))
    rad = math.radians(angle)
    sine = round(math.sin(rad) * _ANGLE_UNIT)
    cosine = round(math.cos(rad) * _ANGLE_UNIT)
    distance = x * sine + (y * cosine)[:, None]
    distance %= (width_a + width_b) * _ANGLE_UNIT
    return distance < width_a * _ANGLE_UNIT


def _maze_axis(axis: np.ndarray, extent: int, count: int, wall_width: int):
    # Invert floor(i * extent / count), including uneven pitches. Terminal
    # strip samples borrow the last cell's ID but do not belong to its bands.
    cell = ((np.minimum(axis, extent - 1) + 1) * count - 1) // extent
    in_cell = axis < extent
    in_band = in_cell & (axis - cell * extent // count < wall_width)
    return cell, in_band, in_cell & ~in_band


def maze_mask(rect: Rect, step: int, *, size: Size, cell_size: int,
              wall_width: int, seed: int, tileable: bool) -> np.ndarray:
    """True on walls, false in passages. The size is the destination canvas."""
    x, y = _axes(rect, step)
    terminal = 0 if tileable else wall_width
    width, height = size.w - terminal, size.h - terminal
    if min(width, height) <= wall_width:
        return np.ones((y.size, x.size), dtype=bool)
    pitch = max(cell_size, wall_width + 1)
    cols, rows = max(1, width // pitch), max(1, height // pitch)
    col, left, inner_x = _maze_axis(x, width, cols, wall_width)
    row, top, inner_y = _maze_axis(y, height, rows, wall_width)
    passage = inner_y[:, None] & inner_x

    # Hash each needed cell once, then expand only across its wall samples.
    # Left and top openings never paint their common corners.
    cell_cols, col_at = np.unique(col, return_inverse=True)
    cell_rows, row_at = np.unique(row, return_inverse=True)
    c, r = cell_cols[None, :], cell_rows[:, None]
    prefer_top = (hash32_grid(c, r, seed, _MAZE_PARENT) & 1) != 0
    opens_left = (c > 0) & ((r == 0) | ~prefer_top)
    opens_top = (r > 0) & ((c == 0) | prefer_top)
    if tileable:
        wrap_row = hash32(0, 0, seed, _MAZE_WRAP_ROW) % rows
        wrap_col = hash32(0, 0, seed, _MAZE_WRAP_COL) % cols
        opens_left |= (c == 0) & (r == wrap_row)
        opens_top |= (r == 0) & (c == wrap_col)

    passage[np.ix_(inner_y, left)] = opens_left[np.ix_(row_at[inner_y], col_at[left])]
    passage[np.ix_(top, inner_x)] = opens_top[np.ix_(row_at[top], col_at[inner_x])]
    return ~passage
