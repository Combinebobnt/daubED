"""Image quilting's shared parts: the candidate list, the scoring and the cut.

Two drivers build on these: `texture_transfer` (a target steers the quilt)
and `texture_synthesis` (only the neighbours do). Each keeps its own block
layout and its own pick; what is here is the part that must not differ
between them.

Every score is an integer sum of squared RGB differences, so a candidate
list scored in chunks gives exactly the scores one pass over it would.
"""

from __future__ import annotations

import numpy as np

from daubed.core.inpaint import box_sum


class NoStylePatch(ValueError):
    """The style holds no fully visible patch of the requested size."""


class Candidates:
    """The candidate patches of one size in raster order: every top-left whose
    `patch` square is all valid. Holds no list when every position is valid."""

    def __init__(self, style_valid: np.ndarray, patch: int) -> None:
        height, width = style_valid.shape
        self.count = 0
        self.grid_w = max(0, width - patch + 1)
        self._flat = None
        # The whole list's positions, built once: only a pass scoring every
        # candidate ever asks.
        self._whole = None
        if height < patch or width < patch:
            return
        full = box_sum(style_valid, patch) == patch * patch
        self.count = int(np.count_nonzero(full))
        if self.count != full.size:
            self._flat = np.flatnonzero(full).astype(np.int32)

    def positions(self, picks: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """Top-left `(sy, sx)` of list entries `picks`, or of the whole list."""
        if picks is None:
            if self._whole is None:
                flat = np.arange(self.count, dtype=np.int64) if self._flat is None else self._flat
                flat = flat.astype(np.int64, copy=False)
                self._whole = (flat // self.grid_w, flat % self.grid_w)
            return self._whole
        flat = picks if self._flat is None else self._flat[picks]
        flat = flat.astype(np.int64, copy=False)
        return flat // self.grid_w, flat % self.grid_w


def placed_ssd(base: np.ndarray, placed_cells: np.ndarray, placed_rgb: np.ndarray,
               s_rgb: np.ndarray) -> np.ndarray:
    """int64 SSD of each candidate against what is already placed.

    `base` is each candidate's top-left as a flat style index, `placed_cells`
    the placed cells' offsets within a patch, `placed_rgb` their `(k, 3)`
    int32 colours and `s_rgb` the flattened `(n, 3)` uint8 style. Only the
    gather is widened, `len(base) * k * 3` int32 values."""
    at = base[:, None] + placed_cells
    diff = s_rgb.take(at, axis=0).astype(np.int32) - placed_rgb
    np.multiply(diff, diff, out=diff)
    return diff.sum(axis=(1, 2), dtype=np.int64)


def seam(cost: np.ndarray) -> np.ndarray:
    """The cheapest top-to-bottom path through `cost` `(rows, cols)`: its
    column in each row, moving at most one column per row, leftmost on ties."""
    rows, cols = cost.shape
    # Plain ints: an overlap strip is a few dozen cells, under numpy's call cost.
    costs = cost.tolist()
    totals = [costs[0]]
    for r in range(1, rows):
        above = totals[-1]
        line = []
        for c in range(cols):
            best = above[c]
            if c > 0 and above[c - 1] < best:
                best = above[c - 1]
            if c + 1 < cols and above[c + 1] < best:
                best = above[c + 1]
            line.append(costs[r][c] + best)
        totals.append(line)
    path = np.empty(rows, dtype=np.intp)
    last = totals[-1]
    column = last.index(min(last))
    path[-1] = column
    for r in range(rows - 2, -1, -1):
        above = totals[r]
        best = column - 1 if column > 0 else column
        for c in range(best + 1, min(cols, column + 2)):
            if above[c] < above[best]:
                best = c
        column = best
        path[r] = column
    return path


def _band(flags: np.ndarray) -> int:
    """Length of the leading run of True in `flags`."""
    return flags.size if flags.all() else int(np.argmin(flags))


def seam_mask(
    cand_rgb: np.ndarray, out_rgb: np.ndarray, was_placed: np.ndarray
) -> tuple[np.ndarray, int]:
    """Which cells of a block lie on the candidate's side of its seams, and
    how many sides were cut.

    A side's overlap is its leading (or trailing) rows or columns that are
    *fully* placed: with a neighbour above, every column holds some placed
    cell, so a partial test would read the whole block as overlap. Each side
    is cut along `seam`, the strip reversed on the right and bottom so the
    old pixels are always on the path's near side. A block wholly placed
    keeps everything already there."""
    height, width = was_placed.shape
    if was_placed.all():
        return np.zeros(was_placed.shape, dtype=bool), 0
    mask = np.ones(was_placed.shape, dtype=bool)
    full_cols = was_placed.all(axis=0)
    full_rows = was_placed.all(axis=1)
    # A band as wide as the block would mean it is wholly placed, handled above.
    left, right = (b if b < width else 0 for b in (_band(full_cols), _band(full_cols[::-1])))
    top, bottom = (b if b < height else 0 for b in (_band(full_rows), _band(full_rows[::-1])))
    if not (left or right or top or bottom):
        return mask, 0
    diff = cand_rgb.astype(np.int64) - out_rgb
    cost = np.where(was_placed, (diff * diff).sum(axis=2), 0)
    if left:
        path = seam(cost[:, :left])
        mask[:, :left] &= np.arange(left)[None, :] >= path[:, None]
    if right:
        path = seam(cost[:, width - right :][:, ::-1])
        mask[:, width - right :] &= (np.arange(right)[None, :] >= path[:, None])[:, ::-1]
    if top:
        path = seam(cost[:top].T)
        mask[:top] &= np.arange(top)[:, None] >= path[None, :]
    if bottom:
        path = seam(cost[height - bottom :][::-1].T)
        mask[height - bottom :] &= (np.arange(bottom)[:, None] >= path[None, :])[::-1]
    return mask, (left > 0) + (right > 0) + (top > 0) + (bottom > 0)


__all__ = ["Candidates", "NoStylePatch", "placed_ssd", "seam", "seam_mask"]
