"""The cheapest path through a strip of costs: a minimum-error boundary cut.

Two images overlap in a strip and one has to give way to the other somewhere
inside it. `cost[r, c]` says how much they disagree at each cell, and the
path that crosses every row once, moving at most one column a row, with the
lowest total is the line along which swapping one for the other shows least.
This is the boundary cut of Efros and Freeman's image quilting.

`core/texture_transfer.py` keeps its own copy in plain Python ints, which is
faster on its strips of a few dozen cells. This one loops over rows only and
does each row in numpy, for strips as long as an image side. A test pins that
the two agree, ties included.
"""

from __future__ import annotations

import numpy as np


def cheapest_path(cost: np.ndarray, pinned: int | None = None) -> np.ndarray:
    """The cheapest top-to-bottom path through `cost` `(rows, cols)`: its
    column in each row, moving at most one column a row, leftmost on ties.

    `pinned` makes the path start and end on that column. A strip whose
    first and last rows are neighbours (it runs the length of an image that
    tiles the other way) needs the cut to close on itself, or the two rows
    would be cut at different places.

    Integer costs are summed in int64 and must total under `2**62`.
    """
    cost = np.asarray(cost)
    if cost.ndim != 2 or cost.shape[0] < 1 or cost.shape[1] < 1:
        raise ValueError(f"cost must be a non-empty (rows, cols) array, got {cost.shape}")
    rows, cols = cost.shape
    if pinned is not None and not 0 <= pinned < cols:
        raise ValueError(f"pinned must be a column in 0..{cols - 1}, got {pinned}")
    if np.issubdtype(cost.dtype, np.integer):
        dtype, unreachable = np.int64, np.iinfo(np.int64).max // 2
    else:
        dtype, unreachable = np.float64, np.inf

    totals = np.empty((rows, cols), dtype=dtype)
    totals[0] = cost[0]
    if pinned is not None:
        totals[0, :pinned] = unreachable
        totals[0, pinned + 1 :] = unreachable
    for r in range(1, rows):
        above = totals[r - 1]
        best = above.copy()
        np.minimum(best[1:], above[:-1], out=best[1:])
        np.minimum(best[:-1], above[1:], out=best[:-1])
        np.add(best, cost[r], out=totals[r])
        if pinned is not None:
            # Keeps an unreachable cell from growing a row at a time.
            np.minimum(totals[r], unreachable, out=totals[r])

    path = np.empty(rows, dtype=np.intp)
    column = int(np.argmin(totals[-1])) if pinned is None else pinned
    path[-1] = column
    for r in range(rows - 2, -1, -1):
        low = max(column - 1, 0)
        # argmin takes the first of equals: the leftmost, which replaces least.
        column = low + int(np.argmin(totals[r, low : column + 2]))
        path[r] = column
    return path


__all__ = ["cheapest_path"]
