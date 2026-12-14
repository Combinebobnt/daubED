"""Connected components of a bool mask, labelled a horizontal run at a time.

A span flood (`tools/fill.py`'s `flood_region`) takes one Python step per
run, which is fine for one click and hopeless for every component at once:
on a 5000x5000 speckled mask of 3.56 million runs it took 35.9 s, where
joining the runs with vectorised union passes took about half a second for
the same answer, and yields each component's area on the way.

The method is `ops/despeckle.py`'s, specialised to one bool mask (Despeckle
keys its runs by colour). Components are 4-connected by default; with
`diagonal=True` they are 8-connected, linking a cell to the three cells below
it as Despeckle does:

- A run starts at a head flag and ends at a tail flag, so a cumulative sum
  of the heads numbers every run in row-major order.
- Two vertically touching runs give one union edge, however many columns
  they share. Diagonal touches (one row down, one column left or right) are
  found the same way, each direction de-duplicated on its own; an edge
  repeated across directions only costs a redundant comparison.
- Each union pass lowers the larger of two roots to the smaller with
  `np.minimum.at`, then pointer jumping makes every run point straight at
  its root again, so the next pass compares roots and not stale parents.
  Without the jumping a pass can leave an edge open that no later pass
  closes, which is why a pass that lowers nothing raises rather than loops.

**Cancelling.** The runs and the edges are found in row bands of about two
million cells, and every band and every union pass reports to `progress`
and calls `check_cancelled`, so neither an Apply (whose one cancel point is
`progress.report`) nor a preview worker (whose token only `check_cancelled`
reads) waits long for a stop.

Ids are int32: 100 MB for a 5000x5000 mask, the largest allocation here.
"""

from __future__ import annotations

import numpy as np

from daubed.core.progress import NULL_PROGRESS, Progress, check_cancelled

#: Cells per row band while finding runs and edges.
BAND_CELLS = 1 << 21


def row_bands(height: int, width: int, rows: int | None = None) -> list[tuple[int, int]]:
    """`(top, bottom)` bands of about `BAND_CELLS` cells covering the first
    `rows` rows (all `height` by default) of an image `width` wide."""
    step = max(1, BAND_CELLS // max(1, width))
    rows = height if rows is None else rows
    return [(top, min(top + step, rows)) for top in range(0, rows, step)]


def label_runs(mask, progress: Progress = NULL_PROGRESS, *, diagonal: bool = False):
    """Label the 4-connected components of a bool `(h, w)` mask, or the
    8-connected ones with `diagonal=True`.

    Returns `(ids, roots, areas)`: `ids` is an int32 `(h, w)` array holding
    each cell's run number (row-major) and -1 outside the mask; `roots[r]`
    is run `r`'s component root, itself a run number; `areas[r]` is the
    component's cell count when `r` is a root and 0 otherwise. A cell's
    component is therefore `roots[ids[y, x]]`.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"a mask must be 2-D, got shape {mask.shape}")
    if mask.size >= 2**31:
        raise ValueError("a mask of 2**31 cells or more cannot be labelled with int32 ids")
    h, w = mask.shape
    ids = np.full((h, w), -1, dtype=np.int32)
    run_bands = row_bands(h, w)
    edge_bands = row_bands(h, w, rows=h - 1) if h > 1 else []
    steps = len(run_bands) + len(edge_bands) + 1
    done = 0

    lengths = []
    count = 0
    for top, bottom in run_bands:
        progress.report(done, steps, "Finding runs")
        check_cancelled()
        band = mask[top:bottom]
        heads = band.copy()
        heads[:, 1:] &= ~band[:, :-1]
        tails = band.copy()
        tails[:, :-1] &= ~band[:, 1:]
        numbered = np.cumsum(heads, axis=None, dtype=np.int32).reshape(band.shape)
        numbered += count - 1
        ids[top:bottom][band] = numbered[band]
        starts = np.flatnonzero(heads)
        lengths.append((np.flatnonzero(tails) - starts + 1).astype(np.int32))
        count += starts.size
        done += 1
    lengths = np.concatenate(lengths) if lengths else np.zeros(0, dtype=np.intp)

    upper, lower = [], []
    shifts = (-1, 0, 1) if diagonal else (0,)
    for top, bottom in edge_bands:
        progress.report(done, steps, "Linking rows")
        check_cancelled()
        for dx in shifts:
            # Column `c` of `up` sits above column `c + dx` of `down`.
            up = slice(max(-dx, 0), w - max(dx, 0))
            down = slice(max(dx, 0), w - max(-dx, 0))
            above, below = ids[top:bottom, up], ids[top + 1:bottom + 1, down]
            touching = mask[top:bottom, up] & mask[top + 1:bottom + 1, down]
            # Consecutive columns joining the same two runs are one union edge.
            touching[:, 1:] &= (above[:, 1:] != above[:, :-1]) | (below[:, 1:] != below[:, :-1])
            upper.append(above[touching])
            lower.append(below[touching])
        done += 1
    upper = np.concatenate(upper) if upper else np.zeros(0, dtype=np.int32)
    lower = np.concatenate(lower) if lower else np.zeros(0, dtype=np.int32)

    roots = np.arange(count, dtype=np.int32)
    while upper.size:
        progress.report(done, steps, "Joining regions")
        check_cancelled()
        above, below = roots[upper], roots[lower]
        open_edges = above != below
        if not open_edges.any():
            break
        above, below = above[open_edges], below[open_edges]
        targets = np.maximum(above, below)
        before = roots[targets]
        np.minimum.at(roots, targets, np.minimum(above, below))
        if not (roots[targets] < before).any():
            raise RuntimeError("a union pass lowered no root, so the parents are not flat")
        # Roots only decrease. Pointer jumping restores direct root lookup before the next pass.
        while not np.array_equal(jump := roots[roots], roots):
            roots = jump
            # Deep chains (5000-row stripes) take a dozen jumps over millions of runs.
            progress.report(done, steps, "Joining regions")
            check_cancelled()
        upper, lower = upper[open_edges], lower[open_edges]
    progress.report(steps, steps, "Joining regions")

    areas = np.bincount(roots, weights=lengths, minlength=count).astype(np.int64)
    return ids, roots, areas


__all__ = ["BAND_CELLS", "label_runs", "row_bands"]
