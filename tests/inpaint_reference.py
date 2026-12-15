"""A slow, obviously-correct `_best_candidate`, the oracle the pruned scan is checked against.

Every valid candidate of the window is scored over every known position, chunk
by chunk, with no bound and nothing skipped. This is the scan the shipped one
replaced, kept here so a change to the pruning cannot also change the
reference it is checked against.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from daubed.core.inpaint import NoSourcePatch


def exhaustive_best_candidate(
    scoring, valid, target, radius, chunk_rows, variation=0, rng=None, valid_bounds=None, poll=None
):
    patch = 2 * target.half + 1
    view = sliding_window_view(scoring, (patch, patch), axis=(0, 1))
    grid_h, grid_w = valid.shape
    if radius is None:
        y0, y1, x0, x1 = valid_bounds if valid_bounds is not None else (0, grid_h, 0, grid_w)
    else:
        y0 = max(0, target.cy - target.half - radius)
        y1 = min(grid_h, target.cy - target.half + radius + 1)
        x0 = max(0, target.cx - target.half - radius)
        x1 = min(grid_w, target.cx - target.half + radius + 1)
    if y0 >= y1 or x0 >= x1:
        raise NoSourcePatch(f"no source patch within {radius} of ({target.cx}, {target.cy})")

    ky, kx = target.known_offsets
    rows_per_chunk = max(1, chunk_rows // (x1 - x0))
    best_score = None
    best = (0, 0)
    kept = []
    for r0 in range(y0, y1, rows_per_chunk):
        if poll is not None and r0 != y0:
            poll()
        r1 = min(y1, r0 + rows_per_chunk)
        ok = valid[r0:r1, x0:x1]
        if not ok.any():
            continue
        found_y, found_x = np.nonzero(ok)
        candidates = view[r0:r1, x0:x1][ok][:, :, ky, kx].astype(np.int32)
        candidates -= target.known_values
        np.multiply(candidates, candidates, out=candidates)
        scores = candidates.sum(axis=(1, 2), dtype=np.int64)
        if rng is not None:
            kept.append((scores, (found_y + r0).astype(np.int32), (found_x + x0).astype(np.int32)))
        index = int(np.argmin(scores))
        if best_score is None or scores[index] < best_score:
            best_score = scores[index]
            best = (r0 + int(found_y[index]), x0 + int(found_x[index]))
    if best_score is None:
        raise NoSourcePatch(f"no source patch within {radius} of ({target.cx}, {target.cy})")
    if rng is None:
        return best
    scores = np.concatenate([chunk[0] for chunk in kept])
    limit = int(best_score) + int(best_score) * variation // 100
    near = np.flatnonzero(scores <= limit)
    pick = int(near[rng.integers(near.size)])
    return (
        int(np.concatenate([chunk[1] for chunk in kept])[pick]),
        int(np.concatenate([chunk[2] for chunk in kept])[pick]),
    )
