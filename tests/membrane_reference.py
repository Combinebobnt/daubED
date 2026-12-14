"""A slow, plain reference for `daubed.core.membrane.solve_membrane`.

The same equations, written down as one dense linear system and handed to
LAPACK: no relaxation, no colouring, no cascade, so nothing here can share a
convergence fault with the shipped solver. Dense, so it is for a few thousand
unknowns at most (the matrix is the unknown count squared).

`anchored_flood` is the same kind of thing for `membrane.unanchored`: a flood
outward from the known cells, one step per pass.
"""

from __future__ import annotations

import numpy as np

_STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def reference_membrane(values, unknown, absent=None, wrap=(False, False)):
    """`values` as float64 with its unknown cells solved exactly: each is the
    mean of its present neighbours. `wrap` is `(x, y)`.

    Every unknown part must touch a known cell, or the system is singular
    and this raises `numpy.linalg.LinAlgError`.
    """
    h, w, c = values.shape
    if absent is None:
        absent = np.zeros((h, w), dtype=bool)
    wrap_x, wrap_y = wrap
    out = values.astype(np.float64)
    ys, xs = np.nonzero(unknown)
    n = len(ys)
    index = np.full((h, w), -1, dtype=np.int64)
    index[ys, xs] = np.arange(n)
    matrix = np.zeros((n, n), dtype=np.float64)
    rhs = np.zeros((n, c), dtype=np.float64)
    cells = np.arange(n)
    for dy, dx in _STEPS:
        ny, nx = ys + dy, xs + dx
        there = np.ones(n, dtype=bool)
        if wrap_y:
            ny = ny % h
        else:
            there &= (ny >= 0) & (ny < h)
        if wrap_x:
            nx = nx % w
        else:
            there &= (nx >= 0) & (nx < w)
        ny, nx = np.where(there, ny, 0), np.where(there, nx, 0)
        there &= ~absent[ny, nx]
        i, ny, nx = cells[there], ny[there], nx[there]
        np.add.at(matrix, (i, i), 1.0)
        inside = unknown[ny, nx]
        np.add.at(matrix, (i[inside], index[ny[inside], nx[inside]]), -1.0)
        np.add.at(rhs, i[~inside], out[ny[~inside], nx[~inside]])
    out[ys, xs] = np.linalg.solve(matrix, rhs)
    return out


def anchored_flood(unknown, known, wrap=(False, False)):
    """The unknown cells a 4-connected path of unknown cells joins to a cell
    beside a known one, found by flooding one step per pass."""
    wrap_x, wrap_y = wrap

    def spread(mask):
        out = np.zeros_like(mask)
        out[1:] |= mask[:-1]
        out[:-1] |= mask[1:]
        out[:, 1:] |= mask[:, :-1]
        out[:, :-1] |= mask[:, 1:]
        if wrap_x:
            out[:, 0] |= mask[:, -1]
            out[:, -1] |= mask[:, 0]
        if wrap_y:
            out[0] |= mask[-1]
            out[-1] |= mask[0]
        return out

    reached = spread(known) & unknown
    while True:
        grown = reached | (spread(reached) & unknown)
        if (grown == reached).all():
            return reached
        reached = grown
