"""A membrane solve: smooth interpolation of boundary data into a region.

`solve_membrane` fills the unknown cells of a window with the harmonic
interpolant of its known ones (Laplace's equation on the pixel grid: every
solved cell ends up the mean of its neighbours). It is the correction of
gradient-domain blending in its simplest, additive form (Perez, Gangnet and
Blake, "Poisson Image Editing", SIGGRAPH 2003): where a copied patch differs
from its surroundings by `d` on the ring just outside it, the membrane of `d`
added to the patch moves its tone to meet the ring and leaves its
pixel-to-pixel differences alone. Written from the paper.

**Additive only. Do not solve in log space or on a ratio.** Dividing the
image by the patch (or subtracting logarithms), solving, and multiplying back
matches contrast as well as tone, and that form is claimed by US 7,605,821,
in force until 2028-03-17. The additive form's own patent (US 6,856,705) has
expired.

**Three cell states.** *Unknown* cells are solved. *Known* cells are boundary
data and are never written. *Absent* cells carry no data at all: they are
skipped as neighbours, so the solve has a free edge there (the mean is taken
over the neighbours that exist). The window's own edge is the same free edge
unless `wrap` joins that axis to its far side, which is how a region crossing
the seam of a tiled image is solved on the torus.

**A part with nothing to interpolate comes back zero.** A 4-connected part of
the unknown area (joined across a wrapped axis) with no known neighbour has
no answer. Left to the cascade it would take a coarser level's guess, which
is some other part's data, so such a part is found first, set to zero and
treated as absent. Only a window with absent cells, or an unknown cell on a
free window edge, can hold one, so the search runs only then.

**The method is a cascade of red-black relaxation.** One sweep moves every
unknown cell toward the mean of its present neighbours, over-relaxed, one
colour class at a time as whole-array arithmetic on a one-cell-padded copy,
all channels together. Cells of one class share no edge, so a class updates
at once without reading its own writes. Two classes do (a chessboard) unless
a wrapped axis has odd length: the seam then joins two cells of one parity,
and the last row or column there gets classes of its own. The cascade solves
a half-size problem first (a coarse cell is known if any child is, with the
mean of its known children; else unknown if any child is; else absent),
upsamples it bilinearly as the first guess, and runs a fixed number of
sweeps. At 64 unknowns or fewer it starts from the mean of the known cells
and sweeps until nothing moves. The unknown count alone ends the cascade,
never a short side: a strip a few cells wide and hundreds long, fed from its
ends, settles too slowly to be swept from a flat start (5x400 stopped 2.8
levels off) and is halved along its length like any other window.

**Accuracy and cost, measured 2026-12-03** on one thread, three channels.
`FINE_SWEEPS` at `FINE_OMEGA` were tuned to stay within half an 8-bit level
of a direct solve of the same equations, on boundary data holding a ramp, a
wave and per-pixel noise of sigma 6. The last two rows are too large for a
direct solve and are compared with this solver run to convergence instead:

    window     unknown cells   time     worst error
    64x64          1 245        6 ms    0.00   a 40 px dab
    72x96          2 434       11 ms    0.10
    96x96          2 809       21 ms    0.34   part of the ring absent
    127x127        4 545       44 ms    0.01   over the seam of an odd torus
    160x160       11 277       33 ms    0.32
    256x256       31 397       98 ms    0.37
    512x512      260 100      244 ms    0.13   the whole window

What is left is the early stop's, not the sweep count's: 200 sweeps measure
the same as 120. A cell that moves less than `TOLERANCE` a sweep can still be
a few tenths from where it would settle, more as the mismatch grows: these
figures are for boundary data a few tens of levels apart, and a step of 400
levels around a 256 px disc measured 0.50. 30 sweeps at 1.7 measured up to 0.94
levels off; 120 at 1.9 measured 0.27 at worst for a third more time on the
largest window.

Cost follows the window's area, not the unknown area: a thin diagonal across
a large window pays for the whole window on every sweep. Callers bound the
window.
"""

from __future__ import annotations

import numpy as np

#: Sweeps at each level above the coarsest, and their over-relaxation.
FINE_SWEEPS = 120
FINE_OMEGA = 1.85

#: The coarsest level sweeps until no cell moves by `TOLERANCE`, at most this
#: many times.
COARSE_SWEEPS = 2000
COARSE_OMEGA = 1.85

#: The largest update that still counts as moving, in the values' own units
#: (8-bit levels for a tone correction). Checked every fourth sweep.
TOLERANCE = 0.005

#: A window with this few unknowns is solved outright, not through a coarser level.
_COARSEST_UNKNOWNS = 64


def solve_membrane(
    values: np.ndarray,
    unknown: np.ndarray,
    absent: np.ndarray | None = None,
    wrap: tuple[bool, bool] = (False, False),
) -> None:
    """Fill the `unknown` cells of `values` with the harmonic interpolant of
    its known cells, in place.

    `values` is `(h, w, c)` float32; `unknown` and `absent` are `(h, w)`
    bool, and every cell in neither is known. `wrap` is `(x, y)`: whether
    the window's left edge joins its right, and its top its bottom. Known
    and absent cells are never written. With no known cell at all nothing
    is written; an unknown part no known cell touches is set to zero.
    """
    if values.ndim != 3 or values.dtype != np.float32:
        raise TypeError("membrane values must be (h, w, c) float32")
    shape = values.shape[:2]
    if unknown.shape != shape or unknown.dtype != np.bool_:
        raise TypeError("membrane unknown mask must be (h, w) bool")
    if absent is None:
        absent = np.zeros(shape, dtype=bool)
    elif absent.shape != shape or absent.dtype != np.bool_:
        raise TypeError("membrane absent mask must be (h, w) bool")
    wrap = (bool(wrap[0]), bool(wrap[1]))
    known = ~unknown & ~absent
    if not unknown.any() or not known.any():
        return
    if absent.any() or _on_free_edge(unknown, wrap):
        orphans = unanchored(unknown, known, wrap)
        if orphans.any():
            values[orphans] = 0.0
            unknown = unknown & ~orphans
            absent = absent | orphans
            if not unknown.any():
                return
    _cascade(values, unknown, absent, wrap)


def _on_free_edge(unknown: np.ndarray, wrap: tuple[bool, bool]) -> bool:
    """Whether an unknown cell sits on a window edge that is not wrapped."""
    wrap_x, wrap_y = wrap
    if not wrap_x and (unknown[:, 0].any() or unknown[:, -1].any()):
        return True
    return not wrap_y and bool(unknown[0].any() or unknown[-1].any())


def unanchored(
    unknown: np.ndarray, known: np.ndarray, wrap: tuple[bool, bool] = (False, False)
) -> np.ndarray:
    """The cells of every 4-connected part of `unknown` that no `known` cell
    touches by a side, parts and touching both joined across a wrapped axis.

    A union-find over row runs: its cost follows the number of runs, where a
    flood outward from the known cells takes one whole-window pass per cell
    of the longest path (measured on a 500 px stroke fed from one end:
    0.2 ms against 7.8 ms; on forty dabs in a 512 window, 1.7 against 4.7).
    """
    h, w = unknown.shape
    wrap_x, wrap_y = wrap
    edges = np.zeros((h, w + 2), dtype=np.int8)
    edges[:, 1:-1] = unknown
    step = np.diff(edges, axis=1)
    rows, starts = np.nonzero(step == 1)
    ends = np.nonzero(step == -1)[1]
    count = len(rows)
    if not count:
        return np.zeros((h, w), dtype=bool)

    # Whether each run holds a cell with a known neighbour.
    near = np.zeros((h, w), dtype=bool)
    near[1:] |= known[:-1]
    near[:-1] |= known[1:]
    near[:, 1:] |= known[:, :-1]
    near[:, :-1] |= known[:, 1:]
    if wrap_x:
        near[:, 0] |= known[:, -1]
        near[:, -1] |= known[:, 0]
    if wrap_y:
        near[0] |= known[-1]
        near[-1] |= known[0]
    near &= unknown
    total = np.zeros((h, w + 1), dtype=np.int64)
    np.cumsum(near, axis=1, out=total[:, 1:])
    anchored = (total[rows, ends] > total[rows, starts]).tolist()

    parent = list(range(count))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(a: int, b: int) -> None:
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    first = np.searchsorted(rows, np.arange(h + 1)).tolist()
    start_of, end_of = starts.tolist(), ends.tolist()
    pairs = [(row - 1, row) for row in range(1, h)]
    if wrap_y and h > 1:
        pairs.append((h - 1, 0))
    for above, below in pairs:
        i, i_end = first[above], first[above + 1]
        j, j_end = first[below], first[below + 1]
        # Two pointers: runs are in column order within a row.
        while i < i_end and j < j_end:
            if start_of[i] < end_of[j] and start_of[j] < end_of[i]:
                join(i, j)
            if end_of[i] <= end_of[j]:
                i += 1
            else:
                j += 1
    if wrap_x and w > 1:
        for row in range(h):
            lo, hi = first[row], first[row + 1] - 1
            if lo < hi and start_of[lo] == 0 and end_of[hi] == w:
                join(lo, hi)

    held = [False] * count
    for i in range(count):
        if anchored[i]:
            held[find(i)] = True
    loose = np.array([not held[find(i)] for i in range(count)], dtype=bool)
    out = np.zeros((h, w + 1), dtype=np.int8)
    np.add.at(out, (rows[loose], starts[loose]), 1)
    np.add.at(out, (rows[loose], ends[loose]), -1)
    return np.cumsum(out, axis=1)[:, :w] > 0


def _cascade(values, unknown, absent, wrap) -> None:
    """Solve at half size, upsample as the first guess, then a few sweeps."""
    h, w, _ = values.shape
    known = ~unknown & ~absent
    if not unknown.any() or not known.any():
        return
    if int(unknown.sum()) <= _COARSEST_UNKNOWNS:
        values[unknown] = values[known].mean(axis=0)
        _relax(values, unknown, absent, COARSE_SWEEPS, COARSE_OMEGA, wrap)
        return
    ch, cw = (h + 1) // 2, (w + 1) // 2
    weight = known.astype(np.float32)
    total = _blocks(values * weight[:, :, None], ch, cw).sum(axis=(1, 3))
    held = _blocks(weight, ch, cw).sum(axis=(1, 3))
    c_known = held > 0
    coarse = np.zeros_like(total)
    coarse[c_known] = total[c_known] / held[c_known][:, None]
    c_unknown = ~c_known & _blocks(unknown, ch, cw).any(axis=(1, 3))
    c_absent = ~c_known & ~c_unknown
    _cascade(coarse, c_unknown, c_absent, wrap)
    guess = _prolong(coarse, (~c_absent).astype(np.float32), h, w)
    values[unknown] = guess[unknown]
    _relax(values, unknown, absent, FINE_SWEEPS, FINE_OMEGA, wrap)


def _blocks(a: np.ndarray, ch: int, cw: int) -> np.ndarray:
    """`a` zero-padded to an even size and cut into 2x2 blocks,
    `(ch, 2, cw, 2, ...)`."""
    h, w = a.shape[:2]
    full = np.zeros((2 * ch, 2 * cw) + a.shape[2:], dtype=a.dtype)
    full[:h, :w] = a
    return full.reshape((ch, 2, cw, 2) + a.shape[2:])


def _prolong(coarse: np.ndarray, weight: np.ndarray, h: int, w: int) -> np.ndarray:
    """`coarse` upsampled bilinearly to `(h, w)`, a coarse cell of zero
    `weight` (an absent one) left out of the mean."""
    ch, cw = weight.shape
    fy = np.clip((np.arange(h) + 0.5) / 2 - 0.5, 0, ch - 1)
    fx = np.clip((np.arange(w) + 0.5) / 2 - 0.5, 0, cw - 1)
    y0 = np.floor(fy).astype(np.int64)
    x0 = np.floor(fx).astype(np.int64)
    y1 = np.minimum(y0 + 1, ch - 1)
    x1 = np.minimum(x0 + 1, cw - 1)
    ty = (fy - y0).astype(np.float32)[:, None]
    tx = (fx - x0).astype(np.float32)[None, :]
    num = np.zeros((h, w, coarse.shape[2]), dtype=np.float32)
    den = np.zeros((h, w), dtype=np.float32)
    for ys, wy in ((y0, 1 - ty), (y1, ty)):
        for xs, wx in ((x0, 1 - tx), (x1, tx)):
            k = weight[ys][:, xs] * (wy * wx)
            num += coarse[ys][:, xs] * k[:, :, None]
            den += k
    den[den == 0] = 1.0
    return num / den[:, :, None]


def _refresh(padded: np.ndarray, wrap: tuple[bool, bool]) -> None:
    """Copy the far edge into the one-cell pad on each wrapped axis."""
    if wrap[0]:
        padded[1:-1, 0] = padded[1:-1, -2]
        padded[1:-1, -1] = padded[1:-1, 1]
    if wrap[1]:
        padded[0, 1:-1] = padded[-2, 1:-1]
        padded[-1, 1:-1] = padded[1, 1:-1]


def _colours(h: int, w: int, wrap: tuple[bool, bool]) -> list[np.ndarray]:
    """Cell classes no two neighbours share: the chessboard's two, unless a
    wrapped axis has odd length, where the last row or column gets its own."""
    yy, xx = np.indices((h, w))
    parity = (yy + xx) & 1
    odd_x = wrap[0] and w % 2 == 1 and w > 1
    odd_y = wrap[1] and h % 2 == 1 and h > 1
    if not (odd_x or odd_y):
        return [parity == 0, parity == 1]
    group = np.zeros((h, w), dtype=np.int64)
    if odd_x:
        group[:, -1] += 1
    if odd_y:
        group[-1, :] += 2
    out = []
    for g in np.unique(group):
        for p in (0, 1):
            cls = (group == g) & (parity == p)
            if cls.any():
                out.append(cls)
    return out


def _relax(values, unknown, absent, sweeps, omega, wrap) -> None:
    """Relax the unknown cells of `values` in place, at most `sweeps` times,
    stopping early once no cell of any channel moves by `TOLERANCE`."""
    h, w, c = values.shape
    present = np.zeros((h + 2, w + 2), dtype=np.float32)
    present[1:-1, 1:-1] = ~absent
    _refresh(present, wrap)
    count = present[:-2, 1:-1] + present[2:, 1:-1] + present[1:-1, :-2] + present[1:-1, 2:]
    live = unknown & (count > 0)
    inverse = np.zeros((h, w), dtype=np.float32)
    inverse[live] = 1.0 / count[live]
    inverse = inverse[:, :, None]
    masks = [
        ((live & cls).astype(np.float32) * omega)[:, :, None]
        for cls in _colours(h, w, wrap)
    ]
    masks = [mask for mask in masks if mask.any()]
    padded = np.zeros((h + 2, w + 2, c), dtype=np.float32)
    inner = padded[1:-1, 1:-1]
    inner[...] = values
    # An absent cell reads as zero and is left out of `count`, so it adds
    # nothing to a neighbour's mean.
    inner[absent] = 0.0
    for done in range(1, sweeps + 1):
        check = done % 4 == 0
        worst = 0.0
        for mask in masks:
            _refresh(padded, wrap)
            total = padded[:-2, 1:-1] + padded[2:, 1:-1]
            total += padded[1:-1, :-2]
            total += padded[1:-1, 2:]
            total *= inverse
            total -= inner
            total *= mask
            inner += total
            if check:
                worst = max(worst, float(np.abs(total).max()))
        if check and worst < TOLERANCE:
            break
    values[unknown] = inner[unknown]
