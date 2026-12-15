"""Exemplar inpainting: fill a hole by copying patches from elsewhere in the image.

Greedy, single-scale, onion-peel (the Criminisi, Perez and Toyama scheme). Each
iteration picks the fill-front pixel whose `P x P` window is best known, finds
the source patch that matches that window's known pixels most closely, and
copies the winner's pixels into the window's unknown ones.

**Copying rather than interpolating is the whole point.** Every value written
already occurs in the source region, so an indexed image stays in its own
palette with nothing requantised, and hard-edged sprite work does not grow the
blended in-between colours a diffusion inpainter would mint.

**Plain arrays in, no `Document`.** `pixels` is `(h, w, C)` uint8 and is what
gets copied; `scoring` is a separate `(h, w, S)` uint8 representation the match
is scored on, defaulting to `pixels` itself. An indexed caller copies indices
and scores on `indexed_scoring`'s RGBA, which takes alpha from the palette's
`opaque_lut` rather than from its `transparent_index`: a palette can carry two
fully transparent entries, and one can duplicate an opaque entry's RGB.

**Deterministic by construction.** The front pixel is the first in raster order
among those tied for most known neighbours, and the winning candidate is the
first in raster order among those tied for lowest SSD. Scores are exact integer
sums, so the chunked scan below picks exactly what one unchunked `argmin` would.
A nonzero `variation` swaps that pick for a seeded random one among the
near-best, the same set an exhaustive scan finds, and reproducible for a given seed.

**The fill order is one of three, and only `inwards` without an axis is the
plain onion peel above.** The others put a distance from the hole's original
centre in front of the known count: `inwards` with an axis takes the front
pixel furthest from the centre line first, so the fill advances from the
sampled sides; `outwards` takes the nearest first, which on a front-driven
fill tunnels to the centre and widens from there rather than literally
starting at it (the centre has no known context to match against). Ties still
go by known count, then raster order. `random` picks uniformly among front
pixels from its own generator, seeded apart from `variation`'s, so the order
never consumes `variation`'s stream and a random order is reproducible for a
seed even at variation 0.

**Candidate scoring is chunked, and that is a memory bound, not a speed trick.**
Scoring a whole search window in one expression materialises an array of
candidates x `P x P` x channels: measured on RGBA at the largest search radius,
that peaked near 1 GB with `P = 7` and 4.5 GB with `P = 15`. The pruned scan
instead takes a bounded number of candidates at a time and carries a running
first-occurrence minimum across chunks. A band fill's matrix scan (below) does
materialise every candidate, once per run, and `MATRIX_BYTES` is its bound.

**The scan is pruned, and the result is the same as scoring everything.** Each
chunk scores every candidate on a sparse subset of the target's known pixels
first, then the rest only for candidates whose partial sum is not already
above a bound: the best full score so far, or with `variation` that score plus
its percentage. Every bound is that threshold for some real candidate's full
score, so it is never below the threshold of the true best; a partial SSD never
exceeds the full one, so nothing pruned could have been the pick or in the
near-best set, and pruning on strictly greater keeps ties. The first bound comes from a full score
of a strided sample of the window's valid candidates; the pick still comes from
the raster-order scan. Pruning discards less than it looks like it should: of
the candidates of a default band fill, 22% survived the first stage on a 64x64
hole in a 512x512 noisy gradient, and around a 300x300 hole in 5000x5000, 56%
on that gradient, 46% posterised and all of them on a flat colour, where
every candidate ties. So the first stage is made cheap rather than relied on:
for each subset position it reads one slice of the image covering every
window position of the chunk's rows, valid or not, and only the survivors'
remaining positions are gathered. Measured about 3x faster than a gather for
both stages on a 64x64 hole in 2048x2048 at search radius 64 and 256.

**A band fill scores every candidate with two matrix products instead.** With
`search_radius` None the candidates never change during a run (filled pixels
never become source), so their patches are gathered once into an `(N, P*P*S)`
float32 matrix `C`, with `C*C` beside it. For a target with known-pixel mask
`m` and values `t`, each candidate's SSD is `(C*C) @ m - 2 C @ (t*m) +
sum(t*t*m)`: no pruning and no access to the image, and the matrix products
spread over numpy's BLAS threads. It is exact: every term is a non-negative
integer, and a product covers at most `MATRIX_GROUP` (256) columns, so every
partial sum stays under 2^24 (256 x 255^2 = 16,646,400) and float32 holds it
exactly in any summation order; wider patches add their column groups in
int64. The pick is `argmin` over rows in raster order, or the seeded pick
among the same near-best set, so the result is byte-identical to the scan's.
Measured on a 300x300 hole in a 5000x5000 image at the default band, about
11x faster at four BLAS threads and 5x at one. The two matrices are capped at
`MATRIX_BYTES`; a fill with more candidates than that (a very wide band, or a
large patch) runs the pruned scan.

**No edge policy.** Candidates are top-left positions on the grid of patches
that fit the canvas, so they lie inside it by construction, and a target window
that overhangs the canvas is clipped: positions past the edge are neither
scored nor written. Every edge
policy would be wrong as source content (a clamped edge repeats a pixel, a
transparent pad invents a hole), so there is none to import.

**Cancellation is the caller's to catch.** `progress.report` raises `Cancelled`,
as does `check_cancelled` when a preview's result has gone stale, and this
module lets either unwind: `pixels` is the caller's working copy and is left
part-filled, which the caller discards. Both are consulted once per fill step
and again between the chunks of a long candidate search, which repeats the
step's `done` count rather than advancing it; `check_cancelled` also runs
between the per-offset gathers that build a band fill's candidate matrix. The
build does not report, so a Cancel pressed during it lands at the first step,
under a second later at the budget's limit.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from daubed.core.palette import Palette
from daubed.core.progress import NULL_PROGRESS, Progress, check_cancelled
from daubed.core.rasterise import dilate_mask_square, erode_mask_square

#: Odd sizes only, so a patch has a centre pixel.
PATCH_SIZE_RANGE = (3, 15)
DEFAULT_PATCH_SIZE = 7

#: Chebyshev distance, in pixels, between a target patch's centre and the
#: centres of the candidates scored against it.
SEARCH_RADIUS_RANGE = (1, 512)
DEFAULT_SEARCH_RADIUS = 64

#: Candidate values scored per pass, so a pass's int32 working array stays near
#: 16 MB whatever the search window, patch size or channel count. A fixed
#: candidate count would not: at `P = 15` it cost four times what it does at 7.
CHUNK_ELEMENTS = 1 << 22

#: Every Nth known position of the target is scored first, for every candidate;
#: the rest only for candidates that partial sum has not already ruled out.
PRUNE_STRIDE = 8

#: Every Nth valid candidate of the search window, in raster order, is scored
#: in full before the scan, so the first chunk already has a bound to prune on.
SEED_STRIDE = 16

#: Bytes a band fill's two candidate matrices may take; a fill over it runs the
#: pruned scan instead. At patch 7 on RGBA that is about 340,000 candidates.
MATRIX_BYTES = 512 << 20

#: Columns per matrix product: 256 x 255^2 is under 2^24, so every float32
#: partial sum of one product is an exact integer in any summation order.
MATRIX_GROUP = 256

#: A band fill builds the matrix only for a hole of at least this many patch
#: areas: a few-step fill of a small scratch under a wide band scans faster
#: than it builds (6x6 under a 240-pixel band measured 0.3 s against 0.12 s).
MATRIX_MIN_PATCHES = 2

ORDERS = ("inwards", "outwards", "random")
AXES = (None, "x", "y")

#: Percent above the best score a varied pick may still take.
VARIATION_RANGE = (0, 100)
DEFAULT_VARIATION = 0

SEED_RANGE = (0, 99999)
DEFAULT_SEED = 1


class NoSourcePatch(ValueError):
    """There is no fully-known source patch to copy from."""


def indexed_scoring(indices: np.ndarray, palette: Palette) -> np.ndarray:
    """The RGBA an indexed image is scored on: palette RGB, alpha 0 or 255.

    Alpha comes from `opaque_lut`, never `transparent_index`, which names only
    the lowest of possibly several transparent entries. A transparent entry
    scores as all zeros whatever RGB it carries, so any two transparent indices
    match each other exactly. The RGB is only ever scored on; what an indexed
    fill copies is the index.
    """
    if indices.ndim == 3:
        indices = indices[:, :, 0]
    lut = np.zeros((len(palette.opaque_lut), 4), dtype=np.uint8)
    opaque = palette.opaque_lut
    lut[opaque, :3] = palette.lut_straight[opaque, :3]
    lut[opaque, 3] = 255
    return lut[indices]


def inpaint(
    pixels: np.ndarray,
    hole: np.ndarray,
    source: np.ndarray,
    *,
    scoring: np.ndarray | None = None,
    patch_size: int = DEFAULT_PATCH_SIZE,
    search_radius: int | None = DEFAULT_SEARCH_RADIUS,
    progress: Progress = NULL_PROGRESS,
    chunk_rows: int | None = None,
    variation: int = 0,
    seed: int = 0,
    sample: np.ndarray | None = None,
    order: str = "inwards",
    axis: str | None = None,
    matrix_bytes: int = MATRIX_BYTES,
) -> int:
    """Fill every `hole` pixel of `pixels` in place; return how many were filled.

    `source` marks the pixels a candidate patch may be taken from; a candidate
    must lie wholly inside `source & ~hole`. `hole` itself is not modified.
    `sample`, when given, narrows that further: a candidate must also overlap
    it, i.e. have its centre within half a patch of a `sample` pixel, so a
    sample region thinner than a patch still offers candidates.

    `search_radius` None searches every candidate at every step rather than a
    window around the fill front; a caller restricting `sample` passes that.
    `order` and `axis` choose the fill order (module docstring).
    When `scoring` is given it is updated in place alongside `pixels`, so a
    filled pixel scores as what was copied into it.

    `chunk_rows` is how many candidates are scored per pass, derived from
    `CHUNK_ELEMENTS` when None. It applies to the pruned scan only: a fill with
    `search_radius` None whose candidate matrices fit `matrix_bytes` scores
    every candidate in one bounded call per step instead (module docstring).

    `variation` is a percentage: above 0, each step copies a candidate chosen
    by `seed` from all of those scoring within that much of the best, rather
    than the first best one. When the best is an exact match only the exact
    matches qualify, so a flat area varies without growing a mismatched edge.

    Raises `NoSourcePatch` when no candidate exists at all, or when a fill-front
    pixel has none within `search_radius`.
    """
    _validate(pixels, hole, source, scoring, patch_size, search_radius, chunk_rows)
    if sample is not None and (sample.dtype != np.bool_ or sample.shape != hole.shape):
        raise ValueError(
            f"sample must be a {hole.shape} bool mask, got {sample.shape} {sample.dtype}"
        )
    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS}, got {order!r}")
    if axis not in AXES:
        raise ValueError(f"axis must be one of {AXES}, got {axis!r}")
    if not VARIATION_RANGE[0] <= variation <= VARIATION_RANGE[1]:
        raise ValueError(f"variation must be in {VARIATION_RANGE}, got {variation}")
    if matrix_bytes < 0:
        raise ValueError(f"matrix_bytes must be at least 0, got {matrix_bytes}")
    if scoring is None:
        scoring = pixels
    if chunk_rows is None:
        chunk_rows = max(1, CHUNK_ELEMENTS // (scoring.shape[2] * patch_size * patch_size))
    # Variation 0 is the deterministic first-best pick, whatever the seed.
    rng = np.random.default_rng(seed) if variation else None
    hole = hole.copy()
    total = int(hole.sum())
    if total == 0:
        return 0

    height, width = hole.shape
    half = patch_size // 2
    if height < patch_size or width < patch_size:
        raise NoSourcePatch("the image is smaller than one patch")
    # Fixed for the whole run: filled pixels never become source.
    valid = source_candidates(hole, source, sample, patch_size)
    if not valid.any():
        raise NoSourcePatch("no patch lies wholly inside the source region")
    valid_rows = np.flatnonzero(valid.any(axis=1))
    valid_cols = np.flatnonzero(valid.any(axis=0))
    valid_bounds = (
        int(valid_rows[0]),
        int(valid_rows[-1]) + 1,
        int(valid_cols[0]),
        int(valid_cols[-1]) + 1,
    )
    matrix = None
    if search_radius is None and total >= MATRIX_MIN_PATCHES * patch_size * patch_size:
        count = int(np.count_nonzero(valid))
        if _CandidateMatrix.nbytes(count, patch_size, scoring.shape[2]) <= matrix_bytes:
            matrix = _CandidateMatrix(scoring, valid, patch_size)

    ys, xs = np.nonzero(hole)
    bbox = [int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1]
    # A copy: `_shrink_bbox` rewrites `bbox` in place, and the order key must not move.
    fill_order = _FillOrder(order, axis, tuple(bbox), patch_size, seed)
    filled = 0

    def poll() -> None:
        # Mid-search, so `filled` is the count before this step, reported again.
        check_cancelled()
        progress.report(filled, total)

    while filled < total:
        # A preview worker's stale fill stops here; a no-op outside `cancel_scope`.
        check_cancelled()
        cy, cx = _pick_front_pixel(hole, bbox, half, fill_order)
        target = _Target(scoring, hole, cy, cx, half)
        if matrix is not None:
            by, bx = matrix.best(target, variation, rng)
        else:
            by, bx = _best_candidate(
                scoring, valid, target, search_radius, chunk_rows, variation, rng, valid_bounds,
                poll,
            )
        fy, fx = target.fill_offsets
        dest_y, dest_x = target.rows[fy], target.cols[fx]
        pixels[dest_y, dest_x] = pixels[by + fy, bx + fx]
        if scoring is not pixels:
            scoring[dest_y, dest_x] = scoring[by + fy, bx + fx]
        hole[dest_y, dest_x] = False
        filled += fy.size
        _shrink_bbox(hole, bbox)
        progress.report(filled, total)
    return filled


def source_candidates(
    hole: np.ndarray, source: np.ndarray, sample: np.ndarray | None, patch_size: int
) -> np.ndarray:
    """Which top-left positions `inpaint` may copy a patch from: the patch
    lies wholly inside `source & ~hole` and, given `sample`, overlaps it.

    One cell per patch position, `(h - patch_size + 1, w - patch_size + 1)`;
    an image smaller than one patch answers an empty grid. The one predicate
    `inpaint` runs on, so a caller asking up front cannot disagree with it.
    """
    height, width = hole.shape
    half = patch_size // 2
    if height < patch_size or width < patch_size:
        return np.zeros((max(0, height - 2 * half), max(0, width - 2 * half)), dtype=bool)
    valid = erode_mask_square(source & ~hole, half)[half : height - half, half : width - half]
    if sample is not None:
        valid &= dilate_mask_square(sample, half)[half : height - half, half : width - half]
    return valid


def _validate(pixels, hole, source, scoring, patch_size, search_radius, chunk_rows) -> None:
    if pixels.ndim != 3 or pixels.dtype != np.uint8:
        raise ValueError(f"pixels must be (h, w, C) uint8, got {pixels.shape} {pixels.dtype}")
    shape = pixels.shape[:2]
    for name, mask in (("hole", hole), ("source", source)):
        if mask.dtype != np.bool_ or mask.shape != shape:
            raise ValueError(f"{name} must be a {shape} bool mask, got {mask.shape} {mask.dtype}")
    if scoring is not None and (
        scoring.ndim != 3 or scoring.dtype != np.uint8 or scoring.shape[:2] != shape
    ):
        raise ValueError(f"scoring must be {shape} x S uint8, got {scoring.shape} {scoring.dtype}")
    low, high = PATCH_SIZE_RANGE
    if patch_size % 2 == 0 or not low <= patch_size <= high:
        raise ValueError(f"patch_size must be odd and within {low}..{high}, got {patch_size}")
    low, high = SEARCH_RADIUS_RANGE
    if search_radius is not None and not low <= search_radius <= high:
        raise ValueError(f"search_radius must be within {low}..{high}, got {search_radius}")
    if chunk_rows is not None and chunk_rows < 1:
        raise ValueError(f"chunk_rows must be at least 1, got {chunk_rows}")


def _shrink_bbox(hole: np.ndarray, bbox: list[int]) -> None:
    """Tighten `bbox` (y0, y1, x0, x1) around what is left of `hole`, reading
    only inside it: the hole only ever shrinks."""
    y0, y1, x0, x1 = bbox
    window = hole[y0:y1, x0:x1]
    rows = np.flatnonzero(window.any(axis=1))
    if rows.size == 0:
        bbox[:] = [y0, y0, x0, x0]
        return
    cols = np.flatnonzero(window.any(axis=0))
    bbox[:] = [y0 + int(rows[0]), y0 + int(rows[-1]) + 1, x0 + int(cols[0]), x0 + int(cols[-1]) + 1]


class _FillOrder:
    """Which front pixel goes next: the key is fixed by the hole's bbox at the
    start of the run, in doubled coordinates so a centre has no half-pixel."""

    def __init__(self, order: str, axis: str | None, bbox: tuple, patch_size: int, seed: int):
        self.order, self.axis = order, axis
        y0, y1, x0, x1 = bbox
        self.centre_y2, self.centre_x2 = y0 + y1 - 1, x0 + x1 - 1
        # A known count is at most P*P, so this keeps the key ahead of it.
        self.scale = patch_size * patch_size + 1
        # Front pixels sit at most one outside the initial bbox.
        corners_y = np.array([y0 - 1, y1])
        corners_x = np.array([x0 - 1, x1])
        self.kmax = int(self.key(corners_y[:, None], corners_x[None, :]).max())
        self.rng = np.random.default_rng((seed, 1)) if order == "random" else None

    def key(self, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
        """Distance from the centre, in doubled pixels, over absolute coordinates."""
        dy = np.abs(2 * ys.astype(np.int64) - self.centre_y2)
        dx = np.abs(2 * xs.astype(np.int64) - self.centre_x2)
        # One axis broadcasts against the front's shape in `priority`.
        if self.axis == "x":
            return dx
        if self.axis == "y":
            return dy
        return dy * dy + dx * dx

    def priority(self, front: np.ndarray, counts: np.ndarray, fy0: int, fx0: int) -> np.ndarray:
        """Per front pixel a value of 0 or more, highest goes first; -1 off the front."""
        if self.order == "inwards" and self.axis is None:
            return np.where(front, counts, -1)
        rows = np.arange(fy0, fy0 + front.shape[0])[:, None]
        cols = np.arange(fx0, fx0 + front.shape[1])[None, :]
        key = self.key(rows, cols)
        if self.order == "outwards":
            key = self.kmax - key
        return np.where(front, key * self.scale + counts.astype(np.int64), -1)


def _pick_front_pixel(
    hole: np.ndarray, bbox: list[int], half: int, order: _FillOrder | None = None
) -> tuple[int, int]:
    """The known pixel bordering the hole that `order` puts first: by default
    the one with the most known pixels in its patch window, first in raster
    order among ties."""
    height, width = hole.shape
    y0, y1, x0, x1 = bbox
    # One pixel past the hole's bbox holds the whole front.
    fy0, fy1 = max(0, y0 - 1), min(height, y1 + 1)
    fx0, fx1 = max(0, x0 - 1), min(width, x1 + 1)
    sub_hole = hole[fy0:fy1, fx0:fx1]
    front = dilate_mask_square(sub_hole, 1) & ~sub_hole

    # Known counts need `half` more context; past the canvas counts as unknown.
    padded = np.zeros((fy1 - fy0 + 2 * half, fx1 - fx0 + 2 * half), dtype=bool)
    ry0, ry1 = max(0, fy0 - half), min(height, fy1 + half)
    rx0, rx1 = max(0, fx0 - half), min(width, fx1 + half)
    oy, ox = ry0 - (fy0 - half), rx0 - (fx0 - half)
    padded[oy : oy + ry1 - ry0, ox : ox + rx1 - rx0] = ~hole[ry0:ry1, rx0:rx1]
    counts = box_sum(padded, 2 * half + 1)

    if order is not None and order.rng is not None:
        candidates = np.flatnonzero(front)
        if candidates.size == 0:
            raise NoSourcePatch("the hole has no known pixel bordering it")
        flat = int(candidates[order.rng.integers(candidates.size)])
    else:
        if order is None:
            priority = np.where(front, counts, -1)
        else:
            priority = order.priority(front, counts, fy0, fx0)
        flat = int(np.argmax(priority))
        if priority.flat[flat] < 0:
            raise NoSourcePatch("the hole has no known pixel bordering it")
    row, col = divmod(flat, fx1 - fx0)
    return fy0 + row, fx0 + col


def box_sum(mask: np.ndarray, size: int) -> np.ndarray:
    """Sum of `mask` over every `size x size` window, valid positions only."""
    integral = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), dtype=np.int32)
    np.cumsum(np.cumsum(mask, axis=0, dtype=np.int32), axis=1, out=integral[1:, 1:])
    return (
        integral[size:, size:]
        - integral[:-size, size:]
        - integral[size:, :-size]
        + integral[:-size, :-size]
    )


class _Target:
    """The `P x P` window centred on a front pixel, clipped to the canvas."""

    def __init__(self, scoring: np.ndarray, hole: np.ndarray, cy: int, cx: int, half: int):
        height, width = hole.shape
        rows = np.arange(cy - half, cy + half + 1)
        cols = np.arange(cx - half, cx + half + 1)
        inside = ((rows >= 0) & (rows < height))[:, None] & ((cols >= 0) & (cols < width))[None, :]
        self.rows = np.clip(rows, 0, height - 1)
        self.cols = np.clip(cols, 0, width - 1)
        window_hole = hole[np.ix_(self.rows, self.cols)]
        self.known_offsets = np.nonzero(inside & ~window_hole)
        self.fill_offsets = np.nonzero(inside & window_hole)
        ky, kx = self.known_offsets
        # (S, k); the scans take it transposed, one row per known position.
        self.known_values = scoring[self.rows[ky], self.cols[kx]].T.astype(np.int32)
        self.cy, self.cx, self.half = cy, cx, half


class _CandidateMatrix:
    """Every candidate patch of a band fill, one float32 row each, scored
    against a target by matrix-vector products (module docstring)."""

    @staticmethod
    def nbytes(count: int, patch_size: int, channels: int) -> int:
        """What the two matrices for `count` candidates take."""
        return 2 * count * patch_size * patch_size * channels * 4

    def __init__(self, scoring: np.ndarray, valid: np.ndarray, patch_size: int):
        # Raster order, so `argmin` keeps the first of a tie as the scan does.
        ys, xs = np.nonzero(valid)
        self.shape = (patch_size, patch_size, scoring.shape[2])
        values = np.empty((ys.size, *self.shape), dtype=np.float32)
        for oy in range(patch_size):
            for ox in range(patch_size):
                # The one long stretch before the first step on a large band.
                check_cancelled()
                values[:, oy, ox] = scoring[ys + oy, xs + ox]
        self.ys, self.xs = ys, xs
        self.values = values.reshape(ys.size, -1)
        self.squares = self.values * self.values

    def best(
        self, target: _Target, variation: int, rng: np.random.Generator | None
    ) -> tuple[int, int]:
        """What `_best_candidate` picks for a band fill, from the same exact scores."""
        ky, kx = target.known_offsets
        mask = np.zeros(self.shape, dtype=np.float32)
        mask[ky, kx] = 1.0
        want = np.zeros(self.shape, dtype=np.float32)
        want[ky, kx] = target.known_values.T
        mask, want = mask.reshape(-1), want.reshape(-1)
        # sum((c - t)^2) over known = sum(c^2 m) - 2 sum(c t m) + sum(t^2 m).
        known = target.known_values.astype(np.int64)
        scores = np.full(self.ys.size, int((known * known).sum()), dtype=np.int64)
        for g0 in range(0, mask.size, MATRIX_GROUP):
            part = slice(g0, g0 + MATRIX_GROUP)
            if not mask[part].any():
                continue
            scores += (self.squares[:, part] @ mask[part]).astype(np.int64)
            scores -= 2 * (self.values[:, part] @ want[part]).astype(np.int64)
        index = int(np.argmin(scores))
        if rng is None:
            return int(self.ys[index]), int(self.xs[index])
        best = int(scores[index])
        # The scan's near-best set, in the same raster order, so the seed picks the same patch.
        near = np.flatnonzero(scores <= best + best * variation // 100)
        pick = int(near[rng.integers(near.size)])
        return int(self.ys[pick]), int(self.xs[pick])


def _ssd(scoring, ys, xs, ky, kx, ref) -> np.ndarray:
    """Exact int64 SSD of each candidate (ys[i], xs[i]) over positions (ky, kx); `ref` is (k, S).

    One gather through the flattened image: a fancy index through a sliding
    window view takes four index arrays and measured several times slower."""
    width = scoring.shape[1]
    index = (ys[:, None] + ky[None, :]) * width + (xs[:, None] + kx[None, :])
    block = scoring.reshape(-1, scoring.shape[2]).take(index, axis=0).astype(np.int32)
    block -= ref
    # int32 holds it for every caller's scoring (at most RGBA): 15 x 15 x 4 x 255^2 < 2^26.
    return np.einsum("ijk,ijk->i", block, block).astype(np.int64)


def _head_scores(scoring, r0, r1, x0, x1, ky, kx, ref) -> np.ndarray:
    """Partial SSD over positions (ky, kx) of every candidate in rows r0..r1,
    columns x0..x1, one slice of the image per position rather than a gather."""
    scores = np.zeros((r1 - r0, x1 - x0), dtype=np.int32)
    for j in range(ky.size):
        block = scoring[r0 + ky[j] : r1 + ky[j], x0 + kx[j] : x1 + kx[j]].astype(np.int32)
        block -= ref[j]
        # einsum over the channel axis measured twice as fast as a `sum`.
        scores += np.einsum("ijk,ijk->ij", block, block)
    return scores


def _best_candidate(
    scoring: np.ndarray,
    valid: np.ndarray,
    target: _Target,
    radius: int | None,
    chunk_rows: int,
    variation: int = 0,
    rng: np.random.Generator | None = None,
    valid_bounds: tuple[int, int, int, int] | None = None,
    poll: Callable[[], None] | None = None,
) -> tuple[int, int]:
    """Top-left of the lowest-SSD valid candidate within `radius`, scanned in
    raster order in chunks, keeping the first of any tie. With `rng`, a random
    one of those scoring within `variation` percent of the lowest instead.
    A None `radius` scans `valid_bounds`, the bounding box of every candidate.

    Pruned, with the same result as scoring everything (module docstring).

    The windowed scan, and a band fill over `inpaint`'s `matrix_bytes` or on
    a small hole; any other band fill takes `_CandidateMatrix.best`, which has
    no chunks and no `poll`.

    `poll` is called before every chunk but the first of the seeding pass and
    the first of the scan, and may raise `Cancelled`: one unpruned search at a
    radius near 500 on a 1024x1024 layer measured up to 0.8 s at patch size 7
    and 1.9 s at 15 before the first stage read by slices (about 3x faster
    since), too long a wait for a Cancel. A search that is one chunk
    of each never calls it, so a small fill reports exactly once per step."""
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
    ref = target.known_values.T
    head = np.zeros(ky.size, dtype=bool)
    head[::PRUNE_STRIDE] = True
    first = (ky[head], kx[head], ref[head])
    rest = (ky[~head], kx[~head], ref[~head])

    def limit_of(score: int) -> int:
        return score + score * variation // 100

    # Each bound is a real candidate's threshold, never below the true best's, so
    # nothing pruned against it is in the final near-best set. The pick never comes from here.
    bound = None
    window = valid[y0:y1, x0:x1]
    seeds = np.flatnonzero(window)[::SEED_STRIDE]
    for s0 in range(0, seeds.size, chunk_rows):
        if poll is not None and s0:
            poll()
        sy, sx = np.divmod(seeds[s0 : s0 + chunk_rows], x1 - x0)
        low = limit_of(int(_ssd(scoring, sy + y0, sx + x0, ky, kx, ref).min()))
        bound = low if bound is None else min(bound, low)

    rows_per_chunk = max(1, chunk_rows // (x1 - x0))
    best_score = None
    best = (0, 0)
    # Only a varied pick keeps scores, and only of candidates that survived the bound.
    kept: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for r0 in range(y0, y1, rows_per_chunk):
        if poll is not None and r0 != y0:
            poll()
        r1 = min(y1, r0 + rows_per_chunk)
        ok = window[r0 - y0 : r1 - y0]
        if not ok.any():
            continue
        # Every window position of these rows, valid or not; only valid ones go on.
        partial = _head_scores(scoring, r0, r1, x0, x1, *first)
        if bound is not None:
            # A partial sum is a lower bound on the full one; an equal one may still tie.
            ok = ok & (partial <= bound)
        found_y, found_x = np.nonzero(ok)
        if found_y.size == 0:
            continue
        scores = partial[found_y, found_x].astype(np.int64)
        found_y += r0
        found_x += x0
        scores += _ssd(scoring, found_y, found_x, *rest)
        if rng is not None:
            kept.append((scores, found_y.astype(np.int32), found_x.astype(np.int32)))
        index = int(np.argmin(scores))
        # Strict: an equal score in a later chunk is a later raster position.
        if best_score is None or scores[index] < best_score:
            best_score = scores[index]
            best = (int(found_y[index]), int(found_x[index]))
            low = limit_of(int(best_score))
            bound = low if bound is None else min(bound, low)
    if best_score is None:
        raise NoSourcePatch(f"no source patch within {radius} of ({target.cx}, {target.cy})")
    if rng is None:
        return best
    # Chunks run in row order and `nonzero` is row-major, so `near` is in raster
    # order whatever the chunk size and the seed picks the same patch.
    scores = np.concatenate([chunk[0] for chunk in kept])
    limit = limit_of(int(best_score))
    near = np.flatnonzero(scores <= limit)
    pick = int(near[rng.integers(near.size)])
    return (
        int(np.concatenate([chunk[1] for chunk in kept])[pick]),
        int(np.concatenate([chunk[2] for chunk in kept])[pick]),
    )


__all__ = [
    "AXES",
    "CHUNK_ELEMENTS",
    "DEFAULT_PATCH_SIZE",
    "DEFAULT_SEARCH_RADIUS",
    "DEFAULT_SEED",
    "DEFAULT_VARIATION",
    "MATRIX_BYTES",
    "PATCH_SIZE_RANGE",
    "SEARCH_RADIUS_RANGE",
    "SEED_RANGE",
    "VARIATION_RANGE",
    "ORDERS",
    "NoSourcePatch",
    "box_sum",
    "indexed_scoring",
    "inpaint",
    "source_candidates",
]
