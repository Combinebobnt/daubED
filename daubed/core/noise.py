"""Deterministic noise fields, anchored to document coordinates.

**Everything here is a pure function of absolute document coordinates**, never
of the region being rendered. That is the one invariant the callers rest on,
and it buys three things at once: a selection renders the same pixels as the
matching sub-window of a whole-canvas render, a tiled render is bit-identical
to a serial one, and two overlapping brush dabs agree about the pixel they
share. The failure mode when it is broken is not an error, it is a field that
crawls as the selection moves or a seam at a tile boundary, so a function here
takes the coordinates it is asked about rather than deriving them from an
array's own shape.

`position_hash` is the cheap 0..255 lattice value the Spray tool's scatter and
the Clouds generator both want. It lives here rather than in `tools/spray.py`
because a generator effect and a brush dab need the same deterministic
per-position value, and a second copy of the constants would be a second
sequence that only diverges once somebody tunes one of them.

`cloud_field` defaults to fractal Value noise: several octaves of that
lattice, bilinearly interpolated with a smoothstep fade and summed with
geometrically decaying weights. Value/fBm keeps the original arithmetic.

Perlin interpolates dot products with unit gradients on a square lattice.
Its quintic fade keeps the second derivative continuous across cells.

Simplex sums radial contributions from three unit gradients on a skewed
triangular lattice. The rectangular wrapping used by the other bases does
not apply to that lattice, so Simplex ignores `tileable` before any snapping.

Cells shades by distance to the nearest feature point (F1). Cell edges
uses F2-F1, which is dark at the boundary where two points are equally
near. Centring jitter in 60% of each cell gives more regular cells than full
jitter, but is exact with a 3x3 search. Both this and full jitter with 5x5
matched a 7x7 oracle for F1 and F2, bit-for-bit on 512x512 at three seeds.

Gradient and cell bases translate each octave by an independently seeded
offset in lattice units. Otherwise gradient lattices share coarse vertices
at every finer octave, pinning turbulence and ridged to grid intersections.

Turbulence folds each signed octave by magnitude. Ridged squares one minus
that magnitude and sums the results with the usual weights. It does not
feed values forward into finer weights: fixed weights keep the contrast
stretch analytic.

**Two hash families live here on purpose.** Spray's scatter and the Clouds
lattice want a cheap 0..255 value per position and nothing more, which is
`position_hash`. Film-grain perturbation wants a full 32-bit uniform with
published golden vectors and a gaussian built from four of them, which is
`hash32` and `gauss_grid`. Cell points and octave offsets use `hash32_grid`
too: eight bits of phase would quantise positions to whole pixels at a
256 px cell size. The cheap hash still suffices for lattice values and
gradient direction indices.

`hash32` is FNV-1a over four 32-bit words followed by MurmurHash3's `fmix32`,
and `gauss_grid` sums four of its uniforms and rescales: Irwin-Hall with N=4,
unit variance, support exactly plus or minus 3.4641 and excess kurtosis -0.3.
**The bounded support is a named qualitative property, not an accident**: it
is why this grain has no rare isolated bright or black specks the way an
unbounded normal would.

The algorithm for those three is from the author's own Paint.NET plugin,
dedicated to the public domain under CC0-1.0.

**Why the contrast stretch is analytic rather than measured off the pixels.**
Dividing the weighted octave sum by its weight sum keeps the field inside
0..1 but nowhere near spanning it: a weighted sum only reaches an end when
every octave reaches it at once, so at scale 32 and roughness 50 the practical
range is about 0.15..0.85 and the result reads as low-contrast grey mush.
Normalising against the rendered region's own min and max would fix that and
break the anchoring invariant above at the same time, invisibly: the field
would then depend on which rectangle was being drawn. Instead, estimate the
normalised field's mean and variance from the octave moments (M, V) and
the weights: M and `sum(w**2) * V / sum(w)**2`, assuming independent octaves.
Map the window from `M - lo*sigma` to `M + hi*sigma` onto 0..1 and clip.
Value/fBm uses 0.5 and a symmetric two-sigma window as before; skewed
distributions can use different multipliers on either side.

**`tileable` snaps each octave's frequency** so a whole number of lattice
cells spans the document on each axis, then wraps the lattice coordinates
modulo that count. Two honest consequences, both surfaced in the option's own
tooltip: rounding the period nudges the effective Scale, and the field wraps
at the *canvas* edge, so a selection is not itself a tile.

Qt-free, like the rest of `core/`.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from daubed.core.geometry import Rect, Size

#: Odd, large, unrelated primes, mixed the way a small integer hash usually
#: is. Not cryptographic: the only properties this needs are "deterministic"
#: and "looks like noise", and a hash is enough for either.
HASH_X = np.int64(374761393)
HASH_Y = np.int64(668265263)
HASH_MULT = np.int64(1274126177)

#: Past eight octaves the cells are sub-pixel and contribute nothing but a
#: cost, so the ramp stops there however large Scale is.
MAX_OCTAVES = 8

#: The variance of one smoothstep-interpolated value-noise octave, which is
#: scale-independent. Measured over 2048x2048 samples at scales 8, 16, 32 and
#: 64: 0.046204, 0.045988, 0.045674, 0.045700, against the closed form
#: `(1 - 2*E[u] + 2*E[u^2])**2 / 12` with `u = smoothstep(t)`, which is
#: `(26/35)**2 / 12 = 0.0459864`. Written in rather than derived at import,
#: since deriving 1/12 from the corner distribution alone would be wrong:
#: smoothstep interpolation narrows it by a factor of about 0.55.
VARIANCE_PER_OCTAVE = 0.0459864

BASIS_VALUE = "value"
BASIS_PERLIN = "perlin"
BASIS_SIMPLEX = "simplex"
BASIS_CELLS = "cells"
BASIS_CELL_EDGES = "cell_edges"

FRACTAL_FBM = "fbm"
FRACTAL_TURBULENCE = "turbulence"
FRACTAL_RIDGED = "ridged"

_ANGLES = np.arange(256, dtype=np.float64) * (np.pi / 128.0)
_GRAD_X = np.cos(_ANGLES)
_GRAD_Y = np.sin(_ANGLES)
_SQRT2 = np.sqrt(2.0)
_SIMPLEX_SKEW = (np.sqrt(3.0) - 1.0) / 2.0
_SIMPLEX_UNSKEW = (3.0 - np.sqrt(3.0)) / 6.0
# Raw unit-gradient peak 0.01007966 across seeds 13..16 at 2, 4, 16 and 64 px.
_SIMPLEX_GAIN = 99.2
_CELL_JITTER = 0.6

#: (Mean, variance, low/high sigma multipliers) for the shaped single octave.
#: New moments measured at 16 px on 1024x1024, seeds 13..16. The 4 and 64 px
#: (2048x2048 at 64 px) averages were close, but 2 px samples only four
#: lattice phases per square cell. Perlin turbulence variance then ranged
#: from .0291 to .0457 across seeds, vs .0307 to .0312 at 16 px. That is
#: phase sensitivity, not a bias a frequency-only fit would eliminate.
#: With 16 seeds, the new bases' mean contrast (std) at 2 vs 32 px differed
#: by at most .006 with one octave; both tails were present down to 2 px.
#: These windows keep both tails populated at 32 px and roughness 0/50/100.
OCTAVE_MOMENTS = {
    (BASIS_VALUE, FRACTAL_FBM): (0.5, VARIANCE_PER_OCTAVE, 2.0, 2.0),
    (BASIS_VALUE, FRACTAL_TURBULENCE): (0.3594, 0.0573, 1.63, 2.10),
    (BASIS_VALUE, FRACTAL_RIDGED): (0.4677, 0.0826, 1.75, 1.92),
    (BASIS_PERLIN, FRACTAL_FBM): (0.4999, 0.0233, 2.0, 2.0),
    (BASIS_PERLIN, FRACTAL_TURBULENCE): (0.2494, 0.0310, 1.53, 2.20),
    (BASIS_PERLIN, FRACTAL_RIDGED): (0.5944, 0.0600, 2.0, 1.76),
    (BASIS_SIMPLEX, FRACTAL_FBM): (0.5000, 0.0727, 1.85, 1.85),
    (BASIS_SIMPLEX, FRACTAL_TURBULENCE): (0.4672, 0.0724, 1.85, 1.85),
    (BASIS_SIMPLEX, FRACTAL_RIDGED): (0.3563, 0.0865, 1.34, 2.13),
    (BASIS_CELLS, FRACTAL_FBM): (0.4018, 0.0268, 2.0, 2.0),
    (BASIS_CELLS, FRACTAL_TURBULENCE): (0.3084, 0.0506, 1.50, 2.18),
    (BASIS_CELLS, FRACTAL_RIDGED): (0.5289, 0.0786, 2.0, 1.77),
    (BASIS_CELL_EDGES, FRACTAL_FBM): (0.2996, 0.0453, 1.54, 2.12),
    (BASIS_CELL_EDGES, FRACTAL_TURBULENCE): (0.5052, 0.0866, 1.81, 1.80),
    (BASIS_CELL_EDGES, FRACTAL_RIDGED): (0.3314, 0.0913, 1.26, 2.10),
}


def position_hash(x: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """A deterministic 0..255 value per `(x, y)`, mixed with `seed`.

    Vectorised, and document-anchored like `core/stamp.py`'s Bayer matrix:
    called with the document coordinates of the field's own top-left corner,
    never with coordinates relative to a dab or a tile, so two callers that
    overlap agree about the same pixel.
    """
    h = x * HASH_X + y * HASH_Y + np.int64(seed)
    h = (h ^ (h >> np.int64(13))) * HASH_MULT
    h = h ^ (h >> np.int64(16))
    return h & np.int64(0xFF)


def octave_count(scale: int) -> int:
    """How many octaves a field at `scale` uses: halve the base cell until it
    is under 2 px, capped at `MAX_OCTAVES` and never below one."""
    count = 1
    cell = float(scale)
    while cell / 2.0 >= 2.0 and count < MAX_OCTAVES:
        cell /= 2.0
        count += 1
    return count


def _smoothstep(t: np.ndarray) -> np.ndarray:
    """The `3t^2 - 2t^3` fade. Without it the lattice reads as a visible grid
    of diamonds, since linear interpolation leaves a gradient discontinuity
    at every cell boundary."""
    return t * t * (3.0 - 2.0 * t)


def _octave(
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    freq_x: float,
    freq_y: float,
    cells_x: int | None,
    cells_y: int | None,
    seed: int,
) -> np.ndarray:
    """One octave of value noise over the outer product of `xs` and `ys`.

    `cells_x`/`cells_y` are the lattice period in cells when the field is
    tileable, or `None` when it is not.
    """
    fx = xs * freq_x
    fy = ys * freq_y
    gx = np.floor(fx)
    gy = np.floor(fy)
    ux = _smoothstep(fx - gx)[None, :]
    uy = _smoothstep(fy - gy)[:, None]

    gx0 = gx.astype(np.int64)
    gy0 = gy.astype(np.int64)
    gx1 = gx0 + 1
    gy1 = gy0 + 1
    if cells_x is not None:
        gx0 = gx0 % cells_x
        gx1 = gx1 % cells_x
    if cells_y is not None:
        gy0 = gy0 % cells_y
        gy1 = gy1 % cells_y

    col0 = gx0[None, :]
    col1 = gx1[None, :]
    if gy0.size >= 8:
        rows, inverse = np.unique(np.stack((gy0, gy1)), return_inverse=True)
        if rows.size < gy0.size:
            # Coarse octaves reuse lattice rows. Interpolate X once on each
            # distinct row, then do the same Y interpolation as below.
            left = position_hash(col0, rows[:, None], seed) / 255.0
            right = position_hash(col1, rows[:, None], seed) / 255.0
            along_x = left + (right - left) * ux
            lo, hi = inverse.reshape(2, -1)
            top, bottom = along_x[lo], along_x[hi]
            return top + (bottom - top) * uy
    row0 = gy0[:, None]
    row1 = gy1[:, None]

    v00 = position_hash(col0, row0, seed) / 255.0
    v10 = position_hash(col1, row0, seed) / 255.0
    v01 = position_hash(col0, row1, seed) / 255.0
    v11 = position_hash(col1, row1, seed) / 255.0

    top = v00 + (v10 - v00) * ux
    bottom = v01 + (v11 - v01) * ux
    return top + (bottom - top) * uy


def _octave_offset(seed: int) -> tuple[float, float]:
    return (
        float(uniform(hash32_grid(0, 0, seed, ST_OCTAVE_OFFSET | 0))),
        float(uniform(hash32_grid(0, 0, seed, ST_OCTAVE_OFFSET | 1))),
    )


def _lattice_axis(
    coords: np.ndarray, freq: float, cells: int | None, offset: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Integer cell and sub-cell phase, separating the document-period term.

    A snapped frequency is `cells / pixels`. Recover the integer pixel period
    before scaling the in-period coordinate, so even a non-dyadic frequency
    yields exactly the same phase on every repeat. Add the cycles back only
    to the integer cell address, so neighbouring pixels on either side of a
    document edge still use one small, contiguous span of cells.
    """
    if cells is not None:
        cycles, coords = np.divmod(coords, round(cells / freq))
    lattice = coords * freq + offset
    whole = np.floor(lattice)
    index = whole.astype(np.int64)
    if cells is not None:
        index += cycles.astype(np.int64) * cells
    return index, lattice - whole


def _gradient_dot(direction: np.ndarray, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    return _GRAD_X[direction] * dx + _GRAD_Y[direction] * dy


def _quintic(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _perlin_octave(
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    freq_x: float,
    freq_y: float,
    cells_x: int | None,
    cells_y: int | None,
    seed: int,
) -> np.ndarray:
    """Square-lattice gradient noise, scaled to signed unit peak."""
    ox, oy = _octave_offset(seed)
    gx, tx = _lattice_axis(xs[None, :], freq_x, cells_x, ox)
    gy, ty = _lattice_axis(ys[:, None], freq_y, cells_y, oy)
    gx1, gy1 = gx + 1, gy + 1
    if cells_x is not None:
        gx, gx1 = gx % cells_x, gx1 % cells_x
    if cells_y is not None:
        gy, gy1 = gy % cells_y, gy1 % cells_y
    ux, uy = _quintic(tx), _quintic(ty)
    dx1, dy1 = tx - 1.0, ty - 1.0
    a = _gradient_dot(position_hash(gx, gy, seed), tx, ty)
    b = _gradient_dot(position_hash(gx1, gy, seed), dx1, ty)
    c = _gradient_dot(position_hash(gx, gy1, seed), tx, dy1)
    d = _gradient_dot(position_hash(gx1, gy1, seed), dx1, dy1)
    top = a + (b - a) * ux
    bottom = c + (d - c) * ux
    return np.clip((top + (bottom - top) * uy) * _SQRT2, -1.0, 1.0)


def _simplex_raw(
    xs: np.ndarray, ys: np.ndarray, freq_x: float, freq_y: float, seed: int,
) -> np.ndarray:
    ox, oy = _octave_offset(seed)
    x = (xs * freq_x + ox)[None, :]
    y = (ys * freq_y + oy)[:, None]
    skew = (x + y) * _SIMPLEX_SKEW
    gx = np.floor(x + skew).astype(np.int64)
    gy = np.floor(y + skew).astype(np.int64)
    unskew = (gx + gy) * _SIMPLEX_UNSKEW
    dx = x - (gx - unskew)
    dy = y - (gy - unskew)
    # The diagonal splits the skewed cell into two triangles.
    i = dx > dy
    j = ~i

    def contribution(direction, xdist, ydist):
        t = xdist * xdist
        np.subtract(0.5, t, out=t)
        t -= ydist * ydist
        np.maximum(t, 0.0, out=t)
        t *= t
        t *= t
        t *= _gradient_dot(direction, xdist, ydist)
        return t

    far = 1.0 - 2.0 * _SIMPLEX_UNSKEW
    x0, y0 = int(gx.min()), int(gy.min())
    width = int(gx.max()) - x0 + 2
    height = int(gy.max()) - y0 + 2
    if width * height <= gx.size:
        # Reuse hashes on dense windows and match the direct path's integer width.
        directions = position_hash(
            np.arange(x0, x0 + width, dtype=np.int64)[None, :],
            np.arange(y0, y0 + height, dtype=np.int64)[:, None],
            seed,
        ).ravel()
        cell = (gy - y0) * width + (gx - x0)
        total = contribution(directions[cell], dx, dy)
        total += contribution(
            directions[cell + np.where(i, 1, width)], dx - i + _SIMPLEX_UNSKEW,
            dy - j + _SIMPLEX_UNSKEW,
        )
        total += contribution(directions[cell + width + 1], dx - far, dy - far)
    else:
        total = contribution(position_hash(gx, gy, seed), dx, dy)
        total += contribution(
            position_hash(gx + i, gy + j, seed), dx - i + _SIMPLEX_UNSKEW,
            dy - j + _SIMPLEX_UNSKEW,
        )
        total += contribution(position_hash(gx + 1, gy + 1, seed), dx - far, dy - far)
    return total


def _simplex_octave(
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    freq_x: float,
    freq_y: float,
    cells_x: int | None,
    cells_y: int | None,
    seed: int,
) -> np.ndarray:
    """Triangular-lattice gradient noise. The axes cannot wrap independently."""
    return np.clip(_simplex_raw(xs, ys, freq_x, freq_y, seed) * _SIMPLEX_GAIN, -1.0, 1.0)


def _cell_axis(indices: np.ndarray, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cells touched along one axis, and the table indices for each neighbour."""
    start = int(indices.min()) + int(offsets[0])
    stop = int(indices.max()) + int(offsets[-1]) + 1
    neighbours = indices + offsets[:, None]
    if stop - start <= neighbours.size:
        return np.arange(start, stop), neighbours - start
    # A preview stride can leave large gaps between the sampled cells.
    cells, inverse = np.unique(neighbours.ravel(), return_inverse=True)
    return cells, inverse.reshape(neighbours.shape)


def _cell_distances(
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    freq_x: float,
    freq_y: float,
    cells_x: int | None,
    cells_y: int | None,
    seed: int,
    second: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Squared F1 and, if requested, F2 from one feature-point table.

    Centred jitter needs only 3x3 cells. If `a` is distance to the closest
    side, both the home cell and its neighbour on that side have a point
    within sqrt((.8+a)^2+(.8-a)^2), strictly less than 1.2+a, the minimum
    distance to any point outside the search. With full jitter, the home
    point is at most sqrt(2) away and the closest-side neighbour is at most
    sqrt(1.5^2+1) away, both closer than any point outside 5x5.
    """
    radius = 1 if _CELL_JITTER <= 0.6 else 2
    ox, oy = _octave_offset(seed)
    gx, tx = _lattice_axis(xs, freq_x, cells_x, ox)
    gy, ty = _lattice_axis(ys, freq_y, cells_y, oy)
    offsets = np.arange(-radius, radius + 1)
    cols, ix = _cell_axis(gx, offsets)
    rows, iy = _cell_axis(gy, offsets)
    if cells_x is not None:
        cols %= cells_x
    if cells_y is not None:
        rows %= cells_y
    px = uniform(hash32_grid(cols[None, :], rows[:, None], seed, ST_CELL_X))
    py = uniform(hash32_grid(cols[None, :], rows[:, None], seed, ST_CELL_Y))
    if _CELL_JITTER != 1.0:
        margin = (1.0 - _CELL_JITTER) / 2.0
        px = margin + _CELL_JITTER * px
        py = margin + _CELL_JITTER * py

    # x distance depends only on the pixel's column and the feature's cell
    # row (y distance is the converse). Square on those smaller tables first.
    dx2 = [np.square(tx - (i + px[:, col])) for i, col in zip(offsets, ix)]
    dy2 = [np.square(ty[:, None] - (j + py[row])) for j, row in zip(offsets, iy)]
    best = np.full((ys.size, xs.size), np.inf)
    runner_up = np.full_like(best, np.inf) if second else None
    for row, dy in zip(iy, dy2):
        for col, dx in zip(ix, dx2):
            d = dx[row]
            d += dy[:, col]
            if runner_up is not None:
                np.minimum(runner_up, np.maximum(best, d), out=runner_up)
            np.minimum(best, d, out=best)
    return best, runner_up


def _cells_octave(xs: np.ndarray, ys: np.ndarray, *, edges: bool, **lattice) -> np.ndarray:
    best, runner_up = _cell_distances(xs, ys, second=edges, **lattice)
    distance = np.sqrt(best)
    if runner_up is not None:
        distance = np.sqrt(runner_up) - distance
    return 2.0 * np.minimum(distance, 1.0) - 1.0


_OCTAVES = {
    BASIS_VALUE: _octave,
    BASIS_PERLIN: _perlin_octave,
    BASIS_SIMPLEX: _simplex_octave,
    BASIS_CELLS: partial(_cells_octave, edges=False),
    BASIS_CELL_EDGES: partial(_cells_octave, edges=True),
}


def _shape_octave(octave: np.ndarray, basis: str, fractal: str) -> np.ndarray:
    if fractal == FRACTAL_FBM:
        return octave if basis == BASIS_VALUE else (octave + 1.0) / 2.0
    if basis == BASIS_VALUE:
        octave = 2.0 * octave - 1.0
    magnitude = np.abs(octave)
    return magnitude if fractal == FRACTAL_TURBULENCE else np.square(1.0 - magnitude)


def _fractal_field(xs, ys, *, scale, roughness, seed, basis, fractal, tile_size):
    """Accumulate and normalize octaves without a display contrast stretch."""
    octave = _OCTAVES[basis]
    persistence = roughness / 100.0
    weights = [persistence**o for o in range(octave_count(scale))]
    weight_sum = float(sum(weights))

    field = np.zeros((ys.size, xs.size), dtype=np.float64)
    for o, weight in enumerate(weights):
        if weight == 0.0:
            continue
        freq = (2.0**o) / float(scale)
        if tile_size is not None:
            cells_x = max(1, int(round(tile_size.w * freq)))
            cells_y = max(1, int(round(tile_size.h * freq)))
            freq_x = cells_x / float(tile_size.w)
            freq_y = cells_y / float(tile_size.h)
        else:
            cells_x = cells_y = None
            freq_x = freq_y = freq
        sample = octave(xs, ys, freq_x=freq_x, freq_y=freq_y,
                        cells_x=cells_x, cells_y=cells_y, seed=seed + o)
        field += weight * _shape_octave(sample, basis, fractal)
    field /= weight_sum
    return field, weights, weight_sum


def value_fbm(xs: np.ndarray, ys: np.ndarray, *, scale: int, roughness: int,
              seed: int) -> np.ndarray:
    """Raw, non-tileable Value fBm (float64 in [0, 1]) on two fractional axes.

    Unlike Clouds, a displacement field does not stretch and clip its tails:
    that would create patches that all move by the same maximum offset.
    """
    field, _, _ = _fractal_field(xs, ys, scale=scale, roughness=roughness, seed=seed,
                                 basis=BASIS_VALUE, fractal=FRACTAL_FBM, tile_size=None)
    return field


def cloud_field(
    rect: Rect,
    size: Size,
    *,
    scale: int,
    roughness: int,
    seed: int,
    tileable: bool,
    step: int = 1,
    basis: str = BASIS_VALUE,
    fractal: str = FRACTAL_FBM,
) -> np.ndarray:
    """The `(rect.h, rect.w)` float32 fractal noise field at `rect`, in 0..1.

    Anchored to the document origin, never to `rect`: the same absolute
    coordinate gives the same value whatever window asks for it. `size` is the
    **document's** size and is what a tileable field derives its period from,
    so handing it a write rect's dimensions makes the field crawl as a
    selection moves. Simplex always renders as untileable.

    `step` samples `rect` every `step` pixels, and the field stays anchored:
    it reads the same absolute coordinates, so the result is the full field
    sampled `[::step, ::step]`, with that shape.
    """
    if basis == BASIS_SIMPLEX:
        tileable = False
    mean, variance, lo, hi = OCTAVE_MOMENTS[basis, fractal]
    xs = np.arange(rect.x, rect.x + rect.w, step, dtype=np.float64)
    ys = np.arange(rect.y, rect.y + rect.h, step, dtype=np.float64)
    if xs.size == 0 or ys.size == 0:
        return np.empty((ys.size, xs.size), dtype=np.float32)

    field, weights, weight_sum = _fractal_field(
        xs, ys, scale=scale, roughness=roughness, seed=seed, basis=basis,
        fractal=fractal, tile_size=size if tileable else None,
    )

    # The analytic stretch. See the module docstring for why this may not be
    # computed from the rendered pixels.
    square_sum = float(sum(w * w for w in weights))
    sigma = np.sqrt(square_sum * variance) / weight_sum
    if sigma > 0.0:
        centre = mean + 0.5 * (hi - lo) * sigma
        field = (field - centre) / ((lo + hi) * sigma) + 0.5
    return np.clip(field, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# The 32-bit hash family, and the gaussian built on it.
# ---------------------------------------------------------------------------

#: Stream ids, `purpose << 8`. **Append-only**: renumbering one changes every
#: image ever rendered with it and invalidates the golden vectors the tests
#: pin. `ST_PIXEL` is further split as `| (channel << 4) | lane`. `ST_SCATTER`
#: is Scatter Colours' pick, one hash per pixel. Clouds uses `ST_CELL_X/Y`
#: per feature point and `ST_OCTAVE_OFFSET | lane` per octave (x then y).
#: Pastel uses separate fields for chalk along the strokes and paper grain.
#: Jitter uses separate lanes for disk radius and angle; Melt draws band lengths.
#: Frosted Glass picks one disk offset; Dents uses separate seeds for X and Y.
ST_COVERAGE = 0 << 8
ST_PIXEL = 1 << 8
ST_SCATTER = 2 << 8
ST_CELL_X = 3 << 8
ST_CELL_Y = 4 << 8
ST_OCTAVE_OFFSET = 5 << 8
ST_PASTEL_CHALK = 6 << 8
ST_PASTEL_PAPER = 7 << 8
ST_JITTER_DISK = 8 << 8
ST_MELT_LENGTH = 9 << 8
ST_FROSTED_GLASS = 10 << 8
ST_DENTS = 11 << 8

#: Irwin-Hall N=4 normalised to unit variance. A literal rather than
#: `math.sqrt(3.0)` so nothing can disagree about the constant itself.
SQRT3 = 1.7320508075688772

_MASK32 = np.uint64(0xFFFFFFFF)
_FNV_OFFSET = np.uint64(2166136261)
_FNV_PRIME = np.uint64(16777619)
_FMIX_M1 = np.uint64(2246822507)
_FMIX_M2 = np.uint64(3266489909)
_SHIFT_13 = np.uint64(13)
_SHIFT_16 = np.uint64(16)


def hash32(x: int, y: int, seed: int, stream: int) -> int:
    """FNV-1a over the four 32-bit words, then MurmurHash3's `fmix32`.

    The scalar oracle `hash32_grid` is welded against. It ships alongside the
    vectorised form rather than being folded into it, because golden vectors
    checked against only one of two implementations check only one of them.

    Masking to 32 bits is the same bit pattern a C-style cast to `uint32`
    gives, which matters: negative coordinates are ordinary here, not an edge
    case, since a window can sit at a negative lattice index.
    """
    h = 2166136261
    for word in (x, y, seed, stream):
        h = ((h ^ (word & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF
    h ^= h >> 16
    h = (h * 2246822507) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 3266489909) & 0xFFFFFFFF
    h ^= h >> 16
    return h


def hash32_grid(x, y, seed: int, stream: int) -> np.ndarray:
    """`hash32` over arrays, broadcasting `x` against `y`.

    **Accumulates in uint64, never int64.** `2246822507 * (2**32 - 1)` is
    9.65e18, which overflows a signed 64-bit accumulator and does not
    overflow an unsigned one, and the failure is a wrong number rather than
    an error. The explicit `np.uint64` constants are hygiene against a stray
    float rather than a live requirement on this tree.
    """
    xv = (np.asarray(x, dtype=np.int64) & 0xFFFFFFFF).astype(np.uint64)
    yv = (np.asarray(y, dtype=np.int64) & 0xFFFFFFFF).astype(np.uint64)
    sv = np.uint64(seed & 0xFFFFFFFF)
    tv = np.uint64(stream & 0xFFFFFFFF)

    h = ((_FNV_OFFSET ^ xv) * _FNV_PRIME) & _MASK32
    h = ((h ^ yv) * _FNV_PRIME) & _MASK32
    h = ((h ^ sv) * _FNV_PRIME) & _MASK32
    h = ((h ^ tv) * _FNV_PRIME) & _MASK32
    h = h ^ (h >> _SHIFT_16)
    h = (h * _FMIX_M1) & _MASK32
    h = h ^ (h >> _SHIFT_13)
    h = (h * _FMIX_M2) & _MASK32
    return h ^ (h >> _SHIFT_16)


def uniform(h) -> np.ndarray:
    """A hash value as a float64 in [0, 1). Exact: 2**32 is a power of two,
    so the division is a pure exponent shift."""
    return np.asarray(h, dtype=np.float64) / 4294967296.0


def gauss_grid(x, y, seed: int, stream_base: int) -> np.ndarray:
    """Irwin-Hall N=4, unit variance, bounded within plus or minus 3.4641.

    The four draws are four independent hashes on lanes 0..3, never one hash
    split across byte lanes: that is the specified arithmetic and the golden
    vectors pin it.
    """
    total = uniform(hash32_grid(x, y, seed, stream_base | 0))
    for lane in (1, 2, 3):
        total = total + uniform(hash32_grid(x, y, seed, stream_base | lane))
    return (total - 2.0) * SQRT3


def coverage_mask(x, y, seed: int, coverage: int) -> np.ndarray:
    """Which positions the coverage gate lets through, as a boolean array.

    Public rather than buried in the operation so a test can measure the gate
    directly. It cannot be inferred from which pixels changed: rounding
    swallows any deviation under half a level, so at a low intensity most
    pixels the gate accepts come out byte-identical anyway.

    Exact at both ends, because `uniform` is half-open: coverage 100 gates
    nothing out and coverage 0 gates everything.
    """
    return uniform(hash32_grid(x, y, seed, ST_COVERAGE)) < (coverage / 100.0)


def weighted_pick(x, y, seed: int, weights) -> np.ndarray:
    """Which entry of a weighted pool each position picks, as int64 indices
    into `weights`, a pure function of coordinates like everything here.

    **Integer arithmetic throughout.** `target = (h * total) >> 32` with `h`
    below 2**32 is always below `total`, so the pick can never run past the
    last entry; a float cumulative sum can end just under 1.0 and do exactly
    that. A weight of 0 is never picked. The weights must hold at least one
    positive value, and their total must stay under 2**32.
    """
    cumulative = np.cumsum(np.asarray(weights, dtype=np.uint64))
    total = cumulative[-1]
    h = hash32_grid(x, y, seed, ST_SCATTER)
    target = (h * total) >> np.uint64(32)
    return np.searchsorted(cumulative, target, side="right").astype(np.int64)


def clamp_round(values: np.ndarray) -> np.ndarray:
    """Round half to even in float64, *then* clamp to 0..255.

    Never byte arithmetic first: 250 + 30 is 255 here, and would be 5 if the
    addition happened in uint8.
    """
    return np.clip(np.rint(values), 0.0, 255.0).astype(np.uint8)


__all__ = [
    "BASIS_CELLS",
    "BASIS_CELL_EDGES",
    "BASIS_PERLIN",
    "BASIS_SIMPLEX",
    "BASIS_VALUE",
    "FRACTAL_FBM",
    "FRACTAL_RIDGED",
    "FRACTAL_TURBULENCE",
    "HASH_MULT",
    "HASH_X",
    "HASH_Y",
    "MAX_OCTAVES",
    "OCTAVE_MOMENTS",
    "SQRT3",
    "ST_CELL_X",
    "ST_CELL_Y",
    "ST_COVERAGE",
    "ST_DENTS",
    "ST_FROSTED_GLASS",
    "ST_OCTAVE_OFFSET",
    "ST_PASTEL_CHALK",
    "ST_PASTEL_PAPER",
    "ST_PIXEL",
    "ST_SCATTER",
    "VARIANCE_PER_OCTAVE",
    "clamp_round",
    "cloud_field",
    "coverage_mask",
    "gauss_grid",
    "hash32",
    "hash32_grid",
    "octave_count",
    "position_hash",
    "uniform",
    "value_fbm",
    "weighted_pick",
]
