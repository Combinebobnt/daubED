"""A validated colour lookup table and the one transform both preview and
Apply run through.

A table maps an input RGB triple to an output triple. The 1D kind maps each
channel through its own curve; the 3D kind maps the whole triple through a
lattice, so a red output can depend on green and blue. The reader that builds
one from a `.cube` file lives in `io/cube_lut.py`; this module holds only the
data and the arithmetic, so it can be tested without a file.

**The sampling rule, stated once.** For an input byte `v`, `x = v / 255` is
clamped to the table's input domain *before* the minimum is subtracted and
the result divided by the domain's span, then scaled by `N - 1`. The last
lattice point clamps both neighbours to `N - 1`. The unrounded table values
are interpolated (linearly in 1D, trilinearly in 3D), the interpolated result
is clipped to `[0, 1]`, and only then mixed with the original, unclamped `x`
by `strength / 100`. One byte conversion, `floor(255 * result + 0.5)`, ends
it. Clipping the knots first, or only after the mix, give different bytes for
tables with values outside `[0, 1]`, which real grading exports carry.

**3D file order is red fastest**, then green, then blue: flat row
`(b * N + g) * N + r`. A swap of the red and blue axes is invisible to an
identity table and to any table symmetric in those channels, so the tests pin
it with an asymmetric one.

The transform works on straight (never premultiplied) RGB bytes, and never
sees alpha.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

#: `(..., 3)` uint8 in, same shape uint8 out.
RgbTransform = Callable[[np.ndarray], np.ndarray]

#: 3D samples evaluated per batch, which bounds the float scratch (about
#: 30 arrays of this many rows) whatever size of image the transform is
#: handed. A tile of `ops/kernel.py`'s `tiled` is exactly this size.
BATCH = 65536


@dataclass(frozen=True, eq=False)
class CubeLut:
    """One loaded table. `table` is float64 `(rows, 3)`, read-only, in file
    order: `rows` is `size` for 1D and `size ** 3` for 3D."""

    dimension: int
    size: int
    domain_min: tuple[float, float, float]
    domain_max: tuple[float, float, float]
    table: np.ndarray
    title: str = ""

    def __post_init__(self) -> None:
        if self.dimension not in (1, 3):
            raise ValueError(f"dimension must be 1 or 3, got {self.dimension}")
        if self.size < 2:
            raise ValueError(f"size must be at least 2, got {self.size}")
        rows = self.size if self.dimension == 1 else self.size ** 3
        table = np.array(self.table, dtype=np.float64, copy=True)
        if table.shape != (rows, 3):
            raise ValueError(f"expected a ({rows}, 3) table, got {table.shape}")
        if not np.isfinite(table).all():
            raise ValueError("table values must be finite")
        low = np.asarray(self.domain_min, dtype=np.float64)
        high = np.asarray(self.domain_max, dtype=np.float64)
        if low.shape != (3,) or high.shape != (3,) or not (high > low).all():
            raise ValueError("each domain axis must increase")
        table.setflags(write=False)
        object.__setattr__(self, "table", table)
        object.__setattr__(self, "domain_min", tuple(float(v) for v in low))
        object.__setattr__(self, "domain_max", tuple(float(v) for v in high))

    @property
    def summary(self) -> str:
        """`1D, 1024 entries` or `3D, 33 x 33 x 33`, for the dialog."""
        if self.dimension == 1:
            return f"1D, {self.size} entries"
        return f"3D, {self.size} x {self.size} x {self.size}"


def _coordinates(x: np.ndarray, lut: CubeLut) -> np.ndarray:
    """Lattice coordinates in `[0, N - 1]` for straight `x`, `(..., 3)`."""
    low = np.asarray(lut.domain_min)
    high = np.asarray(lut.domain_max)
    clamped = np.minimum(np.maximum(x, low), high)
    return (clamped - low) / (high - low) * (lut.size - 1)


def _neighbours(t: np.ndarray, size: int):
    lower = np.minimum(np.floor(t).astype(np.intp), size - 1)
    upper = np.minimum(lower + 1, size - 1)
    return lower, upper, t - lower


def sample(lut: CubeLut, x: np.ndarray) -> np.ndarray:
    """The interpolated, *unclipped* table output for straight `x` (float,
    `(M, 3)`), as float64 `(M, 3)`. Exposed for tests; `prepare` is the one
    callers use."""
    t = _coordinates(np.asarray(x, dtype=np.float64), lut)
    lower, upper, frac = _neighbours(t, lut.size)
    table = lut.table
    if lut.dimension == 1:
        out = np.empty_like(t)
        for channel in range(3):
            column = table[:, channel]
            f = frac[:, channel]
            out[:, channel] = (column[lower[:, channel]] * (1.0 - f)
                               + column[upper[:, channel]] * f)
        return out
    n = lut.size
    r0, g0, b0 = lower[:, 0], lower[:, 1], lower[:, 2]
    r1, g1, b1 = upper[:, 0], upper[:, 1], upper[:, 2]
    fr, fg, fb = frac[:, 0:1], frac[:, 1:2], frac[:, 2:3]

    def at(r, g, b):
        return table[(b * n + g) * n + r]

    c00 = at(r0, g0, b0) * (1.0 - fr) + at(r1, g0, b0) * fr
    c10 = at(r0, g1, b0) * (1.0 - fr) + at(r1, g1, b0) * fr
    c01 = at(r0, g0, b1) * (1.0 - fr) + at(r1, g0, b1) * fr
    c11 = at(r0, g1, b1) * (1.0 - fr) + at(r1, g1, b1) * fr
    c0 = c00 * (1.0 - fg) + c10 * fg
    c1 = c01 * (1.0 - fg) + c11 * fg
    return c0 * (1.0 - fb) + c1 * fb


def _finish(x: np.ndarray, result: np.ndarray, strength: float) -> np.ndarray:
    """Clip the interpolated result, mix with the original, round to bytes."""
    clipped = np.clip(result, 0.0, 1.0)
    mixed = clipped if strength >= 1.0 else x * (1.0 - strength) + clipped * strength
    return np.floor(255.0 * mixed + 0.5).astype(np.uint8)


def prepare(lut: CubeLut, strength: int = 100) -> RgbTransform:
    """The `RgbTransform` for `lut` at `strength` percent (0..100).

    1D gathers through three 256-entry byte tables prepared once, after
    interpolation and mix, so it costs the same per pixel as any other table
    adjustment. 3D evaluates only the samples it is handed, `BATCH` rows at a
    time, never a dense 256^3 cache. Strength 0 returns its input unchanged.
    """
    if not 0 <= strength <= 100:
        raise ValueError(f"strength must be 0..100, got {strength}")
    if strength == 0:
        return lambda rgb: rgb
    weight = strength / 100.0
    if lut.dimension == 1:
        levels = np.arange(256, dtype=np.float64) / 255.0
        x = np.repeat(levels[:, None], 3, axis=1)
        tables = _finish(x, sample(lut, x), weight).T.copy()

        def gather(rgb: np.ndarray) -> np.ndarray:
            out = np.empty_like(rgb)
            for channel in range(3):
                out[..., channel] = tables[channel][rgb[..., channel]]
            return out

        return gather

    def evaluate(rgb: np.ndarray) -> np.ndarray:
        flat = rgb.reshape(-1, 3)
        out = np.empty_like(flat)
        for start in range(0, flat.shape[0], BATCH):
            chunk = flat[start : start + BATCH]
            x = chunk / 255.0
            out[start : start + BATCH] = _finish(x, sample(lut, x), weight)
        return out.reshape(rgb.shape)

    return evaluate


__all__ = ["BATCH", "CubeLut", "RgbTransform", "prepare", "sample"]
