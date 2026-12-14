"""Colour statistics of an image and the linear map that matches one to another.

Match Colours reduces a reference image to nine numbers, the weighted mean
and covariance of its RGB bytes, and moves the target's statistics onto them
with the linear Monge-Kantorovich map (Pitie and Kokaram, 2007): the one
linear map taking the target's covariance to the reference's that moves every
colour the least. It is closed form, carries cross-channel correlation, and
needs no colour space beyond the sRGB bytes themselves.

**The sums are exact.** `accumulate` adds `W`, `sum(w x)` and `sum(w x x^T)`
in int64, so the moments do not depend on chunk size or band order, and a
test can compare them against a float64 reference. The weight is alpha times
selection coverage, so at most 255 x 255, and a channel squared is at most
65025; one pixel adds at most about 4.2e9 to a second-moment sum, so the sums
stay under 2^63 up to about 2.18e9 full-weight pixels, far past any image
this program opens.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from daubed.core.palette_ops import luma_values
from daubed.core.progress import check_cancelled
from daubed.core.tone_curve import rescale_to_luma

#: One byte step of variance, added to both covariances before the map is
#: built. Without it a one-colour or pure-grey target has a singular
#: covariance and the map divides by zero.
COVARIANCE_FLOOR = 1.0

# Rows of pixels summed per step: bounds the int64 scratch to a few MB.
_ACCUMULATE_CHUNK = 1 << 16
# Pixels transformed per step, so a strided RGB view is never flattened whole.
_MAP_CHUNK = 1 << 15


@dataclass(frozen=True)
class Moments:
    """A weighted mean `(3,)` and covariance `(3, 3)`, as floats.

    `weight` is the total weight summed; 0 means there was no sample, and
    `mean` and `cov` are then zeros that mean nothing.
    """

    weight: float
    mean: tuple[float, float, float]
    cov: tuple[tuple[float, float, float], ...]

    @property
    def is_empty(self) -> bool:
        return self.weight <= 0

    def mean_array(self) -> np.ndarray:
        return np.array(self.mean, dtype=np.float64)

    def cov_array(self) -> np.ndarray:
        return np.array(self.cov, dtype=np.float64)


EMPTY = Moments(0.0, (0.0, 0.0, 0.0), ((0.0,) * 3,) * 3)


class _Sums:
    """Running int64 sums for `accumulate`, finished into `Moments`."""

    def __init__(self) -> None:
        self.weight = 0
        self.first = np.zeros(3, dtype=np.int64)
        self.second = np.zeros((3, 3), dtype=np.int64)

    def add(self, rgb: np.ndarray, weights: np.ndarray) -> None:
        if len(rgb) > _ACCUMULATE_CHUNK:
            raise ValueError("add at most one chunk at a time")
        # float64 is exact while a chunk's summed weight times 65025 stays
        # below 2^53 (alpha times coverage, or a palette's usage counts up to
        # about 1.4e11 pixels), and BLAS is ten times int64.
        x = rgb.astype(np.float64)
        weighted = x * weights.astype(np.float64)[:, None]
        self.weight += int(weights.astype(np.int64).sum())
        self.first += weighted.sum(axis=0).astype(np.int64)
        self.second += (weighted.T @ x).astype(np.int64)

    def moments(self) -> Moments:
        total = self.weight
        if total <= 0:
            return EMPTY
        # Fractions keep the subtraction exact before the one cast to float.
        first = [int(v) for v in self.first]
        mean = tuple(float(Fraction(v, total)) for v in first)
        cov = tuple(
            tuple(
                float(Fraction(int(self.second[i, j]) * total - first[i] * first[j], total * total))
                for j in range(3)
            )
            for i in range(3)
        )
        return Moments(float(total), mean, cov)


def accumulate(rgb: np.ndarray, weights: np.ndarray, *, chunk: int = _ACCUMULATE_CHUNK) -> Moments:
    """Weighted moments of `(N, 3)` uint8 colours under `(N,)` integer weights."""
    rgb = np.asarray(rgb)
    weights = np.asarray(weights)
    if rgb.ndim != 2 or rgb.shape[1] != 3 or weights.shape != rgb.shape[:1]:
        raise ValueError(
            f"expected (N, 3) colours and (N,) weights, got {rgb.shape} and {weights.shape}"
        )
    sums = _Sums()
    chunk = max(1, min(chunk, _ACCUMULATE_CHUNK))
    for start in range(0, len(rgb), chunk):
        check_cancelled()
        sums.add(rgb[start:start + chunk], weights[start:start + chunk])
    return sums.moments()


def moments_of_rgba(pixels: np.ndarray, coverage: np.ndarray | None = None) -> Moments:
    """Moments of `(h, w, 4)` straight RGBA, each pixel weighted by its alpha,
    times `coverage` (`(h, w)` uint8) when given. A fully transparent pixel's
    hidden RGB therefore counts for nothing."""
    height, width = pixels.shape[:2]
    if coverage is not None and coverage.shape != (height, width):
        raise ValueError(f"coverage {coverage.shape} does not match pixels {(height, width)}")
    sums = _Sums()
    if height == 0 or width == 0:
        return EMPTY
    rows = max(1, _ACCUMULATE_CHUNK // width)
    for top in range(0, height, rows):
        check_cancelled()
        band = pixels[top:top + rows]
        weights = band[:, :, 3].astype(np.int64)
        if coverage is not None:
            weights *= coverage[top:top + rows]
        rgb = band[:, :, :3].reshape(-1, 3)
        flat = weights.reshape(-1)
        for start in range(0, len(rgb), _ACCUMULATE_CHUNK):
            sums.add(rgb[start:start + _ACCUMULATE_CHUNK], flat[start:start + _ACCUMULATE_CHUNK])
    return sums.moments()


def moments_of_palette(palette, counts: np.ndarray) -> Moments:
    """Moments of an indexed image from its palette and per-index usage
    `counts` (`palette_ops.index_counts`): each entry weighs its count where
    the palette marks it opaque, else nothing."""
    entries = np.asarray(palette.entries)
    size = min(len(entries), len(counts))
    weights = np.where(palette.opaque_lut[:size], np.asarray(counts[:size], dtype=np.int64), 0)
    return accumulate(entries[:size, :3], weights)


def _psd(matrix: np.ndarray) -> np.ndarray:
    """`matrix` symmetrised, with negative eigenvalues clipped to 0 and the
    floor added, so even a hand-edited indefinite covariance gives a finite map."""
    symmetric = (matrix + matrix.T) / 2
    values, vectors = np.linalg.eigh(symmetric)
    values = np.clip(values, 0.0, None) + COVARIANCE_FLOOR
    return (vectors * values) @ vectors.T


def _sqrt_and_inverse(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values, vectors = np.linalg.eigh(matrix)
    values = np.clip(values, 0.0, None)
    root = np.sqrt(values)
    return (vectors * root) @ vectors.T, (vectors / root) @ vectors.T


def match_matrix(cov_t, cov_s) -> np.ndarray:
    """The float64 3x3 map `A` with `A Ct A^T = Cs` for the floored target and
    reference covariances: `Ct^-1/2 (Ct^1/2 Cs Ct^1/2)^1/2 Ct^-1/2`."""
    target = _psd(np.asarray(cov_t, dtype=np.float64))
    reference = _psd(np.asarray(cov_s, dtype=np.float64))
    root, inverse_root = _sqrt_and_inverse(target)
    middle, _ = _sqrt_and_inverse(root @ reference @ root)
    matrix = inverse_root @ middle @ inverse_root
    return (matrix + matrix.T) / 2


def _identity(rgb: np.ndarray) -> np.ndarray:
    return rgb


def match_transform(target: Moments, reference: Moments, strength: int = 100,
                    keep_brightness: bool = False):
    """An `RgbTransform` moving `target`'s statistics onto `reference`'s.

    `out = (x - mean_t) A^T + mean_s`, clipped to 0..255, mixed with the
    original by `strength / 100`, rounded half up once. With
    `keep_brightness` the result is then rescaled to each input colour's own
    Rec.601 luma, as Channel Mixer's Preserve luminosity does. Strength 0 or
    an empty side returns the identity.
    """
    if strength <= 0 or target.is_empty or reference.is_empty:
        return _identity
    matrix = match_matrix(target.cov_array(), reference.cov_array()).T
    offset = reference.mean_array() - target.mean_array() @ matrix
    amount = min(strength, 100) / 100.0

    def transform(rgb: np.ndarray) -> np.ndarray:
        out = np.empty(rgb.shape, dtype=np.uint8)
        flat_shape = rgb.shape[:-1]
        if not flat_shape or rgb.size == 0:
            return rgb.copy()
        # Chunk along the leading axis; a row of a strided view stays a view.
        per_row = max(1, int(np.prod(flat_shape[1:], dtype=np.int64)))
        step = max(1, _MAP_CHUNK // per_row)
        for start in range(0, flat_shape[0], step):
            check_cancelled()
            original = rgb[start:start + step]
            values = original.astype(np.float64)
            mapped = values @ matrix + offset
            np.clip(mapped, 0.0, 255.0, out=mapped)
            if amount < 1.0:
                mapped = values + (mapped - values) * amount
            candidate = np.floor(mapped + 0.5).astype(np.uint8)
            if keep_brightness:
                candidate = rescale_to_luma(candidate, lambda _old, o=original: luma_values(o))
            out[start:start + step] = candidate
        return out

    return transform


def moments_from_value(value) -> Moments:
    """`Moments` from a stored `ColourStatsOption` value: `()` is empty."""
    if not value:
        return EMPTY
    mean = tuple(float(v) for v in value[:3])
    rr, rg, rb, gg, gb, bb = (float(v) for v in value[3:9])
    cov = ((rr, rg, rb), (rg, gg, gb), (rb, gb, bb))
    return Moments(1.0, mean, cov)


def value_from_moments(moments: Moments) -> tuple:
    """The `ColourStatsOption` value for `moments`, `()` when empty. Unrounded;
    the option's `clamp` puts it on the stored grid."""
    if moments.is_empty:
        return ()
    cov = moments.cov
    return (*moments.mean, cov[0][0], cov[0][1], cov[0][2], cov[1][1], cov[1][2], cov[2][2])


__all__ = [
    "COVARIANCE_FLOOR",
    "EMPTY",
    "Moments",
    "accumulate",
    "match_matrix",
    "match_transform",
    "moments_from_value",
    "moments_of_palette",
    "moments_of_rgba",
    "value_from_moments",
]
