"""Dither straight RGBA onto per-channel levels, luma levels or a palette.

Pointwise thresholds have a global image phase and can be sampled on any
grid. Diffusion instead needs one unbroken scan of the write rectangle:
its barriers are original alpha zero and selection coverage zero. Feathered
pixels participate fully, so callers blend the isolated candidate through
coverage only once, after the math. Neither path touches its inputs.
"""

from __future__ import annotations

import math

import numpy as np

from daubed.core._blue_noise import BLUE_NOISE_RANKS
from daubed.core.error_diffusion import (
    KERNELS,
    Kernel,
    _palette_distances,
    _palette_weights,
    _scan,
    step_count,
)
from daubed.core.palette_ops import luma_values
from daubed.core.posterize import LEVELS_RANGE, band_codes
from daubed.core.progress import NULL_PROGRESS, Progress, check_cancelled
from daubed.core.stamp import BAYER_8
from daubed.core.tone_curve import rescale_to_luma

_RANK_THRESHOLDS = {
    f"bayer{size}": (BAYER_8[:size, :size].astype(np.float64) / (64 // size**2) + 0.5)
    / size**2
    for size in (2, 4, 8)
}
_RANK_THRESHOLDS["blue_noise"] = (BLUE_NOISE_RANKS + 0.5) / BLUE_NOISE_RANKS.size
_HALFTONES = {"dots", "lines"}
_PIXEL_BATCH = 16384
_PALETTE_BATCH = 2048


def _palette_rgb(palette) -> np.ndarray:
    entries = np.asarray(palette)
    if entries.ndim != 2 or entries.shape[1] not in (3, 4) or not 1 <= len(entries) <= 256:
        raise ValueError("dither palette must contain 1..256 RGB or RGBA rows")
    if entries.dtype.kind not in "ui" or np.any((entries < 0) | (entries > 255)):
        raise ValueError("dither palette entries must be integer bytes")
    rows = dict.fromkeys(tuple(row[:3]) for row in entries if len(row) == 3 or row[3] != 0)
    if not rows:
        raise ValueError("dither palette has no usable colours")
    return np.array(tuple(rows), dtype=np.int32)


class _Levels:
    """Adjacent actual byte codes, plus the undithered (upper-tie) LUT."""

    def __init__(self, count: int):
        codes = band_codes(np.arange(256), count)
        codes = np.unique(codes).astype(np.int16)
        ramp = np.arange(256)
        upper = codes.searchsorted(ramp)
        lo, hi = codes[np.maximum(upper - 1, 0)], codes[upper]
        self.fraction = (ramp - lo) / np.maximum(1, hi - lo)
        self.lo, self.hi = lo.astype(np.uint8), hi.astype(np.uint8)
        self.nearest = np.where(self.fraction >= 0.5, self.hi, self.lo)

    def ordered(self, values: np.ndarray, threshold: np.ndarray | None) -> np.ndarray:
        if threshold is None:
            return self.nearest[values]
        return np.where(self.fraction[values] >= threshold, self.hi[values], self.lo[values])


def _threshold(method: str, xs: np.ndarray, ys: np.ndarray, period: int, angle: int):
    if method in _RANK_THRESHOLDS:
        table = _RANK_THRESHOLDS[method]
        return table[(ys % len(table))[:, None], xs % len(table)]

    # Cardinal angles should be exact: no trigonometric residue at 90 degrees.
    a = math.radians(angle)
    c, s = (0.0, 1.0) if angle == 90 else (math.cos(a), math.sin(a))
    px, py = xs + 0.5, ys[:, None] + 0.5
    v = np.abs((-px * s + py * c) / period % 1.0 - 0.5)
    if method == "lines":
        return np.clip(2.0 * v, 0.0, 1.0)

    u = np.abs((px * c + py * s) / period % 1.0 - 0.5)
    r2 = u**2 + v**2
    area = np.pi * r2
    # Subtract the four circular segments beyond the cell's edges.
    outer = r2 > 0.25
    edge = r2[outer]
    area[outer] -= 4.0 * (edge * np.arccos(0.5 / np.sqrt(edge)) - 0.5 * np.sqrt(edge - 0.25))
    return np.clip(area, 0.0, 1.0)


def _ordered_palette(wanted, palette, weighted, threshold):
    out = np.empty_like(wanted)
    if len(palette) == 1:
        out[:] = palette[0]
        return out
    for lo in range(0, len(wanted), _PALETTE_BATCH):
        check_cancelled()
        part = slice(lo, lo + _PALETTE_BATCH)
        pixels = wanted[part]
        distance = _palette_distances(pixels, weighted)
        first = distance.argmin(axis=1)
        start = palette[first]
        if threshold is None:
            out[part] = start
            continue
        distance[np.arange(len(pixels)), first] = np.inf
        end = palette[distance.argmin(axis=1)]
        span = end - start
        fraction = np.einsum("ij,ij->i", pixels - start, span) / np.einsum("ij,ij->i", span, span)
        use_second = np.clip(fraction, 0.0, 1.0) > threshold[part]
        out[part] = np.where(use_second[:, None], end, start)
    return out


def _luma_byte(rgb: np.ndarray) -> np.ndarray:
    return np.floor(luma_values(rgb) + 0.5).astype(np.uint8)


def _tiles(height: int, width: int):
    """Tile the view without reshaping a strided source or mask into a copy."""
    if not height or not width:
        return 0, iter(())
    tw = min(width, _PIXEL_BATCH)
    th = _PIXEL_BATCH // tw
    count = ((height + th - 1) // th) * ((width + tw - 1) // tw)
    return count, (
        (slice(y, min(y + th, height)), slice(x, min(x + tw, width)))
        for y in range(0, height, th) for x in range(0, width, tw)
    )


def _eligible(src: np.ndarray, coverage: np.ndarray | None) -> np.ndarray:
    live = src[..., 3] != 0
    if coverage is not None:
        live &= coverage != 0
    return live


def _report(progress: Progress, done: int, total: int) -> None:
    check_cancelled()
    progress.report(done, total)


def _pointwise(src, eligible, method, target, levels, palette, strength,
               period, angle, binary_alpha, x, y, step, progress):
    count, tiles = _tiles(*src.shape[:2])
    total = count + 1
    _report(progress, 0, total)
    out = np.empty_like(src, order="C")
    alpha_levels = _Levels(2) if binary_alpha else None
    weighted = _palette_weights(palette) if palette is not None else None

    for done, (rows, cols) in enumerate(tiles, start=1):
        tile = src[rows, cols]
        candidate = out[rows, cols]
        candidate[:] = tile
        live = _eligible(tile, eligible[rows, cols] if eligible is not None else None)
        if live.any():
            threshold = None
            if strength:
                xs = x + np.arange(cols.start, cols.stop) * step
                ys = y + np.arange(rows.start, rows.stop) * step
                field = _threshold(method, xs, ys, period, angle)
                threshold = 0.5 + strength / 100 * (field[live] - 0.5)
            if alpha_levels is not None:
                alpha = alpha_levels.ordered(tile[live, 3], threshold)
                candidate[live, 3] = alpha
                if threshold is not None:
                    threshold = threshold[alpha != 0]
                live &= candidate[..., 3] != 0
            wanted = tile[live, :3]
            if len(wanted):
                if target == "palette":
                    mapped = _ordered_palette(wanted, palette, weighted, threshold)
                elif target == "luma":
                    codes = levels.ordered(_luma_byte(wanted), threshold)
                    mapped = rescale_to_luma(wanted, lambda _old: codes, toward_grey=False)
                else:
                    mapped = levels.ordered(
                        wanted, None if threshold is None else threshold[:, None]
                    )
                candidate[live, :3] = mapped
        _report(progress, done, total)
    _report(progress, total, total)
    return out


def _diffusion(src, eligible, kernel: Kernel, target, levels, palette, strength,
               binary_alpha, progress):
    shape = src.shape[:2]
    count, tiles = _tiles(*shape)
    scans = step_count(*shape, kernel)
    total = count + scans * (2 if binary_alpha else 1) + 1
    _report(progress, 0, total)
    out = np.empty_like(src, order="C")
    fixed = np.empty(shape, dtype=bool)
    alpha_fixed = np.empty(shape, dtype=bool) if binary_alpha else None
    original_rgb = src[..., :3]
    wanted_codes = np.empty((*shape, 1), dtype=np.uint8) if target == "luma" else original_rgb
    for done, (rows, cols) in enumerate(tiles, start=1):
        tile = src[rows, cols]
        out[rows, cols] = tile
        barrier = ~_eligible(tile, eligible[rows, cols] if eligible is not None else None)
        fixed[rows, cols] = barrier
        if binary_alpha:
            alpha_fixed[rows, cols] = barrier | (tile[..., 3] == 255)
        if target == "luma":
            wanted_codes[rows, cols, 0] = _luma_byte(tile[..., :3])
        _report(progress, done, total)

    offset = count
    if binary_alpha:
        alpha_lut = _Levels(2).nearest

        def choose_alpha(rows, cols, wanted):
            landed = alpha_lut[wanted]
            out[rows, cols, 3] = landed[:, 0]
            return landed

        _scan(src[..., 3:], alpha_fixed, kernel, strength, choose_alpha,
              progress=progress, progress_offset=offset, progress_total=total, poll_preview=True)
        offset += scans

    weighted = _palette_weights(palette) if palette is not None else None

    def choose_colour(rows, cols, wanted):
        if target == "palette":
            landed = _ordered_palette(wanted, palette, weighted, None)
        else:
            landed = levels.nearest[wanted]
        # Output alpha only decides what to store, never what RGB error to pass on.
        keep = out[rows, cols, 3] != 0
        rows, cols = rows[keep], cols[keep]
        if target == "luma":
            rgb = rescale_to_luma(
                original_rgb[rows, cols], lambda _old: landed[keep, 0], toward_grey=False
            )
        else:
            rgb = landed[keep]
        out[rows, cols, :3] = rgb
        return landed

    _scan(wanted_codes, fixed, kernel, strength, choose_colour,
          progress=progress, progress_offset=offset, progress_total=total, poll_preview=True)
    _report(progress, total, total)
    return out


def dither_rgba(
    src: np.ndarray,
    eligible: np.ndarray | None,
    *,
    method: str,
    target: str,
    levels: int,
    palette,
    strength: int,
    period: int,
    angle: int,
    binary_alpha: bool,
    x: int = 0,
    y: int = 0,
    step: int = 1,
    progress: Progress = NULL_PROGRESS,
) -> np.ndarray:
    """Return a uint8 straight RGBA candidate, without blending soft coverage.

    ``eligible`` is an HxW nonzero mask, or None for no selection restriction.
    Palette targets accept RGB/RGBA byte rows in tie-break order. ``x``, ``y``
    and ``step`` describe the document grid for pointwise sampling; nonzero
    diffusion instead needs the entire write region at unit step. Progress
    reports span all work in this call, and cancellation leaves ``src`` intact.
    """
    if src.ndim != 3 or src.shape[2] != 4 or src.dtype != np.uint8:
        raise ValueError("dither source must be an HxWx4 uint8 array")
    if eligible is not None and eligible.shape != src.shape[:2]:
        raise ValueError("dither eligibility must match the image dimensions")
    if target not in ("rgb", "luma", "palette"):
        raise ValueError(f"unknown dither target: {target}")
    if method not in KERNELS and method not in _RANK_THRESHOLDS and method not in _HALFTONES:
        raise ValueError(f"unknown dither method: {method}")
    if not 0 <= strength <= 100 or step < 1:
        raise ValueError("dither needs a strength in 0..100 and a positive sample step")
    if method in _HALFTONES and not (2 <= period <= 64 and 0 <= angle <= 179):
        raise ValueError("halftone period/angle must be in 2..64 and 0..179")
    if target != "palette" and not LEVELS_RANGE[0] <= levels <= LEVELS_RANGE[1]:
        raise ValueError("dither RGB/luma levels must be in 2..64")

    codes = _Levels(levels) if target != "palette" else None
    palette = _palette_rgb(palette) if target == "palette" else None
    if strength and method in KERNELS:
        if step != 1:
            raise ValueError("diffusion needs unit sample step")
        return _diffusion(src, eligible, KERNELS[method], target, codes, palette,
                          strength, binary_alpha, progress)
    return _pointwise(src, eligible, method, target, codes, palette, strength,
                      period, angle, binary_alpha, x, y, step, progress)


__all__ = ["dither_rgba"]
