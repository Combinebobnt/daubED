"""Relight: move broad shading to come from another side, keeping detail.

Under a Lambertian, shallow-slope model the shading a light from direction
`u` casts on a height field `h` is proportional to `grad h . u`, so in the
Fourier domain the same surface lit from `u_new` instead of `u_old` is the old
shading times `(f . u_new) / (f . u_old)`. That ratio is regularised as
`d_new d_old / (d_old^2 + r^2 |f|^2)`, with `d = f . u`, and applied only to
the low-frequency band of log luminance (a Retinex-style split): the band is
the shading, everything finer is albedo and detail and stays where it is.

The part of the band the old light can explain is `E = G_old s`, with
`G_old = d_old^2 / (d_old^2 + r^2 |f|^2)`; the rest (variation running across
the old light) is albedo too. Each pixel's luminance is scaled by
`exp(strength * G_rot s - E)`, never rebuilt from its logarithm, so pure black
stays black, and at the same angle and full strength the two gains are equal
bit for bit, which makes the identity exact.

A lamp over brightness-as-height does not do this: a side-lit bump's
brightness peak sits on its lit flank, so it reads as a ramp facing the old
light and relighting it adds a bevel instead of moving the light.

The band holds nothing finer than its blur, so the whole computation runs on
an area-resampled grid about `width / 4` pixels a cell (at most `MAX_CELLS`
cells a side) and is sampled back bilinearly at each pixel's centre. Each
pixel's result then depends only on its own value and absolute position,
which lets a preview render any window at any step without a halo.

Angles are where the light comes from, 0 the right and increasing clockwise
on screen (x across columns, y down rows), Emboss's convention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from daubed.core.photo_corrections import LINEAR_LEVELS, encode_tone, linear_luminance, map_tone
from daubed.core.progress import check_cancelled

#: Softens the rotation by frequency direction; not a cutoff on frequency size.
REGULARISATION = 0.3
_FLOOR = 1.0 / 4096.0
# Blurred coverage below this counts as none: FFT round-off is not coverage.
_COVERED = 1e-9
# Blurred coverage at which the shading counts in full; below it, in part.
_TAPER = 1 / 16
_ROW_CHUNK = 256
#: Grid cap a side. At width 2 a 5000 px layer measured 52 s and 12 GB on a
#: full-resolution grid; capped, the narrowest widths blur a little wider.
MAX_CELLS = 1024


@dataclass(frozen=True)
class ShadingFields:
    """The log-luminance change per grid cell, and how cells map to pixels."""

    delta: np.ndarray  # (cells_y, cells_x) float64
    height: int
    width: int
    wrap: bool


def cell_stride(height: int, width: int, shading_width: int) -> int:
    """Pixels per cell: a quarter of the shading width, coarser on a layer
    that would otherwise need more than `MAX_CELLS` a side."""
    return max(1, shading_width // 4, math.ceil(max(height, width) / MAX_CELLS))


def prepass_steps(height: int) -> int:
    """Reports `shading_fields` makes: the start, one per row chunk, the blur
    and the rotation."""
    return -(-height // _ROW_CHUNK) + 2


def grid_shape(height: int, width: int, stride: int) -> tuple[int, int]:
    return max(1, round(height / stride)), max(1, round(width / stride))


def _area_means(values: np.ndarray, cells: int, axis: int) -> np.ndarray:
    """Exact mean of `values` over `cells` equal spans of `axis`, fractional
    pixel boundaries included: a piecewise-linear cumulative sum read at the
    cell edges."""
    n = values.shape[axis]
    moved = np.moveaxis(values, axis, 0)
    cumulative = np.zeros((n + 1,) + moved.shape[1:], dtype=np.float64)
    np.cumsum(moved, axis=0, out=cumulative[1:])
    edges = np.arange(cells + 1) * (n / cells)
    lo = np.minimum(np.floor(edges).astype(np.intp), n - 1)
    frac = (edges - lo).reshape((-1,) + (1,) * (moved.ndim - 1))
    at = cumulative[lo] + frac * (cumulative[lo + 1] - cumulative[lo])
    means = (at[1:] - at[:-1]) * (cells / n)
    return np.moveaxis(means, 0, axis)


def _resampled_planes(rgba: np.ndarray, cells_y: int, cells_x: int, tick):
    """Area means of `Y * alpha` and `alpha`, one row chunk at a time so the
    full-resolution float planes never exist at once. `tick` runs per chunk."""
    height = rgba.shape[0]
    rows = np.empty((2, height, cells_x), dtype=np.float64)
    for top in range(0, height, _ROW_CHUNK):
        chunk = rgba[top : top + _ROW_CHUNK]
        alpha = chunk[..., 3] / 255.0
        lum = linear_luminance(LINEAR_LEVELS[chunk[..., :3]])
        planes = np.stack((lum * alpha, alpha))
        rows[:, top : top + _ROW_CHUNK] = _area_means(planes, cells_x, axis=2)
        tick()
    return _area_means(rows, cells_y, axis=1)


def _frequencies(shape: tuple[int, int], cell_h: float, cell_w: float):
    """Cycles per document pixel for `rfft2` of a grid of `shape` cells."""
    fy = np.fft.fftfreq(shape[0], d=cell_h)[:, None]
    fx = np.fft.rfftfreq(shape[1], d=cell_w)[None, :]
    return fy, fx


def shading_fields(
    rgba: np.ndarray,
    *,
    old_angle: float,
    new_angle: float,
    strength: float,
    width: int,
    wrap: bool,
    stride: int | None = None,
    progress=None,
) -> ShadingFields:
    """The per-cell log-luminance change that moves the light from
    `old_angle` to `new_angle`, for `relit` to sample.

    `strength` is a fraction: 1 puts back as much shading as was taken out,
    0 only takes it out. `stride` overrides the cell size, for tests that pin
    the grid against full resolution.

    `progress`, when given, hears `prepass_steps(height)` steps, starting at
    0. Apply's only cancel point is a report, and a preview's is
    `check_cancelled`, so each step makes both.
    """
    height, width_px = rgba.shape[:2]
    total = prepass_steps(height)
    done = 0

    def tick():
        nonlocal done
        if progress is not None:
            progress.report(done, total, "Measuring the lighting")
        check_cancelled()
        done += 1

    k = cell_stride(height, width_px, width) if stride is None else stride
    cells_y, cells_x = grid_shape(height, width_px, k)
    cell_h, cell_w = height / cells_y, width_px / cells_x
    tick()
    planes = _resampled_planes(rgba, cells_y, cells_x, tick)
    if not wrap:
        # Mirror to twice the size so the FFT's implied wrap meets itself.
        planes = np.concatenate((planes, planes[:, ::-1]), axis=1)
        planes = np.concatenate((planes, planes[:, :, ::-1]), axis=2)
    shape = planes.shape[1:]
    fy, fx = _frequencies(shape, cell_h, cell_w)
    f2 = fy * fy + fx * fx

    sigma = width / 2
    blur = np.exp(-2 * math.pi**2 * sigma**2 * f2)
    weighted, coverage = (np.fft.irfft2(np.fft.rfft2(plane) * blur, s=shape) for plane in planes)
    tick()
    covered = coverage > _COVERED
    band = np.divide(weighted, coverage, out=np.zeros(shape), where=covered)
    log_band = np.log(np.maximum(band, _FLOOR))
    if not covered.any():
        return ShadingFields(np.zeros((cells_y, cells_x)), height, width_px, wrap)
    mean = np.average(log_band[covered], weights=coverage[covered])
    # Fade the shading out with coverage, so where it stops is no cliff for
    # the direction filters to carry back into visible pixels.
    s = np.where(covered, (log_band - mean) * np.minimum(coverage / _TAPER, 1.0), 0.0)

    old, new = math.radians(old_angle), math.radians(new_angle)
    d_old = fx * math.cos(old) + fy * math.sin(old)
    d_new = fx * math.cos(new) + fy * math.sin(new)
    denominator = d_old * d_old + REGULARISATION**2 * f2
    live = denominator > 0
    zero = np.zeros(denominator.shape)
    g_old = np.divide(d_old * d_old, denominator, out=zero.copy(), where=live)
    g_rot = np.divide(d_new * d_old, denominator, out=zero.copy(), where=live)
    spectrum = np.fft.rfft2(s)
    explained = np.fft.irfft2(spectrum * g_old, s=shape)
    rotated = np.fft.irfft2(spectrum * g_rot, s=shape)
    tick()
    delta = strength * rotated - explained
    return ShadingFields(np.ascontiguousarray(delta[:cells_y, :cells_x]), height, width_px, wrap)


def _axis_taps(start: int, count: int, step: int, pixels: int, cells: int, wrap: bool):
    """Bilinear taps along one axis for absolute pixel centres."""
    centres = (start + step * np.arange(count) + 0.5) * (cells / pixels) - 0.5
    low = np.floor(centres)
    frac = centres - low
    low = low.astype(np.intp)
    high = low + 1
    if wrap:
        low %= cells
        high %= cells
    else:
        low = np.clip(low, 0, cells - 1)
        high = np.clip(high, 0, cells - 1)
    return low, high, frac


def sample_delta(fields: ShadingFields, rect, step: int, shape: tuple[int, int]) -> np.ndarray:
    """`fields.delta` at the centres of the pixels a `(rect, step)` window holds."""
    delta = fields.delta
    cells_y, cells_x = delta.shape
    y0, y1, fy = _axis_taps(rect.y, shape[0], step, fields.height, cells_y, fields.wrap)
    x0, x1, fx = _axis_taps(rect.x, shape[1], step, fields.width, cells_x, fields.wrap)
    fx = fx[None, :]
    top = delta[y0][:, x0] * (1 - fx) + delta[y0][:, x1] * fx
    bottom = delta[y1][:, x0] * (1 - fx) + delta[y1][:, x1] * fx
    return top * (1 - fy[:, None]) + bottom * fy[:, None]


def relit(window: np.ndarray, rect, step: int, fields: ShadingFields) -> np.ndarray:
    """The RGBA `window` (the pixels of `rect` sampled every `step`) relit.

    Hue is kept through `map_tone`; alpha and every pixel at alpha 0 are
    returned unchanged."""
    rgb = window[..., :3]
    linear = LINEAR_LEVELS[rgb]
    luminance = linear_luminance(linear)
    tone = encode_tone(luminance)
    delta = sample_delta(fields, rect, step, window.shape[:2])
    target = encode_tone(np.minimum(luminance * np.exp(delta), 1.0))
    hidden = window[..., 3] == 0
    target[hidden] = tone[hidden]
    out = window.copy()
    out[..., :3] = map_tone(rgb, linear, luminance, tone, target)
    return out
