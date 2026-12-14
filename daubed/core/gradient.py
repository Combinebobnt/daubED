"""Gradient tool math: the parameter field, repeat modes and RGBA lerps.

Qt-free, per `AGENTS.md`'s hard rule that `core/` must never import PyQt5:
every one of the five shapes, the three repeat modes and the two
lerps are pure numpy over a `Rect` and two `Point`s, so the whole shape matrix
is testable with no tool and no widget. `tools/gradient.py` is the
Qt-adjacent half: options, the live-drag state machine and the history
record.

All five shapes are one function over the drag vector `end - start`,
producing a float `t` field before a repeat mode is applied. Diamond is
written in the frame rotated to the drag vector (a projection onto the drag
plus a projection onto its perpendicular) rather than as `abs(px) + abs(py)`
in document axes, so it turns with the drag the way Linear and Radial do.
"""

from __future__ import annotations

import math

import numpy as np

from daubed.core.geometry import Point, Rect

SHAPE_LINEAR = "linear"
SHAPE_LINEAR_REFLECTED = "linear-reflected"
SHAPE_RADIAL = "radial"
SHAPE_DIAMOND = "diamond"
SHAPE_CONICAL = "conical"

#: In the order a Shape option combo should present them.
SHAPES = (
    SHAPE_LINEAR,
    SHAPE_LINEAR_REFLECTED,
    SHAPE_RADIAL,
    SHAPE_DIAMOND,
    SHAPE_CONICAL,
)

REPEAT_NONE = "none"
REPEAT_WRAPPED = "wrapped"
REPEAT_REFLECTED = "reflected"

#: In the order a Repeat option combo should present them.
REPEATS = (REPEAT_NONE, REPEAT_WRAPPED, REPEAT_REFLECTED)


def parameter_field(
    shape: str,
    region: Rect,
    start: Point,
    end: Point,
    *,
    coords: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """The float `t` table for `shape` over `region`, before any repeat mode.

    Built with one `np.meshgrid` call over the region's own extent, float32,
    one allocation per call. `start`/`end` and `region` share one coordinate
    system (document pixels); the field is evaluated at every pixel `region`
    covers, regardless of where `region` sits relative to the drag, so the
    same document pixel gets the same value however the caller windows it.

    `coords`, None or `(xs, ys)`, evaluates every pixel at those coordinates
    instead of its own: a 1D pair (one per column, one per row) is
    meshgridded as the region's own are, anything else is broadcast to the
    region's shape. What lets every copy a symmetry makes of a pixel take one
    `t`, so the ramp wraps where the lattice anchor puts the cell edge
    (`geometry.PatternLattice.home`); None changes nothing.

    A zero-length drag (`start == end`) yields an all-zero field for the four
    length-dependent shapes rather than dividing by zero; Conical ignores the
    drag's length entirely (its formula never reads `len2`) and still sweeps
    a full turn.
    """
    if shape not in SHAPES:
        raise ValueError(f"unknown gradient shape {shape!r}")

    dx = float(end.x - start.x)
    dy = float(end.y - start.y)
    len2 = dx * dx + dy * dy

    if coords is None:
        xs = np.arange(region.x, region.right, dtype=np.float32)
        ys = np.arange(region.y, region.bottom, dtype=np.float32)
    else:
        xs, ys = (np.asarray(c, dtype=np.float32) for c in coords)
    if xs.ndim == 1 and ys.ndim == 1:
        gx, gy = np.meshgrid(xs, ys)
    else:
        extent = (region.h, region.w)
        gx, gy = np.broadcast_to(xs, extent), np.broadcast_to(ys, extent)
    px = gx - np.float32(start.x)
    py = gy - np.float32(start.y)

    if shape == SHAPE_CONICAL:
        t = (np.arctan2(py, px) - math.atan2(dy, dx)) / (2.0 * math.pi)
        return (t % 1.0).astype(np.float32)

    if len2 == 0.0:
        return np.zeros((region.h, region.w), dtype=np.float32)

    if shape == SHAPE_LINEAR:
        t = (px * dx + py * dy) / len2
    elif shape == SHAPE_LINEAR_REFLECTED:
        t = np.abs(px * dx + py * dy) / len2
    elif shape == SHAPE_RADIAL:
        t = np.sqrt(px * px + py * py) / math.sqrt(len2)
    else:  # SHAPE_DIAMOND
        t = (np.abs(px * dx + py * dy) + np.abs(px * dy - py * dx)) / len2

    return t.astype(np.float32)


def apply_repeat(t: np.ndarray, mode: str) -> np.ndarray:
    """`t` folded through `mode`. Applied after `parameter_field`, before a
    colour or index is chosen.

    None clips to 0..1, Wrapped is `t % 1.0`, Reflected mirrors past each
    integer boundary (`t = 1.5` and `t = 0.5` land on the same value, and a
    `t` already inside 0..1 passes through unchanged).
    """
    if mode == REPEAT_NONE:
        return np.clip(t, 0.0, 1.0).astype(np.float32)
    if mode == REPEAT_WRAPPED:
        return (t % 1.0).astype(np.float32)
    if mode == REPEAT_REFLECTED:
        u = t % 2.0
        return np.where(u > 1.0, 2.0 - u, u).astype(np.float32)
    raise ValueError(f"unknown gradient repeat mode {mode!r}")


def lerp_rgba(start, end, t: np.ndarray) -> np.ndarray:
    """Straight-alpha per-channel lerp between two RGBA 4-tuples at `t`.

    `start`/`end` are RGBA 4-tuples in 0..255; `t` is a `(h, w)` float array,
    normally the output of `apply_repeat`. Rounding matches
    `core/stamp.py`'s `composite_over` and `core/flatten.py`'s convention
    (`np.rint` on the clipped 0..1 float, not `astype` truncation), so a
    gradient and a save cannot disagree by a unit.
    """
    t = np.asarray(t, dtype=np.float32)
    start_f = np.asarray(start, dtype=np.float32) / 255.0
    end_f = np.asarray(end, dtype=np.float32) / 255.0
    mixed = start_f[None, None, :] + (end_f - start_f)[None, None, :] * t[:, :, None]
    return np.rint(np.clip(mixed, 0.0, 1.0) * 255.0).astype(np.uint8)


#: Rows per band in `lerp_rgba_premultiplied`.
LERP_BAND_ROWS = 256


def lerp_rgba_premultiplied(start, end, t: np.ndarray) -> np.ndarray:
    """`lerp_rgba`, but with RGB interpolated premultiplied by alpha.

    A straight lerp from red to clear black passes through a half-opacity
    *dark* red, which shows as a muddy band; premultiplied, the middle is a
    half-opacity red and the fade is clean. Alpha lerps straight either way.

    Endpoints of equal alpha (every opaque ramp) return `lerp_rgba` verbatim,
    so those stay byte-identical. Where the lerped alpha is exactly 0 (only at
    a clear endpoint's own `t`) RGB falls back to the straight lerp, so the
    endpoints are reproduced exactly as `lerp_rgba` reproduces them.

    Computed in row bands of `LERP_BAND_ROWS`, the result being per pixel:
    over a whole 5000x5000 region its float temporaries added about 1 GB of
    peak memory to every recompute.
    """
    if int(start[3]) == int(end[3]):
        return lerp_rgba(start, end, t)
    t = np.asarray(t, dtype=np.float32)
    out = np.empty((*t.shape, 4), dtype=np.uint8)
    for y in range(0, t.shape[0], LERP_BAND_ROWS):
        band = slice(y, y + LERP_BAND_ROWS)
        out[band] = _premultiplied_band(start, end, t[band])
    return out


def _premultiplied_band(start, end, t: np.ndarray) -> np.ndarray:
    t = t[:, :, None]
    start_f = np.asarray(start, dtype=np.float32) / np.float32(255.0)
    end_f = np.asarray(end, dtype=np.float32) / np.float32(255.0)
    a = start_f[3] + (end_f[3] - start_f[3]) * t
    straight = start_f[:3] + (end_f[:3] - start_f[:3]) * t
    pre_start = start_f[:3] * start_f[3]
    pre_end = end_f[:3] * end_f[3]
    premul = pre_start + (pre_end - pre_start) * t
    rgb = np.where(a > 0.0, premul / np.where(a > 0.0, a, np.float32(1.0)), straight)
    mixed = np.concatenate((rgb, a), axis=2)
    return np.rint(np.clip(mixed, 0.0, 1.0) * 255.0).astype(np.uint8)
