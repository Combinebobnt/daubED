"""Sample a shrinking image using a lazy premultiplied mip pyramid.

Each sample's Jacobian chooses up to eight taps along its longer column;
the remaining span selects two mip levels to blend between. A 1.25-pixel
allowance keeps small footprints bilinear and the top level caps both LOD
and tap spread. Derivatives belong to a destination pixel, not the tile or
preview step, so subsampling the output doesn't change the pixels it keeps.

Levels box-average 2x2 pixels with the requested edge padding. Wrap and
Mirror fold coordinates before scaling to the level's actual dimensions.
Wrap's terminal texel averages the actual pixels without padding bias.
Clamp suppresses derivatives on axes outside the source so a footprint
past the far edge filters along that edge, not back into the picture.
"""

from threading import RLock
from weakref import ref

import numpy as np

from daubed.core.edges import EdgeBehaviour, remap_axis
from daubed.core.progress import check_cancelled
from daubed.core.warp import _accumulate, _bilinear_axes, _straight_bytes


def _box_level(source, edge):
    height, width = source.shape[:2]
    h, w = (height + 1) // 2, (width + 1) // 2
    out = np.zeros((h, w, 4), dtype=np.float32)
    xx, yy = 2*np.arange(w), 2*np.arange(h)
    xtaps = (remap_axis(xx, width, edge), remap_axis(xx + 1, width, edge))
    ytaps = (remap_axis(yy, height, edge), remap_axis(yy + 1, height, edge))
    # Level zero is never copied to a source-sized float plane.
    rows = max(1, 65536 // w)
    for start in range(0, h, rows):
        check_cancelled()
        band = slice(start, min(start + rows, h))
        if width % 2 == 0 and 2*band.stop <= height and source.dtype == np.uint8:
            taps = tuple(source[2*start+dy:2*band.stop:2, dx::2]
                         for dy in (0, 1) for dx in (0, 1))
            # uint16 safely holds RGB * alpha. Accumulate the four terms in float32.
            for tap in taps:
                out[band, :, :3] += np.multiply(tap[..., :3], tap[..., 3:], dtype=np.uint16)
                out[band, :, 3] += tap[..., 3]
            out[band] *= np.float32(0.25)
            continue
        for y, vy in ytaps:
            for x, vx in xtaps:
                tap = source[y[band, None], x].astype(np.float32, copy=False)
                if source.dtype == np.uint8:
                    tap[..., :3] *= tap[..., 3:]
                if vy is not None:
                    tap *= (vy[band, None] & vx)[..., None]
                out[band] += tap * np.float32(0.25)
    check_cancelled()
    out.flags.writeable = False
    return out


def _wrap_mean(source):
    """An odd wrap box repeats edge pixels; only the real pixels count at 1x1."""
    h, w = source.shape[:2]
    total = np.zeros(4, np.float64)
    rows = max(1, 65536 // w)
    for start in range(0, h, rows):
        check_cancelled()
        band = source[start:start + rows]
        for channel in range(3):
            total[channel] += np.multiply(band[..., channel], band[..., 3], dtype=np.uint16).sum()
        total[3] += band[..., 3].sum()
    level = (total / (h*w)).astype(np.float32).reshape(1, 1, 4)
    level.flags.writeable = False
    return level


def _power_of_two(n):
    return n & (n - 1) == 0


_lock = RLock()
_cache = None
levels_built = 0


class _Pyramid:
    def __init__(self, shape, edge):
        self.top = (max(shape[:2]) - 1).bit_length()
        self.edge = edge
        self._levels = ()
        self._strips = {}

    def strip(self, source, axis, end):
        i = source.shape[axis] - 1 if end else 0
        slices = (slice(i, i + 1), slice(None))
        strip = source[slices if axis == 0 else slices[::-1]]
        with _lock:
            key = (axis, end)
            if key not in self._strips:
                self._strips[key] = _Pyramid(strip.shape, self.edge)
            return strip, self._strips[key]

    def through(self, source, level):
        global levels_built
        with _lock:
            while len(self._levels) < level:
                previous = self._levels[-1] if self._levels else source
                if (len(self._levels) + 1 == self.top and self.edge is EdgeBehaviour.WRAP
                        and not all(map(_power_of_two, source.shape[:2]))):
                    next_level = _wrap_mean(source)
                else:
                    next_level = _box_level(previous, self.edge)
                self._levels += (next_level,)
                levels_built += 1
            return (source, *self._levels[:level])


def _source_gone(source_ref):
    global _cache
    with _lock:
        if _cache is not None and _cache[0] is source_ref:
            _cache = None


def pyramid_for(source, revision, edge):
    """Reuse completed levels only for the same live source and revision."""
    global _cache
    key = (revision, source.shape, source.dtype, edge)
    with _lock:
        if _cache is None or _cache[0]() is not source or _cache[1] != key:
            _cache = (ref(source, _source_gone), key, _Pyramid(source.shape, edge))
        return _cache[2]


def drop_pyramid_cache():
    global _cache
    with _lock:
        _cache = None


def _level_axis(coord, size, level_size, edge):
    if edge is EdgeBehaviour.WRAP:
        coord = coord % size
    elif edge is EdgeBehaviour.MIRROR:
        if size == 1:
            return np.full_like(coord, 0.5)
        period = 2 * (size - 1)
        folded = (coord - 0.5) % period
        coord = 0.5 + np.minimum(folded, period - folded)
    elif edge is EdgeBehaviour.CLAMP:
        coord = np.clip(coord, 0.5, size - 0.5)
    return coord * (level_size / size)


def _sample_level(level, source, u, v, edge):
    acc = np.zeros((u.size, 4), dtype=np.float64)
    if level is source:
        _accumulate(source, u, v, edge, acc, 1)
        return acc
    h, w = level.shape[:2]
    u = _level_axis(u, source.shape[1], w, edge)
    v = _level_axis(v, source.shape[0], h, edge)
    xtaps, ytaps = _bilinear_axes(u, v, w, h, edge)
    for (y, vy), wy in ytaps:
        for (x, vx), wx in xtaps:
            weight = wy * wx
            if vx is not None:
                weight *= vx & vy
            acc += level[y, x] * weight[:, None]
    return acc


def _blend_fill(acc, fill, amount):
    target = np.asarray(fill, dtype=np.float64).copy()
    target[:3] *= target[3]
    acc *= 1 - amount[..., None]
    acc += target * amount[..., None]


def sample_footprint(source, pyramid, u, v, jx, jy, edge, valid, fill, *, max_taps=8, fog=None):
    """Return RGBA bytes; invalid horizon samples take fill without reading a donor.

    ``jx`` and ``jy`` are (du, dv) pairs, broadcastable to the output grid.
    ``fog`` optionally gives the per-pixel premultiplied blend toward fill.
    """
    shape = np.broadcast_shapes(np.shape(u), np.shape(v), np.shape(valid))
    out = np.empty((*shape, 4), dtype=np.uint8)
    valid = np.broadcast_to(valid, shape)
    out[~valid] = fill
    if not valid.any():
        return out

    def live(a):
        return np.broadcast_to(a, shape)[valid]

    u, v = live(u), live(v)
    ux, vx = map(live, jx)
    uy, vy = map(live, jy)
    acc = _filter(source, pyramid, u, v, ux, vx, uy, vy, edge, max_taps)
    if fog is not None:
        _blend_fill(acc, fill, live(fog))
    out[valid] = _straight_bytes(acc)
    return out


def _filter(source, pyramid, u, v, ux, vx, uy, vy, edge, max_taps):
    if edge is EdgeBehaviour.CLAMP:
        return _filter_clamp(source, pyramid, u, v, ux, vx, uy, vy, max_taps)
    return _filter_taps(source, pyramid, u, v, ux, vx, uy, vy, edge, max_taps)


def _filter_clamp(source, pyramid, u, v, ux, vx, uy, vy, max_taps):
    h, w = source.shape[:2]
    out = np.empty((u.size, 4), dtype=np.float64)
    small = (np.hypot(ux, vx) <= 1.25) & (np.hypot(uy, vy) <= 1.25)
    if small.any():
        out[small] = _sample_level(source, source, u[small], v[small], EdgeBehaviour.CLAMP)
    inside = ~small
    # A mip of the whole picture mixes interior pixels into the outer row or
    # column even with the outward Jacobian component zeroed. Mip the strip itself.
    for axis, coord, size in ((0, v, h), (1, u, w)):
        for end, outside in ((False, coord < 0), (True, coord >= size)):
            use = outside & inside
            if not use.any():
                continue
            strip, strip_pyramid = pyramid.strip(source, axis, end)
            fixed = np.full(np.count_nonzero(use), 0.5)
            zero = np.zeros_like(fixed)
            if axis == 0:
                args = (u[use], fixed, ux[use], zero, uy[use], zero)
            else:
                args = (fixed, v[use], zero, vx[use], zero, vy[use])
            out[use] = _filter(strip, strip_pyramid, *args, EdgeBehaviour.CLAMP, max_taps)
            inside[use] = False
    if inside.any():
        out[inside] = _filter_taps(source, pyramid, u[inside], v[inside], ux[inside], vx[inside],
                                   uy[inside], vy[inside], EdgeBehaviour.CLAMP, max_taps)
    return out


def _filter_taps(source, pyramid, u, v, ux, vx, uy, vy, edge, max_taps):
    len_x, len_y = np.hypot(ux, vx), np.hypot(uy, vy)
    major, minor = np.maximum(len_x, len_y), np.minimum(len_x, len_y)
    if major.max() <= 1.25:
        return _sample_level(source, source, u, v, edge)
    along_x = len_x >= len_y
    n = np.ceil(major / (1.25 * np.maximum(minor, 1))).clip(1, max_taps).astype(np.intp)
    lod = np.log2(np.maximum(1, major / (1.25 * n))).clip(0, pyramid.top)
    lower, upper = np.floor(lod).astype(np.intp), np.ceil(lod).astype(np.intp)
    levels = pyramid.through(source, int(upper.max()))
    acc = np.zeros((u.size, 4), dtype=np.float64)

    # The terminal level has no directional detail left. Never spread taps there.
    # Transparent still needs its capped footprint to preserve coverage as LOD crosses the cap.
    saturated = (lower == pyramid.top) & (edge is not EdgeBehaviour.TRANSPARENT)
    if saturated.any():
        if pyramid.top:
            acc[saturated] = levels[-1][0, 0]
        else:
            acc[saturated] = _sample_level(levels[-1], source, u[saturated], v[saturated], edge)

    spread = np.minimum(1, (1.25 * n * 2.0**pyramid.top) / np.maximum(major, 1))
    du, dv = np.where(along_x, ux, uy) * spread, np.where(along_x, vx, vy) * spread
    for k, level in enumerate(levels):
        rows = np.flatnonzero(~saturated & ((lower == k) | (upper == k)))
        if not rows.size:
            continue
        ns = n[rows]
        weights = (1 - np.abs(lod[rows] - k)) / ns
        for i in range(int(ns.max())):
            check_cancelled()
            active = ns > i
            picks = rows[active]
            offset = (i + 0.5) / ns[active] - 0.5
            samples = _sample_level(level, source, u[picks] + offset*du[picks],
                                    v[picks] + offset*dv[picks], edge)
            acc[picks] += samples * weights[active, None]

    return acc
