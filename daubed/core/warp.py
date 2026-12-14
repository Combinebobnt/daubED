"""Inverse gather in pixel-edge coordinates, over one bounded output tile.

Each output asks where in the original plane to read. Indexed and Nearest
gathers copy one pixel verbatim. Smooth RGBA modes interpolate alpha and
alpha-weighted colour together so invisible RGB cannot tint a visible edge.
Out-of-range Transparent taps keep their share of the filter weight, as if
reading an infinite clear border.
No source-sized float buffer or maximum displacement is needed.
"""

from collections.abc import Callable
from operator import index

import numpy as np

from daubed.core.edges import EdgeBehaviour, remap_axis
from daubed.core.geometry import Rect
from daubed.core.progress import check_cancelled

InverseMap = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
NEAREST = "nearest"
BILINEAR = "bilinear"
SUPERSAMPLE = "supersample"
SAMPLINGS = (NEAREST, BILINEAR, SUPERSAMPLE)
_MAX_COORD = 2**50


def _mapped(mapper, x, y, shape):
    u, v = mapper(x, y)
    coords = tuple(np.asarray(c, dtype=np.float64) for c in (u, v))
    for c in coords:
        if not ((c >= -_MAX_COORD) & (c <= _MAX_COORD)).all():
            raise ValueError("warp coordinates must be finite and within +/- 2**50")
        np.broadcast_to(c, shape)  # validate without densifying a sparse axis
    return coords


def _valid(valid_x, valid_y):
    # One axis may be Transparent while the other is not (a wrapped angle axis).
    if valid_x is None:
        return valid_y
    return valid_x if valid_y is None else valid_x & valid_y


def _gather(source, u, v, edge, clear=0, *, edge_x=None):
    x, valid_x = remap_axis(u, source.shape[1], edge if edge_x is None else edge_x)
    y, valid_y = remap_axis(v, source.shape[0], edge)
    # Keep advanced indexing even when the map returns two scalars: filling
    # missing taps must write an owned array, never a view of a source pixel.
    out = source[np.atleast_1d(y), np.atleast_1d(x)]
    valid = _valid(valid_x, valid_y)
    if valid is not None:
        # A lone axis mask keeps that axis's sparse shape.
        out[~np.broadcast_to(valid, out.shape[:out.ndim - source.ndim + 2])] = clear
    return out


def _mixed_box(source, left, top, shape, edge, mix):
    """Mix nine integer taps in premultiplied space, rounding only the result."""
    alpha = np.zeros(shape, dtype=np.uint32)
    colour = np.zeros((*shape, 3), dtype=np.uint32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            tap = _gather(source, left + dx, top + dy, edge)
            weight = mix if dx or dy else 900 - 8 * mix
            a = tap[..., 3].astype(np.uint32) * weight
            alpha += a
            colour += tap[..., :3] * a[..., None]

    out = np.empty((*shape, 4), dtype=np.uint8)
    out[..., 3] = (alpha + 450) // 900
    rgb = (colour + (alpha // 2)[..., None]) // np.maximum(alpha[..., None], 1)
    out[..., :3] = np.where(out[..., 3:] != 0, rgb, 0)
    return out


def _bilinear_axes(u, v, width, height, edge, *, edge_x=None):
    u, v = u - 0.5, v - 0.5
    left, top = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    fx, fy = u - left, v - top
    # Remap the four axis taps once, not both coordinates for every pair.
    def taps(index, fraction, size, edge):
        return tuple(((index + i, None) if edge is None else remap_axis(index + i, size, edge), w)
                     for i, w in enumerate((1 - fraction, fraction)))

    return (taps(left, fx, width, edge if edge_x is None else edge_x),
            taps(top, fy, height, edge))


def _accumulate(source, u, v, edge, acc, weight, *, edge_x=None):
    xtaps, ytaps = _bilinear_axes(u, v, source.shape[1], source.shape[0], edge, edge_x=edge_x)
    for (y, valid_y), wy in ytaps:
        for (x, valid_x), wx in xtaps:
            tap = source[y, x]
            alpha = tap[..., 3] * (wy * wx * weight)
            if (valid := _valid(valid_x, valid_y)) is not None:
                alpha *= valid
            acc[..., 3] += alpha
            acc[..., :3] += tap[..., :3] * alpha[..., None]


def _straight_bytes(acc, *, tie_slack=0.0):
    alpha = acc[..., 3:]
    np.divide(acc[..., :3], alpha, out=acc[..., :3], where=alpha >= 0.5 - tie_slack)
    np.copyto(acc[..., :3], 0, where=alpha < 0.5 - tie_slack)
    acc += 0.5 + tie_slack
    np.floor(acc, out=acc)
    np.clip(acc, 0, 255, out=acc)
    return acc.astype(np.uint8)


def sample_path(source, rect: Rect, stations, *, step=1, centre=None):
    """Integrate clamped bilinear reads of RGBA before converting to bytes.

    Stations contain an inverse map and its normalized weight. The optional
    fixed centre keeps the original bytes, including RGB under zero alpha.
    The packed view gathers one scalar per tap; channel-first accumulators
    keep the four float64 additions contiguous. Neither copies the source.
    """
    x = np.arange(rect.x, rect.right, step, dtype=np.float64)[None, :] + 0.5
    y = np.arange(rect.y, rect.bottom, step, dtype=np.float64)[:, None] + 0.5
    packed = source.view('<u4')[..., 0] if source.strides[-1] == 1 else None
    acc = np.zeros((4, y.size, x.size), dtype=np.float64)
    for mapper, weight in stations:
        check_cancelled()
        u, v = mapper(x, y)
        if packed is None:
            _accumulate(source, u, v, EdgeBehaviour.CLAMP, acc.transpose(1, 2, 0), weight)
            continue
        xtaps, ytaps = _bilinear_axes(u, v, source.shape[1], source.shape[0], EdgeBehaviour.CLAMP)
        for (iy, _), wy in ytaps:
            wy = wy * weight
            for (ix, _), wx in xtaps:
                tap = packed[iy, ix]
                alpha = (tap >> 24) * (wy * wx)
                acc[3] += alpha
                acc[0] += (tap & 255) * alpha
                acc[1] += ((tap >> 8) & 255) * alpha
                acc[2] += ((tap >> 16) & 255) * alpha
    # Repeated floating-point additions can leave a mathematical half-byte
    # tie a few ulps below the threshold. Leave legacy warp rounding alone.
    result = _straight_bytes(acc.transpose(1, 2, 0), tie_slack=1e-11)
    if centre is not None:
        cy, cx = (y[:, 0] == centre[1], x[0] == centre[0])
        if cy.any() and cx.any():
            result[cy, cx] = source[int(centre[1]), int(centre[0])]
    return result


def translation_taps(stations):
    """Collapse overlapping bilinear taps on a path of constant offsets."""
    taps = {}
    for dx, dy, weight in stations:
        xtaps, ytaps = _bilinear_axes(dx + 0.5, dy + 0.5, 1, 1, None)
        for (y, _), wy in ytaps:
            for (x, _), wx in xtaps:
                if (w := wy * wx * weight):
                    taps[x, y] = taps.get((x, y), 0) + w
    return tuple((x, y, w) for (x, y), w in taps.items())


def sample_translation_path(source, rect: Rect, taps, *, step=1):
    """Use a tile-local premultiplied halo and stream shifted views into a sum."""
    x0 = min(x for x, _, _ in taps)
    x1 = max(x for x, _, _ in taps)
    y0 = min(y for _, y, _ in taps)
    y1 = max(y for _, y, _ in taps)
    width = (rect.w - 1) // step * step + 1
    height = (rect.h - 1) // step * step + 1
    # Sparse display grids must not allocate the pixels they skip.
    if step == 1:
        xx = np.arange(rect.x + x0, rect.x + width + x1).clip(0, source.shape[1] - 1)
        yy = np.arange(rect.y + y0, rect.y + height + y1).clip(0, source.shape[0] - 1)
        plane = source[yy[:, None], xx].astype(np.float64)
        plane[..., :3] *= plane[..., 3:]
        acc = np.zeros((height, width, 4), dtype=np.float64)
        work = np.empty_like(acc)
        for x, y, weight in taps:
            check_cancelled()
            dx, dy = x - x0, y - y0
            np.multiply(plane[dy:dy+height, dx:dx+width], weight, out=work)
            acc += work
    else:
        xx = np.arange(rect.x, rect.right, step)
        yy = np.arange(rect.y, rect.bottom, step)[:, None]
        acc = np.zeros((yy.size, xx.size, 4), dtype=np.float64)
        for x, y, weight in taps:
            check_cancelled()
            tap = _gather(source, xx + x, yy + y, EdgeBehaviour.CLAMP)
            alpha = tap[..., 3] * weight
            acc[..., 3] += alpha
            acc[..., :3] += (tap[..., :3] * tap[..., 3:].astype(np.float64)) * weight
    return _straight_bytes(acc, tie_slack=1e-11)


def sample_warp(
    source: np.ndarray,
    rect: Rect,
    mapper: InverseMap,
    *,
    step: int = 1,
    edge: EdgeBehaviour = EdgeBehaviour.CLAMP,
    sampling: str = BILINEAR,
    clear_index: int | None = None,
    box_mix: int = 0,
    edge_x: EdgeBehaviour | None = None,
    origin: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Sample absolute destination centres (or their four quarter offsets).

    The mapper returns broadcastable coordinates local to `source`. For a
    source crop, the map must subtract that crop's origin, and `origin` names
    it: Supersampling's test for an untouched pixel compares in absolute
    coordinates, so without it a crop's identity pixels read as moved. Exact
    single-tap reads preserve hidden RGB; at 2x2 quality, fixed points stay
    byte-exact.
    Indexed sources always use Nearest, regardless of the sampling choice.
    A positive `box_mix` instead mixes integer RGBA reads with their eight
    neighbours. Edge handling applies to each tap, not just the donor.
    `edge_x`, when given, replaces `edge` on the horizontal axis only.
    """
    step = index(step)
    if step < 1:
        raise ValueError("warp step must be positive")
    if sampling not in SAMPLINGS:
        raise ValueError(f"unknown warp sampling: {sampling!r}")
    indexed = source.ndim == 2
    if (source.dtype != np.uint8 or not source.size
            or not (indexed or (source.ndim == 3 and source.shape[2] == 4))):
        raise ValueError("warp source must be a non-empty uint8 index or RGBA plane")
    box_mix = index(box_mix)
    supersample = sampling == SUPERSAMPLE
    if not 0 <= box_mix <= 100 or (box_mix and (indexed or supersample)):
        raise ValueError("warp box_mix must be 0..100 and needs RGBA without supersampling")
    if box_mix and edge_x is not None:
        raise ValueError("warp box_mix does not take a separate horizontal edge")
    if indexed and EdgeBehaviour.TRANSPARENT in (edge, edge_x):
        if clear_index is None or not 0 <= index(clear_index) <= 255:
            raise ValueError("indexed Transparent requires a clear index byte")

    x = np.arange(rect.x, rect.right, step, dtype=np.float64)[None, :] + 0.5
    y = np.arange(rect.y, rect.bottom, step, dtype=np.float64)[:, None] + 0.5
    shape = (len(y), x.size)
    if rect.is_empty:
        return np.empty(shape + source.shape[2:], dtype=np.uint8)
    u, v = _mapped(mapper, x, y, shape)
    left, top = np.floor(u), np.floor(v)
    if box_mix:
        if not ((u == left + 0.5).all() and (v == top + 0.5).all()):
            raise ValueError("warp box_mix requires source pixel centres")
        return _mixed_box(source, left.astype(np.int64), top.astype(np.int64),
                          shape, edge, box_mix)
    if indexed or sampling == NEAREST:
        out = _gather(source, left.astype(np.int64), top.astype(np.int64),
                      edge, clear_index if indexed else 0, edge_x=edge_x)
        result_shape = shape + source.shape[2:]
        return np.broadcast_to(out, result_shape).copy() if out.shape != result_shape else out

    if supersample:
        exact = (u + origin[0] == x) & (v + origin[1] == y)
    else:
        exact = (u == left + 0.5) & (v == top + 0.5)
    exact = np.broadcast_to(exact, shape)

    def exact_bytes():
        return np.broadcast_to(
            _gather(source, left.astype(np.int64), top.astype(np.int64), edge, edge_x=edge_x),
            (*shape, 4)
        )

    if exact.all():
        return exact_bytes().copy()

    acc = np.zeros((*shape, 4), dtype=np.float64)
    if supersample:
        for dy in (-0.25, 0.25):
            for dx in (-0.25, 0.25):
                qu, qv = _mapped(mapper, x + dx, y + dy, shape)
                _accumulate(source, qu, qv, edge, acc, 0.25, edge_x=edge_x)
    else:
        _accumulate(source, u, v, edge, acc, 1, edge_x=edge_x)
    out = _straight_bytes(acc)
    if exact.any():
        out[exact] = exact_bytes()[exact]
    return out
