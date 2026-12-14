"""The Line/Curve pen's footprint: a dab folded along a whole path at once.

The Brush builds its coverage dab by dab as the pointer moves, writing as it
goes. A Line knows its whole path before anything is written and writes
nothing until it lands, so it needs the same dabs folded into one footprint
instead. These are the Brush's own kernels (`core.stamp`), placed the way the
Brush places them, combined by maximum as the Brush's coverage buffer combines
them, so a Line and a Brush stroke along the same centres agree to the kernel.

Three shapes, from cheapest to richest:

- `pen_footprint`, a boolean mask: the hard pen, `dab_mask` at every point.
- `pen_coverage`, float coverage at whole pixels: `dab_coverage` at every
  point, for a soft (hardness below 100) pen without anti-aliasing.
- `pen_coverage_fine`, float coverage with the dabs between pixels: the
  anti-aliased pen. The Brush can only place dabs between pixels zoomed in,
  where the pointer carries sub-pixel position; a Line knows its exact
  geometry at every zoom, so it walks real-valued centres along it.

**Size is the dab's width, odd or even**, placed as a Brush dab is: the box
spans `x - side // 2` to `x - side // 2 + side - 1`, so an even dab puts the
point on the lower-right of its four middle pixels.

**A dashed fine path measures Chebyshev arc length**, `max(|dx|, |dy|)` per
piece, which equals the Bresenham step count `curve.dashed` measures on a
straight line, so a dash keeps its length when Anti-alias is ticked, diagonal
included. A Dot run is one centre at its start.

**End caps** are separate footprints folded into the line's by maximum, never
dashed. `line_footprint` is the whole order: trim the body by each cap's
length, dash the trimmed body, stamp it, then fold the caps in. `S` is
`cap_px(width, cap_size)`.

- **none**: the pen's own end, whatever the tip makes.
- **round**: the last `width / 2` of arc length re-stamped with Round dabs of
  the line's width, the body trimmed by the same length, so a Square or Full
  round tip gets a round end and a Round tip draws exactly what none does.
  Anti-aliased the pen is already Round, so a solid line takes no trim and no
  cap at all; a dashed one still gets its solid tail.
- **dot**: one dab of side `S` in the line's own tip and hardness, centred on
  the end node, no trim.
- **arrow**: an isosceles triangle, apex on the end node, `S` long and `S`
  wide at its base, pointing along the chord from `S` of arc back to the end
  on the untrimmed path, so a curve that bends inside the head points where
  it visibly arrives. The body is trimmed by `S`, so the pen's own end sits
  inside the base rather than poking through the apex. A path with no length
  has no direction, so its arrow draws as none.

The hard arrow is an inclusive test at pixel centres, symmetric under every
rotation and mirror (an edge through a centre keeps it), with the apex pixel
forced on. A half-open polygon fill is the wrong rule here: it treats the
two sides of an axis differently, and drops the apex pixel of a rightward
head. The coverage arrow is `clip(min_i(d_i) / band + 0.5, 0, 1)` over the
three signed edge distances, `band` being `arrow_band`: the pen's own falloff
width, one pixel at full hardness and wider below it, so a soft line gets an
equally soft head.

Qt-free, as every module in `core/` is.
"""

from __future__ import annotations

import math

import numpy as np

from daubed.core.curve import dash_runs, dashed
from daubed.core.geometry import SUBPIXEL, Rect
from daubed.core.path import chord, fine_path, flatten, trim, trim_fine
from daubed.core.rasterise import EDGE_SLACK
from daubed.core.stamp import (
    TIP_ROUND,
    aa_box_side,
    continuous_step,
    dab_coverage,
    dab_coverage_at,
    dab_mask,
    falloff_radius,
    fine_box,
)

__all__ = [
    "CAP_KINDS",
    "MAX_CAP_PX",
    "arrow_band",
    "arrow_coverage",
    "arrow_mask",
    "cap_coverage",
    "cap_coverage_fine",
    "cap_footprint",
    "cap_px",
    "fine_centres",
    "line_footprint",
    "pen_coverage",
    "pen_coverage_fine",
    "pen_footprint",
]

CAP_KINDS = ("none", "round", "dot", "arrow")

#: The largest cap side, in pixels, whatever width and Cap size ask for.
MAX_CAP_PX = 260

#: Slack on arc-length comparisons, in pixels, so float error never drops the
#: centre due exactly at a run's end.
_SLACK = 1e-6


def _box_rect(points, side: int) -> Rect:
    lo = side // 2
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return Rect.from_bounds(min(xs) - lo, min(ys) - lo, max(xs) - lo + side, max(ys) - lo + side)


def pen_footprint(points, side: int, tip: str) -> tuple[Rect, np.ndarray]:
    """The union of `dab_mask(side, tip)` stamped at every whole-pixel point,
    over the smallest rect holding every dab.

    Coordinates may be negative or reach past any document: this is scene
    space, narrowed to the canvas by the caller, not clipped here.
    """
    side = max(1, int(side))
    rect = _box_rect(points, side)
    mask = np.zeros((rect.h, rect.w), dtype=bool)
    dab = dab_mask(side, tip)
    lo = side // 2
    for x, y in points:
        left, top = x - lo - rect.x, y - lo - rect.y
        mask[top : top + side, left : left + side] |= dab
    return rect, mask


def pen_coverage(points, side: int, hardness: int, tip: str) -> tuple[Rect, np.ndarray]:
    """`dab_coverage(side, hardness, False, tip)` folded by maximum at every
    whole-pixel point, as float32 in 0..1, over `pen_footprint`'s rect."""
    side = max(1, int(side))
    rect = _box_rect(points, side)
    coverage = np.zeros((rect.h, rect.w), dtype=np.float32)
    kernel = dab_coverage(side, hardness, False, tip)
    lo = side // 2
    for x, y in points:
        left, top = x - lo - rect.x, y - lo - rect.y
        window = coverage[top : top + side, left : left + side]
        np.maximum(window, kernel, out=window)
    return rect, coverage


def _dedupe(path) -> list[tuple[float, float]]:
    kept = [(float(path[0][0]), float(path[0][1]))]
    for x, y in path[1:]:
        if (x, y) != kept[-1]:
            kept.append((float(x), float(y)))
    return kept


def fine_centres(path, side: int, style: str) -> list[tuple[int, int]]:
    """The anti-aliased pen's dab centres along the float polyline `path`, in
    `SUBPIXEL` units: `continuous_step(side)` apart or closer, each run's
    first and last centre exactly on its ends, consecutive repeats dropped.

    `path` is in pixel-centre coordinates (pixel `i`'s centre is `i`), the
    convention the whole-pixel points use, so an even pen's centre lands half
    a pixel up-left of the point exactly as its hard dab does.
    """
    vertices = _dedupe(path)
    xs = np.array([v[0] for v in vertices], dtype=np.float64)
    ys = np.array([v[1] for v in vertices], dtype=np.float64)
    dx, dy = np.diff(xs), np.diff(ys)
    euclid = np.concatenate(([0.0], np.cumsum(np.hypot(dx, dy))))
    cheb = np.concatenate(([0.0], np.cumsum(np.maximum(np.abs(dx), np.abs(dy)))))
    total = float(cheb[-1])

    runs = dash_runs(style, side - 1)
    if runs is None:
        spans = [(0.0, total)]
    else:
        on, off = runs
        period = on + off
        spans = []
        start = 0.0
        while start <= total + _SLACK:
            spans.append((start, min(start + on - 1, total)))
            start += period

    step = continuous_step(side)
    positions: list[float] = []
    for a, b in spans:
        if len(vertices) == 1:
            positions.append(0.0)
            continue
        ea, eb = np.interp((a, b), cheb, euclid)
        count = max(0, math.ceil((eb - ea) / step - _SLACK))
        if count == 0:
            positions.append(float(ea))
        else:
            positions.extend(float(ea + (eb - ea) * k / count) for k in range(count + 1))
    along = np.asarray(positions, dtype=np.float64)
    if len(vertices) == 1:
        px, py = np.full(along.shape, xs[0]), np.full(along.shape, ys[0])
    else:
        px, py = np.interp(along, euclid, xs), np.interp(along, euclid, ys)
    fixed_x = np.floor(px * SUBPIXEL + 0.5).astype(np.int64)
    fixed_y = np.floor(py * SUBPIXEL + 0.5).astype(np.int64)
    centres: list[tuple[int, int]] = []
    for cx, cy in zip(fixed_x.tolist(), fixed_y.tolist()):
        if not centres or centres[-1] != (cx, cy):
            centres.append((cx, cy))
    return centres


def pen_coverage_fine(path, side: int, hardness: int, style: str) -> tuple[Rect, np.ndarray]:
    """The anti-aliased Round pen along `path` (`fine_centres`), float32 in
    0..1: `dab_coverage_at` at each centre's phase, placed by `fine_box` on the
    anti-aliased box and folded by maximum, over the rect its ink spans.
    End caps fold in beside it (`line_footprint`), not inside it.
    """
    side = max(1, int(side))
    geo = aa_box_side(side)
    box = geo + 1
    placed = []
    for cx, cy in fine_centres(path, side, style):
        left, top, fx, fy = fine_box(cx, cy, geo)
        placed.append((left, top, fx, fy))
    x0 = min(p[0] for p in placed)
    y0 = min(p[1] for p in placed)
    x1 = max(p[0] for p in placed) + box
    y1 = max(p[1] for p in placed) + box
    coverage = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    for left, top, fx, fy in placed:
        window = coverage[top - y0 : top - y0 + box, left - x0 : left - x0 + box]
        np.maximum(window, dab_coverage_at(side, hardness, fx, fy), out=window)
    # The kernel's box keeps a spare empty column; trim so the rect is the ink.
    rows = np.flatnonzero(coverage.any(axis=1))
    cols = np.flatnonzero(coverage.any(axis=0))
    if rows.size == 0:
        return Rect(x0, y0, 0, 0), coverage[:0, :0]
    top, bottom, left, right = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    trimmed = coverage[top:bottom, left:right]
    return Rect(x0 + int(left), y0 + int(top), int(right - left), int(bottom - top)), trimmed


def cap_px(width: int, cap_size: int) -> int:
    """A cap's side `S`, `cap_size * width + 2`, at most `MAX_CAP_PX`. The
    `+ 2` keeps every Cap size step visible at width 1."""
    return max(1, min(MAX_CAP_PX, int(cap_size) * max(1, int(width)) + 2))


def _empty(dtype) -> tuple[Rect, np.ndarray]:
    return Rect(0, 0, 0, 0), np.zeros((0, 0), dtype=dtype)


def _arrow_vertices(apex, direction, size: float):
    ax, ay = float(apex[0]), float(apex[1])
    norm = math.hypot(direction[0], direction[1])
    dx, dy = direction[0] / norm, direction[1] / norm
    bx, by = ax - size * dx, ay - size * dy
    hx, hy = -dy * size / 2, dx * size / 2
    return ((ax, ay), (bx + hx, by + hy), (bx - hx, by - hy))


def _arrow_rect(vertices, pad: int) -> Rect:
    xs = [v[0] for v in vertices]
    ys = [v[1] for v in vertices]
    return Rect.from_bounds(
        math.floor(min(xs)) - pad,
        math.floor(min(ys)) - pad,
        math.ceil(max(xs)) + pad + 1,
        math.ceil(max(ys)) + pad + 1,
    )


def _edge_distance(vertices, rect: Rect) -> np.ndarray:
    """Each pixel centre's signed distance to the triangle's nearest edge
    line, positive inside: the smallest of the three."""
    cols = np.arange(rect.x, rect.right, dtype=np.float64)
    rows = np.arange(rect.y, rect.bottom, dtype=np.float64)
    x, y = np.meshgrid(cols, rows)
    nearest = None
    for i in range(3):
        (px, py), (qx, qy), (rx, ry) = vertices[i], vertices[(i + 1) % 3], vertices[(i + 2) % 3]
        ex, ey = qx - px, qy - py
        inward = 1.0 if ex * (ry - py) - ey * (rx - px) > 0 else -1.0
        d = (ex * (y - py) - ey * (x - px)) * (inward / math.hypot(ex, ey))
        nearest = d if nearest is None else np.minimum(nearest, d)
    return nearest


def arrow_mask(apex, direction, size: int) -> tuple[Rect, np.ndarray]:
    """The hard arrowhead: the triangle with its apex on `apex`, `size` long
    against the unit-or-not `direction` it points along and `size` wide at its
    base, as a bool mask over its bounding rect. Inclusive at pixel centres,
    with the apex's own pixel always on."""
    vertices = _arrow_vertices(apex, direction, size)
    rect = _arrow_rect(vertices, 0)
    mask = _edge_distance(vertices, rect) >= -EDGE_SLACK
    ax, ay = math.floor(apex[0] + 0.5), math.floor(apex[1] + 0.5)
    mask[ay - rect.y, ax - rect.x] = True
    return rect, mask


def arrow_coverage(apex, direction, size: int, band: float) -> tuple[Rect, np.ndarray]:
    """`arrow_mask`'s triangle as float32 coverage, `clip(d / band + 0.5, 0,
    1)` of the nearest edge's signed distance `d`, so an edge crossing a
    centre covers it half. `band <= 0` is the hard mask exactly."""
    if band <= 0:
        rect, mask = arrow_mask(apex, direction, size)
        return rect, mask.astype(np.float32)
    vertices = _arrow_vertices(apex, direction, size)
    # The fade reaches (band / 2) / sin(half-angle) past a corner: 1.118 band at the apex.
    rect = _arrow_rect(vertices, math.ceil(band * 1.12) + 1)
    coverage = np.clip(_edge_distance(vertices, rect) / band + 0.5, 0.0, 1.0)
    return rect, coverage.astype(np.float32)


def arrow_band(side: int, hardness: int, antialias: bool) -> float:
    """The width an arrowhead's edge fades across for a pen `side` wide: the
    dab's own falloff, from `hardness` percent of its radius to a pixel past
    it, which is one pixel at full hardness. Zero, a hard edge, at full
    hardness without Anti-alias."""
    if not antialias and hardness >= 100:
        return 0.0
    radius = falloff_radius(max(1, int(side)))
    return radius + 1.0 - radius * max(0, min(100, int(hardness))) / 100.0


def _check_kind(kind: str) -> None:
    if kind not in CAP_KINDS:
        raise ValueError(f"unknown end cap: {kind!r}")


def cap_footprint(
    kind: str, end, direction, side: int, cap_px: int, tip: str, *, tail=None
) -> tuple[Rect, np.ndarray]:
    """One end cap of the hard pen as `(Rect, bool)`, for the caller to fold
    into the line's by OR. `end` is the end node; `direction` the arrow's
    (None draws no arrow); `tail` the whole-pixel points a Round cap
    re-stamps, the end node alone when omitted. An empty rect means nothing."""
    _check_kind(kind)
    if kind == "round":
        return pen_footprint(tail or [end], side, TIP_ROUND)
    if kind == "dot":
        return pen_footprint([end], cap_px, tip)
    if kind == "arrow" and direction is not None:
        return arrow_mask(end, direction, cap_px)
    return _empty(bool)


def cap_coverage(
    kind: str, end, direction, side: int, cap_px: int, tip: str, hardness: int, *, tail=None
) -> tuple[Rect, np.ndarray]:
    """`cap_footprint` for the soft whole-pixel pen (`pen_coverage`), as
    float32, folded by maximum."""
    _check_kind(kind)
    if kind == "round":
        return pen_coverage(tail or [end], side, hardness, TIP_ROUND)
    if kind == "dot":
        return pen_coverage([end], cap_px, hardness, tip)
    if kind == "arrow" and direction is not None:
        return arrow_coverage(end, direction, cap_px, arrow_band(side, hardness, False))
    return _empty(np.float32)


def _fine_dab(centre, side: int, hardness: int) -> tuple[Rect, np.ndarray]:
    """One anti-aliased Round dab at the float `centre`, placed as
    `pen_coverage_fine` places one. A whole-pixel centre takes the exact
    kernel, which spares building every phase of a dab as large as a cap."""
    cx = math.floor(centre[0] * SUBPIXEL + 0.5)
    cy = math.floor(centre[1] * SUBPIXEL + 0.5)
    left, top, fx, fy = fine_box(cx, cy, aa_box_side(side))
    if fx == 0 and fy == 0:
        kernel = dab_coverage(side, hardness, True)
    else:
        kernel = dab_coverage_at(side, hardness, fx, fy)
    return Rect(left, top, kernel.shape[1], kernel.shape[0]), kernel


def cap_coverage_fine(
    kind: str, end, direction, side: int, cap_px: int, hardness: int, *, tail=None
) -> tuple[Rect, np.ndarray]:
    """`cap_footprint` for the anti-aliased pen, whose tip is always Round:
    `end` and `tail` are float, `tail` the polyline a Round cap walks."""
    _check_kind(kind)
    if kind == "round":
        return pen_coverage_fine(tail or [end], side, hardness, "solid")
    if kind == "dot":
        return _fine_dab(end, cap_px, hardness)
    if kind == "arrow" and direction is not None:
        return arrow_coverage(end, direction, cap_px, arrow_band(side, hardness, True))
    return _empty(np.float32)


def _tail(points, length: float, at_end: bool) -> list[tuple[int, int]]:
    """What `path.trim` cuts off `points`, the cut point included, so the
    tail and the trimmed body share it."""
    kept = trim(points, length, at_end)
    count = len(points) - len(kept) + 1 if kept else len(points)
    return list(points[-count:]) if at_end else list(points[:count])


def _tail_fine(path, length: float, at_end: bool) -> list[tuple[float, float]]:
    """What `path.trim_fine` cuts off `path`, ending on the same cut point."""
    walk = list(path[::-1] if at_end else path)
    total = 0.0
    tail = [walk[0]]
    for a, b in zip(walk, walk[1:]):
        piece = math.hypot(b[0] - a[0], b[1] - a[1])
        if total + piece >= length:
            t = (length - total) / piece
            tail.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
            break
        total += piece
        tail.append(b)
    return tail[::-1] if at_end else tail


def _fold(parts, dtype) -> tuple[Rect, np.ndarray]:
    parts = [(r, a) for r, a in parts if not r.is_empty]
    if not parts:
        return _empty(dtype)
    if len(parts) == 1:
        return parts[0]
    rect = parts[0][0]
    for r, _a in parts[1:]:
        rect = rect.union(r)
    out = np.zeros((rect.h, rect.w), dtype=dtype)
    for r, a in parts:
        window = out[r.y - rect.y : r.bottom - rect.y, r.x - rect.x : r.right - rect.x]
        if dtype is bool:
            window |= a
        else:
            np.maximum(window, a, out=window)
    return rect, out


def line_footprint(
    nodes,
    side: int,
    tip: str,
    hardness: int,
    *,
    antialias: bool = False,
    hard: bool = False,
    style: str = "solid",
    start_cap: str = "none",
    end_cap: str = "none",
    cap_size: int = 3,
) -> tuple[Rect, np.ndarray]:
    """The whole Line/Curve footprint of the `core.path` nodes `nodes` in scene
    space, caps included: trim, dash, stamp, fold the caps in.

    Anti-aliased, float coverage along `path.fine_path` (`tip` unused: the
    anti-aliased tip is Round). Otherwise along `path.flatten`'s points, a
    bool mask when `hard`, else `pen_coverage`'s float32. With both caps
    "none" this is, to the byte, `pen_coverage_fine` of the fine path, or
    `pen_footprint` / `pen_coverage` of the flattened points dashed with
    `gap=side - 1`. An arrow's direction comes from the fine path in every
    mode, so the head does not turn when Anti-alias is ticked.
    """
    side = max(1, int(side))
    if not nodes:
        return _empty(bool if hard and not antialias else np.float32)
    size = cap_px(side, cap_size)
    # Only an arrow reads it off the anti-aliased path: a fifth of a short hard preview.
    fine = fine_path(nodes) if antialias or "arrow" in (start_cap, end_cap) else None
    caps = []
    for kind, at_end in ((start_cap, False), (end_cap, True)):
        _check_kind(kind)
        direction = chord(fine, size, at_end) if kind == "arrow" else None
        if kind == "arrow" and direction is None:
            kind = "none"
        if kind == "round":
            length = 0.0 if antialias and style == "solid" else side / 2
            if not length:
                kind = "none"
        else:
            length = float(size) if kind == "arrow" else 0.0
        caps.append((kind, at_end, direction, length))

    if antialias:
        body = fine
        for _kind, at_end, _direction, length in caps:
            if body and length:
                body = trim_fine(body, length, at_end)
        parts = [pen_coverage_fine(body, side, hardness, style)] if body else []
        for kind, at_end, direction, length in caps:
            end = fine[-1] if at_end else fine[0]
            tail = _tail_fine(fine, length, at_end) if kind == "round" else None
            parts.append(cap_coverage_fine(kind, end, direction, side, size, hardness, tail=tail))
        return _fold(parts, np.float32)

    points = flatten(nodes)
    body = points
    for _kind, at_end, _direction, length in caps:
        if body and length:
            body = trim(body, length, at_end)
    body = dashed(body, style, gap=side - 1) if body else []
    parts = []
    for kind, at_end, direction, length in caps:
        end = points[-1] if at_end else points[0]
        tail = _tail(points, length, at_end) if kind == "round" else None
        if hard:
            parts.append(cap_footprint(kind, end, direction, side, size, tip, tail=tail))
        else:
            parts.append(cap_coverage(kind, end, direction, side, size, tip, hardness, tail=tail))
    if hard:
        stamped = [pen_footprint(body, side, tip)] if body else []
        return _fold(stamped + parts, bool)
    stamped = [pen_coverage(body, side, hardness, tip)] if body else []
    return _fold(stamped + parts, np.float32)
