"""The Line/Curve tool's path: a run of nodes joined by cubic segments.

A path is a tuple of frozen `Node`s, each a pixel position with a type:

- **straight**: both handles retracted onto the node, so a segment between
  two straight nodes is an exact line, and a straight node beside a curved
  one is a corner.
- **bezier**: handles stored on the node and dragged by the user. An end
  node uses one handle, an interior node two.
- **spline**: handles computed from the neighbouring node positions every
  time they are needed, never stored. Centripetal Catmull-Rom (alpha 0.5),
  because the uniform kind loops when a short segment sits between long
  ones, and hand-placed nodes are rarely even. A missing neighbour at a path
  end is the reflection `2 P1 - P2`, so a two-node spline is a straight line.

Every type reduces to the same cubic segment, `(A, out(A), in(B), B)`
between consecutive nodes, so one flattener serves them all. A node keeps
whatever handles it was given when it is retyped away from bezier, unused, so
retyping it back restores them exactly.

**Straightness is decided from integer inputs, with two flags.** Nodes and
stored handles are integers; spline handles are floats, and an exact integer
collinearity test does not survive them. So each segment records:

- `flat_straight`, whether the pixel path draws it with `line_points`
  instead of sampling: its integer controls are collinear, or both ends are
  straight nodes, or (with a spline end) every integer position its handles
  are computed from is collinear, or each control is either its own node or
  that node's rounded third toward the other end, with at least one end
  retracted (a straight node, or a bezier node with no handle on that side;
  a stored handle that happens to sit on its node does not count, so two
  bezier nodes draw exactly the single cubic they always have). Not the
  both-thirds case a fresh line starts with: the sampled curve with those
  controls differs from `line_points` at most endpoints, and lines drawn
  that way already exist. Retyping a whole straight path to bezier lands in
  that case on every segment, which is the curve a freshly released line is.
- `walk_straight`, whether the between-pixels pen walks the exact segment:
  everything `flat_straight` takes, plus the both-thirds case, about which a
  float Bezier would wobble.

Collinear nodes that double back along their own line lose the overshoot,
the same degeneracy `curve.is_straight` already accepts.

Qt-free by the same rule as the rest of `core/`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import NamedTuple

from daubed.core.curve import (
    _eval_cubic,
    _eval_cubic_float,
    _step_count,
    curve_points,
    curve_samples,
    is_straight,
)
from daubed.core.geometry import line_points

NODE_KINDS = ("straight", "bezier", "spline")

#: Catmull-Rom's knot exponent: 0.5 is centripetal, 0 uniform, 1 chordal.
_ALPHA = 0.5


@dataclass(frozen=True)
class Node:
    """One node of a path. `h_in` points back toward the previous node and
    `h_out` toward the next; either may be None, which reads as retracted."""

    point: tuple[int, int]
    kind: str
    h_in: tuple[int, int] | None = None
    h_out: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if self.kind not in NODE_KINDS:
            raise ValueError(f"unknown node kind: {self.kind!r}")


class Segment(NamedTuple):
    """The cubic between two consecutive nodes and how straight it counts as
    (see the module docstring). Controls are floats where a spline made them."""

    p0: tuple[int, int]
    c1: tuple[float, float]
    c2: tuple[float, float]
    p3: tuple[int, int]
    flat_straight: bool
    walk_straight: bool


class Hit(NamedTuple):
    """What a press landed on: `part` is "node", "in", "out" or "body";
    `index` the node, or the segment for the body, where `t` is set too."""

    part: str
    index: int
    t: float | None = None


def default_controls(
    p0: tuple[int, int], p3: tuple[int, int]
) -> tuple[tuple[int, int], tuple[int, int]]:
    """The interior points a fresh release starts with: one third and two
    thirds along the segment just drawn, so the curve begins as exactly the
    straight line the user drew."""
    x0, y0 = p0
    x3, y3 = p3
    c1 = (x0 + round((x3 - x0) / 3), y0 + round((y3 - y0) / 3))
    c2 = (x0 + round((x3 - x0) * 2 / 3), y0 + round((y3 - y0) * 2 / 3))
    return c1, c2


def _rounded_third(node: tuple[int, int], toward: tuple[int, int]) -> tuple[int, int]:
    """`node`'s rounded third toward `toward`: `default_controls`' own value
    from either end, since a third never rounds from a tie."""
    return default_controls(node, toward)[0]


def _third(a, b) -> tuple[float, float]:
    return (a[0] + (b[0] - a[0]) / 3, a[1] + (b[1] - a[1]) / 3)


def _round_point(p) -> tuple[int, int]:
    return (round(p[0]), round(p[1]))


def _lerp(a, b, t: float) -> tuple[float, float]:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def _spline_handle(prev, a, b) -> tuple[float, float]:
    """`a`'s handle toward `b` on a centripetal Catmull-Rom through `prev`,
    `a`, `b`; `prev` None at a path end, where the reflection `2 a - b`
    reduces the formula to the one-third handle exactly."""
    if prev is None:
        return _third(a, b)
    d1 = math.hypot(a[0] - prev[0], a[1] - prev[1]) ** _ALPHA
    d2 = math.hypot(b[0] - a[0], b[1] - a[1]) ** _ALPHA
    if d1 == 0 or d2 == 0:
        return _third(a, b)
    k_b, k_prev = d1 * d1, d2 * d2
    k_a = 2 * d1 * d1 + 3 * d1 * d2 + d2 * d2
    denom = 3 * d1 * (d1 + d2)
    return (
        (k_b * b[0] - k_prev * prev[0] + k_a * a[0]) / denom,
        (k_b * b[1] - k_prev * prev[1] + k_a * a[1]) / denom,
    )


def _handle(nodes, i: int, toward: int):
    """Node `i`'s control for the segment to node `toward` (its neighbour),
    and the integer positions that control is computed from."""
    node, other = nodes[i], nodes[toward]
    if node.kind == "straight":
        return node.point, ()
    if node.kind == "bezier":
        stored = node.h_out if toward > i else node.h_in
        point = node.point if stored is None else stored
        return point, (point,)
    far = i - (toward - i)
    prev = nodes[far].point if 0 <= far < len(nodes) else None
    return _spline_handle(prev, node.point, other.point), (() if prev is None else (prev,))


def _collinear(a, b, points) -> bool:
    if a == b:
        return all(p == a for p in points)
    return all(
        (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) == 0 for p in points
    )


def _segment(nodes, i: int) -> Segment:
    a, b = nodes[i], nodes[i + 1]
    c1, from_a = _handle(nodes, i, i + 1)
    c2, from_b = _handle(nodes, i + 1, i)
    p0, p3 = a.point, b.point
    if "spline" in (a.kind, b.kind):
        # A zero-length spline segment's handles fall back onto its node.
        inputs = (
            tuple(p for p, k in ((c1, a.kind), (c2, b.kind)) if k == "bezier")
            if p0 == p3
            else from_a + from_b
        )
        flat = _collinear(p0, p3, inputs)
        return Segment(p0, c1, c2, p3, flat, flat)
    if (a.kind, b.kind) == ("straight", "straight") or is_straight(p0, c1, c2, p3):
        return Segment(p0, c1, c2, p3, True, True)
    third_1, third_2 = default_controls(p0, p3)
    # Retracted means a straight node or no handle, never a stored handle on its node.
    retracted = a.kind == "straight" or a.h_out is None or b.kind == "straight" or b.h_in is None
    flat = c1 in (p0, third_1) and c2 in (p3, third_2) and retracted
    walk = flat or (c1, c2) == (third_1, third_2)
    return Segment(p0, c1, c2, p3, flat, walk)


def segments(nodes) -> list[Segment]:
    """Every segment of the path in order; empty below two nodes."""
    return [_segment(nodes, i) for i in range(len(nodes) - 1)]


def flatten(nodes) -> list[tuple[int, int]]:
    """The path as one pixel polyline with `curve_points`' invariants: both
    ends inclusive, no consecutive duplicates, 8-connected."""
    if len(nodes) == 1:
        return [nodes[0].point]
    points: list[tuple[int, int]] = []
    for seg in segments(nodes):
        if seg.flat_straight:
            run = line_points(seg.p0[0], seg.p0[1], seg.p3[0], seg.p3[1])
        else:
            run = curve_points(seg.p0, seg.c1, seg.c2, seg.p3)
        points.extend(run if not points else run[1:])
    return points


def fine_path(nodes) -> list[tuple[float, float]]:
    """The float polyline the between-pixels pen walks: a straight segment's
    two ends, a curved one's `curve_samples`, the shared node kept once."""
    if len(nodes) == 1:
        x, y = nodes[0].point
        return [(float(x), float(y))]
    path: list[tuple[float, float]] = []
    for seg in segments(nodes):
        if seg.walk_straight:
            run = [(float(seg.p0[0]), float(seg.p0[1])), (float(seg.p3[0]), float(seg.p3[1]))]
        else:
            run = curve_samples(seg.p0, seg.c1, seg.c2, seg.p3)
        path.extend(run if not path else run[1:])
    return path


def _nearest_on(seg: Segment, x: float, y: float) -> tuple[float, float]:
    steps = _step_count(seg.p0, seg.c1, seg.c2, seg.p3)
    samples = [
        _eval_cubic_float(seg.p0, seg.c1, seg.c2, seg.p3, i / steps) for i in range(steps + 1)
    ]
    best_t, best_d = 0.0, math.inf
    for i, (a, b) in enumerate(zip(samples, samples[1:])):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length2 = dx * dx + dy * dy
        u = 0.0
        if length2:
            u = max(0.0, min(1.0, ((x - a[0]) * dx + (y - a[1]) * dy) / length2))
        d = math.hypot(a[0] + dx * u - x, a[1] + dy * u - y)
        if d < best_d:
            best_t, best_d = (i + u) / steps, d
    return best_t, best_d


def nearest(nodes, x: float, y: float) -> tuple[int, float, float] | None:
    """`(segment_index, t, distance)` of the point of the path nearest
    `(x, y)`, the first segment winning a tie; None below two nodes. Each
    segment is sampled at its control-length step count and projected onto."""
    best = None
    for i, seg in enumerate(segments(nodes)):
        t, d = _nearest_on(seg, x, y)
        if best is None or d < best[2]:
            best = (i, t, d)
    return best


def used_handles(nodes, i: int):
    """Node `i`'s grabbable handles in path order: ("in", point), ("out", point)."""
    node = nodes[i]
    if node.kind != "bezier":
        return ()
    used = []
    if i > 0 and node.h_in is not None:
        used.append(("in", node.h_in))
    if i < len(nodes) - 1 and node.h_out is not None:
        used.append(("out", node.h_out))
    return tuple(used)


def hit(nodes, x: float, y: float, reach: float, body_reach: float) -> Hit | None:
    """What a press at `(x, y)` grabs, walking the path in order: node 0, its
    out handle, node 1's in handle, node 1, and so on, the first within
    `reach` (a square, as the handles are drawn) winning; else the body when
    the centre line is within `body_reach`; else None."""

    def near(p) -> bool:
        return abs(x - p[0]) <= reach and abs(y - p[1]) <= reach

    for i, node in enumerate(nodes):
        handles = dict(used_handles(nodes, i))
        if "in" in handles and near(handles["in"]):
            return Hit("in", i)
        if near(node.point):
            return Hit("node", i)
        if "out" in handles and near(handles["out"]):
            return Hit("out", i)
    found = nearest(nodes, x, y)
    if found is not None and found[2] <= body_reach:
        return Hit("body", found[0], found[1])
    return None


def _split(seg: Segment, t: float):
    """De Casteljau at `t`: the left half's two controls, the point, and the
    right half's two controls, all floats."""
    q0 = _lerp(seg.p0, seg.c1, t)
    q1 = _lerp(seg.c1, seg.c2, t)
    q2 = _lerp(seg.c2, seg.p3, t)
    r0 = _lerp(q0, q1, t)
    r1 = _lerp(q1, q2, t)
    return q0, r0, _lerp(r0, r1, t), r1, q2


def insert(nodes, segment_index: int, t: float, kind: str) -> tuple[Node, ...]:
    """A node of `kind` inserted into segment `segment_index` at `t`, so it
    becomes node `segment_index + 1`.

    A curved segment is split by de Casteljau: a bezier node takes the split's
    handles, and each bezier neighbour's adjacent handle is rescaled by the
    same split, so the shape is kept to rounding. A segment the pen walks
    straight stays straight instead: a bezier node's handles sit at the
    rounded third toward each neighbour, and a neighbour's retracted or
    rounded-third handle stays retracted or moves to the third toward the new
    node. A spline neighbour recomputes from the new node, by design.
    """
    nodes = tuple(nodes)
    seg = segments(nodes)[segment_index]
    a, b = nodes[segment_index], nodes[segment_index + 1]
    point = _eval_cubic(seg.p0, seg.c1, seg.c2, seg.p3, t)
    q0, r0, _mid, r1, q2 = _split(seg, t)
    if seg.walk_straight:
        h_in, h_out = _rounded_third(point, a.point), _rounded_third(point, b.point)

        def rescaled(node, handle, far, split):
            if handle is None or handle == node.point:
                return handle
            if handle == _rounded_third(node.point, far):
                return _rounded_third(node.point, point)
            return _round_point(split)

    else:
        h_in, h_out = _round_point(r0), _round_point(r1)

        def rescaled(node, handle, far, split):
            return None if handle is None else _round_point(split)

    if a.kind == "bezier":
        a = replace(a, h_out=rescaled(a, a.h_out, b.point, q0))
    if b.kind == "bezier":
        b = replace(b, h_in=rescaled(b, b.h_in, a.point, q2))
    new = Node(point, kind, h_in, h_out) if kind == "bezier" else Node(point, kind)
    return nodes[:segment_index] + (a, new, b) + nodes[segment_index + 2 :]


def delete(nodes, index: int) -> tuple[Node, ...]:
    """The path without node `index`; unchanged at two nodes or fewer."""
    if len(nodes) <= 2:
        return tuple(nodes)
    return tuple(nodes[:index]) + tuple(nodes[index + 1 :])


def append(nodes, point: tuple[int, int], kind: str, *, at_end: bool = True) -> tuple[Node, ...]:
    """A node of `kind` added after the last node, or before the first.

    A bezier end node turning interior gains a second handle mirroring its
    existing one (smooth), a third of the new segment long; a retracted one
    gets the rounded third toward the new node. A new bezier node's one handle
    sits at its rounded third toward the old end.
    """
    nodes = tuple(nodes)
    end = nodes[-1] if at_end else nodes[0]
    if end.kind == "bezier":
        existing = end.h_in if at_end else end.h_out
        ex, ey = end.point
        if existing is None or existing == end.point:
            handle = _rounded_third(end.point, point)
        else:
            vx, vy = ex - existing[0], ey - existing[1]
            scale = math.hypot(point[0] - ex, point[1] - ey) / 3 / math.hypot(vx, vy)
            handle = _round_point((ex + vx * scale, ey + vy * scale))
        end = replace(end, h_out=handle) if at_end else replace(end, h_in=handle)
    new = Node(point, kind)
    if kind == "bezier":
        third = _rounded_third(point, end.point)
        new = Node(point, kind, h_in=third) if at_end else Node(point, kind, h_out=third)
    if at_end:
        return nodes[:-1] + (end, new)
    return (new, end) + nodes[1:]


def _retyped(nodes, i: int, kind: str) -> Node:
    node = nodes[i]
    if node.kind == kind:
        return node
    if kind != "bezier":
        return replace(node, kind=kind)
    # Handles the node still holds from an earlier bezier spell come back as
    # they were; a missing one is derived so the curve barely moves.
    h_in, h_out = node.h_in, node.h_out
    if i > 0 and h_in is None:
        h_in = (
            _round_point(_handle(nodes, i, i - 1)[0])
            if node.kind == "spline"
            else _rounded_third(node.point, nodes[i - 1].point)
        )
    if i < len(nodes) - 1 and h_out is None:
        h_out = (
            _round_point(_handle(nodes, i, i + 1)[0])
            if node.kind == "spline"
            else _rounded_third(node.point, nodes[i + 1].point)
        )
    return Node(node.point, kind, h_in, h_out)


def retype(nodes, index: int, kind: str) -> tuple[Node, ...]:
    """Node `index` as `kind`, keeping the shape where it can: to bezier, any
    handles the node still holds, else a spline's current handles rounded or a
    straight node's rounded thirds toward its neighbours; away from bezier,
    the handles stay on the node, unused."""
    nodes = tuple(nodes)
    return nodes[:index] + (_retyped(nodes, index, kind),) + nodes[index + 1 :]


def retype_all(nodes, kind: str) -> tuple[Node, ...]:
    """Every node as `kind`, each by `retype`'s rule against the original path."""
    nodes = tuple(nodes)
    return tuple(_retyped(nodes, i, kind) for i in range(len(nodes)))


def move_node(nodes, index: int, point: tuple[int, int]) -> tuple[Node, ...]:
    """Node `index` moved to `point`. An interior node carries its handles by
    the same offset; an end node leaves its handle where it was."""
    nodes = tuple(nodes)
    node = nodes[index]
    if 0 < index < len(nodes) - 1:
        dx, dy = point[0] - node.point[0], point[1] - node.point[1]

        def shift(h):
            return None if h is None else (h[0] + dx, h[1] + dy)

        moved = Node(point, node.kind, shift(node.h_in), shift(node.h_out))
    else:
        moved = replace(node, point=point)
    return nodes[:index] + (moved,) + nodes[index + 1 :]


def drag_handle(
    nodes, index: int, which: str, point: tuple[int, int], smooth: bool = True
) -> tuple[Node, ...]:
    """Node `index`'s `which` ("in" or "out") handle moved to `point`. With
    `smooth`, an interior node's other handle swings to stay collinear through
    the node, keeping its own length (rounded)."""
    nodes = tuple(nodes)
    node = nodes[index]
    field, other_field = ("h_in", "h_out") if which == "in" else ("h_out", "h_in")
    changes = {field: point}
    other = getattr(node, other_field)
    if smooth and 0 < index < len(nodes) - 1 and other is not None:
        vx, vy = point[0] - node.point[0], point[1] - node.point[1]
        length = math.hypot(vx, vy)
        if length:
            keep = math.hypot(other[0] - node.point[0], other[1] - node.point[1])
            changes[other_field] = _round_point(
                (node.point[0] - vx * keep / length, node.point[1] - vy * keep / length)
            )
    return nodes[:index] + (replace(node, **changes),) + nodes[index + 1 :]


def _arc(path) -> list[float]:
    total = [0.0]
    for a, b in zip(path, path[1:]):
        total.append(total[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    return total


def trim(points, length: float, at_end: bool) -> list[tuple[int, int]]:
    """`points` with `length` of Euclidean arc removed from one end, cut at
    the point nearest that distance; empty when the path is shorter."""
    points = list(points)
    if length <= 0:
        return points
    walk = points[::-1] if at_end else points
    arc = _arc(walk)
    if arc[-1] < length:
        return []
    k = next(i for i, s in enumerate(arc) if s >= length)
    if k > 0 and length - arc[k - 1] < arc[k] - length:
        k -= 1
    kept = walk[k:]
    return kept[::-1] if at_end else kept


def _cut(walk, arc, length: float) -> tuple[float, float]:
    k = next(i for i, s in enumerate(arc) if s >= length)
    if k == 0:
        return (float(walk[0][0]), float(walk[0][1]))
    a, b = walk[k - 1], walk[k]
    span = arc[k] - arc[k - 1]
    return _lerp(a, b, (length - arc[k - 1]) / span)


def trim_fine(path, length: float, at_end: bool) -> list[tuple[float, float]]:
    """The float polyline `path` with exactly `length` of arc removed from
    one end, a new end point interpolated there; empty when it is shorter."""
    path = [(float(x), float(y)) for x, y in path]
    if length <= 0:
        return path
    walk = path[::-1] if at_end else path
    arc = _arc(walk)
    if arc[-1] < length:
        return []
    k = next(i for i, s in enumerate(arc) if s >= length)
    kept = walk[k:] if arc[k] == length else [_cut(walk, arc, length)] + walk[k:]
    return kept[::-1] if at_end else kept


def chord(path, length: float, at_end: bool) -> tuple[float, float] | None:
    """The unit direction from the point `length` of arc back from one end
    (the far end, on a shorter path) to that end: where an arrowhead points.
    None when the two coincide, so a zero-length path has no direction."""
    walk = list(path[::-1] if at_end else path)
    if not walk:
        return None
    arc = _arc(walk)
    back = _cut(walk, arc, min(length, arc[-1]))
    end = walk[0]
    dx, dy = end[0] - back[0], end[1] - back[1]
    norm = math.hypot(dx, dy)
    if norm == 0:
        return None
    return (dx / norm, dy / norm)
