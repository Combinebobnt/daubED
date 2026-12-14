"""The Line/Curve path model: node types, straightness flags, editing."""

from __future__ import annotations

import math
import random

import pytest

from daubed.core.curve import _eval_cubic_float, curve_points, curve_samples, is_straight
from daubed.core.geometry import line_points
from daubed.core.path import (
    NODE_KINDS,
    Node,
    append,
    chord,
    default_controls,
    delete,
    drag_handle,
    fine_path,
    flatten,
    hit,
    insert,
    move_node,
    nearest,
    retype,
    retype_all,
    segments,
    trim,
    trim_fine,
)
from daubed.tools.frame import HANDLE_RADIUS_PX


def _bezier_pair(p0, c1, c2, p3):
    return (Node(p0, "bezier", h_out=c1), Node(p3, "bezier", h_in=c2))


def _assert_polyline(points):
    for a, b in zip(points, points[1:]):
        assert a != b
        assert max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1


BENT = [
    ((0, 0), (0, 30), (30, 30), (30, 0)),
    ((5, 5), (40, -10), (-12, 22), (25, 25)),
    ((0, 0), (20, 0), (20, 0), (0, 0)),
    ((3, 7), (3, 8), (60, 1), (61, 30)),
]


def test_two_bezier_nodes_flatten_to_todays_curve():
    """At two nodes the path is today's single cubic, byte for byte, both for
    the controls a release places and for bent ones."""
    for x in range(1, 40):
        for y in range(0, 40):
            c1, c2 = default_controls((0, 0), (x, y))
            nodes = _bezier_pair((0, 0), c1, c2, (x, y))
            assert flatten(nodes) == curve_points((0, 0), c1, c2, (x, y)), (x, y)
    for p0, c1, c2, p3 in BENT:
        assert flatten(_bezier_pair(p0, c1, c2, p3)) == curve_points(p0, c1, c2, p3)


def test_the_both_thirds_case_walks_straight_but_is_not_flat():
    seg = segments(_bezier_pair((0, 0), *default_controls((0, 0), (40, 13)), (40, 13)))[0]
    assert seg.walk_straight and not seg.flat_straight


def _random_path(rng: random.Random):
    nodes = []
    for _ in range(rng.randint(2, 7)):
        point = (rng.randint(-30, 30), rng.randint(-30, 30))
        kind = rng.choice(NODE_KINDS)

        def near():
            return (point[0] + rng.randint(-15, 15), point[1] + rng.randint(-15, 15))

        nodes.append(Node(point, kind, near(), near()))
        if rng.random() < 0.15:
            nodes.append(Node(point, rng.choice(NODE_KINDS)))
    return tuple(nodes)


def test_a_random_path_passes_through_every_node_connected_without_repeats():
    rng = random.Random(289)
    for _ in range(300):
        nodes = _random_path(rng)
        points = flatten(nodes)
        assert points[0] == nodes[0].point and points[-1] == nodes[-1].point
        for node in nodes:
            assert node.point in points
        _assert_polyline(points)
        fine = fine_path(nodes)
        assert fine[0] == nodes[0].point and fine[-1] == nodes[-1].point
        assert all(math.isfinite(v) for p in fine for v in p)
        for node in nodes:
            assert node.point in fine


def test_fine_path_at_two_nodes_is_what_the_pen_walks_today():
    """The exact segment for the controls a release places, else the float
    Bezier's samples."""
    for p3 in ((40, 13), (7, 30), (1, 0)):
        c1, c2 = default_controls((0, 0), p3)
        assert fine_path(_bezier_pair((0, 0), c1, c2, p3)) == [(0, 0), p3]
    for p0, c1, c2, p3 in BENT:
        assert fine_path(_bezier_pair(p0, c1, c2, p3)) == curve_samples(p0, c1, c2, p3)


def test_a_bezier_handle_dragged_onto_its_node_keeps_todays_curve():
    """Only a straight node or a missing handle counts as retracted, so two
    bezier nodes with one handle on its node still draw the sampled cubic."""
    for x in range(1, 40):
        for y in range(0, 40):
            p3 = (x, y)
            t1, t2 = default_controls((0, 0), p3)
            for c1, c2 in (((0, 0), t2), (t1, p3)):
                nodes = _bezier_pair((0, 0), c1, c2, p3)
                assert flatten(nodes) == curve_points((0, 0), c1, c2, p3), (p3, c1, c2)
                today = (
                    [(0, 0), p3]
                    if is_straight((0, 0), c1, c2, p3) or (c1, c2) == (t1, t2)
                    else curve_samples((0, 0), c1, c2, p3)
                )
                assert fine_path(nodes) == today, (p3, c1, c2)
    p3 = (40, 13)
    t1, t2 = default_controls((0, 0), p3)
    for nodes in (
        (Node((0, 0), "bezier"), Node(p3, "bezier", h_in=t2)),
        (Node((0, 0), "straight", h_out=t1), Node(p3, "bezier", h_in=t2)),
        (Node((0, 0), "bezier", h_out=t1), Node(p3, "bezier")),
    ):
        assert segments(nodes)[0].flat_straight
        assert flatten(nodes) == line_points(0, 0, *p3)


def test_a_rounded_third_is_the_same_from_either_end():
    """The straightness clause compares a far-end handle with
    `default_controls`' second point, so the two must agree everywhere."""
    for dx in range(-40, 41):
        for dy in range(-40, 41):
            c1, c2 = default_controls((0, 0), (dx, dy))
            back, _ = default_controls((dx, dy), (0, 0))
            assert c2 == back


def test_fine_path_keeps_each_shared_node_once():
    nodes = (Node((0, 0), "straight"), Node((10, 0), "straight"), Node((10, 10), "straight"))
    assert fine_path(nodes) == [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]


def test_a_spline_end_handle_is_the_one_third_handle_exactly():
    p0, p1, p2 = (0, 0), (9, 3), (4, 12)
    segs = segments(tuple(Node(p, "spline") for p in (p0, p1, p2)))
    assert segs[0].c1 == (p0[0] + (p1[0] - p0[0]) / 3, p0[1] + (p1[1] - p0[1]) / 3)
    assert segs[1].c2 == (p2[0] + (p1[0] - p2[0]) / 3, p2[1] + (p1[1] - p2[1]) / 3)


def test_coincident_spline_nodes_fall_back_to_the_one_third_handle():
    nodes = tuple(Node(p, "spline") for p in ((0, 0), (0, 0), (12, 6), (20, 0)))
    segs = segments(nodes)
    assert segs[1].c1 == (4.0, 2.0)
    for seg in segs:
        assert all(math.isfinite(v) for v in seg.c1 + seg.c2)
    _assert_polyline(flatten(nodes))


def test_a_two_node_spline_is_a_straight_line():
    nodes = (Node((0, 0), "spline"), Node((69, 15), "spline"))
    assert flatten(nodes) == line_points(0, 0, 69, 15)
    assert segments(nodes)[0].flat_straight


def test_a_spline_through_collinear_nodes_flattens_to_one_bresenham_line():
    """Float handles would stair-step this shallow slope differently from
    `line_points`; collinear integer nodes decide it straight instead."""
    nodes = tuple(Node(p, "spline") for p in ((0, 0), (23, 5), (69, 15)))
    assert flatten(nodes) == line_points(0, 0, 69, 15)


def _crosses(a, b, c, d) -> bool:
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    return side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0


def _self_intersects(p0, c1, c2, p3, samples=400) -> bool:
    pts = [_eval_cubic_float(p0, c1, c2, p3, i / samples) for i in range(samples + 1)]
    chords = list(zip(pts, pts[1:]))
    return any(
        _crosses(*chords[i], *chords[j])
        for i in range(len(chords))
        for j in range(i + 2, len(chords))
    )


QUARTET = ((0, 0), (10, 10), (11, 10), (21, 0))


def test_uniform_catmull_rom_loops_on_the_quartet():
    """The premise of the next test: uniform Catmull-Rom loops here."""
    p0, p1, p2, p3 = QUARTET
    c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
    c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
    assert _self_intersects(p1, c1, c2, p2)


def test_a_short_spline_segment_between_long_ones_does_not_loop():
    seg = segments(tuple(Node(p, "spline") for p in QUARTET))[1]
    assert not _self_intersects(seg.p0, seg.c1, seg.c2, seg.p3)


STRAIGHT_PATH = ((0, 0), (17, 6), (30, 25), (5, 33), (-9, 4))


@pytest.mark.parametrize("index", range(len(STRAIGHT_PATH)))
def test_retyping_a_straight_node_to_bezier_keeps_its_segments_straight(index):
    nodes = tuple(Node(p, "straight") for p in STRAIGHT_PATH)
    retyped = retype(nodes, index, "bezier")
    assert retyped[index].kind == "bezier"
    for i, (before, after) in enumerate(zip(segments(nodes), segments(retyped))):
        assert flatten(retyped[i : i + 2]) == flatten(nodes[i : i + 2])
        assert after.flat_straight
    assert flatten(retyped) == flatten(nodes)


def _near_everywhere(a, b) -> bool:
    bs = set(b)
    return all(
        any((x + dx, y + dy) in bs for dx in (-1, 0, 1) for dy in (-1, 0, 1)) for x, y in a
    )


@pytest.mark.parametrize("t", [0.2, 0.4, 0.5, 0.73])
def test_inserting_a_bezier_node_keeps_the_curve(t):
    nodes = _bezier_pair((0, 0), (0, 40), (40, 40), (40, 0))
    after = insert(nodes, 0, t, "bezier")
    assert len(after) == 3
    original, split = flatten(nodes), flatten(after)
    assert _near_everywhere(original, split) and _near_everywhere(split, original)


def test_inserting_into_a_fresh_line_keeps_it_straight():
    p3 = (40, 13)
    nodes = _bezier_pair((0, 0), *default_controls((0, 0), p3), p3)
    after = insert(nodes, 0, 0.5, "bezier")
    for seg in segments(after):
        assert seg.walk_straight
        assert (seg.c1, seg.c2) == default_controls(seg.p0, seg.p3)
    straight = (Node((0, 0), "straight"), Node(p3, "straight"))
    for seg in segments(insert(straight, 0, 0.5, "bezier")):
        assert seg.flat_straight


def test_insert_keeps_the_neighbours_and_takes_the_given_kind():
    nodes = tuple(Node(p, "spline") for p in ((0, 0), (20, 10), (40, 0)))
    after = insert(nodes, 1, 0.5, "straight")
    assert [n.kind for n in after] == ["spline", "spline", "straight", "spline"]
    assert after[0] == nodes[0] and after[1] == nodes[1] and after[3] == nodes[2]


def test_bezier_to_spline_to_bezier_restores_the_stored_handles():
    nodes = (
        Node((0, 0), "bezier", h_out=(3, 9)),
        Node((20, 5), "bezier", (14, -2), (27, 11)),
        Node((40, 0), "bezier", h_in=(33, 7)),
    )
    for index in range(3):
        there = retype(nodes, index, "spline")
        assert retype(there, index, "bezier") == nodes
        assert retype(retype(there, index, "straight"), index, "bezier") == nodes
    assert retype_all(retype_all(nodes, "spline"), "bezier") == nodes


def test_spline_to_bezier_takes_the_current_handles_rounded():
    nodes = tuple(Node(p, "spline") for p in ((0, 0), (20, 15), (37, 2), (50, 30)))
    bez = retype_all(nodes, "bezier")
    for seg, new in zip(segments(nodes), segments(bez)):
        assert new.c1 == (round(seg.c1[0]), round(seg.c1[1]))
        assert new.c2 == (round(seg.c2[0]), round(seg.c2[1]))
    assert retype_all(nodes, "spline") == nodes


def test_a_smooth_handle_drag_swings_the_other_handle_and_keeps_its_length():
    nodes = (
        Node((0, 0), "bezier", h_out=(5, 5)),
        Node((20, 0), "bezier", (10, 0), (35, 0)),
        Node((40, 0), "bezier", h_in=(35, 5)),
    )
    smooth = drag_handle(nodes, 1, "in", (20, -10), smooth=True)
    assert smooth[1].h_in == (20, -10) and smooth[1].h_out == (20, 15)
    smooth = drag_handle(nodes, 1, "out", (26, 8), smooth=True)
    node, h_in, h_out = smooth[1].point, smooth[1].h_in, smooth[1].h_out
    cross = (h_out[0] - node[0]) * (h_in[1] - node[1]) - (h_out[1] - node[1]) * (h_in[0] - node[0])
    assert abs(cross) <= 10 * 1.5
    assert abs(math.dist(h_in, node) - 10) <= 0.75
    alone = drag_handle(nodes, 1, "in", (20, -10), smooth=False)
    assert alone[1].h_out == (35, 0)
    # An end node has one handle, so there is nothing to mirror.
    end = drag_handle(nodes, 0, "out", (9, -3), smooth=True)
    assert end[0] == Node((0, 0), "bezier", h_out=(9, -3))


def test_moving_a_node_carries_an_interior_nodes_handles_only():
    nodes = (
        Node((0, 0), "bezier", h_out=(5, 5)),
        Node((20, 0), "bezier", (10, 0), (35, 0)),
        Node((40, 0), "bezier", h_in=(35, 5)),
    )
    moved = move_node(nodes, 1, (22, 3))
    assert moved[1] == Node((22, 3), "bezier", (12, 3), (37, 3))
    assert move_node(nodes, 0, (2, 2))[0] == Node((2, 2), "bezier", h_out=(5, 5))
    assert move_node(nodes, 2, (1, 1))[2] == Node((1, 1), "bezier", h_in=(35, 5))


def test_delete_stops_at_two_nodes():
    nodes = tuple(Node(p, "straight") for p in ((0, 0), (5, 5), (10, 0)))
    assert delete(nodes, 1) == (nodes[0], nodes[2])
    assert delete(delete(nodes, 1), 0) == (nodes[0], nodes[2])


def test_append_mirrors_a_bezier_end_handle_at_a_third_of_the_new_segment():
    nodes = _bezier_pair((0, 0), (5, 5), (20, -10), (20, 0))
    after = append(nodes, (20, 30), "bezier")
    assert after[1] == Node((20, 0), "bezier", (20, -10), (20, 10))
    assert after[2] == Node((20, 30), "bezier", h_in=(20, 20))
    before = append(nodes, (-30, 0), "straight", at_end=False)
    assert before[0] == Node((-30, 0), "straight")
    assert before[1].h_in == (-7, -7) and before[1].h_out == (5, 5)
    plain = tuple(Node(p, "spline") for p in ((0, 0), (9, 9)))
    assert append(plain, (20, 0), "spline")[:2] == plain


def _today(p0, c1, c2, p3, x, y, reach):
    """The two-node handle hit test the tool shipped with: p0, c1, c2, p3."""
    for name, (px, py) in zip(("p0", "c1", "c2", "p3"), (p0, c1, c2, p3)):
        if abs(x - px) <= reach and abs(y - py) <= reach:
            return name
    return None


NAMES = {("node", 0): "p0", ("out", 0): "c1", ("in", 1): "c2", ("node", 1): "p3"}


@pytest.mark.parametrize(
    "c1, c2", [((2, 1), (8, -1)), ((3, 0), (7, 0)), ((4, 4), (6, -4)), ((9, 2), (1, -2))]
)
def test_hit_order_at_two_nodes_is_todays(c1, c2):
    p0, p3 = (0, 0), (10, 0)
    nodes = _bezier_pair(p0, c1, c2, p3)
    reach = HANDLE_RADIUS_PX / 1.0
    for x in range(-9, 20):
        for y in range(-9, 10):
            found = hit(nodes, x, y, reach, 0.0)
            got = None if found is None or found.part == "body" else NAMES[found[:2]]
            assert got == _today(p0, c1, c2, p3, x, y, reach), (x, y)


def test_hit_falls_back_to_the_body_then_nothing():
    nodes = (Node((0, 0), "straight"), Node((40, 0), "straight"))
    found = hit(nodes, 20, 3, 2.0, 4.0)
    assert found.part == "body" and found.index == 0
    assert abs(_eval_cubic_float((0, 0), (0, 0), (40, 0), (40, 0), found.t)[0] - 20) < 0.5
    assert hit(nodes, 20, 5, 2.0, 4.0) is None
    seg, t, distance = nearest(nodes, 20, 3)
    assert seg == 0 and distance == pytest.approx(3.0)


def test_a_spline_node_offers_no_handles():
    nodes = tuple(Node(p, "spline", (p[0] - 3, 3), (p[0] + 3, 3)) for p in ((0, 0), (30, 0)))
    assert hit(nodes, 3, 3, 1.0, 0.0) is None
    assert hit(retype_all(nodes, "bezier"), 3, 3, 1.0, 0.0) == ("out", 0, None)


def _arc_lengths(points):
    total = [0.0]
    for a, b in zip(points, points[1:]):
        total.append(total[-1] + math.dist(a, b))
    return total


TRIM_PATHS = {
    "straight": line_points(0, 0, 40, 13),
    "tight": curve_points((0, 0), (30, 0), (30, 12), (0, 12)),
}


@pytest.mark.parametrize("name", TRIM_PATHS)
@pytest.mark.parametrize("length", [1, 2.5, 4, 7, 11])
@pytest.mark.parametrize("at_end", [False, True])
def test_trim_cuts_within_a_pixel_of_the_length(name, length, at_end):
    points = TRIM_PATHS[name]
    kept = trim(points, length, at_end)
    walk = points[::-1] if at_end else points
    arc = _arc_lengths(walk)
    cut = len(walk) - len(kept)
    assert (kept[::-1] if at_end else kept) == walk[cut:]
    assert abs(arc[cut] - length) <= 1
    fine = trim_fine(points, length, at_end)
    fine_walk = fine[::-1] if at_end else fine
    assert _arc_lengths(fine_walk)[-1] == pytest.approx(arc[-1] - length)
    assert fine_walk[-1] == walk[-1]


def test_a_path_shorter_than_its_trim_is_trimmed_to_nothing():
    points = line_points(0, 0, 3, 0)
    assert trim(points, 4, True) == [] and trim_fine(points, 4, False) == []
    assert trim(points, 0, True) == points


def test_chord_points_along_the_untrimmed_path():
    straight = line_points(0, 0, 20, 0)
    assert chord(straight, 5, True) == (1.0, 0.0)
    assert chord(straight, 5, False) == (-1.0, 0.0)
    # A hook inside the last stretch: the chord, not the final step.
    hook = [(0, 0), (10, 0), (10, 1)]
    dx, dy = chord(hook, 5, True)
    assert dx > 0.9 and 0 < dy < 0.3
    assert chord([(4, 4), (4, 4)], 5, True) is None
    assert chord([(0, 0), (3, 4)], 50, True) == pytest.approx((0.6, 0.8))
