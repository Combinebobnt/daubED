"""`core.pen`: the Line/Curve pen's footprint from the Brush's own dab kernels."""

from __future__ import annotations

import math

import numpy as np
import pytest

from daubed.core.curve import curve_points, dashed
from daubed.core.document import Document
from daubed.core.geometry import SUBPIXEL, Rect, Size, line_points
from daubed.core.layer import Layer, PixelKind
from daubed.core.path import Node, chord, fine_path, flatten, trim, trim_fine
from daubed.core.pen import (
    MAX_CAP_PX,
    arrow_band,
    arrow_coverage,
    arrow_mask,
    cap_coverage,
    cap_coverage_fine,
    cap_footprint,
    cap_px,
    fine_centres,
    line_footprint,
    pen_coverage,
    pen_coverage_fine,
    pen_footprint,
)
from daubed.core.stamp import TIP_SHAPES, dab_coverage, dab_coverage_at, dab_mask
from daubed.tools.base import ToolContext
from daubed.tools.brush import BrushTool
from daubed.tools.stroke import disc_mask

BACKGROUND = (200, 30, 30, 255)
PAINT = (12, 200, 90, 255)
FOOTPRINT_WIDTHS = (*range(1, 13), 31, 32, 65)


def _old_polyline_mask(points, radius):
    """The Line's footprint before `core.pen`, copied here as the reference."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    rect = Rect.from_bounds(
        min(xs) - radius, min(ys) - radius, max(xs) + radius + 1, max(ys) + radius + 1
    )
    mask = np.zeros((rect.h, rect.w), dtype=bool)
    disc = disc_mask(radius)
    span = 2 * radius + 1
    for x, y in points:
        left, top = x - radius - rect.x, y - radius - rect.y
        mask[top : top + span, left : left + span] |= disc
    return rect, mask


def _curve(offset: int = 0):
    """A bent, self-crossing curve, so an overlap is folded and not assigned."""
    return curve_points(
        (40 + offset, 60 + offset), (150, -20), (-30, -20), (80 + offset, 60 + offset)
    )


def _brush_mask(points, side, tip, size=Size(260, 220)):
    layer = Layer(pixels=np.full((size.h, size.w, 4), BACKGROUND, np.uint8), name="L0")
    doc = Document(size=size, kind=PixelKind.RGBA8, layers=[layer])
    ctx = ToolContext(document=doc, invalidate=lambda *a, **k: None, primary_color=PAINT)
    tool = BrushTool()
    for name, value in (("size", side), ("tip", tip), ("hardness", 100), ("antialias", False)):
        tool.set_option(name, value)
    tool.on_press(ctx, *points[0])
    for point in points[1:]:
        tool.on_move(ctx, *point)
    tool.on_release(ctx, *points[-1])
    return (doc.layers[0].pixels != np.array(BACKGROUND, np.uint8)).any(axis=2)


def _placed(rect: Rect, array: np.ndarray, size: Size) -> np.ndarray:
    whole = np.zeros((size.h, size.w), dtype=array.dtype)
    whole[rect.y : rect.y + rect.h, rect.x : rect.x + rect.w] = array
    return whole


@pytest.mark.parametrize("side", FOOTPRINT_WIDTHS)
def test_the_hard_footprint_is_a_hard_brush_stroke_along_the_same_points(side):
    """Every tip, odd and even, placed where the Brush places its dab box.

    Controls: anchoring the box at `x - (side - 1) // 2` reddens the even
    widths; `disc_mask` for `dab_mask` reddens an even width and every Square."""
    points = [(x + 70, y + 70) for x, y in _curve()]
    size = Size(260, 220)
    for tip in TIP_SHAPES:
        rect, mask = pen_footprint(points, side, tip)
        np.testing.assert_array_equal(
            _placed(rect, mask, size), _brush_mask(points, side, tip, size), err_msg=tip
        )
    if side % 2:
        rect, mask = pen_footprint(points, side, "round")
        assert (rect, mask.tolist()) == (
            lambda old: (old[0], old[1].tolist())
        )(_old_polyline_mask(points, side // 2))


@pytest.mark.parametrize("side", (1, 2, 5, 8, 13))
def test_full_hardness_coverage_is_the_hard_footprint(side):
    """Control: assigning each kernel instead of folding it by maximum
    reddens the self-crossing curve."""
    points = _curve()
    for tip in TIP_SHAPES:
        rect, mask = pen_footprint(points, side, tip)
        crect, coverage = pen_coverage(points, side, 100, tip)
        assert crect == rect
        np.testing.assert_array_equal(coverage, mask.astype(np.float32))


def _horizontal(length=60.0, y=40.0):
    return [(10.0, y), (10.0 + length, y)]


@pytest.mark.parametrize("side", (*range(1, 9), 16, 32, 65))
def test_an_antialiased_line_keeps_its_width(side):
    """Each column away from the ends sums to the width on a horizontal, the
    same in every column, and to that over `cos(theta)` on a 30 degree line,
    with no staircase ripple along it.

    Not to the width exactly: dabs folded by maximum scallop the rim, which
    the Brush's own stroke does too (one dab's cross-section is 0.06 short at
    size 3). Measured: the 30 degree ripple is at most 0.11 with real-valued
    centres and 0.33 to 1.0 with them rounded to whole pixels, at every size
    here.

    Control: rounding the centres to whole pixels reddens the 30 degree case."""
    _rect, coverage = pen_coverage_fine(_horizontal(200.0), side, 100, "solid")
    middle = coverage.sum(axis=0)[side + 4 : -(side + 4)]
    across = float(middle.mean())
    assert float(middle.max() - middle.min()) < 1e-4
    assert abs(across - side) < 0.1

    theta = math.radians(30)
    length = 220.0
    path = [(0.0, 0.0), (length * math.cos(theta), length * math.sin(theta))]
    _rect, coverage = pen_coverage_fine(path, side, 100, "solid")
    margin = side + 6
    middle = coverage.sum(axis=0)[margin:-margin]
    assert float(middle.max() - middle.min()) < 0.12
    assert abs(float(middle.mean()) - across / math.cos(theta)) < 0.06


@pytest.mark.parametrize("side", (1, 2, 3, 4, 7, 8, 16))
def test_an_antialiased_line_sits_on_the_hard_lines_centre(side):
    """Per column, the coverage-weighted centre row is the hard line's, odd
    and even widths: an even pen sits half a pixel up-left of its points.

    Control: `fine_box` handed `side` instead of `aa_box_side(side)`."""
    hard_rect, hard = pen_footprint([(x, 40) for x in range(10, 71)], side, "round")
    rows = np.arange(hard.shape[0]) + hard_rect.y
    hard_centre = float((hard[:, 30] * rows).sum() / hard[:, 30].sum())

    rect, coverage = pen_coverage_fine(_horizontal(), side, 100, "solid")
    rows = np.arange(coverage.shape[0]) + rect.y
    columns = coverage[:, side + 4 : -(side + 4)]
    centres = (columns * rows[:, None]).sum(axis=0) / columns.sum(axis=0)
    assert np.abs(centres - hard_centre).max() < 0.05


def _runs(centres, side):
    """Split fine centres into dash runs at jumps wider than two steps."""
    runs = [[centres[0]]]
    for previous, centre in zip(centres, centres[1:]):
        jump = max(abs(centre[0] - previous[0]), abs(centre[1] - previous[1]))
        if jump > 2 * SUBPIXEL:
            runs.append([])
        runs[-1].append(centre)
    return runs


@pytest.mark.parametrize("style", ("dash", "dot"))
@pytest.mark.parametrize("side", (1, 2, 5, 8))
def test_antialiased_dash_runs_start_where_the_hard_ones_do(side, style):
    """On a horizontal and on a 45 degree line: arc length is Chebyshev, the
    Bresenham step count.

    Control: Euclidean arc length reddens the 45 degree case."""
    for end in ((90, 10), (90, 90)):
        start = (10, 10)
        hard = dashed(line_points(*start, *end), style, gap=side - 1)
        steps = [max(abs(x - start[0]), abs(y - start[1])) for x, y in hard]
        hard_starts = [p for p, s, prev in zip(hard, steps, [None] + steps) if prev != s - 1]
        path = [tuple(map(float, start)), tuple(map(float, end))]
        fine_starts = [run[0] for run in _runs(fine_centres(path, side, style), side)]
        assert fine_starts == [(x * SUBPIXEL, y * SUBPIXEL) for x, y in hard_starts], end


@pytest.mark.parametrize("style", ("dash", "dot"))
@pytest.mark.parametrize("side", (*range(1, 13), 32, 65))
def test_every_antialiased_dash_gap_keeps_an_empty_column(side, style):
    path = _horizontal(length=float(12 * (side + 8)))
    rect, coverage = pen_coverage_fine(path, side, 100, style)
    runs = _runs(fine_centres(path, side, style), side)
    columns = coverage.any(axis=0)
    for before, after in zip(runs, runs[1:]):
        lo = before[-1][0] // SUBPIXEL - rect.x
        hi = after[0][0] // SUBPIXEL - rect.x
        assert not columns[lo:hi].all(), (before[-1], after[0])


@pytest.mark.parametrize("side", (1, 4, 9))
def test_a_dot_is_one_kernel(side):
    """Control: two centres per dot."""
    path = _horizontal(length=40.0)
    centres = fine_centres(path, side, "dot")
    assert all(len(run) == 1 for run in _runs(centres, side))
    rect, coverage = pen_coverage_fine(path, side, 70, "dot")
    lone_rect, lone = pen_coverage_fine([path[0]], side, 70, "solid")
    np.testing.assert_array_equal(
        coverage[: lone_rect.h, : lone_rect.w], lone
    )
    assert lone_rect.top_left == rect.top_left


def test_a_single_point_path_is_one_dab():
    rect, coverage = pen_coverage_fine([(5.0, 5.0), (5.0, 5.0)], 3, 100, "solid")
    kernel = dab_coverage_at(3, 100, 0.0, 0.0)
    assert coverage.sum() == pytest.approx(float(kernel.sum()))
    assert rect.w == rect.h == 5


# End caps.

FRAME = Rect(-60, -60, 260, 260)

BENT = (Node((40, 60), "bezier", h_out=(150, -20)), Node((80, 60), "bezier", h_in=(-30, -20)))
DIAGONAL = (Node((10, 10), "straight"), Node((47, 29), "straight"))
SPLINE = (Node((10, 40), "spline"), Node((30, 10), "spline"), Node((60, 35), "spline"))
CAP_PATHS = (BENT, DIAGONAL, SPLINE)

#: The pen modes `line_footprint` offers: hard mask, soft coverage, fine walk.
MODES = (
    ("hard", {"hard": True}, 100),
    ("soft", {}, 60),
    ("fine", {"antialias": True}, 100),
)


def _framed(part, frame: Rect = FRAME) -> np.ndarray:
    rect, array = part
    whole = np.zeros((frame.h, frame.w), dtype=array.dtype)
    if not rect.is_empty:
        whole[rect.translated(-frame.x, -frame.y).slices()] = array
    return whole


def _straight(a, b):
    return (Node(a, "straight"), Node(b, "straight"))


def _assert_same(one, other):
    assert one[0] == other[0]
    np.testing.assert_array_equal(one[1], other[1])


def test_cap_px_is_cap_size_widths_plus_two_clamped():
    assert [cap_px(1, size) for size in range(2, 9)] == [4, 5, 6, 7, 8, 9, 10]
    assert cap_px(8, 3) == 26
    assert cap_px(65, 8) == MAX_CAP_PX == 260
    assert cap_px(33, 8) == 260


@pytest.mark.parametrize("style", ("solid", "dash", "dot"))
def test_no_caps_is_the_bare_pen(style):
    """What the Line drew before caps, to the byte, so a capless line keeps its bytes."""
    for nodes in CAP_PATHS:
        for side in (1, 4, 9):
            points = dashed(flatten(nodes), style, gap=side - 1)
            _assert_same(
                line_footprint(nodes, side, "square", 100, hard=True, style=style),
                pen_footprint(points, side, "square"),
            )
            _assert_same(
                line_footprint(nodes, side, "full-round", 70, style=style),
                pen_coverage(points, side, 70, "full-round"),
            )
            _assert_same(
                line_footprint(nodes, side, "round", 80, antialias=True, style=style),
                pen_coverage_fine(fine_path(nodes), side, 80, style),
            )


@pytest.mark.parametrize("side", range(1, 13))
def test_a_round_cap_on_the_round_tip_is_no_cap(side):
    """The same dabs at the same centres, so the bytes are None's.

    Control: one disc on the end node in place of re-stamping the tail, the
    body still trimmed, reddens the hard and soft modes (a notch at side 8).
    Anti-aliased the pen is Round already, so a solid line takes no trim and
    no cap; trimming it anyway reddens every side, since the walk re-spaces
    its centres over the shorter body."""
    for nodes in CAP_PATHS:
        for name, mode, hardness in MODES:
            plain = line_footprint(nodes, side, "round", hardness, **mode)
            capped = line_footprint(
                nodes, side, "round", hardness, start_cap="round", end_cap="round", **mode
            )
            assert capped[0] == plain[0], name
            np.testing.assert_array_equal(capped[1], plain[1], err_msg=name)


def test_a_round_cap_rounds_a_square_tip():
    """Width 8: nothing past either end lies farther than 4.5 px from its node.

    Control: skipping the re-stamp leaves the Square's corners, 5 px out."""
    for a, b in (((20, 20), (60, 20)), ((20, 20), (50, 50)), ((30, 70), (40, 25))):
        nodes = _straight(a, b)
        for name, mode, hardness in MODES[:2]:
            for tip in ("square", "full-round"):
                rect, ink = line_footprint(
                    nodes, 8, tip, hardness, start_cap="round", end_cap="round", **mode
                )
                ys, xs = np.nonzero(ink)
                xs, ys = xs + rect.x, ys + rect.y
                for end, back in ((b, a), (a, b)):
                    ux, uy = end[0] - back[0], end[1] - back[1]
                    beyond = (xs - end[0]) * ux + (ys - end[1]) * uy > 0
                    far = np.hypot(xs - end[0], ys - end[1]) > 4.5
                    assert not (beyond & far).any(), (a, b, end, name, tip)


#: Width 1, Cap size 3, so `S = 5`: the head of a rightward line, apex on the right.
RIGHTWARD_HEAD = (
    "##....",
    "####..",
    "######",
    "####..",
    "##....",
)


def _picture(rows) -> np.ndarray:
    return np.array([[c == "#" for c in row] for row in rows], dtype=bool)


def test_a_hard_arrow_is_the_inclusive_triangle_with_its_apex_on():
    """Pinned for a rightward head; the other three are its exact rotations.

    Control: `polygon_mask`'s half-open fill (no forced apex) drops the
    rightward apex and keeps the leftward one."""
    head = _picture(RIGHTWARD_HEAD)
    rect, ink = line_footprint(_straight((10, 20), (40, 20)), 1, "round", 100, hard=True,
                               end_cap="arrow", cap_size=3)
    expected = np.zeros((FRAME.h, FRAME.w), dtype=bool)
    expected[20 - FRAME.y, 10 - FRAME.x : 35 - FRAME.x] = True
    expected[18 - FRAME.y : 23 - FRAME.y, 35 - FRAME.x : 41 - FRAME.x] |= head
    np.testing.assert_array_equal(_framed((rect, ink)), expected)

    def bare(direction):
        rect, mask = arrow_mask((0, 0), direction, 5)
        rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        return mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]

    np.testing.assert_array_equal(bare((1, 0)), head)
    np.testing.assert_array_equal(bare((-1, 0)), np.fliplr(head))
    np.testing.assert_array_equal(bare((0, -1)), np.rot90(head))
    np.testing.assert_array_equal(bare((0, 1)), np.rot90(head, -1))


@pytest.mark.parametrize("side", range(1, 13))
def test_an_arrow_hides_the_line_s_own_end(side):
    """No body pixel within `S` of the end node lies outside the head, every
    tip, at the two smallest Cap sizes, along four directions.

    Control: skipping the trim reddens every side from 2."""
    for end in ((90, 20), (80, 80), (90, 45), (45, 95)):
        nodes = _straight((20, 20), end)
        for cap_size in (2, 3):
            size = cap_px(side, cap_size)
            direction = chord(fine_path(nodes), size, True)
            head = _framed(arrow_mask(end, direction, size))
            for tip in TIP_SHAPES:
                ink = _framed(line_footprint(nodes, side, tip, 100, hard=True,
                                             end_cap="arrow", cap_size=cap_size))
                ys, xs = np.nonzero(ink & ~head)
                near = np.hypot(xs + FRAME.x - end[0], ys + FRAME.y - end[1]) <= size
                assert not near.any(), (end, cap_size, tip)


#: A rightward curve that hooks upward in its last few pixels.
HOOK = (Node((10, 42), "bezier", h_out=(40, 42)), Node((60, 40), "bezier", h_in=(60, 44)))


def test_an_arrow_points_along_the_untrimmed_chord():
    """Its end tangent `p3 - c2` points straight up; the chord from `S` back
    runs nearly rightward, and the head follows the chord.

    Control: the direction taken from `p3 - c2`."""
    side, cap_size = 3, 3
    size = cap_px(side, cap_size)
    end = HOOK[-1].point
    along = chord(fine_path(HOOK), size, True)
    assert along[0] > 0.9 and along[1] < 0
    ink = _framed(line_footprint(HOOK, side, "round", 100, hard=True, end_cap="arrow",
                                 cap_size=cap_size))
    chord_head = _framed(arrow_mask(end, along, size))
    tangent_head = _framed(arrow_mask(end, (0, -1), size))
    assert not (chord_head & ~ink).any()
    assert (tangent_head & ~ink).any()


def test_a_soft_arrow_fades_its_edges():
    """Anti-aliased at hardness 100: a one-pixel band, edge pixels fractional,
    interior whole. Hardness 50 widens it to the pen's falloff."""
    nodes = _straight((10, 10), (70, 40))
    side = 5
    size = cap_px(side, 3)
    end = (70.0, 40.0)
    direction = chord(fine_path(nodes), size, True)
    hard = _framed(arrow_mask(end, direction, size))

    crisp = _framed(cap_coverage_fine("arrow", end, direction, side, size, 100))
    rim = (crisp > 0) & (crisp < 1)
    assert rim.sum() > 0
    # Inside the hard triangle and away from its edges the head is whole.
    interior = hard & ~np.roll(~hard, 1, 0) & ~np.roll(~hard, -1, 0)
    interior &= ~np.roll(~hard, 1, 1) & ~np.roll(~hard, -1, 1)
    assert interior.sum() > 20
    assert (crisp[interior] == 1.0).all()

    soft = _framed(cap_coverage_fine("arrow", end, direction, side, size, 50))
    assert ((soft > 0) & (soft < 1)).sum() > rim.sum()

    ink = _framed(line_footprint(nodes, side, "round", 100, antialias=True, end_cap="arrow"))
    assert (ink >= crisp).all()


def test_arrow_coverage_is_one_inside_and_half_on_an_edge():
    rect, coverage = arrow_coverage((40, 20), (1, 0), 11, 1.0)
    framed = _framed((rect, coverage))
    # The axis runs through pixel centres from the apex back to the base.
    axis = framed[20 - FRAME.y, 29 - FRAME.x : 41 - FRAME.x]
    assert axis[-1] == 0.5 and axis[0] == 0.5
    assert (axis[2:-2] == 1.0).all()
    mask_rect, mask = arrow_mask((40, 20), (1, 0), 11)
    _assert_same(arrow_coverage((40, 20), (1, 0), 11, 0.0), (mask_rect, mask.astype(np.float32)))


@pytest.mark.parametrize("side", (1, 2, 5, 8))
def test_a_dot_cap_is_one_dab_of_the_cap_side(side):
    size = cap_px(side, 3)
    end = (50, 30)
    nodes = _straight((10, 30), end)
    for tip in TIP_SHAPES:
        rect, mask = cap_footprint("dot", end, None, side, size, tip)
        assert rect == Rect(50 - size // 2, 30 - size // 2, size, size)
        np.testing.assert_array_equal(mask, dab_mask(size, tip))
        if tip == "square":
            assert mask.all()
        rect, coverage = cap_coverage("dot", end, None, side, size, tip, 60)
        np.testing.assert_array_equal(coverage, dab_coverage(size, 60, False, tip))

        plain = _framed(line_footprint(nodes, side, tip, 100, hard=True))
        capped = _framed(line_footprint(nodes, side, tip, 100, hard=True, end_cap="dot"))
        np.testing.assert_array_equal(capped, plain | _framed((rect, mask)))

    for centre in ((50.0, 30.0), (50.375, 29.75)):
        fine = _framed(cap_coverage_fine("dot", centre, None, side, size, 70))
        np.testing.assert_array_equal(fine, _framed(pen_coverage_fine([centre], size, 70, "solid")))


@pytest.mark.parametrize("side", (1, 3))
def test_a_dashed_line_keeps_a_solid_head(side):
    """Trim, dash the trimmed body, then add the heads, hard and anti-aliased.
    The start head shifts the dash phase by its trim.

    Controls: dashing before trimming reddens the hard leg; skipping the
    start trim reddens the anti-aliased one."""
    nodes = _straight((10, 30), (90, 30))
    size = cap_px(side, 3)
    points = flatten(nodes)
    trimmed = trim(trim(points, size, False), size, True)
    body_points = dashed(trimmed, "dash", gap=side - 1)
    assert len(body_points) < len(trimmed)
    caps = {"style": "dash", "start_cap": "arrow", "end_cap": "arrow"}

    heads = _framed(arrow_mask((90, 30), (1.0, 0.0), size))
    heads |= _framed(arrow_mask((10, 30), (-1.0, 0.0), size))
    ink = line_footprint(nodes, side, "round", 100, hard=True, **caps)
    expected = _framed(pen_footprint(body_points, side, "round")) | heads
    np.testing.assert_array_equal(_framed(ink), expected)

    ink = line_footprint(nodes, side, "round", 100, antialias=True, **caps)
    fine_body = trim_fine(trim_fine(fine_path(nodes), size, False), size, True)
    expected = _framed(pen_coverage_fine(fine_body, side, 100, "dash"))
    for apex, direction in (((90.0, 30.0), (1.0, 0.0)), ((10.0, 30.0), (-1.0, 0.0))):
        expected = np.maximum(expected, _framed(arrow_coverage(apex, direction, size, 1.0)))
    np.testing.assert_array_equal(_framed(ink), expected)


def test_a_dashed_antialiased_line_keeps_a_solid_round_tail():
    """Side 4 dashes 4 on, 7 off, so a line 83 long ends in a gap; the Round
    cap still paints its last `width / 2` solid."""
    nodes = _straight((10, 30), (93, 30))
    plain = _framed(line_footprint(nodes, 4, "round", 100, antialias=True, style="dash"))
    capped = _framed(line_footprint(nodes, 4, "round", 100, antialias=True, style="dash",
                                    end_cap="round"))
    tail = _framed(pen_coverage_fine([(91.0, 30.0), (93.0, 30.0)], 4, 100, "solid"))
    assert plain[30 - FRAME.y, 93 - FRAME.x] == 0
    np.testing.assert_array_equal(capped, np.maximum(plain, tail))


@pytest.mark.parametrize("side", (1, 4, 9))
def test_a_zero_length_arrow_draws_as_none(side):
    click = Node((20, 20), "bezier")
    for nodes in ((click,), (click, click)):
        for _name, mode, hardness in MODES:
            plain = line_footprint(nodes, side, "round", hardness, **mode)
            capped = line_footprint(
                nodes, side, "round", hardness, start_cap="arrow", end_cap="arrow", **mode
            )
            _assert_same(capped, plain)


@pytest.mark.parametrize("cap", ("round", "dot", "arrow"))
def test_full_hardness_coverage_with_caps_is_the_hard_footprint(cap):
    for nodes in CAP_PATHS:
        for side in (1, 2, 6, 9):
            for tip in TIP_SHAPES:
                rect, mask = line_footprint(nodes, side, tip, 100, hard=True,
                                            start_cap=cap, end_cap=cap)
                crect, coverage = line_footprint(nodes, side, tip, 100, start_cap=cap, end_cap=cap)
                assert crect == rect
                np.testing.assert_array_equal(coverage, mask.astype(np.float32))


def test_an_unknown_cap_is_refused():
    with pytest.raises(ValueError):
        line_footprint(DIAGONAL, 3, "round", 100, end_cap="flat")


@pytest.mark.parametrize("direction", [(1, 0), (0, -1), (3, 2)])
def test_a_soft_arrowhead_fades_out_inside_its_own_rect(direction):
    band = arrow_band(65, 0, True)
    _rect, coverage = arrow_coverage((300, 300), direction, 197, band)
    border = np.concatenate((coverage[0], coverage[-1], coverage[:, 0], coverage[:, -1]))
    assert not border.any()


@pytest.mark.parametrize("hard, antialias", [(True, False), (False, False), (False, True)])
def test_an_empty_path_has_no_footprint(hard, antialias):
    rect, footprint = line_footprint(
        (), 3, "round", 100, hard=hard, antialias=antialias, end_cap="arrow"
    )
    assert rect.is_empty and footprint.size == 0
