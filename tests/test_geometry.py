"""Geometry primitive tests.

Two things matter here beyond the arithmetic. First, `Rect.slices()` is the
single sanctioned way to address a region, so it is checked against real numpy
indexing (shape, edge, zero-extent) rather than by reading it back as a tuple.
Second, the grAb flip/rotate helpers carry the `width - x` convention: the
centred-sprite tests below are what would catch a silent switch to
`width - 1 - x`, the other exact involution that would otherwise pass every
round-trip test just as cleanly.
"""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from daubed.core import geometry
from daubed.core.geometry import (
    CENTRED,
    MAX_SYMMETRY_COPIES,
    NO_SYMMETRY,
    ORIGIN,
    SUBPIXEL,
    LatticeAnchor,
    MirrorAxes,
    PatternLattice,
    Point,
    Rect,
    Size,
    Symmetry,
    SymmetryCopy,
    bounding_rect_of_mask,
    mirror_flips,
    mirror_fold,
    mirror_positions,
    mirror_rect,
    offset_after_crop,
    offset_after_flip_h,
    offset_after_flip_v,
    offset_after_resize,
    offset_after_rotate_90,
    preview_symmetry,
    rect_between,
    ring_pixel,
    snap_line_end,
    symmetry_copies,
    symmetry_copies_fine,
    symmetry_pattern,
    symmetry_source,
    symmetry_union,
)
from daubed.core.geometry import _box_translation_reach as box_translation_reach
from daubed.core.geometry import _box_translations as box_translations
from daubed.core.geometry import _lattice_box_offsets as lattice_box_offsets
from daubed.core.geometry import _lattice_offsets as lattice_offsets
from daubed.core.geometry import _run_plan as run_plan
from daubed.core.noise import position_hash
from daubed.core.stamp import TIP_ROUND, dab_mask, stipple_mask


def test_rect_bounds_are_half_open():
    r = Rect(3, 5, 10, 20)
    assert (r.right, r.bottom) == (13, 25)
    assert r.area == 200
    assert r.size == Size(10, 20)
    assert r.top_left == Point(3, 5)


def test_from_bounds_round_trips_and_clamps_reversed_input():
    assert Rect.from_bounds(2, 4, 12, 14) == Rect(2, 4, 10, 10)
    # Reversed bounds must not produce a negative extent.
    assert Rect.from_bounds(12, 14, 2, 4) == Rect(12, 14, 0, 0)


def test_negative_extents_are_rejected_at_construction():
    with pytest.raises(ValueError, match="negative"):
        Rect(0, 0, -1, 5)
    with pytest.raises(ValueError, match="negative"):
        Size(4, -2)


def test_slices_index_an_array_to_exactly_the_rect_shape():
    arr = np.arange(20 * 30).reshape(20, 30)
    r = Rect(4, 7, 11, 6)
    sub = arr[r.slices()]
    assert sub.shape == (6, 11)
    # Same region computed by hand, to prove slices() isn't self-consistently wrong.
    assert np.array_equal(sub, arr[7:13, 4:15])


def test_slices_at_the_canvas_edge_and_on_a_zero_extent_rect():
    arr = np.arange(5 * 5).reshape(5, 5)
    edge = Rect(3, 3, 2, 2)
    assert arr[edge.slices()].shape == (2, 2)

    empty = Rect(2, 2, 0, 0)
    assert arr[empty.slices()].shape == (0, 0)
    assert empty.is_empty


def test_slices_work_on_a_channelled_array():
    arr = np.zeros((10, 12, 4), dtype=np.uint8)
    assert arr[Rect(1, 2, 5, 3).slices()].shape == (3, 5, 4)


def test_intersect_of_disjoint_rects_is_empty_with_non_negative_extents():
    a = Rect(0, 0, 4, 4)
    b = Rect(100, 100, 4, 4)
    got = a.intersect(b)
    assert got.is_empty
    assert got.w >= 0 and got.h >= 0
    assert got.area == 0


def test_intersect_and_clipped_to_agree():
    a = Rect(2, 2, 10, 10)
    b = Rect(6, 0, 10, 6)
    assert a.intersect(b) == Rect(6, 2, 6, 4)
    assert a.clipped_to(b) == a.intersect(b)


def test_union_ignores_an_empty_operand():
    a = Rect(5, 5, 3, 3)
    assert a.union(Rect(0, 0, 0, 0)) == a
    assert Rect(0, 0, 0, 0).union(a) == a
    assert a.union(Rect(10, 10, 2, 2)) == Rect(5, 5, 7, 7)


def test_translated_and_expanded():
    r = Rect(4, 4, 6, 6)
    assert r.translated(-2, 3) == Rect(2, 7, 6, 6)
    assert r.expanded(2) == Rect(2, 2, 10, 10)
    # Shrinking past zero clamps rather than raising.
    assert r.expanded(-10).is_empty


def test_contains_respects_exclusive_right_and_bottom():
    r = Rect(1, 1, 3, 3)
    assert r.contains(Point(1, 1))
    assert r.contains(Point(3, 3))
    assert not r.contains(Point(4, 3))
    assert not r.contains(Point(0, 1))


def test_bounding_rect_of_mask_single_pixel_all_false_and_full():
    mask = np.zeros((6, 8), dtype=bool)
    assert bounding_rect_of_mask(mask) == Rect(0, 0, 0, 0)

    mask[4, 5] = True
    assert bounding_rect_of_mask(mask) == Rect(5, 4, 1, 1)

    assert bounding_rect_of_mask(np.ones((6, 8), dtype=bool)) == Rect(0, 0, 8, 6)


def test_bounding_rect_of_mask_is_tight_around_scattered_pixels():
    mask = np.zeros((10, 10), dtype=bool)
    mask[2, 3] = True
    mask[7, 8] = True
    assert bounding_rect_of_mask(mask) == Rect(3, 2, 6, 6)


def test_bounding_rect_of_mask_rejects_non_2d():
    with pytest.raises(ValueError, match="2D"):
        bounding_rect_of_mask(np.zeros((4, 4, 4), dtype=bool))


def test_offset_after_crop_hand_computed_including_a_negative_result():
    # Cropping 10 from the left and 4 from the top moves the anchor that far up-left.
    assert offset_after_crop(Point(30, 20), Rect(10, 4, 50, 50)) == Point(20, 16)
    # The anchor can legitimately end up outside the cropped image.
    assert offset_after_crop(Point(3, 2), Rect(10, 4, 50, 50)) == Point(-7, -2)


def test_offset_after_resize_rounding_is_pinned_half_up():
    # Exact doubling, no rounding involved.
    assert offset_after_resize(Point(10, 20), Size(64, 64), Size(128, 128)) == Point(
        20, 40
    )
    # 5 * 64/128 = 2.5 -> 3 under half-up (Python's round() would give 2).
    assert offset_after_resize(Point(5, 5), Size(128, 128), Size(64, 64)) == Point(3, 3)
    # Negative offsets round toward positive infinity by the same rule:
    # -5 * 0.5 = -2.5 -> -2.
    assert offset_after_resize(Point(-5, -5), Size(128, 128), Size(64, 64)) == Point(
        -2, -2
    )


def test_offset_after_resize_rejects_zero_extent_source():
    with pytest.raises(ValueError, match="zero-extent"):
        offset_after_resize(Point(1, 1), Size(0, 10), Size(5, 5))


def test_offset_after_flip_h_hand_computed():
    assert offset_after_flip_h(Point(10, 20), Size(64, 48)) == Point(54, 20)
    assert offset_after_flip_h(Point(0, 0), Size(1, 1)) == Point(1, 0)


def test_offset_after_flip_v_hand_computed():
    assert offset_after_flip_v(Point(10, 20), Size(64, 48)) == Point(10, 28)


def test_offset_after_rotate_90_clockwise_and_anticlockwise_hand_computed():
    # A 5-wide, 3-tall image, offset at its top-left corner.
    assert offset_after_rotate_90(Point(0, 0), Size(5, 3), clockwise=True) == Point(
        3, 0
    )
    assert offset_after_rotate_90(Point(0, 0), Size(5, 3), clockwise=False) == Point(
        0, 5
    )


def test_offset_after_flip_h_matches_the_engines_gl_mirror():
    """The measured case: a 21-wide sprite at x 7, mirrored by UZDoom's and
    Zandronum's GL renderers, draws starting 14 pixels left of the actor."""
    assert offset_after_flip_h(Point(7, 32), Size(21, 32)) == Point(14, 32)


def test_offset_after_flip_h_keeps_only_a_truly_centred_offset():
    """The actor sits on a grid line, so only x == w / 2 is symmetric. An
    odd-width sprite at (w - 1) / 2 is drawn half a pixel off-centre and
    mirrors to (w + 1) / 2, as the GL renderers draw it."""
    assert offset_after_flip_h(Point(17, 7), Size(34, 20)) == Point(17, 7)
    assert offset_after_flip_h(Point(17, 7), Size(35, 20)) == Point(18, 7)


def test_offset_after_flip_v_keeps_only_a_truly_centred_offset():
    assert offset_after_flip_v(Point(9, 21), Size(20, 42)) == Point(9, 21)
    assert offset_after_flip_v(Point(9, 21), Size(20, 43)) == Point(9, 22)


def test_offset_after_rotate_90_clockwise_then_anticlockwise_is_identity():
    """Two independently-stated formulas composed, which catches a transposed
    axis that a single-direction check alone would miss."""
    size = Size(35, 20)
    offset = Point(12, 6)
    rotated = offset_after_rotate_90(offset, size, clockwise=True)
    back = offset_after_rotate_90(
        rotated, Size(size.h, size.w), clockwise=False
    )
    assert back == offset


@given(
    x=st.integers(min_value=-50, max_value=50),
    y=st.integers(min_value=-50, max_value=50),
    w=st.integers(min_value=0, max_value=40),
    h=st.integers(min_value=0, max_value=40),
    ox=st.integers(min_value=-50, max_value=50),
    oy=st.integers(min_value=-50, max_value=50),
    ow=st.integers(min_value=0, max_value=40),
    oh=st.integers(min_value=0, max_value=40),
)
def test_intersect_is_contained_in_both_operands(x, y, w, h, ox, oy, ow, oh):
    a = Rect(x, y, w, h)
    b = Rect(ox, oy, ow, oh)
    got = a.intersect(b)
    assert got.w >= 0 and got.h >= 0
    if not got.is_empty:
        assert got.x >= a.x and got.x >= b.x
        assert got.right <= a.right and got.right <= b.right
        assert got.y >= a.y and got.y >= b.y
        assert got.bottom <= a.bottom and got.bottom <= b.bottom


# ----------------------------------------------------------------------
# Drag rects, and the 45-degree snap
# ----------------------------------------------------------------------


def test_the_rect_between_two_pixels_includes_both_ends():
    """Inclusive because the two points are pixels rather than corners:
    dragging to the pixel beside the anchor spans both of them."""
    assert rect_between((4, 7), 5, 7) == Rect(4, 7, 2, 1)
    assert rect_between((4, 7), 4, 7) == Rect(4, 7, 1, 1)


def test_a_drag_rect_is_the_same_whichever_end_it_started_from():
    assert rect_between((10, 10), 2, 3) == rect_between((2, 3), 10, 10)


def test_a_drag_rect_is_not_clipped_to_anything():
    """The property the selection tools' own clipped wrapper cannot have, and
    the reason this lives in `core/`: a shape is inscribed in the rect the
    hand dragged, so clipping first squashes it rather than cropping it."""
    assert rect_between((-5, -5), 4, 4) == Rect(-5, -5, 10, 10)
    assert rect_between((2, 2), -8, -3) == Rect(-8, -3, 11, 6)


def test_square_takes_the_larger_extent_and_keeps_the_drag_direction():
    assert rect_between((1, 1), 10, 5, square=True) == Rect(1, 1, 10, 10)
    assert rect_between((10, 10), 1, 6, square=True) == Rect(1, 1, 10, 10)


@pytest.mark.parametrize(
    "drag_to, expected",
    [
        ((10, 2), (10, 0)),
        ((-10, 2), (-10, 0)),
        ((2, 10), (0, 10)),
        ((10, 8), (9, 9)),
        ((-10, 8), (-9, 9)),
        ((-10, -8), (-9, -9)),
        ((10, -8), (9, -9)),
        ((0, 0), (0, 0)),
    ],
)
def test_a_line_end_snaps_to_the_nearest_forty_five_degrees(drag_to, expected):
    """Stated as offsets from the anchor, so the anchor's own position cannot
    quietly carry the answer."""
    anchor = (20, 30)
    snapped = snap_line_end(anchor, anchor[0] + drag_to[0], anchor[1] + drag_to[1])
    assert (snapped[0] - anchor[0], snapped[1] - anchor[1]) == expected


def test_a_snapped_diagonal_lands_nearest_the_pointer_rather_than_overshooting():
    """The diagonal takes the mean of the two extents, not the larger. Every
    other snapped ray keeps the reach the pointer actually had, and the larger
    would leave the diagonal alone running past it."""
    assert snap_line_end((0, 0), 10, 8) == (9, 9)
    assert snap_line_end((0, 0), 10, 2) == (10, 0), "the flat ray keeps its reach"


def _frozen_snap_45(anchor, x, y):
    """The 45-degree snap as it was before `snap_angle` generalised it, kept
    as an oracle: comparing against `snap_line_end` would compare the new
    function with itself."""
    tan_22_5 = 2.0**0.5 - 1.0
    ax, ay = anchor
    dx, dy = x - ax, y - ay
    reach_x, reach_y = abs(dx), abs(dy)
    if reach_y <= reach_x * tan_22_5:
        return (x, ay)
    if reach_x <= reach_y * tan_22_5:
        return (ax, y)
    reach = (reach_x + reach_y) // 2
    return (ax + reach * (1 if dx >= 0 else -1), ay + reach * (1 if dy >= 0 else -1))


def test_a_forty_five_degree_snap_matches_the_frozen_integer_form():
    anchor = (7, -3)
    wrong = [
        (dx, dy)
        for dx in range(-60, 61)
        for dy in range(-60, 61)
        if geometry.snap_angle(anchor, anchor[0] + dx, anchor[1] + dy, 45)
        != _frozen_snap_45(anchor, anchor[0] + dx, anchor[1] + dy)
    ]
    assert wrong == []


def test_a_fifteen_degree_snap_lands_on_the_pixel_nearest_the_nearest_ray():
    """Every result sits within half a pixel per axis of the pointer's
    projection onto the 15-degree ray nearest the pointer's own angle."""
    import math

    anchor = (40, 25)
    wrong = []
    for dx in range(-50, 51):
        for dy in range(-50, 51):
            if dx == 0 and dy == 0:
                continue
            got = geometry.snap_angle(anchor, anchor[0] + dx, anchor[1] + dy, 15)
            angle = math.degrees(math.atan2(dy, dx))
            ray = math.radians(round(angle / 15) * 15)
            along = dx * math.cos(ray) + dy * math.sin(ray)
            ideal = (along * math.cos(ray), along * math.sin(ray))
            off = (got[0] - anchor[0] - ideal[0], got[1] - anchor[1] - ideal[1])
            if abs(off[0]) > 0.5 + 1e-9 or abs(off[1]) > 0.5 + 1e-9:
                wrong.append(((dx, dy), got))
    assert wrong == []


@pytest.mark.parametrize(
    "drag_to, expected",
    [
        ((20, 8), (21, 6)),  # 21.8 degrees to 15: (cos 15, sin 15) * 21.39
        ((20, 9), (19, 11)),  # 24.2 degrees to 30: (cos 30, sin 30) * 21.82
        ((20, 2), (20, 0)),  # the flat ray keeps its full reach
        ((10, 8), (9, 9)),  # the diagonal takes the mean, as at 45
    ],
)
def test_a_fifteen_degree_snap_worked_examples(drag_to, expected):
    anchor = (100, 100)
    got = geometry.snap_angle(anchor, anchor[0] + drag_to[0], anchor[1] + drag_to[1], 15)
    assert (got[0] - anchor[0], got[1] - anchor[1]) == expected


def test_a_zero_length_snap_returns_the_anchor_at_any_step():
    for step in (15, 45):
        assert geometry.snap_angle((4, 9), 4, 9, step) == (4, 9)


# ----------------------------------------------------------------------
# Mirror painting
# ----------------------------------------------------------------------


def test_no_symmetry_is_inactive_and_mirrors_nothing():
    assert not NO_SYMMETRY.active
    assert Symmetry(horizontal=True).active
    assert Symmetry(vertical=True).active
    assert mirror_positions(3, 2, Size(10, 8), NO_SYMMETRY) == ((3, 2, False, False),)


def test_mirror_positions_hand_computed_on_an_even_size():
    """`horizontal` is left/right, as Flip Horizontal is. The pixel map is
    `w - 1 - x`, so on a 10-wide image column 1 pairs with column 8."""
    size = Size(10, 8)
    assert mirror_positions(1, 2, size, Symmetry(horizontal=True)) == (
        (1, 2, False, False),
        (8, 2, True, False),
    )
    assert mirror_positions(1, 2, size, Symmetry(vertical=True)) == (
        (1, 2, False, False),
        (1, 5, False, True),
    )
    assert mirror_positions(1, 2, size, Symmetry(True, True)) == (
        (1, 2, False, False),
        (8, 2, True, False),
        (1, 5, False, True),
        (8, 5, True, True),
    )


def test_the_pixel_map_is_the_same_formula_on_an_odd_size():
    size = Size(9, 7)
    assert mirror_positions(0, 0, size, Symmetry(True, True)) == (
        (0, 0, False, False),
        (8, 0, True, False),
        (0, 6, False, True),
        (8, 6, True, True),
    )


def test_the_centre_column_of_an_odd_width_is_not_repeated():
    """The centre column maps onto itself; listed twice, a tool whose coverage
    adds would lay twice the ink on the axis."""
    size = Size(9, 7)
    assert mirror_positions(4, 1, size, Symmetry(horizontal=True)) == (
        (4, 1, False, False),
    )
    assert mirror_positions(4, 3, size, Symmetry(True, True)) == (
        (4, 3, False, False),
    )
    assert mirror_positions(4, 1, size, Symmetry(True, True)) == (
        (4, 1, False, False),
        (4, 5, False, True),
    )


@pytest.mark.parametrize("size", [Size(10, 8), Size(9, 7)])
def test_mirroring_twice_is_the_identity(size):
    both = Symmetry(True, True)
    for x in range(-2, size.w + 2):
        for y in range(-2, size.h + 2):
            for mx, my, _h, _v in mirror_positions(x, y, size, both):
                assert (x, y) in [p[:2] for p in mirror_positions(mx, my, size, both)]


#: The vertical line moved to x = 3.5 on a 10x8 image, the horizontal one
#: left centred.
MOVED_10x8 = MirrorAxes(x2=7, size=Size(10, 8))


# Control: `mirror_lines` ignoring `axes` pairs column 1 with column 8: red.
def test_a_moved_line_mirrors_through_its_own_position_and_keeps_an_off_image_twin():
    """Line at 3.5 (`x2 = 7`): column 1 pairs with 5, column 3 lies on the
    line and stamps once, and column 8's twin at -2 is off the image and
    kept, since a dab there can still reach the image by its radius."""
    size = Size(10, 8)
    h_only = Symmetry(horizontal=True, axes=MOVED_10x8)
    assert mirror_positions(1, 2, size, h_only) == ((1, 2, False, False), (5, 2, True, False))
    assert mirror_positions(3, 2, size, h_only) == ((3, 2, False, False),)
    assert mirror_positions(8, 2, size, h_only) == ((8, 2, False, False), (-2, 2, True, False))
    # The horizontal line on y = 1.5 (`y2 = 3`) as well.
    both = Symmetry(True, True, axes=MirrorAxes(7, 3, size))
    assert mirror_positions(1, 2, size, both) == (
        (1, 2, False, False),
        (5, 2, True, False),
        (1, 0, False, True),
        (5, 0, True, True),
    )


# Control: `MirrorAxes.lines` dropping its size check keeps a moved line at
# every size: red.
def test_a_moved_line_applies_only_at_the_size_it_was_placed_at():
    """At any other size both lines read as centred, so a crop shows them
    centred and its undo brings the moved one back."""
    assert MOVED_10x8.lines(Size(10, 8)) == (7, 8)
    for other in (Size(9, 8), Size(10, 9), Size(20, 16)):
        assert MOVED_10x8.lines(other) == (other.w, other.h), other
    h_only = Symmetry(horizontal=True, axes=MOVED_10x8)
    assert mirror_positions(1, 2, Size(12, 8), h_only)[1][:2] == (10, 2)
    assert CENTRED.lines(Size(10, 8)) == (10, 8)
    assert Symmetry(True, True).axes == CENTRED


def test_placing_a_line_clamps_it_keeps_the_other_at_its_own_size_and_stores_the_centre_as_none():
    """What a knob drag builds: each case one row."""
    size, other = Size(10, 8), Size(6, 4)
    both = MirrorAxes(7, 3, size)
    cases = [
        # (axes, axis, line2, size, expected)
        (CENTRED, "x", 7, size, MirrorAxes(7, None, size)),
        (CENTRED, "y", 3, size, MirrorAxes(None, 3, size)),
        (both, "x", 5, size, MirrorAxes(5, 3, size)),
        (both, "y", 11, size, MirrorAxes(7, 11, size)),
        (CENTRED, "x", 0, size, MirrorAxes(1, None, size)),
        (CENTRED, "x", 25, size, MirrorAxes(19, None, size)),
        (CENTRED, "y", -4, size, MirrorAxes(None, 1, size)),
        (both, "x", 10, size, MirrorAxes(None, 3, size)),
        (MirrorAxes(7, None, size), "x", 10, size, CENTRED),
        # Placed at another size, the other line reads as centred here, and
        # must not come back off-centre.
        (both, "x", 5, other, MirrorAxes(5, None, other)),
        (both, "y", 4, other, CENTRED),
    ]
    failures = [
        (axes, axis, line2, at, axes.with_line(axis, line2, at), expected)
        for axes, axis, line2, at, expected in cases
        if axes.with_line(axis, line2, at) != expected
    ]
    assert not failures, failures


@pytest.mark.parametrize("size", [Size(10, 8), Size(9, 7)])
def test_mirroring_twice_about_a_moved_line_is_the_identity(size):
    """Every line position the canvas allows (`1..2w-1` half pixels) on both
    parities, points on and off the image."""
    for x2, y2 in itertools.product(range(1, 2 * size.w, 2), range(2, 2 * size.h, 3)):
        both = Symmetry(True, True, axes=MirrorAxes(x2, y2, size))
        for x in range(-2, size.w + 2):
            for y in range(-2, size.h + 2):
                for mx, my, _h, _v in mirror_positions(x, y, size, both):
                    twins = [p[:2] for p in mirror_positions(mx, my, size, both)]
                    assert (x, y) in twins, (x2, y2, x, y)


def _dab_pixels(mask, x, y):
    """The pixels a `(side, side)` mask anchored at `(x, y)` covers, its box
    starting at `x - side // 2` as a stroke places it."""
    half = mask.shape[0] // 2
    rows, cols = np.nonzero(mask)
    return frozenset(zip((cols + x - half).tolist(), (rows + y - half).tolist()))


# Control: `mirror_positions` ignoring `even` (the odd `x2 - 1 - x` for every
# dab) puts each even copy one pixel short of the mirror: red.
@pytest.mark.parametrize("side", [2, 4])
@pytest.mark.parametrize("size", [Size(10, 8), Size(9, 7)])
def test_an_even_dab_mirrors_to_the_exact_pixel_mirror_with_its_mask_unflipped(size, side):
    """Every line position on both parities, centred and moved, points on
    and off the image: each copy `even=True` gives, stamped with the same
    unflipped mask, covers exactly the pixel mirror (`p -> x2 - 1 - p`) of the
    original under its own flips, and every flip's mirror is some copy, so
    deduplication drops only a copy whose pixels another already covers."""
    mask = dab_mask(side, TIP_ROUND)
    for x2, y2 in itertools.product(range(1, 2 * size.w), (3, size.h - 1, size.h, size.h + 1)):
        both = Symmetry(True, True, axes=MirrorAxes(x2, y2, size))
        for x in range(-2, size.w + 2):
            for y in range(-2, size.h + 2):
                original = _dab_pixels(mask, x, y)
                mirrors = {
                    (flip_h, flip_v): frozenset(
                        (x2 - 1 - px if flip_h else px, y2 - 1 - py if flip_v else py)
                        for px, py in original
                    )
                    for flip_h, flip_v in mirror_flips(both)
                }
                copies = symmetry_copies(x, y, size, both, side // 2, even=True)
                for copy in copies:
                    painted = _dab_pixels(mask, copy.x, copy.y)
                    assert painted == mirrors[copy.flip_h, copy.flip_v], (x2, y2, x, y, copy)
                assert {_dab_pixels(mask, c.x, c.y) for c in copies} == set(
                    mirrors.values()
                ), (x2, y2, x, y)


def test_an_even_dab_is_its_own_twin_only_straddling_an_even_line():
    """On an odd `x2` (a 9-wide image's centre line runs through column 4) a
    2-wide dab on the centre column covers columns 3..4 and its mirror 4..5,
    two distinct pixel sets, so both are kept and the stroke paints the
    3-wide union. On an even `x2` (10 wide, the line between columns 4 and 5)
    the dab at column 5 covers 4..5, which is its own mirror: one copy."""
    h_only = Symmetry(horizontal=True)
    for side in (2, 4):
        odd = symmetry_copies(4, 3, Size(9, 7), h_only, side // 2, even=True)
        assert [(c.x, c.flip_h) for c in odd] == [(4, False), (5, True)], side
        even = symmetry_copies(5, 3, Size(10, 8), h_only, side // 2, even=True)
        assert [(c.x, c.flip_h) for c in even] == [(5, False)], side
    assert mirror_positions(5, 3, Size(10, 8), h_only, even=True) == ((5, 3, False, False),)
    assert mirror_positions(5, 3, Size(10, 8), h_only) == (
        (5, 3, False, False),
        (4, 3, True, False),
    )


@pytest.mark.parametrize("extent", [8, 9])
def test_the_fold_pairs_a_coordinate_with_its_mirror_and_keeps_the_near_half(extent):
    coords = np.arange(extent)
    folded = mirror_fold(coords, extent)
    assert np.array_equal(folded, folded[::-1])
    near = (extent + 1) // 2
    assert np.array_equal(folded[:near], coords[:near])
    assert mirror_fold(coords, None) is coords


@pytest.mark.parametrize("extent", [8, 9])
def test_the_far_fold_pairs_a_coordinate_with_its_mirror_and_keeps_the_far_half(extent):
    coords = np.arange(extent)
    folded = mirror_fold(coords, extent, far=True)
    assert np.array_equal(folded, folded[::-1])
    far = extent // 2
    assert np.array_equal(folded[far:], coords[far:])
    assert mirror_fold(coords, None, far=True) is coords


@pytest.mark.parametrize("line2", [5, 11, 16])
def test_a_moved_fold_pairs_a_coordinate_with_its_mirror_about_the_moved_line(line2):
    """`line2` unequal to the extent (10): `c` pairs with `line2 - 1 - c`, each
    side the fold keeps reads as it is, and a coordinate whose twin is off
    the image folds negative, which the stipple's `% 8` and the position
    hash's mask both take in range."""
    coords = np.arange(-3, 13)
    near = mirror_fold(coords, line2)
    far = mirror_fold(coords, line2, far=True)
    twins = mirror_fold(line2 - 1 - coords, line2)
    assert np.array_equal(near, twins)
    assert np.array_equal(far, mirror_fold(line2 - 1 - coords, line2, far=True))
    on_near_side = 2 * coords <= line2 - 1
    assert np.array_equal(near[on_near_side], coords[on_near_side])
    assert np.array_equal(far[~on_near_side], coords[~on_near_side])
    canvas = mirror_fold(np.arange(10), line2)
    if line2 < 10:
        assert (canvas < 0).any(), "the premise: a twin off the image folds negative"
    assert set((canvas % 8).tolist()) <= set(range(8))
    hashed = position_hash(canvas, np.zeros_like(canvas), 7)
    assert hashed.min() >= 0 and hashed.max() <= 255


# ----------------------------------------------------------------------
# Mirroring a region (the tools that build a mask rather than stamp dabs)
# ----------------------------------------------------------------------

MIRROR_SIZES = [Size(10, 8), Size(9, 7)]

#: Each mirror pair with tiling off, where the region helpers mirror alone and
#: give what they gave before they tiled. Their tiled counterparts follow.
MIRROR_SYMMETRIES = [Symmetry(h, v) for h, v in itertools.product((False, True), repeat=2)]


def _pixels(rect):
    return {(x, y) for x in range(rect.x, rect.right) for y in range(rect.y, rect.bottom)}


def _rects_around(size):
    """Small rects on, across the centre lines of, partly off and wholly off
    the image, zero extents included."""
    for x in range(-3, size.w + 2):
        for y in range(-2, size.h + 2, 2):
            for w in (0, 1, 2, 3, 5):
                for h in (0, 1, 3):
                    yield Rect(x, y, w, h)


def test_the_flips_are_the_identity_then_each_mirror_the_flags_allow():
    expected = {
        (False, False): ((False, False),),
        (True, False): ((False, False), (True, False)),
        (False, True): ((False, False), (False, True)),
        (True, True): ((False, False), (True, False), (False, True), (True, True)),
    }
    for flags in itertools.product((False, True), repeat=4):
        assert mirror_flips(Symmetry(*flags)) == expected[flags[:2]], flags


@pytest.mark.parametrize("size", MIRROR_SIZES)
def test_a_mirrored_rect_holds_exactly_the_mirrored_pixels(size):
    """`mirror_rect` is the pixel map `w - 1 - x` (and `h - 1 - y`) applied to
    every pixel of the rect, the extent kept even where it is empty."""
    both = Symmetry(True, True)
    failures = []
    for rect in _rects_around(size):
        for flip_h, flip_v in mirror_flips(both):
            got = mirror_rect(rect, size, both, flip_h, flip_v)
            want = {
                (size.w - 1 - x if flip_h else x, size.h - 1 - y if flip_v else y)
                for x, y in _pixels(rect)
            }
            if _pixels(got) != want or got.size != rect.size:
                failures.append((rect, flip_h, flip_v, got))
    assert not failures, failures[:10]


def test_mirrored_rects_hand_computed_including_the_odd_centre_column():
    """A rect on or across the centre column of an odd width maps onto
    itself, which a corner-by-corner build through `mirror_positions` would
    lose to its deduplication."""
    h_only = Symmetry(horizontal=True)
    assert mirror_rect(Rect(1, 2, 3, 1), Size(10, 8), h_only, True, False) == Rect(6, 2, 3, 1)
    assert mirror_rect(Rect(4, 1, 1, 2), Size(9, 7), h_only, True, False) == Rect(4, 1, 1, 2)
    assert mirror_rect(Rect(3, 0, 3, 1), Size(9, 7), h_only, True, False) == Rect(3, 0, 3, 1)
    assert mirror_rect(Rect(1, 2, 3, 1), Size(10, 8), h_only, False, True) == Rect(1, 5, 3, 1)


@pytest.mark.parametrize("size", MIRROR_SIZES)
def test_a_rect_mirrored_about_a_moved_line_holds_exactly_the_mirrored_pixels(size):
    """`mirror_rect` through `mirror_lines`, so a moved line moves every
    region tool's copies with it; the document's own mirror image then
    overhangs it, which `symmetry_source` keeps."""
    both = Symmetry(True, True, axes=MirrorAxes(size.w - 3, size.h + 2, size))
    x2, y2 = both.axes.lines(size)
    failures = []
    for rect in _rects_around(size):
        for flip_h, flip_v in mirror_flips(both):
            got = mirror_rect(rect, size, both, flip_h, flip_v)
            want = {
                (x2 - 1 - x if flip_h else x, y2 - 1 - y if flip_v else y)
                for x, y in _pixels(rect)
            }
            if _pixels(got) != want or got.size != rect.size:
                failures.append((rect, flip_h, flip_v, got))
    assert not failures, failures[:10]
    h_only = Symmetry(horizontal=True, axes=MOVED_10x8)
    assert symmetry_source(Rect(-5, 1, 4, 2), Size(10, 8), h_only) == Rect(-3, 1, 2, 2)


@pytest.mark.parametrize("size", MIRROR_SIZES)
def test_with_the_centre_lines_the_symmetry_source_untiled_is_the_rect_on_the_document(size):
    document = Rect.from_size(size)
    failures = [
        (rect, symmetry)
        for symmetry in MIRROR_SYMMETRIES
        for rect in _rects_around(size)
        if symmetry_source(rect, size, symmetry) != rect.intersect(document)
    ]
    assert not failures, failures[:10]


# Control: `symmetry_source` clipping every axis as with tiling off, red for
# every rect off the image on a tiled axis.
@pytest.mark.parametrize("size", MIRROR_SIZES)
def test_on_a_tiled_axis_the_symmetry_source_keeps_the_rect_whole(size):
    """A translation can bring any part of a shape back onto the image, so a
    tiled axis keeps the rect's own extent; an untiled one still clips to the
    document and its mirror images, a moved line's overhang included."""
    moved = MirrorAxes(size.w - 3, size.h + 2, size)
    failures = []
    for flags in itertools.product((False, True), repeat=4):
        for axes in (CENTRED, moved):
            symmetry = Symmetry(*flags, axes=axes)
            th, tv = flags[2:]
            document = Rect.from_size(size)
            mirrors = document
            for flip_h, flip_v in mirror_flips(symmetry):
                mirrors = mirrors.union(mirror_rect(document, size, symmetry, flip_h, flip_v))
            for rect in _rects_around(size):
                want = rect.intersect(
                    Rect.from_bounds(
                        rect.x if th else mirrors.x,
                        rect.y if tv else mirrors.y,
                        rect.right if th else mirrors.right,
                        rect.bottom if tv else mirrors.bottom,
                    )
                )
                if symmetry_source(rect, size, symmetry) != want:
                    failures.append((symmetry, rect))
    assert not failures, failures[:10]


def _slow_mirror_union(source, array, size, symmetry):
    """The obviously-correct union over a whole-document canvas: the source
    clipped to the image, then the maximum of that canvas and each of its
    flips. Valid with the centre lines, where an off-image pixel mirrors off
    the image too."""
    canvas = np.zeros((size.h, size.w), dtype=array.dtype)
    on = source.intersect(Rect.from_size(size))
    canvas[on.slices()] = array[on.translated(-source.x, -source.y).slices()]
    out = canvas.copy()
    for flip_h, flip_v in mirror_flips(symmetry)[1:]:
        out = np.maximum(out, canvas[:: -1 if flip_v else 1, :: -1 if flip_h else 1])
    return out


# Control: `symmetry_union` returning the primary alone, red for every
# mirrored case that reaches the image.
@pytest.mark.parametrize("size", MIRROR_SIZES)
def test_the_untiled_union_is_the_maximum_of_every_flipped_copy_on_the_document(size):
    """Every source rect around the image, every mirror pair with tiling
    off, three dtypes in one call: each combined array, put back on a
    blank document at `window`, is the slow union; `window` bounds the
    clipped copies; `rects` is those copies deduplicated in flip order; and
    None exactly when no copy reaches the image. With no mirror flag the
    window and arrays are today's crop, unchanged."""
    rng = np.random.default_rng(83)
    document = Rect.from_size(size)
    failures = []
    for symmetry in MIRROR_SYMMETRIES:
        mirrored = symmetry.horizontal or symmetry.vertical
        for source in _rects_around(size):
            arrays = (
                rng.random((source.h, source.w)) < 0.5,
                rng.integers(1, 256, (source.h, source.w), dtype=np.uint8),
                rng.random((source.h, source.w), dtype=np.float32),
            )
            clipped = []
            for flip_h, flip_v in mirror_flips(symmetry):
                rect = mirror_rect(source, size, symmetry, flip_h, flip_v).intersect(document)
                if not rect.is_empty and rect not in clipped:
                    clipped.append(rect)
            got = symmetry_union(source, arrays, size, symmetry)
            if not clipped:
                if got is not None:
                    failures.append((symmetry, source, "expected None"))
                continue
            if got is None:
                failures.append((symmetry, source, "unexpected None"))
                continue
            window = clipped[0]
            for rect in clipped[1:]:
                window = window.union(rect)
            if got.window != window or got.rects != tuple(clipped):
                failures.append((symmetry, source, got.window, got.rects))
                continue
            for array, combined in zip(arrays, got.arrays):
                placed = np.zeros((size.h, size.w), dtype=array.dtype)
                placed[window.slices()] = combined
                slow = _slow_mirror_union(source, array, size, symmetry)
                if combined.dtype != array.dtype or not np.array_equal(placed, slow):
                    failures.append((symmetry, source, array.dtype))
                if not mirrored:
                    crop = array[window.translated(-source.x, -source.y).slices()]
                    if window != source.intersect(document) or not np.array_equal(combined, crop):
                        failures.append((symmetry, source, array.dtype, "not today's crop"))
    assert not failures, failures[:10]


def test_overlapping_copies_combine_by_maximum_not_sum_or_last_wins():
    """A centred rect on an even width is its own mirror rect, so its copy
    lands on it reversed: the maximum, not 50 everywhere and not the flip."""
    source = Rect(3, 2, 4, 1)
    values = np.array([[10, 20, 30, 40]], dtype=np.uint8)
    got = symmetry_union(source, [values], Size(10, 8), Symmetry(horizontal=True))
    assert got.window == source
    assert got.rects == (source,)
    assert got.arrays[0].tolist() == [[40, 30, 30, 40]]


def test_a_mirrored_copy_keeps_its_own_rect_apart_from_the_primary():
    """Copies at opposite edges come back as two small rects, not the span."""
    both = Symmetry(True, True)
    got = symmetry_union(Rect(0, 0, 2, 1), [np.ones((1, 2), bool)], Size(10, 8), both)
    assert got.rects == (Rect(0, 0, 2, 1), Rect(8, 0, 2, 1), Rect(0, 7, 2, 1), Rect(8, 7, 2, 1))
    assert got.window == Rect(0, 0, 10, 8)


@pytest.mark.parametrize("size", MIRROR_SIZES)
def test_a_moved_line_unions_each_copy_at_its_own_mirror_image(size):
    """Against a per-pixel oracle: each source pixel sent through every
    pixel map about the moved lines, kept where it lands on the image, the
    maximum where copies meet. A copy wholly off the image is dropped and a
    partial one clipped, so only the in-image half of a pair is written."""
    rng = np.random.default_rng(84)
    both = Symmetry(True, True, axes=MirrorAxes(size.w - 3, size.h + 2, size))
    x2, y2 = both.axes.lines(size)
    failures = []
    for source in _rects_around(size):
        values = rng.integers(1, 256, (source.h, source.w), dtype=np.uint8)
        want = np.zeros((size.h, size.w), dtype=np.uint8)
        for flip_h, flip_v in mirror_flips(both):
            for j, i in itertools.product(range(source.h), range(source.w)):
                x, y = source.x + i, source.y + j
                mx, my = (x2 - 1 - x if flip_h else x), (y2 - 1 - y if flip_v else y)
                if 0 <= mx < size.w and 0 <= my < size.h:
                    want[my, mx] = max(want[my, mx], values[j, i])
        got = symmetry_union(source, [values], size, both)
        placed = np.zeros_like(want)
        if got is not None:
            placed[got.window.slices()] = got.arrays[0]
        if (got is None) != (not want.any()) or not np.array_equal(placed, want):
            failures.append(source)
    assert not failures, failures[:10]


def _union_cases():
    """Lattices for the tiled union: wrap at even and odd sizes under each
    mirror pair, then the interval, shift and moved-line walks."""
    cases = {
        f"wrap-{size.w}x{size.h}-{h:d}{v:d}": (size, Symmetry(h, v, True, True))
        for size in MIRROR_SIZES
        for h, v in itertools.product((False, True), repeat=2)
    }
    cases["wrap-across-only"] = (Size(9, 7), Symmetry(True, False, True, False))
    cases.update(PART2_CASES)
    return cases


def _union_sources(size):
    """Sources on, across each edge and corner of, wholly off, and wider
    than one period of the image."""
    w, h = size.w, size.h
    return [
        Rect(1, 1, 2, 2),
        Rect(w - 2, 1, 4, 3),
        Rect(-3, h - 2, 5, 4),
        Rect(-6, 2, 3, 2),
        Rect(2, h + 1, 3, 2),
        Rect(-2, -1, w + 4, 2),
        Rect(3, -2, 2, h + 5),
    ]


def _slow_symmetry_union(source, array, size, symmetry):
    """The obviously-correct tiled union, per pixel: each source pixel sent
    through every mirror map, then every lattice translation from the
    definition, kept where it lands on the image, the maximum where copies
    meet. With a count each mirror image takes its own run, the mirrored
    way on a flipped axis (`_image_run_translations`)."""
    x2, y2 = symmetry.axes.lines(size)
    out = np.zeros((size.h, size.w), dtype=array.dtype)
    ys, xs = np.mgrid[source.y : source.bottom, source.x : source.right]
    counted = (symmetry.count_horizontal, symmetry.count_vertical) != (None, None)
    shared = np.array(_translations(size, symmetry, 0, extra=4))
    for flip_x, flip_y in _mirror_images(symmetry):
        translations = shared
        if counted:
            translations = np.array(_image_run_translations(flip_x, flip_y, size, symmetry))
        values = np.broadcast_to(array.reshape(-1, 1), (array.size, len(translations)))
        mx = (x2 - 1 - xs if flip_x else xs).reshape(-1, 1)
        my = (y2 - 1 - ys if flip_y else ys).reshape(-1, 1)
        cx, cy = mx + translations[:, 0], my + translations[:, 1]
        on = (cx >= 0) & (cx < size.w) & (cy >= 0) & (cy < size.h)
        np.maximum.at(out, (cy[on], cx[on]), values[on])
    return out


# Controls: the fold dropping its row offset (each band folded at `window.x`),
# red for the shifted cases; the pad losing its origin alignment (`before =
# 0`), red for sources not starting on a period boundary.
def test_the_tiled_union_places_and_folds_every_copy_alike():
    """Each mirror copy moved by every lattice translation, against the
    per-pixel oracle, on both paths: placement forced (`max_placed` huge),
    the fold forced (`max_placed=0`), and the default. Three dtypes. The
    placed rects, laid over an all-set source, cover exactly what the union
    sets, each inside the window, the primary's on-image part first; the fold
    reports its one window. Every case is reported together."""
    rng = np.random.default_rng(168)
    failures = []
    for case, (size, symmetry) in sorted(_union_cases().items()):
        document = Rect.from_size(size)
        for source in _union_sources(size):
            arrays = (
                rng.random((source.h, source.w)) < 0.5,
                rng.integers(1, 256, (source.h, source.w), dtype=np.uint8),
                rng.random((source.h, source.w), dtype=np.float32),
                np.ones((source.h, source.w), bool),
            )
            slows = [_slow_symmetry_union(source, array, size, symmetry) for array in arrays]
            for name, max_placed in (("placed", 10**9), ("folded", 0), ("default", None)):
                keyword = {} if max_placed is None else {"max_placed": max_placed}
                got = symmetry_union(source, arrays, size, symmetry, **keyword)
                where = (case, source, name)
                if got is None:
                    if any(slow.any() for slow in slows):
                        failures.append((*where, "unexpected None"))
                    continue
                for array, combined, slow in zip(arrays, got.arrays, slows):
                    placed = np.zeros((size.h, size.w), dtype=array.dtype)
                    placed[got.window.slices()] = combined
                    if combined.dtype != array.dtype or not np.array_equal(placed, slow):
                        failures.append((*where, array.dtype))
                if not all(rect.intersect(got.window) == rect for rect in got.rects):
                    failures.append((*where, "a rect outside the window"))
                if name == "folded" and got.rects != (got.window,):
                    failures.append((*where, got.rects))
                if name != "placed":
                    continue
                covered = np.zeros((size.h, size.w), bool)
                for rect in got.rects:
                    covered[rect.slices()] = True
                if not np.array_equal(covered, slows[-1]):
                    failures.append((*where, "rects do not cover the copies"))
                primary = source.intersect(document)
                if not primary.is_empty and got.rects[0] != primary:
                    failures.append((*where, "primary not first", got.rects[0]))
    assert not failures, failures[:10]


# Control: the placement path invalidating its whole window: red.
def test_a_rect_across_the_right_edge_with_wrap_lands_as_two_narrow_rects():
    """The common wrap case placed: two rects, neither wider than the shape's
    own piece, on a window spanning the image; forced onto the fold, the one
    document window. A small interval with the default limit folds."""
    size, wrap = Size(10, 8), Symmetry(tile_horizontal=True, tile_vertical=True)
    source = Rect(8, 2, 4, 2)
    ones = [np.ones((2, 4), bool)]
    placed = symmetry_union(source, ones, size, wrap)
    assert placed.rects == (Rect(8, 2, 2, 2), Rect(0, 2, 2, 2))
    assert placed.window == Rect(0, 2, 10, 2)
    assert placed.arrays[0].tolist() == [[True, True] + [False] * 6 + [True, True]] * 2
    folded = symmetry_union(source, ones, size, wrap, max_placed=0)
    assert folded.rects == (folded.window,) == (Rect(0, 0, 10, 8),)
    small = replace(wrap, interval_horizontal=2, interval_vertical=2)
    assert len(symmetry_union(Rect(0, 0, 1, 1), [ones[0][:1, :1]], size, small).rects) == 1
    untiled = symmetry_union(source, ones, size, NO_SYMMETRY)
    assert untiled.rects == (Rect(8, 2, 2, 2),)


# Control: the limit ignored (`preview_symmetry` always `symmetry`): red.
def test_a_preview_drops_the_tiling_once_the_built_window_passes_the_limit(monkeypatch):
    """Over every tiled union case and shape rect, against the window
    `symmetry_union` really builds from `symmetry_source`: at a limit that
    window meets the preview keeps `symmetry`; one pixel under, it is
    `symmetry` with the tile flags off and nothing else changed. With
    tiling off, or no copy reaching the image, it is `symmetry` at any
    limit."""
    failures = []
    for case, (size, symmetry) in sorted(_union_cases().items()):
        untiled = replace(symmetry, tile_horizontal=False, tile_vertical=False)
        for rect in _union_sources(size) + [Rect(-30, -30, 2, 2), Rect(size.w + 9, 0, 2, 2)]:
            source = symmetry_source(rect, size, symmetry)
            built = None
            if not source.is_empty:
                ones = [np.ones((source.h, source.w), bool)]
                built = symmetry_union(source, ones, size, symmetry)
            limits = [(-1, symmetry)] if built is None else [
                (built.window.area, symmetry), (built.window.area - 1, untiled)
            ]
            for limit, want in limits:
                monkeypatch.setattr(geometry, "MAX_PREVIEW_WINDOW", limit)
                if preview_symmetry(rect, size, symmetry) != want:
                    failures.append((case, rect, limit))
                if preview_symmetry(rect, size, untiled) != untiled:
                    failures.append((case, rect, limit, "untiled"))
    assert not failures, failures[:10]


def test_the_box_offsets_are_the_brute_force_translations_meeting_the_extent():
    """Small extents, periods and spans, including spans wider than the
    period, empty ones, and ones wholly off either side."""
    failures = []
    for extent in range(1, 7):
        for period in (None, 1, 2, 3, 5, 8):
            for lo in range(-14, 15):
                for hi in range(lo, lo + 12):
                    offsets = [k * period for k in range(-40, 41)] if period else [0]
                    want = [t for t in offsets if lo < hi and lo + t < extent and hi + t > 0]
                    got = list(lattice_box_offsets(lo, hi, extent, period))
                    if got != want:
                        failures.append((extent, period, lo, hi, got, want))
    assert not failures, failures[:10]


# Control: the count off by one (each row's run counted one short): red.
def test_the_counted_reach_is_the_built_list_and_its_window():
    """`_box_translation_reach` against `_box_translations` itself, over
    every tiled union case and source: the count is the list's length, the
    placed window the bounding box of the list's clipped translates, and past
    the limit the fold's window."""
    failures = []
    for case, (size, symmetry) in sorted(_union_cases().items()):
        document = Rect.from_size(size)
        px, py = symmetry.periods(size)
        for box in _union_sources(size) + [Rect(-25, -19, 3, 2), Rect(0, 0, 1, 1)]:
            if px is None:
                box = box.intersect(Rect(0, box.y, size.w, box.h))
            if py is None:
                box = box.intersect(Rect(box.x, 0, box.w, size.h))
            if box.is_empty:
                continue
            translations = box_translations(box, size, symmetry)
            placed = Rect(0, 0, 0, 0)
            for tx, ty in translations:
                placed = placed.union(box.translated(tx, ty).intersect(document))
            count, window = box_translation_reach(box, size, symmetry, 10**9)
            if (count, window) != (len(translations), placed):
                failures.append((case, box, count, window, len(translations), placed))
            fold = Rect.from_bounds(
                0 if px is not None else box.x,
                0 if py is not None else box.y,
                size.w if px is not None else box.right,
                size.h if py is not None else box.bottom,
            )
            if translations and box_translation_reach(box, size, symmetry, 0) != (
                len(translations),
                fold,
            ):
                failures.append((case, box, "fold window"))
    assert not failures, failures[:10]


def test_the_path_turns_on_the_counted_translates_at_the_limit():
    """A rect across a corner with wrap has exactly four translates: placed
    (four narrow rects) at a limit of four, folded (the document) at three."""
    size, wrap = Size(10, 8), Symmetry(tile_horizontal=True, tile_vertical=True)
    source = Rect(8, 6, 4, 4)
    ones = [np.ones((4, 4), bool)]
    assert len(symmetry_union(source, ones, size, wrap, max_placed=4).rects) == 4
    assert symmetry_union(source, ones, size, wrap, max_placed=3).rects == (Rect(0, 0, 10, 8),)


def test_an_array_not_shaped_like_the_source_is_refused():
    with pytest.raises(ValueError, match="does not match"):
        symmetry_union(Rect(0, 0, 3, 2), [np.zeros((3, 2), bool)], Size(10, 8), NO_SYMMETRY)


@pytest.mark.parametrize("size", MIRROR_SIZES)
def test_the_untiled_pattern_is_none_unmirrored_and_shared_by_a_pixel_and_its_mirror(size):
    """Tiling off: None with neither mirror flag, so `stipple_mask` keeps its
    plain lookup. With a flag it is the mirror flags' lattice alone, the
    interval settings ignored but the lines kept, and a pixel and each of its
    mirror images on the image look the pattern up at the same point.

    Control: `symmetry_pattern` building its lattice without `axes` folds a
    moved line's lookup through the centre: red."""
    yy, xx = np.mgrid[0 : size.h, 0 : size.w]
    moved = MirrorAxes(size.w - 3, size.h + 3, size)
    for flags in itertools.product((False, True), repeat=2):
        for across, down, shift in ((None, None, 0), (3, 4, 2)):
            for axes in (CENTRED, moved):
                symmetry = Symmetry(*flags, False, False, across, down, shift, axes)
                pattern = symmetry_pattern(size, symmetry)
                if not (symmetry.horizontal or symmetry.vertical):
                    assert pattern is None, symmetry
                    continue
                expected = PatternLattice.of(Symmetry(*flags, axes=axes), size)
                assert pattern == expected, symmetry
                lx, ly = pattern.points(xx, yy)
                x2, y2 = axes.lines(size)
                for flip_h, flip_v in mirror_flips(symmetry):
                    mx = x2 - 1 - xx if flip_h else xx
                    my = y2 - 1 - yy if flip_v else yy
                    on = (mx >= 0) & (mx < size.w) & (my >= 0) & (my < size.h)
                    assert on.any()
                    assert np.array_equal(lx[my[on], mx[on]], lx[on]), (symmetry, flip_h, flip_v)
                    assert np.array_equal(ly[my[on], mx[on]], ly[on]), (symmetry, flip_h, flip_v)


# Control: `symmetry_pattern` keeping the old mirror-only rule (None with no
# mirror flag, the tile flags dropped): red.
@pytest.mark.parametrize("size", MIRROR_SIZES)
def test_with_tiling_the_pattern_is_the_lattice_a_stroke_latches(size):
    """Tiled, the lookup is `PatternLattice.of` the whole setting, intervals,
    shift and lines included, so a mask tool's copies dither as a stroke's
    do; tiling alone gives a lattice, not None."""
    moved = MirrorAxes(size.w - 3, size.h + 3, size)
    for flags in itertools.product((False, True), repeat=4):
        if not (flags[2] or flags[3]):
            continue
        for across, down, shift in ((None, None, 0), (3, 4, 2)):
            for axes in (CENTRED, moved):
                symmetry = Symmetry(*flags, across, down, shift, axes)
                pattern = symmetry_pattern(size, symmetry)
                assert pattern is not None, symmetry
                assert pattern == PatternLattice.of(symmetry, size), symmetry
                assert pattern.period_x == symmetry.periods(size)[0], symmetry


@pytest.mark.parametrize("size", [Size(32, 16), Size(31, 15)])
def test_a_symmetric_coverage_stipples_symmetric_through_the_mirror_pattern(size):
    """What Text and Gradient rely on: a symmetric coverage dithered through
    the mirror pattern is an exact mirror, where the plain lookup is not."""
    rng = np.random.default_rng(84)
    for symmetry in (Symmetry(True), Symmetry(False, True), Symmetry(True, True)):
        flips = mirror_flips(symmetry)
        coverage = rng.random((size.h, size.w)).astype(np.float32)
        coverage = np.maximum.reduce(
            [coverage[:: -1 if v else 1, :: -1 if h else 1] for h, v in flips]
        )
        plain = stipple_mask(coverage, 0, 0)
        mask = stipple_mask(coverage, 0, 0, pattern=symmetry_pattern(size, symmetry))
        for h, v in flips[1:]:
            # The premise: the plain lookup alone would break the mirror.
            assert not np.array_equal(plain, plain[:: -1 if v else 1, :: -1 if h else 1])
            assert np.array_equal(mask, mask[:: -1 if v else 1, :: -1 if h else 1]), symmetry


# ----------------------------------------------------------------------
# Tile painting
# ----------------------------------------------------------------------

H_TILE = Symmetry(tile_horizontal=True)
BOTH_TILES = Symmetry(tile_horizontal=True, tile_vertical=True)

#: Every combination of the four flags, in field order.
ALL_SYMMETRIES = [Symmetry(*flags) for flags in itertools.product((False, True), repeat=4)]
TILED = [s for s in ALL_SYMMETRIES if s.tiling]
UNTILED = [s for s in ALL_SYMMETRIES if not s.tiling]


def _points_out_to_one_image_beyond(size):
    """Every point of the image and of the eight images around it."""
    return itertools.product(range(-size.w, 2 * size.w), range(-size.h, 2 * size.h))


def test_the_tile_flags_default_off_so_existing_constructions_are_unchanged():
    assert Symmetry(True, True) == Symmetry(
        horizontal=True, vertical=True, tile_horizontal=False, tile_vertical=False
    )
    assert not NO_SYMMETRY.tiling
    assert not Symmetry(True, True).tiling


@pytest.mark.parametrize(
    "field", ["horizontal", "vertical", "tile_horizontal", "tile_vertical"]
)
def test_any_one_flag_makes_a_symmetry_active(field):
    symmetry = Symmetry(**{field: True})
    assert symmetry.active
    assert symmetry.tiling == field.startswith("tile_")


def test_the_period_is_the_image_size_on_each_tiled_axis_only():
    size = Size(10, 8)
    assert NO_SYMMETRY.periods(size) == (None, None)
    assert Symmetry(True, True).periods(size) == (None, None)
    assert H_TILE.periods(size) == (10, None)
    assert Symmetry(tile_vertical=True).periods(size) == (None, 8)
    assert BOTH_TILES.periods(size) == (10, 8)


def test_an_empty_extent_has_no_period_rather_than_a_zero_one():
    """A zero step would divide by zero in every lookup downstream."""
    size = Size(0, 8)
    assert BOTH_TILES.periods(size) == (None, 8)
    assert BOTH_TILES.glued(size) == (False, True)
    assert symmetry_copies(0, 0, size, BOTH_TILES, reach=3)[0] == (0, 0, False, False, 0, 0)
    assert BOTH_TILES.copy_bound(size, 3) >= 1


@pytest.mark.parametrize("size", [Size(10, 8), Size(9, 7)])
def test_at_the_image_size_an_axis_is_glued_exactly_when_it_tiles(size):
    for symmetry in ALL_SYMMETRIES:
        assert symmetry.glued(size) == (symmetry.tile_horizontal, symmetry.tile_vertical)


@pytest.mark.parametrize("size", [Size(10, 8), Size(9, 7)])
@pytest.mark.parametrize("reach", [0, 3])
def test_with_tiling_off_the_copies_are_the_mirror_positions(size, reach):
    """Odd and even sizes, since the odd one's centre column is where
    `mirror_positions` dedupes; and points off the image, which it keeps."""
    for symmetry in UNTILED:
        for x, y in _points_out_to_one_image_beyond(size):
            copies = symmetry_copies(x, y, size, symmetry, reach)
            assert [c[:4] for c in copies] == list(mirror_positions(x, y, size, symmetry))
            assert all(c.tx == 0 and c.ty == 0 for c in copies)


def test_a_dab_at_the_right_edge_wraps_to_the_left_only_when_its_reach_crosses():
    size = Size(10, 8)
    assert symmetry_copies(9, 2, size, H_TILE, reach=2) == (
        SymmetryCopy(9, 2, False, False, 0, 0),
        SymmetryCopy(-1, 2, False, False, -10, 0),
    )
    assert symmetry_copies(9, 2, size, H_TILE, reach=0) == (
        SymmetryCopy(9, 2, False, False, 0, 0),
    )


@pytest.mark.parametrize("size", [Size(10, 8), Size(9, 7), Size(3, 2)])
@pytest.mark.parametrize("reach", [0, 1, 4])
def test_a_translation_is_kept_exactly_when_its_reach_box_touches_the_canvas(size, reach):
    """Against a brute-force walk over a generous block of lattice vectors.

    The box test applies on both axes, so a press far above the image with
    only Horizontal tiling on makes no copies: its row of translations is as
    far off the canvas as it is. Every position appears once, the original
    first."""

    def touches(cx, cy):
        return -reach <= cx < size.w + reach and -reach <= cy < size.h + reach

    steps = range(-6 - reach, 7 + reach)
    for symmetry in TILED:
        px, py = symmetry.periods(size)
        for x, y in _points_out_to_one_image_beyond(size):
            copies = symmetry_copies(x, y, size, symmetry, reach)
            assert copies[0] == SymmetryCopy(x, y, False, False, 0, 0)
            positions = [(c.x, c.y) for c in copies]
            assert len(set(positions)) == len(positions)

            allowed = set()
            for mx, my, flip_h, flip_v in mirror_positions(x, y, size, symmetry):
                allowed.add(SymmetryCopy(mx, my, flip_h, flip_v, 0, 0))
                for kx in steps if px else [0]:
                    for ky in steps if py else [0]:
                        tx, ty = kx * (px or 0), ky * (py or 0)
                        if touches(mx + tx, my + ty):
                            allowed.add(
                                SymmetryCopy(mx + tx, my + ty, flip_h, flip_v, tx, ty)
                            )
            assert set(copies) <= allowed
            assert set(positions) == {(c.x, c.y) for c in allowed}


def test_a_wrapped_mirror_image_landing_on_a_kept_copy_is_not_repeated():
    """On a 9-wide image column 13 mirrors to -5, and both wrap onto column 4.
    Listed twice, a tool whose coverage adds would lay double ink there."""
    symmetry = Symmetry(horizontal=True, tile_horizontal=True)
    assert symmetry_copies(13, 1, Size(9, 7), symmetry) == (
        SymmetryCopy(13, 1, False, False, 0, 0),
        SymmetryCopy(4, 1, False, False, -9, 0),
        SymmetryCopy(-5, 1, True, False, 0, 0),
    )


def test_each_mirror_image_comes_untranslated_then_row_by_row():
    """Mirror image order is `mirror_positions`'; within one, the untranslated
    copy leads even where a translation sorts before it, then `(ty, tx)`."""
    symmetry = Symmetry(horizontal=True, tile_horizontal=True, tile_vertical=True)
    assert symmetry_copies(0, 0, Size(10, 8), symmetry, reach=1) == (
        SymmetryCopy(0, 0, False, False, 0, 0),
        SymmetryCopy(10, 0, False, False, 10, 0),
        SymmetryCopy(0, 8, False, False, 0, 8),
        SymmetryCopy(10, 8, False, False, 10, 8),
        SymmetryCopy(9, 0, True, False, 0, 0),
        SymmetryCopy(-1, 0, True, False, -10, 0),
        SymmetryCopy(-1, 8, True, False, -10, 8),
        SymmetryCopy(9, 8, True, False, 0, 8),
    )


def test_a_press_far_off_the_image_keeps_itself_first_and_wraps_onto_it():
    assert symmetry_copies(-30, 2, Size(10, 8), H_TILE) == (
        SymmetryCopy(-30, 2, False, False, 0, 0),
        SymmetryCopy(0, 2, False, False, 30, 0),
    )


@pytest.mark.parametrize("size", [Size(1, 1), Size(4, 3), Size(5, 5), Size(6, 2)])
def test_the_copy_bound_is_never_below_any_points_copy_count(size):
    """Brute force over every point out to one image beyond each edge, where a
    press on a tile copy lands. Exact with tiling off."""
    for reach in (0, 1, 2, 5):
        for symmetry in ALL_SYMMETRIES:
            worst = max(
                len(symmetry_copies(x, y, size, symmetry, reach))
                for x, y in _points_out_to_one_image_beyond(size)
            )
            bound = symmetry.copy_bound(size, reach)
            assert worst <= bound, (symmetry, reach)
            if not symmetry.tiling:
                assert worst == bound, (symmetry, reach)


@pytest.mark.parametrize("size", [Size(1, 1), Size(4, 3), Size(5, 5), Size(6, 2)])
def test_the_copy_bound_at_half_the_side_holds_for_dabs_of_either_parity(size):
    """A stroke asks both with `side // 2`, which for an even side covers
    the box with a column to spare, and its copies anchor by parity. No
    control: the bound is position-free, so the parity shift cannot move it;
    this guards a later edit that ties either to the anchor."""
    for side in range(1, 7):
        even = side % 2 == 0
        for symmetry in ALL_SYMMETRIES:
            worst = max(
                len(symmetry_copies(x, y, size, symmetry, side // 2, even=even))
                for x, y in _points_out_to_one_image_beyond(size)
            )
            assert worst <= symmetry.copy_bound(size, side // 2), (symmetry, side)


def test_the_copy_limit_catches_a_tiny_tiled_image_and_spares_a_texture():
    every = Symmetry(True, True, True, True)
    assert every.copy_bound(Size(4, 4), 32) > MAX_SYMMETRY_COPIES
    assert every.copy_bound(Size(64, 64), 32) <= MAX_SYMMETRY_COPIES


# ----------------------------------------------------------------------
# Tile painting at a custom interval, with a row shift
# ----------------------------------------------------------------------


def _tiles(h=False, v=False, *, across=None, down=None, shift=0, th=True, tv=True):
    """A tiling symmetry, both axes tiled unless told otherwise."""
    return Symmetry(h, v, th, tv, across, down, shift)


#: Small lattices for the brute-force walks: intervals that do and do not
#: divide the extent, shifts that do and do not glue top to bottom, with and
#: without mirrors, one axis tiled and both, and a negative shift.
PART2_CASES = {
    "across-3": (Size(10, 8), _tiles(across=3, tv=False)),
    "down-3": (Size(10, 8), _tiles(down=3, th=False)),
    "both-4x3": (Size(10, 8), _tiles(across=4, down=3)),
    "shift-glued": (Size(10, 8), _tiles(across=4, down=4, shift=2)),
    "shift-unglued": (Size(10, 8), _tiles(across=5, down=4, shift=3)),
    "mirror-h-shift": (Size(9, 7), _tiles(True, across=4, down=3, shift=1)),
    "mirror-both-shift": (Size(9, 7), _tiles(True, True, down=3, shift=2)),
    "mirror-v-across": (Size(9, 7), _tiles(v=True, across=4, tv=False)),
    "mirror-h-tiny": (Size(7, 5), _tiles(True, across=3, down=2, shift=1)),
    "mirror-both-even": (Size(12, 6), _tiles(True, True, across=4, down=3, shift=2)),
    "mirror-v-shift": (Size(12, 6), _tiles(v=True, across=6, down=2, shift=3)),
    "one-axis-ignores-shift": (Size(6, 9), _tiles(True, True, across=4, shift=3, tv=False)),
    "negative-shift": (Size(10, 8), _tiles(True, across=5, down=3, shift=-1)),
    # Moved lines, whose twins can leave the image and wrap: `w - x2` off the
    # 8 grid, so a lookup folding through the centre instead dithers apart.
    "moved-mirror-wrap": (
        Size(16, 8),
        replace(_tiles(True, True), axes=MirrorAxes(11, 5, Size(16, 8))),
    ),
    "moved-mirror-shift": (
        Size(12, 6),
        replace(_tiles(True, True, across=4, down=3, shift=2), axes=MirrorAxes(7, 4, Size(12, 6))),
    ),
    "moved-mirror-across": (
        Size(9, 7),
        replace(_tiles(True, across=4, tv=False), axes=MirrorAxes(3, None, Size(9, 7))),
    ),
}

#: Moved anchors, none a lattice vector: a mirrored shifted lattice, an
#: unmirrored shifted one with an anchor past the image's edge, a separable
#: mirrored one anchored on its mirrored rows, and a moved line with an anchor
#: on its untiled axis that must be ignored. On a mirrored axis twice the
#: anchor must not be a whole period (on a shifted x, a whole `step_x`), or a
#: lookup that forgot to move the mirror sums would agree with one that did.
#: `anchored-mirror-shift`'s x has step 1, so `anchored-mirror-x-step` covers
#: the shifted x sum: step `gcd(8, 4) = 4` against twice the anchor, 6.
ANCHORED_CASES = {
    "anchored-mirror-x-step": (
        Size(24, 16),
        replace(_tiles(True, across=8, down=4, shift=2), anchor=LatticeAnchor(3, 1, Size(24, 16))),
    ),
    "anchored-mirror-shift": (
        Size(12, 9),
        replace(
            _tiles(True, True, across=5, down=4, shift=2), anchor=LatticeAnchor(5, 3, Size(12, 9))
        ),
    ),
    "anchored-shift": (
        Size(10, 8),
        replace(_tiles(across=5, down=4, shift=3), anchor=LatticeAnchor(13, 0, Size(10, 8))),
    ),
    "anchored-mirror-separable": (
        Size(20, 13),
        replace(_tiles(True, True, across=6, down=5), anchor=LatticeAnchor(0, 7, Size(20, 13))),
    ),
    "anchored-moved-mirror": (
        Size(9, 7),
        replace(
            _tiles(True, across=4, tv=False),
            axes=MirrorAxes(3, None, Size(9, 7)),
            anchor=LatticeAnchor(1, 5, Size(9, 7)),
        ),
    ),
}
PART2_CASES.update(ANCHORED_CASES)

#: Lattices too large to walk every point of but cheap to look up on every
#: pixel: interval 12 on 48x24, off the 8 grid; a mirror with interval 12 on
#: width 20, which 12 does not divide; and shifts 8 and 4 on 64x32 with Px 16,
#: Py 8, the second mirrored so the lookup narrows to `gcd(16, 8)`.
NAMED_LATTICES = {
    "interval-12": (Size(48, 24), _tiles(across=12, tv=False)),
    "mirror-interval-12-on-20": (Size(20, 13), _tiles(True, across=12, tv=False)),
    "shift-8": (Size(64, 32), _tiles(across=16, down=8, shift=8)),
    "mirror-shift-4": (Size(64, 32), _tiles(True, across=16, down=8, shift=4)),
}

LATTICE_CASES = {**PART2_CASES, **NAMED_LATTICES}


def _translations(size, symmetry, reach, extra=3):
    """Every lattice translation `(tx, ty)` that could carry a point within
    one image of the canvas back within `reach` of it, from the definition:
    `a * (px, 0) + b * (shift, py)` over a generous block of `(a, b)`."""
    px, py = symmetry.periods(size)
    shift = symmetry.row_shift(size)
    rows = [0]
    if py:
        reach_rows = (3 * size.h + reach) // py + extra
        rows = range(-reach_rows, reach_rows + 1)
    out = []
    for b in rows:
        span = (3 * size.w + reach + abs(b * shift)) // px + extra if px else 0
        for a in range(-span, span + 1) if px else [0]:
            out.append((a * (px or 0) + b * shift, b * (py or 0)))
    return out


def _mirror_images(symmetry):
    """`(flip_x, flip_y)` for every mirror image, the identity first."""
    return [
        (flip_x, flip_y)
        for flip_y in ((False, True) if symmetry.vertical else (False,))
        for flip_x in ((False, True) if symmetry.horizontal else (False,))
    ]


def test_the_new_fields_default_so_existing_constructions_are_unchanged():
    every = Symmetry(True, True, True, True)
    assert every == Symmetry(True, True, True, True, None, None, 0)
    assert hash(every) == hash(Symmetry(True, True, True, True, None, None, 0))
    assert NO_SYMMETRY == Symmetry(interval_horizontal=None, shift=0)
    assert every == Symmetry(True, True, True, True, anchor=ORIGIN)
    assert every.lattice_anchor(Size(10, 8)) == (0, 0)
    assert every.periods(Size(10, 8)) == (10, 8)
    assert every.row_shift(Size(10, 8)) == 0


@pytest.mark.parametrize("field", ["interval_horizontal", "interval_vertical"])
@pytest.mark.parametrize("value", [0, -4])
def test_an_interval_below_one_is_refused_at_construction(field, value):
    """The one place it is checked: an interval of 0 would divide by zero in
    every lookup downstream, and a negative one reverse the lattice."""
    with pytest.raises(ValueError, match=field):
        Symmetry(tile_horizontal=True, tile_vertical=True, **{field: value})
    assert Symmetry(**{field: 1}).periods(Size(4, 4)) == (None, None)


def test_an_interval_sets_the_period_only_on_an_axis_that_tiles():
    size = Size(48, 24)
    assert _tiles(across=12, down=5).periods(size) == (12, 5)
    assert _tiles(across=12).periods(size) == (12, 24)
    assert _tiles(down=5).periods(size) == (48, 5)
    assert _tiles(across=12, down=5, tv=False).periods(size) == (12, None)
    assert Symmetry(interval_horizontal=12, interval_vertical=5).periods(size) == (None, None)
    assert _tiles(across=60).periods(size) == (60, 24), "wider than the image is a period too"


def test_the_shift_applies_modulo_the_horizontal_period_and_only_with_both_axes():
    size = Size(64, 32)
    assert _tiles(across=16, down=8, shift=8).row_shift(size) == 8
    assert _tiles(across=16, down=8, shift=21).row_shift(size) == 5
    assert _tiles(across=16, down=8, shift=-3).row_shift(size) == 13
    assert _tiles(across=16, down=8, shift=16).row_shift(size) == 0
    assert _tiles(across=16, shift=8, tv=False).row_shift(size) == 0
    assert _tiles(down=8, shift=8, th=False).row_shift(size) == 0
    assert Symmetry(shift=8).row_shift(size) == 0


def _holds(size, symmetry, vector):
    """Whether the lattice holds `vector`, by brute force over its points."""
    return vector in set(_translations(size, symmetry, 0))


# Control: `glued` returning the toggle state alone calls width 64 at interval
# 24 glued, and every unglued case here: red.
@pytest.mark.parametrize("case", sorted(LATTICE_CASES))
def test_an_edge_is_glued_exactly_when_the_lattice_holds_the_jump_across_it(case):
    size, symmetry = LATTICE_CASES[case]
    across = symmetry.tile_horizontal and _holds(size, symmetry, (size.w, 0))
    down = symmetry.tile_vertical and _holds(size, symmetry, (0, size.h))
    assert symmetry.glued(size) == (across, down)


def test_width_64_is_glued_at_interval_16_and_not_at_24():
    size = Size(64, 64)
    assert _tiles(across=16, tv=False).glued(size) == (True, False)
    assert _tiles(across=24, tv=False).glued(size) == (False, False)
    # Top to bottom with a shift: 32 / 8 = 4 rows, 4 * shift a multiple of 16.
    tall = Size(64, 32)
    assert _tiles(across=16, down=8, shift=8).glued(tall) == (True, True)
    assert _tiles(across=16, down=8, shift=4).glued(tall) == (True, True)
    assert _tiles(across=16, down=8, shift=2).glued(tall) == (True, False)
    assert _tiles(across=16, down=8, shift=6).glued(tall) == (True, False)


# Control: `symmetry_copies` dropping the row step (`step = 0`) puts every row
# of copies in one column: red.
def test_the_copies_of_a_shifted_lattice_stagger_row_by_row():
    """Px 16, Py 8, shift 8 on 64x32: the odd rows of copies sit half an
    interval along, each row in ascending x after the untranslated copy."""
    copies = symmetry_copies(3, 2, Size(64, 32), _tiles(across=16, down=8, shift=8))
    expected = [(3, 2)]
    expected += [(19, 2), (35, 2), (51, 2)]
    expected += [(11, 10), (27, 10), (43, 10), (59, 10)]
    expected += [(3, 18), (19, 18), (35, 18), (51, 18)]
    expected += [(11, 26), (27, 26), (43, 26), (59, 26)]
    assert [(c.x, c.y) for c in copies] == expected
    assert all(c.tx == c.x - 3 and c.ty == c.y - 2 for c in copies)
    assert not any(c.flip_h or c.flip_v for c in copies)


@pytest.mark.parametrize("case", sorted(PART2_CASES))
def test_with_an_interval_a_translation_is_kept_exactly_when_its_box_touches(case):
    """The wrap brute-force walk above, over lattices with intervals and shifts:
    every position once, the original first, and exactly the lattice images
    of each mirror image whose reach box touches the canvas."""
    size, symmetry = PART2_CASES[case]
    for reach in (0, 2):
        translations = np.array(_translations(size, symmetry, reach))
        for x, y in _points_out_to_one_image_beyond(size):
            copies = symmetry_copies(x, y, size, symmetry, reach)
            assert copies[0] == SymmetryCopy(x, y, False, False, 0, 0)
            positions = [(c.x, c.y) for c in copies]
            assert len(set(positions)) == len(positions)

            allowed = set()
            for mx, my, flip_h, flip_v in mirror_positions(x, y, size, symmetry):
                allowed.add(SymmetryCopy(mx, my, flip_h, flip_v, 0, 0))
                cx, cy = mx + translations[:, 0], my + translations[:, 1]
                keep = (
                    (cx >= -reach) & (cx < size.w + reach) & (cy >= -reach) & (cy < size.h + reach)
                )
                for tx, ty in translations[keep].tolist():
                    allowed.add(SymmetryCopy(mx + tx, my + ty, flip_h, flip_v, tx, ty))
            assert set(copies) <= allowed, (case, x, y, reach)
            assert set(positions) == {(c.x, c.y) for c in allowed}, (case, x, y, reach)


@pytest.mark.parametrize("case", sorted(PART2_CASES))
def test_the_copy_bound_holds_at_any_interval_and_shift(case):
    """The wrap formula, unchanged: a shift moves where each lattice row of
    copies starts, never how many of them a box can meet."""
    size, symmetry = PART2_CASES[case]
    for reach in (0, 1, 3):
        worst = max(
            len(symmetry_copies(x, y, size, symmetry, reach))
            for x, y in _points_out_to_one_image_beyond(size)
        )
        assert worst <= symmetry.copy_bound(size, reach), (case, reach)


# ----------------------------------------------------------------------
# Copies of a dab centred between pixels
# ----------------------------------------------------------------------

U = SUBPIXEL

#: Every flag combination at an even and an odd size, then every interval,
#: shift and moved-line lattice above.
FINE_CASES = {
    **{
        f"{size.w}x{size.h}-{sym.horizontal:d}{sym.vertical:d}"
        f"{sym.tile_horizontal:d}{sym.tile_vertical:d}": (size, sym)
        for size in (Size(10, 8), Size(9, 7))
        for sym in ALL_SYMMETRIES
    },
    **PART2_CASES,
}


def _as_fine(copy, half=0):
    return SymmetryCopy(copy.x * U - half, copy.y * U - half, *copy[2:])


@pytest.mark.parametrize("case", sorted(FINE_CASES))
def test_fine_copies_of_a_whole_pixel_centre_are_the_pixel_copies(case):
    """On an odd dab's whole-pixel centre, exactly `symmetry_copies` in units,
    order included. An even dab's centre is half a pixel up-left of its
    anchor: its mirror images are `symmetry_copies`' even ones exactly, and
    its translations, taken from the pixel the centre floors to with one more
    pixel of reach, include every one the anchor's give."""
    size, symmetry = FINE_CASES[case]
    for x, y in itertools.product(range(-3, size.w + 3), range(-3, size.h + 3)):
        for reach in (0, 2):
            fine = symmetry_copies_fine(x * U, y * U, size, symmetry, reach)
            pixel = symmetry_copies(x, y, size, symmetry, reach)
            assert fine == tuple(_as_fine(c) for c in pixel), (x, y, reach)

            half = U // 2
            fine = symmetry_copies_fine(x * U - half, y * U - half, size, symmetry, reach + 1)
            pixel = symmetry_copies(x, y, size, symmetry, reach, even=True)
            expected = [_as_fine(c, half) for c in pixel]
            if symmetry.tiling:
                # Positions, since the wider reach can bring a translated copy
                # first to a place a later mirror image would have taken.
                positions = {(c.x, c.y) for c in fine}
                assert {(c.x, c.y) for c in expected} <= positions, (x, y, reach)
                assert fine[0] == expected[0]
            else:
                assert list(fine) == expected, (x, y, reach)


# Control: deduplicating on `x // unit` drops the twin on the even line, and on
# the rounded pixel drops it on the odd one: red either way.
@pytest.mark.parametrize(
    "size,axes,centre,twin",
    [
        # Line through column 4's centre (x2 = 9): 4.25 and 3.75.
        (Size(9, 7), CENTRED, 4 * U + U // 4, 4 * U - U // 4),
        # Line between columns 4 and 5 (x2 = 10): 4.25 and 4.75.
        (Size(10, 8), CENTRED, 4 * U + U // 4, 4 * U + 3 * U // 4),
        # A moved line through column 2's centre (x2 = 5): 2.25 and 1.75.
        (Size(10, 8), MirrorAxes(5, None, Size(10, 8)), 2 * U + U // 4, 2 * U - U // 4),
    ],
    ids=["odd-line", "even-line", "moved-odd-line"],
)
def test_a_fine_twin_a_quarter_pixel_across_the_line_is_kept(size, axes, centre, twin):
    """Two dabs that land in, or round to, the same whole pixel are still two
    dabs; dropping the twin leaves the mirrored half a quarter pixel thin."""
    symmetry = Symmetry(horizontal=True, axes=axes)
    copies = symmetry_copies_fine(centre, 3 * U, size, symmetry)
    assert copies == (
        SymmetryCopy(centre, 3 * U, False, False, 0, 0),
        SymmetryCopy(twin, 3 * U, True, False, 0, 0),
    )


@pytest.mark.parametrize("case", sorted(PART2_CASES))
def test_fine_copies_keep_exactly_the_lattice_images_whose_box_touches(case):
    """The brute-force walk again, at centres between pixels: every position
    once, the original first, and exactly the lattice images of each mirror
    image whose pixel, the one its centre floors to, is within `reach` of
    the canvas."""
    size, symmetry = PART2_CASES[case]
    x2, y2 = symmetry.axes.lines(size)
    reach = 2
    translations = _translations(size, symmetry, reach)
    flips = mirror_flips(symmetry)
    for x, y in itertools.product(range(-4, size.w + 4, 3), range(-4, size.h + 4, 2)):
        for fx, fy in ((U // 4, 3 * U // 8), (U - 1, 1), (U // 2, U // 2)):
            cx, cy = x * U + fx, y * U + fy
            copies = symmetry_copies_fine(cx, cy, size, symmetry, reach)
            assert copies[0] == SymmetryCopy(cx, cy, False, False, 0, 0)
            positions = [(c.x, c.y) for c in copies]
            assert len(set(positions)) == len(positions)

            allowed = set()
            for flip_h, flip_v in flips:
                mx = U * (x2 - 1) - cx if flip_h else cx
                my = U * (y2 - 1) - cy if flip_v else cy
                allowed.add(SymmetryCopy(mx, my, flip_h, flip_v, 0, 0))
                for tx, ty in translations:
                    ax, ay = mx // U + tx, my // U + ty
                    if -reach <= ax < size.w + reach and -reach <= ay < size.h + reach:
                        allowed.add(
                            SymmetryCopy(mx + tx * U, my + ty * U, flip_h, flip_v, tx, ty)
                        )
            assert set(copies) <= allowed, (case, cx, cy)
            assert set(positions) == {(c.x, c.y) for c in allowed}, (case, cx, cy)


# ----------------------------------------------------------------------
# Finite runs: a count of copies across and down
# ----------------------------------------------------------------------


def _runs(symmetry, across=None, down=None):
    """`symmetry` with a run of `across` copies left to right and `down` top
    to bottom, None unlimited."""
    return replace(symmetry, count_horizontal=across, count_vertical=down)


#: Small lattices with runs for the brute-force walks: one axis finite and
#: both, each mirror, a shift with both finite and one ignored with one
#: finite, a count of 1 beside a run, a run longer than the image, a moved
#: line and an anchor. `odd-axis` has the centre column of an odd `x2`, and
#: `even-axis` an even dab straddling an even `x2`: there a mirror image
#: lands on the original and its run must still go the other way.
FINITE_CASES = {
    "across-3": (Size(10, 8), _runs(_tiles(across=3, tv=False), 3)),
    "down-2-mirror-v": (Size(9, 7), _runs(_tiles(v=True, down=2, th=False), down=2)),
    "both-finite-shift": (
        Size(9, 7), _runs(_tiles(True, True, across=2, down=3, shift=1), 3, 2)
    ),
    "mixed-x-finite": (Size(10, 8), _runs(_tiles(True, across=3, down=4, shift=2), 3)),
    "mixed-y-finite": (
        Size(12, 6), _runs(_tiles(True, True, across=4, down=2, shift=3), down=3)
    ),
    "odd-axis": (Size(9, 5), _runs(_tiles(True, across=2, tv=False), 3)),
    "even-axis": (Size(10, 6), _runs(_tiles(True, True, across=3, down=2), 4, 2)),
    "count-1-beside-a-run": (Size(8, 6), _runs(_tiles(True, True, across=3, down=2), 1, 3)),
    "longer-than-the-image": (Size(7, 5), _runs(_tiles(True, across=2, tv=False), 9)),
    "moved-mirror": (
        Size(9, 7),
        _runs(replace(_tiles(True, across=4, tv=False), axes=MirrorAxes(3, None, Size(9, 7))), 2),
    ),
    "anchored-shift": (
        Size(12, 9),
        _runs(
            replace(
                _tiles(True, True, across=5, down=4, shift=2),
                anchor=LatticeAnchor(5, 3, Size(12, 9)),
            ),
            3,
            2,
        ),
    ),
}


def _run_steps(count, flipped, span):
    """The lattice indices a run takes on one axis: `0..N-1`, `-(N-1)..0` on
    a flipped axis, or `-span..span` unlimited."""
    if count is None:
        return range(-span, span + 1)
    return range(1 - count, 1) if flipped else range(count)


def _definition_lattice(size, symmetry):
    """`(px, py, nx, ny, shift)` from the definition rather than from
    `periods`, `counts` or `row_shift`: a count of 1 is the axis untiled, and
    the shift applies only with both axes finite or both unlimited."""
    nx, ny = symmetry.count_horizontal, symmetry.count_vertical
    px = (symmetry.interval_horizontal or size.w) if symmetry.tile_horizontal else None
    py = (symmetry.interval_vertical or size.h) if symmetry.tile_vertical else None
    px, nx = (None, None) if nx == 1 or px is None else (px, nx)
    py, ny = (None, None) if ny == 1 or py is None else (py, ny)
    shift = symmetry.shift % px if px and py and (nx is None) == (ny is None) else 0
    return px, py, nx, ny, shift


def _image_lattice(size, symmetry, flip_h, flip_v):
    """`_definition_lattice` for one mirror image: on a counted lattice its
    run is the exact mirror of the primary's, so over its own run indices
    `(a, b)` it is `a * px + b * shift` across with one flip alone negating
    the shift."""
    px, py, nx, ny, shift = _definition_lattice(size, symmetry)
    if (nx, ny) != (None, None) and flip_h != flip_v:
        shift = -shift
    return px, py, nx, ny, shift


def _run_translations(ax, ay, flip_h, flip_v, size, symmetry, reach):
    """Every translation of one mirror image, at pixel `(ax, ay)`, that a
    copy may take, from the definition (`_image_lattice`): `a * (px, 0)
    + b * (shift, py)` for each index pair in that image's own run, kept
    untranslated or when its reach box touches the canvas."""
    px, py, nx, ny, shift = _image_lattice(size, symmetry, flip_h, flip_v)
    out = {(0, 0)}
    rows = _run_steps(ny, flip_v, (3 * size.h + reach) // py + 3) if py else [0]
    for b in rows:
        span = (3 * size.w + reach + abs(b * shift)) // px + 3 if px else 0
        for a in _run_steps(nx, flip_h, span) if px else [0]:
            tx, ty = a * (px or 0) + b * shift, b * (py or 0)
            if -reach <= ax + tx < size.w + reach and -reach <= ay + ty < size.h + reach:
                out.add((tx, ty))
    return out


def _image_run_translations(flip_h, flip_v, size, symmetry, extra=4):
    """Every translation in one mirror image's run, from the definition and
    unfiltered: each index pair the run takes (`_run_steps`, the whole
    lattice out past three images on an unlimited axis), as `a * (px, 0) +
    b * (shift, py)`, the shift that image's own (`_image_lattice`)."""
    px, py, nx, ny, shift = _image_lattice(size, symmetry, flip_h, flip_v)
    rows = _run_steps(ny, flip_v, 3 * size.h // py + extra) if py else [0]
    out = []
    for b in rows:
        span = (3 * size.w + abs(b * shift)) // px + extra if px else 0
        for a in _run_steps(nx, flip_h, span) if px else [0]:
            out.append((a * (px or 0) + b * shift, b * (py or 0)))
    return out


def _unlimited_copies(x, y, size, symmetry, reach, even=False):
    """`symmetry_copies` as it was before runs: the mirror images
    deduplicated by `mirror_positions` first, then each one's whole lattice."""
    px, py = symmetry.periods(size)
    shift = symmetry.row_shift(size)
    seen, out = set(), []
    for mx, my, flip_h, flip_v in mirror_positions(x, y, size, symmetry, even):
        translations = [(0, 0)]
        if px is not None or py is not None:
            for ty in lattice_offsets(my, size.h, py, reach):
                step = ty // py * shift if shift else 0
                for tx in lattice_offsets(mx + step, size.w, px, reach):
                    if tx + step or ty:
                        translations.append((tx + step, ty))
        for tx, ty in translations:
            if (mx + tx, my + ty) not in seen:
                seen.add((mx + tx, my + ty))
                out.append(SymmetryCopy(mx + tx, my + ty, flip_h, flip_v, tx, ty))
    return tuple(out)


def _unlimited_fine_copies(cx, cy, size, symmetry, reach):
    """`symmetry_copies_fine` as it was before runs."""
    x2, y2 = symmetry.axes.lines(size)
    px, py = symmetry.periods(size)
    shift = symmetry.row_shift(size)
    seen, out = set(), []
    for flip_h, flip_v in mirror_flips(symmetry):
        mx = U * (x2 - 1) - cx if flip_h else cx
        my = U * (y2 - 1) - cy if flip_v else cy
        translations = [(0, 0)]
        if px is not None or py is not None:
            for ty in lattice_offsets(my // U, size.h, py, reach):
                step = ty // py * shift if shift else 0
                for tx in lattice_offsets(mx // U + step, size.w, px, reach):
                    if tx + step or ty:
                        translations.append((tx + step, ty))
        for tx, ty in translations:
            key = (mx + tx * U, my + ty * U)
            if key not in seen:
                seen.add(key)
                out.append(SymmetryCopy(*key, flip_h, flip_v, tx, ty))
    return tuple(out)


#: Centres between pixels, for the fine walks: off-centre, on a whole pixel
#: and at the middle of one.
FINE_OFFSETS = ((U // 4, 3 * U // 8), (0, 0), (U // 2, U // 2))


def test_the_counts_default_to_unlimited_so_existing_constructions_are_unchanged():
    every = Symmetry(True, True, True, True, None, None, 0, CENTRED, ORIGIN)
    assert every == _runs(Symmetry(True, True, True, True))
    assert hash(every) == hash(Symmetry(True, True, True, True))
    assert every.counts(Size(10, 8)) == (None, None)


@pytest.mark.parametrize("field", ["count_horizontal", "count_vertical"])
@pytest.mark.parametrize("value", [0, -2])
def test_a_count_below_one_is_refused_at_construction(field, value):
    with pytest.raises(ValueError, match=field):
        Symmetry(tile_horizontal=True, tile_vertical=True, **{field: value})


def test_a_count_reads_only_on_an_axis_that_tiles():
    size = Size(48, 24)
    assert _runs(_tiles(across=12), 3, 2).counts(size) == (3, 2)
    assert _runs(_tiles(across=12, tv=False), 3, 2).counts(size) == (3, None)
    assert _runs(Symmetry(True, True), 3, 2).counts(size) == (None, None)
    assert _runs(_tiles(across=12), 1, 2).counts(size) == (None, 2)


@pytest.mark.parametrize("case", sorted(FINE_CASES))
def test_with_no_count_the_copies_are_what_they_were_before_runs(case):
    """Every flag combination and every interval, shift, moved-line and
    anchor lattice: `symmetry_copies` translating every mirror image before
    deduplicating gives byte-identical tuples to deduplicating them first,
    since a coinciding image's translates all land on the original's."""
    size, symmetry = FINE_CASES[case]
    assert symmetry.counts(size) == (None, None)
    for x, y in _points_out_to_one_image_beyond(size):
        for reach, even in ((0, False), (2, False), (1, True)):
            got = symmetry_copies(x, y, size, symmetry, reach, even=even)
            assert got == _unlimited_copies(x, y, size, symmetry, reach, even), (x, y, reach)
    for x, y in itertools.product(range(-4, size.w + 4, 3), range(-4, size.h + 4, 2)):
        for fx, fy in FINE_OFFSETS:
            cx, cy = x * U + fx, y * U + fy
            got = symmetry_copies_fine(cx, cy, size, symmetry, 2)
            assert got == _unlimited_fine_copies(cx, cy, size, symmetry, 2), (cx, cy)


# Control: `periods` ignoring a count of 1 tiles that axis unlimited, red.
@pytest.mark.parametrize("case", sorted(FINE_CASES))
def test_a_count_of_1_is_that_axis_untiled(case):
    """For every tool: the copies, the gluing, the pattern lookup, the
    anchor it reads and the copy bound all match the axis switched off,
    beside a run or an unlimited axis on the other."""
    size, symmetry = FINE_CASES[case]
    for across, down in ((1, None), (None, 1), (1, 1), (1, 3), (2, 1)):
        counted = _runs(symmetry, across, down)
        untiled = replace(
            counted,
            tile_horizontal=symmetry.tile_horizontal and across != 1,
            tile_vertical=symmetry.tile_vertical and down != 1,
            count_horizontal=None if across == 1 else across,
            count_vertical=None if down == 1 else down,
        )
        assert counted.periods(size) == untiled.periods(size)
        assert counted.counts(size) == untiled.counts(size)
        assert counted.row_shift(size) == untiled.row_shift(size)
        assert counted.glued(size) == untiled.glued(size)
        assert counted.lattice_anchor(size) == untiled.lattice_anchor(size)
        assert PatternLattice.of(counted, size) == PatternLattice.of(untiled, size)
        # `symmetry_pattern` may give None for the untiled one: the plain lookup.
        plain = np.mgrid[0 : size.h, 0 : size.w][::-1]
        reads = [
            plain if pattern is None else np.array(_lookup(pattern, size))
            for pattern in (symmetry_pattern(size, counted), symmetry_pattern(size, untiled))
        ]
        assert np.array_equal(*reads)
        for reach in (0, 2):
            assert counted.copy_bound(size, reach) == untiled.copy_bound(size, reach)
        for x, y in itertools.product(range(-3, size.w + 3, 2), range(-3, size.h + 3, 2)):
            assert symmetry_copies(x, y, size, counted, 1) == symmetry_copies(
                x, y, size, untiled, 1
            )
            cx, cy = x * U + U // 4, y * U + 3 * U // 8
            assert symmetry_copies_fine(cx, cy, size, counted, 2) == symmetry_copies_fine(
                cx, cy, size, untiled, 2
            )


# Control: `_run_offsets` ignoring the count gives the whole lattice, red.
def test_runs_of_3_across_and_2_down_give_exactly_six_copies():
    """Interval 10 across and 12 down on 64x48: the dab and the next two
    steps right of it, on its own row and the one below, row by row."""
    symmetry = _runs(_tiles(across=10, down=12), 3, 2)
    expected = [(5, 4), (15, 4), (25, 4), (5, 16), (15, 16), (25, 16)]
    copies = symmetry_copies(5, 4, Size(64, 48), symmetry)
    assert [(c.x, c.y) for c in copies] == expected
    assert all(c[2:] == (False, False, c.x - 5, c.y - 4) for c in copies)
    cx, cy = 5 * U + U // 4, 4 * U + U // 8
    fine = symmetry_copies_fine(cx, cy, Size(64, 48), symmetry, 0)
    assert [(c.x, c.y) for c in fine] == [(x * U + U // 4, y * U + U // 8) for x, y in expected]


# Control: `_run_offsets` dropping `flipped` sends the mirror image's run
# right, off the image, red.
@pytest.mark.parametrize("vertical", [False, True])
def test_a_mirror_images_run_goes_the_mirrored_way(vertical):
    """Mirror plus a run of 3 at interval 10 on 64 wide: the dab runs right
    from 5, its mirror image left from 58, a symmetric picture. The same
    turned on its side for Mirror Vertically."""

    def turn(pairs):
        return [(b, a) for a, b in pairs] if vertical else pairs

    flat = _tiles(not vertical, vertical, across=10, down=10, th=not vertical, tv=vertical)
    symmetry = _runs(flat, None, 3) if vertical else _runs(flat, 3)
    size = Size(20, 64) if vertical else Size(64, 20)
    copies = symmetry_copies(*turn([(5, 4)])[0], size, symmetry)
    assert [(c.x, c.y) for c in copies] == turn(
        [(5, 4), (15, 4), (25, 4), (58, 4), (38, 4), (48, 4)]
    )
    assert [c.flip_h or c.flip_v for c in copies] == [False] * 3 + [True] * 3
    fine = symmetry_copies_fine(*turn([(5 * U + U // 4, 4 * U)])[0], size, symmetry, 0)
    mirrored = 58 * U - U // 4
    assert [(c.x, c.y) for c in fine] == turn(
        [(5 * U + U // 4 + k * 10 * U, 4 * U) for k in range(3)]
        + [(mirrored + k * 10 * U, 4 * U) for k in (0, -2, -1)]
    )


def test_a_run_drops_a_copy_whose_box_misses_the_canvas():
    """From 45 on 64 wide at interval 10, the run's third copy at 65 lands
    only when the reach brings its box back to column 63; nothing ever comes
    in from the left, where the run does not go."""
    size, symmetry = Size(64, 8), _runs(_tiles(across=10, tv=False), 3)
    for reach, xs in ((0, [45, 55]), (1, [45, 55]), (2, [45, 55, 65])):
        assert [c.x for c in symmetry_copies(45, 3, size, symmetry, reach)] == xs


# Control: `symmetry_copies` deduplicating the mirror images first (looping
# over `mirror_positions`) drops the leftward run, red.
def test_a_dab_on_the_mirror_axis_gets_its_mirrored_run_too():
    """Column 4 of a 9-wide image is its own mirror image, and so is an even
    dab anchored at 5 on a 10-wide one, straddling the line. The mirror
    image lands on the dab, but its run goes left, so a run of 3 at interval
    2 paints both ways. The same for a centre between pixels on the line."""
    symmetry = _runs(_tiles(True, across=2, tv=False), 3)
    odd = symmetry_copies(4, 2, Size(9, 5), symmetry)
    assert [(c.x, c.flip_h) for c in odd] == [
        (4, False), (6, False), (8, False), (0, True), (2, True)
    ]
    even = symmetry_copies(5, 2, Size(10, 5), symmetry, 1, even=True)
    assert [c.x for c in even] == [5, 7, 9, 1, 3]
    fine = symmetry_copies_fine(4 * U, 2 * U, Size(9, 5), symmetry, 0)
    assert [c.x for c in fine] == [4 * U, 6 * U, 8 * U, 0, 2 * U]


@pytest.mark.parametrize("case", sorted(FINITE_CASES))
def test_a_run_keeps_exactly_each_mirror_images_own_run_whose_box_touches(case):
    """Brute force over every point out to one image beyond each edge, odd
    and even dabs: every position once, the original first, and exactly the
    copies the definition gives, each mirror image taking its own run."""
    size, symmetry = FINITE_CASES[case]
    x2, y2 = symmetry.axes.lines(size)
    for reach, even in ((0, False), (2, False), (1, True)):
        back = 0 if even else 1
        for x, y in _points_out_to_one_image_beyond(size):
            copies = symmetry_copies(x, y, size, symmetry, reach, even=even)
            assert copies[0] == SymmetryCopy(x, y, False, False, 0, 0)
            positions = [(c.x, c.y) for c in copies]
            assert len(set(positions)) == len(positions)
            allowed = set()
            for flip_h, flip_v in mirror_flips(symmetry):
                mx = x2 - back - x if flip_h else x
                my = y2 - back - y if flip_v else y
                for tx, ty in _run_translations(mx, my, flip_h, flip_v, size, symmetry, reach):
                    allowed.add(SymmetryCopy(mx + tx, my + ty, flip_h, flip_v, tx, ty))
            assert set(copies) <= allowed, (case, x, y, reach, even)
            assert set(positions) == {(c.x, c.y) for c in allowed}, (case, x, y, reach, even)


@pytest.mark.parametrize("case", sorted(FINITE_CASES))
def test_fine_copies_keep_exactly_each_mirror_images_own_run(case):
    """The walk above at centres between pixels, the translations taken from
    the pixel each mirror image's centre floors to."""
    size, symmetry = FINITE_CASES[case]
    x2, y2 = symmetry.axes.lines(size)
    reach = 2
    for x, y in itertools.product(range(-4, size.w + 4, 3), range(-4, size.h + 4, 2)):
        for fx, fy in FINE_OFFSETS:
            cx, cy = x * U + fx, y * U + fy
            copies = symmetry_copies_fine(cx, cy, size, symmetry, reach)
            assert copies[0] == SymmetryCopy(cx, cy, False, False, 0, 0)
            positions = [(c.x, c.y) for c in copies]
            assert len(set(positions)) == len(positions)
            allowed = set()
            for flip_h, flip_v in mirror_flips(symmetry):
                mx = U * (x2 - 1) - cx if flip_h else cx
                my = U * (y2 - 1) - cy if flip_v else cy
                for tx, ty in _run_translations(
                    mx // U, my // U, flip_h, flip_v, size, symmetry, reach
                ):
                    allowed.add(SymmetryCopy(mx + tx * U, my + ty * U, flip_h, flip_v, tx, ty))
            assert set(copies) <= allowed, (case, cx, cy)
            assert set(positions) == {(c.x, c.y) for c in allowed}, (case, cx, cy)


# Control: `row_shift` ignoring the counts staggers the unlimited axis's
# rows into a diagonal band, red.
def test_with_one_axis_finite_the_shift_is_ignored_and_only_that_axis_unglued():
    """Interval 16 by 12 on 64x48 with shift 4 glues both edges (4 rows of
    4 is a whole period). A run on one axis drops the shift, so the copies
    stand in straight columns, and unglues that axis alone; runs on both
    keep the shift, a finite brick wall, and glue neither."""
    size = Size(64, 48)
    lattice = _tiles(across=16, down=12, shift=4)
    assert lattice.row_shift(size) == 4 and lattice.glued(size) == (True, True)
    across, down, both = _runs(lattice, 3), _runs(lattice, None, 2), _runs(lattice, 3, 2)
    assert across.row_shift(size) == down.row_shift(size) == 0
    assert both.row_shift(size) == 4
    assert across.glued(size) == (False, True)
    assert down.glued(size) == (True, False)
    assert both.glued(size) == (False, False)

    copies = symmetry_copies(5, 3, size, across)
    assert {(c.x, c.y) for c in copies} == {
        (x, y) for x in (5, 21, 37) for y in (3, 15, 27, 39)
    }
    copies = symmetry_copies(5, 3, size, down)
    assert {(c.x, c.y) for c in copies} == {(x, y) for x in (5, 21, 37, 53) for y in (3, 15)}
    copies = symmetry_copies(5, 3, size, both)
    assert {(c.x, c.y) for c in copies} == {(5, 3), (21, 3), (37, 3), (9, 15), (25, 15), (41, 15)}


# Control: `glued` ignoring the counts calls the run glued here, red.
def test_a_finite_axis_never_glues_even_at_an_interval_dividing_the_width():
    size = Size(64, 64)
    assert _tiles(across=16, tv=False).glued(size) == (True, False)
    for count in (2, 4, 5, 100):
        assert _runs(_tiles(across=16, tv=False), count).glued(size) == (False, False)


@pytest.mark.parametrize("case", sorted(FINITE_CASES))
def test_the_copy_bound_holds_with_runs(case):
    """Brute force over every point out to one image beyond each edge, at
    half the side for dabs of either parity."""
    size, symmetry = FINITE_CASES[case]
    for side in (1, 2, 3, 6):
        reach, even = side // 2, side % 2 == 0
        worst = max(
            len(symmetry_copies(x, y, size, symmetry, reach, even=even))
            for x, y in _points_out_to_one_image_beyond(size)
        )
        assert worst <= symmetry.copy_bound(size, reach), (case, side)


# Control: `copy_bound` ignoring the counts keeps today's 1296, red.
def test_a_short_run_lifts_the_copy_limit_on_a_tiny_image():
    every = Symmetry(True, True, True, True)
    assert every.copy_bound(Size(4, 4), 32) > MAX_SYMMETRY_COPIES
    assert _runs(every, 2, 2).copy_bound(Size(4, 4), 32) <= MAX_SYMMETRY_COPIES


#: Lattices with runs for the tiled union, beside `FINITE_CASES`: runs of 3, 5
#: and 7 (none a power of two) under a mirror, across and down; both axes
#: finite with a shift under both mirrors, where the images flipped once take
#: the shift negated; one axis finite beside an unlimited one under the
#: other axis's mirror; a source wholly off the left that its run carries on;
#: and a shift drifting the rows further than the image is wide.
COUNTED_UNION_CASES = {
    **FINITE_CASES,
    "runs-3-mirror": (Size(30, 5), _runs(_tiles(True, across=3, tv=False), 3)),
    "runs-5-mirror": (Size(30, 5), _runs(_tiles(True, across=3, tv=False), 5)),
    "runs-7-mirror": (Size(30, 5), _runs(_tiles(True, across=3, tv=False), 7)),
    "runs-7-down": (Size(5, 30), _runs(_tiles(v=True, down=3, th=False), down=7)),
    "runs-5x3-shift-mirror-both": (
        Size(20, 14), _runs(_tiles(True, True, across=3, down=2, shift=1), 5, 3)
    ),
    "runs-3x7-mirror-h": (Size(16, 20), _runs(_tiles(True, across=4, down=2), 3, 7)),
    "mixed-5-across-mirror-v": (Size(18, 9), _runs(_tiles(v=True, across=3, down=4), 5)),
    "mixed-5-down-mirror-h": (Size(9, 18), _runs(_tiles(True, across=4, down=3), None, 5)),
    # Columns -3 and -2: the run's first copy is wholly off the image, the
    # next two land at 1 and 5.
    "off-left-across-3": (Size(16, 5), _runs(_tiles(across=4, tv=False), 3)),
    # Four rows down at shift 3 drift 12 along, past the 9-wide image.
    "drift-9x6": (Size(9, 6), _runs(_tiles(True, across=4, down=1, shift=3), 4, 5)),
}


def _counted_union_sources(size):
    """`_union_sources`, and a 2x2 source at x = -3, wholly off the left."""
    return _union_sources(size) + [Rect(-3, 1, 2, 2)]


# Controls, each red: every image given the primary's run (flipped cases), passes
# clipped to the document (`off-left-across-3`), doubling stopped at a power of two.
@pytest.mark.parametrize("case", sorted(COUNTED_UNION_CASES))
def test_a_counted_union_lands_each_mirror_images_own_run_on_every_path(case):
    """Each mirror copy moved by its own run, against the per-pixel oracle
    (the run from the definition), with every image placed (`max_placed`
    huge), none placed (0), some of each (3) and the default. Three dtypes.
    The window lies on the image and holds every rect; with every image
    placed the rects over an all-set source cover exactly what the union
    sets, the primary's on-image part first; with none, the one window."""
    size, symmetry = COUNTED_UNION_CASES[case]
    assert symmetry.counts(size) != (None, None)
    rng = np.random.default_rng(167)
    document = Rect.from_size(size)
    failures = []
    for source in _counted_union_sources(size):
        arrays = (
            rng.random((source.h, source.w)) < 0.5,
            rng.integers(1, 256, (source.h, source.w), dtype=np.uint8),
            rng.random((source.h, source.w), dtype=np.float32),
            np.ones((source.h, source.w), bool),
        )
        slows = [_slow_symmetry_union(source, array, size, symmetry) for array in arrays]
        paths = (("placed", 10**9), ("unplaced", 0), ("some", 3), ("default", None))
        for name, max_placed in paths:
            keyword = {} if max_placed is None else {"max_placed": max_placed}
            got = symmetry_union(source, arrays, size, symmetry, **keyword)
            where = (source, name)
            if got is None:
                if any(slow.any() for slow in slows):
                    failures.append((*where, "unexpected None"))
                continue
            if got.window.intersect(document) != got.window:
                failures.append((*where, "a window off the image", got.window))
                continue
            for array, combined, slow in zip(arrays, got.arrays, slows):
                placed = np.zeros((size.h, size.w), dtype=array.dtype)
                placed[got.window.slices()] = combined
                if combined.dtype != array.dtype or not np.array_equal(placed, slow):
                    failures.append((*where, array.dtype))
            if not all(rect.intersect(got.window) == rect for rect in got.rects):
                failures.append((*where, "a rect outside the window"))
            if name == "unplaced" and got.rects != (got.window,):
                failures.append((*where, got.rects))
            if name != "placed":
                continue
            covered = np.zeros((size.h, size.w), bool)
            for rect in got.rects:
                covered[rect.slices()] = True
            if not np.array_equal(covered, slows[-1]):
                failures.append((*where, "rects do not cover the copies"))
            primary = source.intersect(document)
            if not primary.is_empty and got.rects[0] != primary:
                failures.append((*where, "primary not first", got.rects[0]))
    assert not failures, failures[:10]


def test_a_union_with_a_count_of_1_is_that_axis_untiled():
    """Copies across 1 with down unlimited is down alone: today's fold path,
    the same window, arrays and rects."""
    size, source = Size(10, 8), Rect(7, 6, 5, 4)
    ones = [np.ones((4, 5), bool)]
    counted = _runs(_tiles(True, across=3, down=3), 1)
    untiled = _tiles(True, down=3, th=False)
    for max_placed in (10**9, 0):
        got = symmetry_union(source, ones, size, counted, max_placed=max_placed)
        want = symmetry_union(source, ones, size, untiled, max_placed=max_placed)
        assert got.window == want.window and got.rects == want.rects
        assert np.array_equal(got.arrays[0], want.arrays[0])


@pytest.mark.parametrize("case", sorted(COUNTED_UNION_CASES))
def test_a_runs_box_translations_are_the_definitions_meeting_the_image(case):
    """For each flip pair: `_box_translations` is exactly the run's
    translations from the definition whose box meets the image, row by row;
    `_box_translation_reach` counts them, and gives their clipped bounding
    box placed, and past the limit the document on an unlimited axis, the
    box on an untiled one and that bounding box on a finite one."""
    size, symmetry = COUNTED_UNION_CASES[case]
    document = Rect.from_size(size)
    px, py, nx, ny, _shift = _definition_lattice(size, symmetry)
    failures = []
    for box in _counted_union_sources(size) + [Rect(-25, -19, 3, 2), Rect(0, 0, 1, 1)]:
        if px is None:
            box = box.intersect(Rect(0, box.y, size.w, box.h))
        if py is None:
            box = box.intersect(Rect(box.x, 0, box.w, size.h))
        if box.is_empty:
            continue
        for flip_h, flip_v in itertools.product((False, True), repeat=2):
            where = (box, flip_h, flip_v)
            want = sorted(
                (
                    t
                    for t in _image_run_translations(flip_h, flip_v, size, symmetry, extra=12)
                    if not box.translated(*t).intersect(document).is_empty
                ),
                key=lambda t: (t[1], t[0]),
            )
            if box_translations(box, size, symmetry, flip_h, flip_v) != want:
                failures.append((*where, "translations"))
            count, window = box_translation_reach(box, size, symmetry, 10**9, flip_h, flip_v)
            if count != len(want):
                failures.append((*where, "count", count, len(want)))
            if not want:
                continue
            # The per-pixel bounding box of every translate on the image.
            covered = np.zeros((size.h, size.w), bool)
            for t in want:
                covered[box.translated(*t).intersect(document).slices()] = True
            ys, xs = np.nonzero(covered)
            placed = Rect.from_bounds(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
            if window != placed:
                failures.append((*where, "placed window", window, placed))
            # Unplaced, an unlimited axis's fold reads back the whole document.
            unplaced = Rect.from_bounds(
                0 if px and nx is None else placed.x,
                0 if py and ny is None else placed.y,
                size.w if px and nx is None else placed.right,
                size.h if py and ny is None else placed.bottom,
            )
            got = box_translation_reach(box, size, symmetry, 0, flip_h, flip_v)
            if got != (len(want), unplaced):
                failures.append((*where, "unplaced window", got, unplaced))
    assert not failures, failures[:10]


# Control: the counted gate judging each image's window alone (no passes):
# the doubled run keeps the lattice at its windows' area, red.
def test_a_counted_preview_limits_the_passes_over_each_images_window(monkeypatch):
    """A 4x2 rect at the left of 64x8 with Mirror Horizontally, interval 1
    across, the limit set to the two images' windows together (each the
    rect and its run's steps, `4 + N - 1` by 2): Copies across 3 is placed,
    costs each window once and keeps the lattice, dropping it one pixel
    lower; Copies across 40 is doubled, costs its passes too and drops it.
    A limit far above either keeps both."""
    size, rect = Size(64, 8), Rect(0, 0, 4, 2)
    for across, kept in ((3, True), (40, False)):
        symmetry = _runs(_tiles(True, across=1, tv=False), across)
        untiled = replace(symmetry, tile_horizontal=False, tile_vertical=False)
        windows = 2 * (rect.w + across - 1) * rect.h
        monkeypatch.setattr(geometry, "MAX_PREVIEW_WINDOW", windows)
        assert preview_symmetry(rect, size, symmetry) == (symmetry if kept else untiled)
        assert preview_symmetry(rect, size, untiled) == untiled
        monkeypatch.setattr(geometry, "MAX_PREVIEW_WINDOW", windows - 1)
        assert preview_symmetry(rect, size, symmetry) == untiled, across
        monkeypatch.setattr(geometry, "MAX_PREVIEW_WINDOW", 100 * windows)
        assert preview_symmetry(rect, size, symmetry) == symmetry, across


# Control: `row_step` keeping the lattice's shift for an image flipped on one
# axis carries its rows the other way from its steps across, past this: red.
@pytest.mark.parametrize("case", sorted(COUNTED_UNION_CASES))
def test_a_doubled_runs_working_window_stays_within_the_document_and_its_source(case):
    """Every source and flip pair, doubling forced (`max_placed` 0): the
    working window lies within the bounding box of the source and the
    document together, so no setting can make it grow with the run."""
    size, symmetry = COUNTED_UNION_CASES[case]
    document = Rect.from_size(size)
    failures = []
    for box in _counted_union_sources(size) + [Rect(-25, -19, 3, 2)]:
        for flip_h, flip_v in itertools.product((False, True), repeat=2):
            plan = run_plan(box, size, symmetry, flip_h, flip_v, 0)
            if plan.work is None:
                continue
            bound = box.union(document)
            if plan.work.intersect(bound) != plan.work:
                failures.append((box, flip_h, flip_v, plan.work, bound))
    assert not failures, failures[:10]


# ----------------------------------------------------------------------
# PatternLattice: the dither and hash lookup the copies share
# ----------------------------------------------------------------------


def slow_pattern_point(symmetry, size, x, y):
    """Where a pattern should be looked up for pixel `(x, y)`, from the
    definition and by brute force rather than with a gcd: the row-first
    smallest point, both coordinates non-negative, of the orbit of `(x, y)`
    under the maps the copies are made by.

    Those maps are each mirror image moved by a lattice translation. The
    orbit is under the group they generate, so it also takes in a copy
    composed with a mirrored one, which moves `(shift, py)` by its own
    reflection: with a mirror, a row step `j` times over can trade `2 * j *
    shift` for nothing, which the inner minimum walks.

    A moved anchor is applied after mirroring in document coordinates, not
    by moving the mirror sums: the orbit is the document's, and only the
    point chosen from it is measured from the anchor. An untiled axis has no
    lattice for an anchor to sit on.
    """
    px, py = symmetry.periods(size)
    shift = symmetry.row_shift(size)
    mirrored = symmetry.horizontal or symmetry.vertical
    x2, y2 = symmetry.axes.lines(size)
    ax, ay = (symmetry.anchor.x, symmetry.anchor.y) if symmetry.anchor.size == size else (0, 0)
    ax, ay = (ax if px else 0), (ay if py else 0)
    best = None
    for flip_x, flip_y in _mirror_images(symmetry):
        mx = (x2 - 1 - x if flip_x else x) - ax
        my = (y2 - 1 - y if flip_y else y) - ay
        row, cy = (0, my) if py is None else (my // py, my % py)
        if px is None:
            cx = mx
        else:
            trades = range(px) if mirrored else range(1)
            cx = min((mx - row * shift - 2 * j * shift) % px for j in trades)
        if best is None or (cy, cx) < best:
            best = (cy, cx)
    return best[1], best[0]


def _lookup(pattern, size):
    yy, xx = np.mgrid[0 : size.h, 0 : size.w]
    return pattern.points(xx, yy)


# Control: `_fold_axis` folding a tiled axis whether mirrored or not is no
# longer the identity at the image size: red. Its tiled twin taken one pixel
# over, `(extent - coords) % period`, disagrees with `mirror_fold`: red.
@pytest.mark.parametrize("size", [Size(10, 8), Size(9, 7)])
def test_the_separable_lookup_is_mirror_fold_untiled_and_the_identity_at_the_image_size(size):
    """With no tiling the lookup is `mirror_fold`, on and off the canvas; at
    the image size it is the identity on the canvas (or `mirror_fold`,
    mirrored), so wrap and mirror painting dither as they did before."""
    plane_x = np.arange(-size.w, 2 * size.w)
    plane_y = np.arange(-size.h, 2 * size.h)
    canvas_x, canvas_y = np.arange(size.w), np.arange(size.h)
    for horizontal, vertical in itertools.product((False, True), repeat=2):
        fold_w = size.w if horizontal else None
        fold_h = size.h if vertical else None
        untiled = PatternLattice.of(Symmetry(horizontal, vertical), size)
        assert untiled.separable
        assert np.array_equal(untiled.columns(plane_x), mirror_fold(plane_x, fold_w))
        assert np.array_equal(untiled.rows(plane_y), mirror_fold(plane_y, fold_h))
        wrapped = PatternLattice.of(Symmetry(horizontal, vertical, True, True), size)
        assert wrapped.separable
        assert np.array_equal(wrapped.columns(canvas_x), mirror_fold(canvas_x, fold_w))
        assert np.array_equal(wrapped.rows(canvas_y), mirror_fold(canvas_y, fold_h))


# Control: `PatternLattice.of` folding through the extents rather than
# `mirror_lines` keeps a moved line's lookup on the centre: red.
def test_a_moved_line_moves_the_untiled_lookup_with_it():
    """The fold a stroke latches at press: through each moved line, on and
    off the canvas, with `w - x2` and `h - y2` off the 8 grid."""
    size = Size(16, 12)
    axes = MirrorAxes(11, 9, size)
    plane_x, plane_y = np.arange(-size.w, 2 * size.w), np.arange(-size.h, 2 * size.h)
    for horizontal, vertical in itertools.product((False, True), repeat=2):
        lattice = PatternLattice.of(Symmetry(horizontal, vertical, axes=axes), size)
        assert np.array_equal(
            lattice.columns(plane_x), mirror_fold(plane_x, 11 if horizontal else None)
        )
        assert np.array_equal(lattice.rows(plane_y), mirror_fold(plane_y, 9 if vertical else None))


# Control: dropping the doubly mirrored image from `_lexicographic`'s minimum
# loses half the row-first ties with both mirrors on: red.
@pytest.mark.parametrize("size", [Size(10, 8), Size(9, 7), Size(20, 13)])
def test_the_lexicographic_lookup_is_the_separable_one_at_shift_zero(size):
    """At shift 0 the two dimensional lookup, which only a shift selects,
    must agree with the separable one on every pixel, for every flag
    combination and with and without intervals."""
    yy, xx = np.mgrid[0 : size.h, 0 : size.w]
    for flags in itertools.product((False, True), repeat=4):
        for across, down in ((None, None), (3, None), (None, 4), (4, 3), (6, 5)):
            pattern = PatternLattice.of(Symmetry(*flags, across, down), size)
            assert pattern.separable
            separable = pattern.points(xx, yy)
            lexicographic = pattern._lexicographic(xx, yy)
            assert np.array_equal(lexicographic[0], separable[0]), (flags, across, down)
            assert np.array_equal(lexicographic[1], separable[1]), (flags, across, down)


def test_a_mirror_narrows_the_shifted_lattice_to_the_gcd_of_the_interval_and_twice_the_shift():
    size = Size(64, 32)
    assert PatternLattice.of(_tiles(across=16, down=8, shift=4), size).step_x == 16
    assert PatternLattice.of(_tiles(True, across=16, down=8, shift=4), size).step_x == 8
    assert PatternLattice.of(_tiles(v=True, across=16, down=8, shift=6), size).step_x == 4
    assert PatternLattice.of(_tiles(True, True, across=16, down=8, shift=8), size).step_x == 16
    assert not PatternLattice.of(_tiles(across=16, down=8, shift=4), size).separable


# Control: `PatternLattice.of` keeping `step_x = px` under a mirror misses the
# `(2 * shift, 0)` trade, red for every mirrored shifted case.
@pytest.mark.parametrize("case", sorted(LATTICE_CASES))
def test_the_lookup_is_the_brute_force_orbit_minimum(case):
    size, symmetry = LATTICE_CASES[case]
    lx, ly = _lookup(PatternLattice.of(symmetry, size), size)
    for y in range(size.h):
        for x in range(size.w):
            assert (lx[y, x], ly[y, x]) == slow_pattern_point(symmetry, size, x, y), (x, y)


# Control: `PatternLattice.of` keeping `step_x = px` under a mirror, red for
# every mirrored shifted case; an identity lookup, red for every case.
@pytest.mark.parametrize("case", sorted(LATTICE_CASES))
def test_the_lookup_is_invariant_under_every_map_a_copy_is_made_by(case):
    """What makes every copy of a soft dab exact: a pixel and its image under
    any mirror-then-translate map a copy is stamped by, both on the canvas,
    look the pattern up at the same point."""
    size, symmetry = LATTICE_CASES[case]
    lx, ly = _lookup(PatternLattice.of(symmetry, size), size)
    yy, xx = np.mgrid[0 : size.h, 0 : size.w]
    x2, y2 = symmetry.axes.lines(size)
    moved = 0
    for flip_x, flip_y in _mirror_images(symmetry):
        for tx, ty in _translations(size, symmetry, 0, extra=1):
            ax = (x2 - 1 - xx if flip_x else xx) + tx
            ay = (y2 - 1 - yy if flip_y else yy) + ty
            on = (ax >= 0) & (ax < size.w) & (ay >= 0) & (ay < size.h)
            assert np.array_equal(lx[ay[on], ax[on]], lx[on]), (flip_x, flip_y, tx, ty)
            assert np.array_equal(ly[ay[on], ax[on]], ly[on]), (flip_x, flip_y, tx, ty)
            if (flip_x or flip_y or tx or ty) and on.any():
                moved += 1
    assert moved, "the premise: some copy lands on the canvas"


def _home(lattice, size, start):
    """`home` over the whole canvas, broadcast to two `(h, w)` arrays."""
    got = lattice.home(np.arange(size.w), np.arange(size.h), start)
    if got[0].ndim == 1:
        got = np.meshgrid(*got)
    return np.broadcast_arrays(*got)


# Control: `home` returning its input unmapped, red for every case.
@pytest.mark.parametrize("case", sorted(LATTICE_CASES))
def test_home_fixes_the_start_and_is_invariant_under_every_copy(case):
    """Where a gradient evaluates each pixel: the start maps to itself, a
    pixel and each of its copies on the canvas map to one point, and that
    point lies in the pixel's own orbit (the lookup, the orbit's minimum,
    agrees). Starts on the canvas, on its centre and corner, and off it."""
    size, symmetry = LATTICE_CASES[case]
    lattice = PatternLattice.of(symmetry, size)
    yy, xx = np.mgrid[0 : size.h, 0 : size.w]
    x2, y2 = symmetry.axes.lines(size)
    starts = [(0, 0), (size.w // 2, size.h // 2), ((size.w - 1) // 2, 1)]
    starts += [(size.w - 1, size.h - 1), (size.w + 3, -2)]
    for start in starts:
        own = lattice.home(np.array([start[0]]), np.array([start[1]]), start)
        assert [int(np.ravel(c)[0]) for c in own] == list(start), start
        hx, hy = _home(lattice, size, start)
        lookup = lattice.points(hx, hy)
        plain = lattice.points(xx, yy)
        assert np.array_equal(lookup[0], plain[0]) and np.array_equal(lookup[1], plain[1]), start
        for flip_x, flip_y in _mirror_images(symmetry):
            for tx, ty in _translations(size, symmetry, 0, extra=1):
                ax = (x2 - 1 - xx if flip_x else xx) + tx
                ay = (y2 - 1 - yy if flip_y else yy) + ty
                on = (ax >= 0) & (ax < size.w) & (ay >= 0) & (ay < size.h)
                assert np.array_equal(hx[ay[on], ax[on]], hx[on]), (start, flip_x, flip_y, tx, ty)
                assert np.array_equal(hy[ay[on], ax[on]], hy[on]), (start, flip_x, flip_y, tx, ty)


# Control: building the separable `home` from the lexicographic lookup (the
# shifted path's `g^-1(points(p))`), red: pixel 3 jumps to pixel 0's image.
def test_home_with_a_mirror_and_an_interval_is_the_bracket_holding_the_start():
    """Width 10, interval 6, mirrored: lines at 1.5, 4.5 and 7.5. Started at
    4, the domain is the bracket 2..4 between the lines around it, each
    pixel reflected into it, so a ramp runs on unbroken through the start.
    The lookup's own domain is disconnected there, which is the premise."""
    size = Size(10, 4)
    lattice = PatternLattice.of(_tiles(True, across=6, tv=False), size)
    assert lattice.columns(np.arange(6)).tolist() == [0, 1, 1, 0, 4, 4]
    xs, ys = lattice.home(np.arange(10), np.arange(4), (4, 0))
    assert xs.tolist() == [3, 2, 2, 3, 4, 4, 3, 2, 2, 3]
    assert ys.tolist() == [0, 1, 2, 3]
    # Width 9 puts the lines through columns 1, 4 and 7. A start on one takes
    # the lower bracket, as the untiled fold keeps the near side.
    odd = PatternLattice.of(_tiles(True, across=6, tv=False), Size(9, 4))
    assert odd.home(np.arange(9), np.arange(1), (4, 0))[0].tolist() == [2, 1, 2, 3, 4, 3, 2, 1, 2]


# Control: `home` folding toward the far side whatever the start (`far=True`)
# or breaking the centre column's tie the other way (`>=`): red.
@pytest.mark.parametrize("size", MIRROR_SIZES)
def test_home_untiled_is_the_fold_toward_the_starts_side(size):
    """Mirror alone, the centre and a moved line: each axis is `mirror_fold`
    onto the side holding the start, `far` only strictly past the line, so a
    start on an odd width's centre column keeps the near half."""
    xs, ys = np.arange(-size.w, 2 * size.w), np.arange(-size.h, 2 * size.h)
    for axes in (CENTRED, MirrorAxes(size.w - 3, size.h + 3, size)):
        x2, y2 = axes.lines(size)
        lattice = PatternLattice.of(Symmetry(True, True, axes=axes), size)
        for sx, sy in itertools.product(range(size.w), range(size.h)):
            hx, hy = lattice.home(xs, ys, (sx, sy))
            assert np.array_equal(hx, mirror_fold(xs, x2, far=2 * sx > x2 - 1)), (axes, sx)
            assert np.array_equal(hy, mirror_fold(ys, y2, far=2 * sy > y2 - 1)), (axes, sy)


# Controls: the brick dropping its row's shift (`out_x` not stepped by
# `row * shift`), red; `home` not adding a moved anchor back, red for every
# anchored case.
@pytest.mark.parametrize("anchor", [(0, 0), (5, 3), (21, 0), (0, 13)])
@pytest.mark.parametrize("shift", [0, 5, 8])
def test_home_with_no_mirror_is_the_lattice_cell_holding_the_start(shift, anchor):
    """Px 16, Py 8 on 64x32: the pixels `home` leaves where they are are
    exactly the brick (the rows of the start's lattice row, and the run of 16
    from its row's step) holding the start, the rows counted from the
    anchor's row and each row's run from the anchor's column."""
    size = Size(64, 32)
    ax, ay = anchor
    symmetry = _tiles(across=16, down=8, shift=shift)
    symmetry = replace(symmetry, anchor=LatticeAnchor.placed(ax, ay, size))
    lattice = PatternLattice.of(symmetry, size)
    yy, xx = np.mgrid[0 : size.h, 0 : size.w]
    for sx, sy in ((0, 0), (20, 3), (63, 12), (7, 31), (40, 17)):
        hx, hy = _home(lattice, size, (sx, sy))
        fixed = (hx == xx) & (hy == yy)
        row = (sy - ay) // 8
        left = ax + row * shift + (sx - ax - row * shift) // 16 * 16
        brick = ((yy - ay) // 8 == row) & (xx >= left) & (xx < left + 16)
        assert np.array_equal(fixed, brick), (shift, anchor, sx, sy)


# Control: a band taking the region's first rows instead of its own
# (`row[: band.stop - band.start]`, `rows[: band.stop - band.start]`), each red.
@pytest.mark.parametrize("mirror", [False, True])
def test_home_built_in_bands_equals_home_built_whole(monkeypatch, mirror):
    """Px 16, Py 8, shift 4 on 64x48, rows 3..40 in bands of 5: neither the
    region's 37 rows nor the lattice's 8-row period is a whole number of
    bands. The whole build is one band, the map before banding."""
    size = Size(64, 48)
    lattice = PatternLattice.of(_tiles(mirror, across=16, down=8, shift=4), size)
    xs, ys = np.arange(-5, 70), np.arange(3, 40)
    for start in ((0, 0), (20, 11), (63, 47), (37, 26)):
        monkeypatch.setattr(geometry, "PATTERN_BAND_ROWS", 10**6)
        whole = np.broadcast_arrays(*lattice.home(xs, ys, start))
        monkeypatch.setattr(geometry, "PATTERN_BAND_ROWS", 5)
        assert len(geometry.pattern_bands(len(ys))) == 8, "the premise: banded"
        banded = np.broadcast_arrays(*lattice.home(xs, ys, start))
        assert all(b.dtype == np.int32 for b in banded)
        assert np.array_equal(banded[0], whole[0]), start
        assert np.array_equal(banded[1], whole[1]), start


# ----------------------------------------------------------------------
# A moved lattice anchor
# ----------------------------------------------------------------------


def _at_origin(symmetry):
    return replace(symmetry, anchor=ORIGIN)


def _homes(lattice, size):
    starts = [(0, 0), (size.w // 2, size.h // 2), (size.w - 1, 1), (size.w + 3, -2)]
    return [_home(lattice, size, start) for start in starts]


def _same_arrays(one, other):
    return all(np.array_equal(a, b) for a, b in zip(one, other, strict=True))


@pytest.mark.parametrize("case", sorted(ANCHORED_CASES))
def test_an_anchor_reaches_the_lookup(case):
    """The premise the anchored lattice cases rest on: each one's lookup
    differs from the same lattice at the origin somewhere on the canvas.
    Compared raw rather than mod 8, since an anchor of 8 on interval 16
    leaves the stipple's `% 8` alone but still moves the spray's hash."""
    size, symmetry = ANCHORED_CASES[case]
    anchored = _lookup(PatternLattice.of(symmetry, size), size)
    origin = _lookup(PatternLattice.of(_at_origin(symmetry), size), size)
    assert not _same_arrays(anchored, origin)


# Control: `lattice_anchor` not zeroing an untiled axis: red.
@pytest.mark.parametrize("size", [Size(10, 8), Size(9, 7)])
def test_an_axis_that_does_not_tile_ignores_its_anchor(size):
    """Untiled the lookup is the mirror fold, and an anchor there would shift
    the mirror-only dither with no lattice to justify it: mirror alone, and
    mirror with only the other axis tiled, read as if never anchored."""
    anchor = LatticeAnchor(3, 2, size)
    for symmetry in (
        Symmetry(True, True),
        _tiles(True, True, across=4, tv=False),
        _tiles(True, True, down=3, th=False),
    ):
        moved = replace(symmetry, anchor=anchor)
        untiled = tuple(0 if p is None else a for p, a in zip(symmetry.periods(size), (3, 2)))
        assert moved.lattice_anchor(size) == untiled
        if untiled == (0, 0):
            pattern, plain = PatternLattice.of(moved, size), PatternLattice.of(symmetry, size)
            assert _same_arrays(_lookup(pattern, size), _lookup(plain, size))
            for got, want in zip(_homes(pattern, size), _homes(plain, size)):
                assert _same_arrays(got, want)
        lattice = PatternLattice.of(moved, size)
        assert (lattice.anchor_x, lattice.anchor_y) == untiled


# A pin, not a control: the lookup reduces modulo a lattice holding these
# vectors, and the cell holding a start is the same cell, so moving the anchor
# by one changes nothing. Storage is unreduced on the strength of it.
@pytest.mark.parametrize("case", sorted(ANCHORED_CASES))
def test_anchors_a_lattice_vector_apart_give_the_same_lookup_and_home(case):
    size, symmetry = ANCHORED_CASES[case]
    px, py = symmetry.periods(size)
    shift = symmetry.row_shift(size)
    ax, ay = symmetry.lattice_anchor(size)
    lattice = PatternLattice.of(symmetry, size)
    vectors = [(px, 0)] + ([(shift, py)] if py else [])
    for dx, dy in vectors:
        other = replace(symmetry, anchor=LatticeAnchor(ax + dx, ay + dy, size))
        moved = PatternLattice.of(other, size)
        assert _same_arrays(_lookup(moved, size), _lookup(lattice, size)), (dx, dy)
        for got, want in zip(_homes(moved, size), _homes(lattice, size)):
            assert _same_arrays(got, want), (dx, dy)


# Control: `at` dropping the size comparison, red.
def test_an_anchor_reads_as_the_origin_at_any_other_size():
    size = Size(20, 13)
    anchor = LatticeAnchor.placed(5, 3, size)
    assert anchor.at(size) == (5, 3)
    assert anchor.at(Size(13, 20)) == (0, 0)
    assert anchor.at(Size(21, 13)) == (0, 0)
    assert LatticeAnchor.placed(0, 0, size) == ORIGIN
    assert LatticeAnchor.placed(0, 0, size) is ORIGIN
    assert ORIGIN.at(size) == (0, 0)
    tiled = replace(_tiles(across=6, down=5), anchor=anchor)
    assert tiled.lattice_anchor(size) == (5, 3)
    assert tiled.lattice_anchor(Size(40, 26)) == (0, 0)


def test_on_a_mirrored_axis_with_no_shift_the_anchor_moves_the_dither_not_the_gradient():
    """A pin on an exception, not a defect: with a mirror and an interval and
    no shift, `home`'s domain is the bracket between two reflection lines,
    which the mirror knob and the interval place and the anchor does not.
    The conjugation cancels exactly there, so a gradient's seam stays put
    while the dither moves. Read this before "fixing" `home` to follow the
    anchor on that axis."""
    size = Size(20, 13)
    symmetry = _tiles(True, True, across=6, down=5)
    moved = replace(symmetry, anchor=LatticeAnchor(4, 3, size))
    anchored, plain = PatternLattice.of(moved, size), PatternLattice.of(symmetry, size)
    assert not _same_arrays(_lookup(anchored, size), _lookup(plain, size))
    for got, want in zip(_homes(anchored, size), _homes(plain, size)):
        assert _same_arrays(got, want)


@pytest.mark.parametrize("reach", [0, 2])
def test_the_anchor_moves_no_copy_and_no_gluing(reach):
    """These cannot fail today, since none of them reads the anchor: a
    lattice of translations is a group, so a point's copies are the same
    wherever its origin is. They are here to stop the anchor being wired into
    the copies, the gluing, the bound or the union later for consistency,
    which would move where a stroke lands for no reason."""
    size, symmetry = ANCHORED_CASES["anchored-mirror-shift"]
    plain = _at_origin(symmetry)
    assert symmetry.glued(size) == plain.glued(size)
    assert symmetry.copy_bound(size, reach) == plain.copy_bound(size, reach)
    for x, y in ((0, 0), (5, 3), (11, 8), (-3, 14)):
        assert symmetry_copies(x, y, size, symmetry, reach) == symmetry_copies(
            x, y, size, plain, reach
        )
    source = Rect(3, 2, 4, 3)
    array = np.arange(12, dtype=np.uint8).reshape(3, 4) + 1
    for max_placed in (10**9, 0):
        got = symmetry_union(source, (array,), size, symmetry, max_placed=max_placed)
        want = symmetry_union(source, (array,), size, plain, max_placed=max_placed)
        assert got.window == want.window and got.rects == want.rects
        assert np.array_equal(got.arrays[0], want.arrays[0])


# ----------------------------------------------------------------------
# The ring of tile copies: which image pixel a copy shows
# ----------------------------------------------------------------------

#: Odd and unequal, so a swapped axis or a wrap by the wrong extent shows.
RING_SIZE = Size(5, 3)


def test_on_the_image_the_ring_pixel_is_the_pixel_itself():
    w, h = RING_SIZE.w, RING_SIZE.h
    for y in range(h):
        for x in range(w):
            assert ring_pixel(x, y, RING_SIZE) == (x, y)


def test_each_of_the_eight_copies_shows_the_pixel_at_the_same_place_in_the_image():
    """Built from the copies' origins rather than from `%`, so the oracle is
    not the implementation restated."""
    w, h = RING_SIZE.w, RING_SIZE.h
    wrong = []
    for column, row in itertools.product((-1, 0, 1), repeat=2):
        if column == row == 0:
            continue
        for py in range(h):
            for px in range(w):
                x, y = column * w + px, row * h + py
                if ring_pixel(x, y, RING_SIZE) != (px, py):
                    wrong.append(((x, y), ring_pixel(x, y, RING_SIZE), (px, py)))
    assert wrong == []


def test_the_rings_outer_corners_and_a_negative_coordinate_wrap():
    w, h = RING_SIZE.w, RING_SIZE.h
    assert ring_pixel(-w, -h, RING_SIZE) == (0, 0)
    assert ring_pixel(2 * w - 1, 2 * h - 1, RING_SIZE) == (w - 1, h - 1)
    assert ring_pixel(-1, 2, RING_SIZE) == (w - 1, 2)
    assert ring_pixel(1, -1, RING_SIZE) == (1, h - 1)


def test_one_step_past_the_ring_shows_nothing():
    w, h = RING_SIZE.w, RING_SIZE.h
    past = [(-w - 1, 0), (2 * w, 0), (0, -h - 1), (0, 2 * h)]
    past += [(-w - 1, -h - 1), (2 * w, 2 * h), (-w - 1, 2 * h - 1), (2 * w - 1, 2 * h)]
    for x, y in past:
        assert ring_pixel(x, y, RING_SIZE) is None, (x, y)


def test_a_wider_ring_reaches_its_own_outer_copies():
    w, h = RING_SIZE.w, RING_SIZE.h
    assert ring_pixel(-2 * w, -2 * h, RING_SIZE, rings=2) == (0, 0)
    assert ring_pixel(-2 * w, 0, RING_SIZE) is None


def test_a_one_axis_ring_reads_beside_the_image_and_nothing_across_the_other_axis():
    """A Horizontal ring has copies left and right only, so a point above or
    below the image is on no copy; Vertical is the same turned."""
    w, h = RING_SIZE.w, RING_SIZE.h
    across, down = (True, False), (False, True)
    assert ring_pixel(-1, 2, RING_SIZE, axes=across) == (w - 1, 2)
    assert ring_pixel(2 * w - 1, 0, RING_SIZE, axes=across) == (w - 1, 0)
    assert ring_pixel(1, -1, RING_SIZE, axes=across) is None
    assert ring_pixel(-1, -1, RING_SIZE, axes=across) is None
    assert ring_pixel(1, -1, RING_SIZE, axes=down) == (1, h - 1)
    assert ring_pixel(-1, 2, RING_SIZE, axes=down) is None
    assert ring_pixel(-1, 2, RING_SIZE, axes=(False, False)) is None


@pytest.mark.parametrize("size", [Size(0, 0), Size(0, 3), Size(5, 0)])
def test_an_empty_size_has_no_ring_to_read(size):
    for x, y in ((0, 0), (-1, -1), (1, 1)):
        assert ring_pixel(x, y, size) is None
