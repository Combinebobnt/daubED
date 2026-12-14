"""`core/gradient.py`: the five shapes, the three repeat modes, and the RGBA
lerp. Qt-free, no tool and no widget, per the module's own docstring.

Four of the tests below are named `test_control_*` and each guards one
specific defect: A is shape distinctness and rotation invariance, B is the
three repeat modes' exact phase, C is the lerp's rounding convention against
truncation, D is a zero-length drag staying defined rather than raising. Each
was verified by reverting the fix it guards and watching the test go red
before restoring it.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import gradient as gradient_module
from daubed.core.geometry import Point, Rect, Size, mirror_fold
from daubed.core.gradient import (
    REPEAT_NONE,
    REPEAT_REFLECTED,
    REPEAT_WRAPPED,
    SHAPE_CONICAL,
    SHAPE_DIAMOND,
    SHAPE_LINEAR,
    SHAPE_LINEAR_REFLECTED,
    SHAPE_RADIAL,
    SHAPES,
    apply_repeat,
    lerp_rgba,
    lerp_rgba_premultiplied,
    parameter_field,
)


def _rotate_scale(vx: int, vy: int) -> tuple[int, int]:
    """Rotation by ~53.13 degrees (cos = 3/5, sin = 4/5), scaled by 5 so
    every integer vector maps to another integer vector exactly. Deliberately
    not a multiple of 90 degrees, so it is not a symmetry an axis-aligned
    `abs(px) + abs(py)` formula would also survive: only a field genuinely
    expressed in the frame rotated to the drag stays invariant under it."""
    return (3 * vx - 4 * vy, 4 * vx + 3 * vy)


# ----------------------------------------------------------------------
# Control A: the shapes are distinct and oriented.
# ----------------------------------------------------------------------


def test_control_a_shapes_are_distinct_and_rotation_invariant():
    start = Point(50, 50)
    end = Point(80, 67)  # start + (30, 17): a drag close to 30 degrees.

    # Leg 1: over a fixed region, each of the five shapes differs from all
    # four others.
    region = Rect(30, 30, 41, 41)
    fields = {shape: parameter_field(shape, region, start, end) for shape in SHAPES}
    names = list(fields)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not np.array_equal(fields[names[i]], fields[names[j]]), (
                f"{names[i]} and {names[j]} produced identical fields"
            )

    # Leg 2: each shape is invariant when the region and the drag are
    # rotated together. Rotating by a non-right angle (rather than 90
    # degrees) matters: an axis-aligned L1 formula is already symmetric
    # under 90-degree rotations, so only a genuinely off-axis rotation can
    # tell the rotated-frame Diamond apart from the document-axes one.
    probe = Point(61, 44)  # start + (11, -6)
    rdx, rdy = _rotate_scale(end.x - start.x, end.y - start.y)
    rpx, rpy = _rotate_scale(probe.x - start.x, probe.y - start.y)
    end_r = Point(start.x + rdx, start.y + rdy)
    probe_r = Point(start.x + rpx, start.y + rpy)

    for shape in SHAPES:
        t0 = parameter_field(shape, Rect(probe.x, probe.y, 1, 1), start, end)[0, 0]
        t1 = parameter_field(shape, Rect(probe_r.x, probe_r.y, 1, 1), start, end_r)[
            0, 0
        ]
        assert float(t0) == pytest.approx(float(t1), abs=1e-4), (
            f"{shape} is not invariant under a shared rotation of region and drag"
        )


# ----------------------------------------------------------------------
# Control B: repeat modes.
# ----------------------------------------------------------------------


def _apply_one(value: float, mode: str) -> float:
    return float(apply_repeat(np.array([value], dtype=np.float32), mode)[0])


def test_control_b_repeat_modes_match_their_definitions():
    # Wrapped: t = 1.5 equals t = 0.5.
    assert _apply_one(1.5, REPEAT_WRAPPED) == pytest.approx(0.5)

    # Reflected: t = 1.5 equals t = 0.5, and t = 1.25 equals t = 0.75.
    assert _apply_one(1.5, REPEAT_REFLECTED) == pytest.approx(0.5)
    assert _apply_one(1.25, REPEAT_REFLECTED) == pytest.approx(0.75)

    # None clamps rather than wrapping or reflecting.
    assert _apply_one(-0.3, REPEAT_NONE) == pytest.approx(0.0)
    assert _apply_one(1.3, REPEAT_NONE) == pytest.approx(1.0)


# ----------------------------------------------------------------------
# Control C: the lerp matches flatten's rounding.
# ----------------------------------------------------------------------


def test_control_c_lerp_matches_flattens_rounding_convention():
    """Chosen so the mixed float lands exactly on a half-integer byte value
    (127.5) in every channel, where `np.rint`'s round-half-to-even and
    `astype(np.uint8)` truncation disagree by a whole unit (128 vs 127)."""
    start = (0, 10, 250, 255)
    end = (255, 245, 5, 0)
    out = lerp_rgba(start, end, np.array([[0.5]], dtype=np.float32))
    assert out.shape == (1, 1, 4)
    assert tuple(int(c) for c in out[0, 0]) == (128, 128, 128, 128)


@pytest.mark.parametrize("lerp", [lerp_rgba, lerp_rgba_premultiplied])
@pytest.mark.parametrize(
    "start, end",
    [((10, 20, 30, 255), (200, 150, 90, 0)), ((10, 20, 30, 37), (200, 150, 90, 211))],
)
def test_lerp_boundaries_reproduce_the_endpoint_colours_exactly(lerp, start, end):
    zero = lerp(start, end, np.array([[0.0]], dtype=np.float32))
    one = lerp(start, end, np.array([[1.0]], dtype=np.float32))
    assert tuple(int(c) for c in zero[0, 0]) == start
    assert tuple(int(c) for c in one[0, 0]) == end


def test_a_premultiplied_lerp_toward_clear_fades_the_colour_rather_than_darkening():
    t = np.array([[0.5]], dtype=np.float32)
    red, clear = (255, 0, 0, 255), (0, 0, 0, 0)
    assert tuple(int(c) for c in lerp_rgba_premultiplied(red, clear, t)[0, 0]) == (
        255,
        0,
        0,
        128,
    )
    # The straight lerp's dark red, which the premultiplied one exists to avoid.
    assert tuple(int(c) for c in lerp_rgba(red, clear, t)[0, 0]) == (128, 0, 0, 128)


def test_a_banded_premultiplied_lerp_is_the_whole_array_one():
    """600 rows is not a multiple of the band, so the last band is short."""
    assert 600 % gradient_module.LERP_BAND_ROWS
    t = np.random.default_rng(282).random((600, 7)).astype(np.float32)
    start, end = (200, 40, 90, 255), (10, 250, 30, 17)
    assert np.array_equal(
        lerp_rgba_premultiplied(start, end, t),
        gradient_module._premultiplied_band(start, end, t),
    )


def test_a_premultiplied_lerp_between_equal_alphas_is_the_straight_one():
    rng = np.random.default_rng(282)
    t = np.linspace(0.0, 1.0, 101, dtype=np.float32)[None, :]
    for _ in range(300):
        start = tuple(int(c) for c in rng.integers(0, 256, 4))
        end = tuple(int(c) for c in rng.integers(0, 256, 3)) + (start[3],)
        assert np.array_equal(
            lerp_rgba_premultiplied(start, end, t), lerp_rgba(start, end, t)
        ), (start, end)


# ----------------------------------------------------------------------
# Control D: a zero-length drag is defined, not raised.
# ----------------------------------------------------------------------


def test_control_d_zero_length_drag_is_defined_not_raised():
    start = Point(10, 10)
    region = Rect(5, 5, 11, 11)

    for shape in (SHAPE_LINEAR, SHAPE_LINEAR_REFLECTED, SHAPE_RADIAL, SHAPE_DIAMOND):
        field = parameter_field(shape, region, start, start)
        assert field.shape == (region.h, region.w)
        assert np.all(field == 0.0), f"{shape} did not collapse to all zeros"

    conical = parameter_field(SHAPE_CONICAL, region, start, start)
    assert conical.shape == (region.h, region.w)
    # Conical still sweeps a full turn: it does not collapse to one value
    # the way the four length-dependent shapes do.
    assert conical.min() < conical.max()


# ----------------------------------------------------------------------
# Supporting sanity checks (not among the four controls above).
# ----------------------------------------------------------------------


def test_parameter_field_shape_and_dtype():
    region = Rect(3, 4, 9, 6)
    field = parameter_field(SHAPE_LINEAR, region, Point(0, 0), Point(20, 0))
    assert field.shape == (region.h, region.w)
    assert field.dtype == np.float32


def test_parameter_field_is_anchored_to_document_position_not_the_window():
    """The same document pixel gets the same value whichever region window
    contains it, the same property `stipple_mask` pins for its own matrix."""
    start = Point(4, 4)
    end = Point(40, 12)
    whole = parameter_field(SHAPE_DIAMOND, Rect(0, 0, 30, 30), start, end)
    window = Rect(11, 7, 9, 8)
    sub = parameter_field(SHAPE_DIAMOND, window, start, end)
    expected = whole[window.y : window.bottom, window.x : window.right]
    assert np.allclose(sub, expected)


def _folded_coords(region, size, on_x, on_y, far_x, far_y):
    """`coords` folding `region`'s columns and rows through `mirror_fold` on
    the axes asked for, toward the far side where told."""
    xs = np.arange(region.x, region.right)
    ys = np.arange(region.y, region.bottom)
    return (
        mirror_fold(xs, size.w, far=far_x) if on_x else xs,
        mirror_fold(ys, size.h, far=far_y) if on_y else ys,
    )


# Control: `parameter_field` ignoring `coords`, red for every folded case;
# folding without `far`, red for every far-side start.
@pytest.mark.parametrize("size", [Size(10, 8), Size(9, 7)])
def test_a_folded_field_is_its_own_mirror_and_unchanged_on_the_side_it_keeps(size):
    """Every shape, a start on each side of each line, `coords` folding x, y
    or both toward the start's side: the whole-document field equals its own
    flip on each folded axis; on the kept half (the quadrant, folding both)
    it is the unfolded field bit for bit; and a window of it is the matching
    crop, so the coordinates are document ones, not the window's."""
    document = Rect(0, 0, size.w, size.h)
    window = Rect(2, 1, size.w - 4, size.h - 3)
    failures = []
    for shape in SHAPES:
        for start in (Point(1, 2), Point(size.w - 2, size.h - 1), Point(2, size.h - 2)):
            end = Point(start.x + 3, start.y - 2)
            far_x, far_y = 2 * start.x > size.w - 1, 2 * start.y > size.h - 1
            plain = parameter_field(shape, document, start, end)
            for on_x, on_y in ((True, False), (False, True), (True, True)):
                folds = (on_x, on_y, far_x, far_y)
                coords = _folded_coords(document, size, *folds)
                field = parameter_field(shape, document, start, end, coords=coords)
                case = (shape, start, on_x, on_y)
                if on_x and not np.array_equal(field, field[:, ::-1]):
                    failures.append((*case, "not mirrored left/right"))
                if on_y and not np.array_equal(field, field[::-1, :]):
                    failures.append((*case, "not mirrored top/bottom"))
                cols = slice(size.w // 2, None) if far_x else slice(0, (size.w + 1) // 2)
                rows = slice(size.h // 2, None) if far_y else slice(0, (size.h + 1) // 2)
                kept = (rows if on_y else slice(None), cols if on_x else slice(None))
                if not np.array_equal(field[kept], plain[kept]):
                    failures.append((*case, "kept side changed"))
                coords = _folded_coords(window, size, *folds)
                sub = parameter_field(shape, window, start, end, coords=coords)
                if not np.array_equal(sub, field[window.slices()]):
                    failures.append((*case, "window disagrees"))
    assert not failures, failures[:10]


# Control: `parameter_field` meshgridding whatever `coords` it is given, red
# (a 2D pair does not meshgrid to the region's shape).
def test_two_dimensional_coords_broadcast_to_the_region():
    """A 1D pair of the region's own coordinates is the plain field; the same
    coordinates as full arrays, or as a full x beside a column of rows (the
    shape `PatternLattice.home` gives with a shift), give it too."""
    region = Rect(3, 2, 7, 5)
    start, end = Point(4, 3), Point(9, 1)
    xs, ys = np.arange(region.x, region.right), np.arange(region.y, region.bottom)
    gx, gy = np.meshgrid(xs, ys)
    for shape in SHAPES:
        plain = parameter_field(shape, region, start, end)
        for coords in ((xs, ys), (gx, gy), (gx, ys.reshape(-1, 1))):
            field = parameter_field(shape, region, start, end, coords=coords)
            assert field.shape == (region.h, region.w) and field.dtype == np.float32
            assert np.array_equal(field, plain), (shape, [c.shape for c in coords])


def test_unknown_shape_and_repeat_mode_raise():
    with pytest.raises(ValueError):
        parameter_field("spiral-cw", Rect(0, 0, 2, 2), Point(0, 0), Point(1, 1))
    with pytest.raises(ValueError):
        apply_repeat(np.zeros((2, 2), dtype=np.float32), "bogus")
