"""The new outlines fit the drag box and keep their symmetry on a pixel grid."""

from itertools import product

import numpy as np
import pytest

from daubed.core.geometry import Rect
from daubed.core.rasterise import (
    EDGE_SLACK,
    closed_polygon_mask,
    erode_mask_square,
    polygon_coverage,
    polygon_mask,
)
from daubed.core.shape_outlines import SHAPE_UNIT_POLYGONS, shape_points, snapped_to_pixels
from tests.polygon_oracle import square_meets_segment

SHAPES_AND_AXES = {
    "rounded_rectangle": (0, 1),
    "triangle": (1,),
    "right_triangle": (),
    "diamond": (0, 1),
    "pentagon": (1,),
    "hexagon": (0, 1),
    "octagon": (0, 1),
    "star_4": (0, 1),
    "star_5": (1,),
    "star_6": (0, 1),
    "arrow_right": (0,),
    "arrow_left": (0,),
    "arrow_up": (1,),
    "arrow_down": (1,),
    "heart": (1,),
    "cross": (0, 1),
}


@pytest.mark.parametrize("shape", SHAPES_AND_AXES)
def test_vertices_fit_the_continuous_box_and_a_press_draws_a_dot(shape):
    for w, h in ((1, 1), (40, 32), (13, 40)):
        rect = Rect(37, -13, w, h)
        points = shape_points(shape, rect)
        np.testing.assert_allclose(points.min(axis=0), (rect.x, rect.y), atol=1e-12)
        np.testing.assert_allclose(points.max(axis=0), (rect.right, rect.bottom), atol=1e-12)
    dot = Rect(37, -13, 1, 1)
    assert closed_polygon_mask(shape_points(shape, dot), dot).item()


@pytest.mark.parametrize("shape", [s for s, axes in SHAPES_AND_AXES.items() if axes])
def test_closed_pixel_grid_is_symmetric_even_on_edge_ties(shape):
    for w, h in product(range(1, 41), repeat=2):
        rect = Rect(37, -13, w, h)
        mask = closed_polygon_mask(shape_points(shape, rect), rect)
        for axis in SHAPES_AND_AXES[shape]:
            np.testing.assert_array_equal(mask, np.flip(mask, axis=axis), err_msg=str(rect))


def _nudge_oracle(points, window):
    return np.logical_or.reduce([
        polygon_mask(points + (dx, dy), window)
        for dx, dy in product((-EDGE_SLACK, EDGE_SLACK), repeat=2)
    ])


@pytest.mark.parametrize("shape", SHAPES_AND_AXES)
def test_closed_polygon_matches_four_nudges_across_sprite_sizes(shape):
    for w, h in product(range(1, 41), repeat=2):
        rect = Rect(0, 0, w, h)
        points = shape_points(shape, rect)
        np.testing.assert_array_equal(
            closed_polygon_mask(points, rect), _nudge_oracle(points, rect), err_msg=str(rect)
        )


@pytest.mark.parametrize("shape", SHAPES_AND_AXES)
def test_cropped_windows_match_the_whole_shape_and_the_oracle(shape):
    rect = Rect(-777, 123456, 35, 32)
    points = shape_points(shape, rect)
    whole = closed_polygon_mask(points, rect)
    for local in (Rect(6, 0, 29, 32), Rect(0, 3, 35, 29), Rect(0, 0, 25, 32), Rect(0, 0, 35, 15)):
        window = Rect(rect.x + local.x, rect.y + local.y, local.w, local.h)
        cropped = closed_polygon_mask(points, window)
        np.testing.assert_array_equal(cropped, whole[local.slices()])
        np.testing.assert_array_equal(cropped, _nudge_oracle(points, window))


@pytest.mark.parametrize("shape", SHAPE_UNIT_POLYGONS)
def test_unit_vertices_are_reflected_from_the_positive_half(shape):
    points = SHAPE_UNIT_POLYGONS[shape]
    for axis in SHAPES_AND_AXES[shape]:
        pairs = [(1 - high[1 - axis], high[axis]) for high in points if high[1 - axis] > 0.5]
        low = [(p[1 - axis], p[axis]) for p in points if p[1 - axis] < 0.5]
        if axis == 1 or shape.startswith("arrow_"):
            assert sorted(low) == sorted(pairs)
        else:
            # The regular polygons are built by reflecting their right halves.
            # Trigonometric y coordinates need not be bitwise complements.
            for point in low:
                assert any(np.allclose(point, pair, rtol=0, atol=1e-15) for pair in pairs)


def _hard_masks(points, rect, width):
    """The hard ring and interior, sampled over `rect` as the Shapes tool does."""
    solid = closed_polygon_mask(points, rect.expanded(width))
    crop = np.s_[width:width + rect.h, width:width + rect.w]
    interior = erode_mask_square(solid, width)[crop]
    return solid[crop] & ~interior, interior


#: Box widths where a fraction of the width lands a hair past .5 (`0.55 * 50`).
FLOAT_NOISE_BOXES = [(50, 20), (90, 31), (110, 17), (170, 40)]


def _boxes(sizes):
    """Sprite boxes off the origin, then the noise boxes at it, where no offset
    can round the noise away (`37 + 27.500000000000004` is exactly 64.5)."""
    yield from (Rect(37, -13, w, h) for w, h in sizes)
    yield from (Rect(0, 0, w, h) for w, h in FLOAT_NOISE_BOXES)


@pytest.mark.parametrize("width", [0, 1])
def test_a_snapped_cross_anti_aliases_to_exactly_its_hard_mask(width):
    """Every edge axis-aligned, so snapping leaves nothing partly covered.
    Unsnapped, a 10 px Cross has arms 3.33 px wide against 4 hard columns.
    From 3 px up: below that its edges are under a pixel and stay put."""
    failures = []
    for rect in _boxes(product(range(3, 41), repeat=2)):
        points = shape_points("cross", rect)
        ring, inner, _ = polygon_coverage(snapped_to_pixels(points), rect, width)
        hard_ring, hard_inner = _hard_masks(points, rect, width)
        if not (np.array_equal(ring, hard_ring * np.uint8(255))
                and np.array_equal(inner, hard_inner * np.uint8(255))):
            failures.append(rect)
    assert not failures


def _far_from_slopes(points, rect):
    """Pixels whose square, grown by more than the half pixel a snap can move
    a vertex, meets no edge that is not axis-aligned."""
    ys, xs = np.mgrid[rect.y:rect.bottom, rect.x:rect.right] + 0.5
    far = np.ones(xs.shape, dtype=bool)
    following = np.roll(points, -1, axis=0)
    for (x0, y0), (x1, y1) in zip(points, following):
        if x0 != x1 and y0 != y1:
            far &= ~square_meets_segment(xs, ys, 1.1, x0, y0, x1, y1)
    return far


@pytest.mark.parametrize("shape", [s for s in SHAPES_AND_AXES if s != "cross"])
def test_snapped_straight_sides_land_where_the_hard_masks_do(shape):
    """Shafts, head backs, flat sides and star shoulders: away from the
    diagonals, the anti-aliased solid is exactly the hard one. Without the
    hard mask's slack an arrow's head back lands a column off at 50x20."""
    failures = []
    for rect in _boxes(product(range(8, 41, 4), repeat=2)):
        points = shape_points(shape, rect)
        snapped = snapped_to_pixels(points)
        _, solid, _ = polygon_coverage(snapped, rect, 0)
        hard = closed_polygon_mask(points, rect)
        far = _far_from_slopes(snapped, rect)
        if not np.array_equal(solid[far], hard[far] * np.uint8(255)):
            failures.append(rect)
    assert not failures


def test_a_rectangles_corners_anti_alias_to_its_hard_mask():
    for w, h in product(range(1, 13), repeat=2):
        rect = Rect(-4, 9, w, h)
        corners = [
            (rect.x, rect.y), (rect.right, rect.y), (rect.right, rect.bottom), (rect.x, rect.bottom)
        ]
        _, solid, partial = polygon_coverage(snapped_to_pixels(corners), rect, 0)
        assert (solid == 255).all() and partial.size == 0


@pytest.mark.parametrize("shape", [s for s, axes in SHAPES_AND_AXES.items() if axes])
def test_snapping_keeps_mirror_pairs_mirrored(shape):
    for rect in _boxes(product(range(1, 41, 3), repeat=2)):
        points = shape_points(shape, rect)
        snapped = snapped_to_pixels(points)
        for flip_axis in SHAPES_AND_AXES[shape]:
            axis = 1 - flip_axis
            twice_centre = 2 * (rect.x, rect.y)[axis] + (rect.w, rect.h)[axis]
            mirrored = points.copy()
            mirrored[:, axis] = twice_centre - mirrored[:, axis]
            for i, point in enumerate(points):
                j = int(np.argmin(np.abs(mirrored - point).sum(axis=1)))
                assert abs(points[i, axis] + points[j, axis] - twice_centre) <= 1e-9
                if snapped[i, axis] != points[i, axis] or snapped[j, axis] != points[j, axis]:
                    assert snapped[i, axis] + snapped[j, axis] == twice_centre, (rect, i)


@pytest.mark.parametrize("shape", SHAPES_AND_AXES)
def test_snapping_moves_no_vertex_more_than_half_a_pixel(shape):
    for rect in _boxes(product(range(1, 41, 3), repeat=2)):
        points = shape_points(shape, rect)
        assert np.abs(snapped_to_pixels(points) - points).max() <= 0.5 + EDGE_SLACK


def test_snapping_leaves_short_and_sloped_edges_alone():
    points = np.array([(0.5, 0.3), (1.2, 0.3), (5.3, 6.7), (0.5, 6.1)])
    snapped = snapped_to_pixels(points)
    # The 0.7 px top edge and the 4.1 px diagonal keep their positions; only
    # the 5.8 px vertical left side moves to a whole column.
    np.testing.assert_array_equal(snapped[1:3], points[1:3])
    np.testing.assert_array_equal(snapped[[0, 3], 0], [0.0, 0.0])
    np.testing.assert_array_equal(snapped[[0, 3], 1], points[[0, 3], 1])


def test_a_vertex_on_a_centre_lands_even_when_diagonal_nudges_miss_it():
    rect = Rect(0, 0, 7, 7)
    points = np.array([(3.5, 1.5), (4, 6), (3, 6)])
    assert not _nudge_oracle(points, rect)[1, 3]
    assert closed_polygon_mask(points, rect)[1, 3]
