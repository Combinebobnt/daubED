"""Shape rasterisation, checked against an independent oracle.

**The oracle is a brute-force ray cast written from the definition**, not a
second call into the module under test. It shares the sampling convention
deliberately, which is also its one blind spot: move every sample from the
pixel centre to its corner and both would move together, so the convention
itself is pinned separately, as an exact cell set.

**Pillow is not used as a second opinion here, and that is a measured
finding rather than an omission.** `ImageDraw.polygon` fills its own outline
as well as the interior, and on a 32x32 five-pointed test shape it disagrees
in *both* directions (9 cells this module includes that Pillow does not,
31 the other way), so there is no containment relation to assert. Any
tolerance loose enough to absorb that also absorbs a whole-pixel shift: with
the difference allowed a one-cell band, a mask shifted one pixel right and one
shifted a pixel diagonally both passed. A cross-check that cannot fail is
worse than none, so the oracle carries this instead.
"""

from __future__ import annotations

from collections import deque
from itertools import product

import numpy as np
import pytest

from daubed.core.geometry import Rect
from daubed.core.rasterise import (
    closed_polygon_mask,
    dilate_mask_square,
    ellipse_coverage,
    ellipse_mask,
    erode_mask_square,
    erode_spans,
    outline_of,
    polygon_coverage,
    polygon_mask,
    shape_spans,
    spans_to_mask,
)
from daubed.core.shape_outlines import SHAPE_UNIT_POLYGONS, shape_points, snapped_to_pixels
from daubed.ops.morphology import dilate_mask, erode_mask
from tests.polygon_oracle import reference_polygon_coverage


def oracle_polygon(points, rect: Rect) -> np.ndarray:
    """Point-in-polygon by ray cast, one pixel at a time, in plain Python.

    The classic crossing test, sampling at `(x + 0.5, y + 0.5)` and casting
    rightward, the same convention `polygon_mask` states, written the slow
    obvious way so the two can only agree by being right.
    """
    mask = np.zeros((rect.h, rect.w), dtype=bool)
    count = len(points)
    for row in range(rect.h):
        sample_y = rect.y + row + 0.5
        for col in range(rect.w):
            sample_x = rect.x + col + 0.5
            inside = False
            for index in range(count):
                x1, y1 = points[index]
                x2, y2 = points[(index + 1) % count]
                if (y1 > sample_y) != (y2 > sample_y):
                    crossing = x1 + (sample_y - y1) * (x2 - x1) / (y2 - y1)
                    if crossing > sample_x:
                        inside = not inside
            mask[row, col] = inside
    return mask


SHAPES = {
    "square": [(0, 0), (6, 0), (6, 6), (0, 6)],
    "triangle": [(0, 0), (7, 0), (0, 7)],
    "diamond": [(4, 0), (8, 4), (4, 8), (0, 4)],
    "concave-L": [(0, 0), (8, 0), (8, 3), (3, 3), (3, 8), (0, 8)],
    "self-crossing pentagram": [(8, 1), (12, 13), (1, 6), (15, 6), (4, 13)],
    "sliver": [(0, 0), (9, 1), (9, 2), (0, 1)],
    "negative coordinates": [(-3, -2), (4, -2), (4, 5), (-3, 5)],
}


@pytest.mark.parametrize("name", sorted(SHAPES))
def test_polygon_matches_the_brute_force_oracle(name):
    points = SHAPES[name]
    rect = Rect(-4, -3, 15, 14)
    assert np.array_equal(polygon_mask(points, rect), oracle_polygon(points, rect))


def test_a_self_crossing_lasso_leaves_a_hole_where_it_overlaps():
    """Even-odd rather than nonzero winding.

    A pentagram is the shape that tells the two rules apart: its centre is
    enclosed *twice*, so even-odd leaves it empty while nonzero winding fills
    it. A bowtie was the first choice here and does not discriminate at all:
    its two lobes are each enclosed once, so both rules fill both.
    """
    star = [(16, 2), (24, 27), (3, 12), (29, 12), (8, 27)]
    mask = polygon_mask(star, Rect(0, 0, 32, 32))
    assert not mask[16, 16], "the doubly-enclosed centre must be a hole"
    assert mask[6, 16], "a singly-enclosed arm must be filled"


def test_a_polygon_with_no_area_selects_nothing():
    """A lasso the user clicked rather than dragged. A gesture, not an error."""
    assert not polygon_mask([(1, 1), (5, 5)], Rect(0, 0, 8, 8)).any()
    assert not polygon_mask([], Rect(0, 0, 8, 8)).any()


def test_a_horizontal_edge_does_not_divide_by_its_own_zero_height():
    """Dropped rather than special-cased at the crossing test: the two edges
    meeting it carry the crossings it would have contributed."""
    with np.errstate(all="raise"):
        mask = polygon_mask([(0, 0), (6, 0), (6, 4), (0, 4)], Rect(0, 0, 8, 8))
    assert mask[:4, :6].all()
    assert not mask[4:, :].any()


def test_the_mask_covers_the_rect_it_was_asked_for_not_the_shape():
    """The rect is the caller's window onto the shape. A polygon reaching past
    it is clipped; one falling short leaves False, rather than the mask
    silently being the shape's own bounding box under another name."""
    mask = polygon_mask(SHAPES["square"], Rect(2, 2, 3, 3))
    assert mask.shape == (3, 3)
    assert mask.all()


@pytest.mark.parametrize(
    "points, rect, expected_cells",
    [
        # One unit square encloses exactly the pixel whose centre it contains.
        ([(0, 0), (1, 0), (1, 1), (0, 1)], Rect(0, 0, 3, 3), {(0, 0)}),
        # And a 3x3 one encloses the 3x3 block, not a 4x4 one.
        (
            [(0, 0), (3, 0), (3, 3), (0, 3)],
            Rect(0, 0, 5, 5),
            {(row, col) for row in range(3) for col in range(3)},
        ),
    ],
)
def test_the_sampling_convention_is_the_pixel_centre(points, rect, expected_cells):
    """Stated as an exact cell set, because this is the convention every other
    test here shares with the oracle and so cannot catch.

    A rasteriser sampling at pixel *corners* passes every oracle comparison
    above (the oracle would be wrong the same way) and fails this: it puts
    a unit square across four pixels' corners rather than inside one's middle.
    """
    mask = polygon_mask(points, rect)
    assert {tuple(cell) for cell in np.argwhere(mask)} == expected_cells


# ----------------------------------------------------------------------
# Ellipses
# ----------------------------------------------------------------------


def oracle_ellipse(rect: Rect) -> np.ndarray:
    mask = np.zeros((rect.h, rect.w), dtype=bool)
    radius_x, radius_y = rect.w / 2.0, rect.h / 2.0
    for row in range(rect.h):
        for col in range(rect.w):
            dx = (col + 0.5 - radius_x) / radius_x
            dy = (row + 0.5 - radius_y) / radius_y
            mask[row, col] = dx * dx + dy * dy <= 1.0
    return mask


@pytest.mark.parametrize(
    "rect",
    [
        Rect(0, 0, 1, 1),
        Rect(0, 0, 2, 2),
        Rect(0, 0, 9, 9),
        Rect(0, 0, 16, 4),
        Rect(3, 5, 11, 7),
    ],
)
def test_ellipse_matches_the_brute_force_oracle(rect):
    assert np.array_equal(ellipse_mask(rect), oracle_ellipse(rect))


def test_an_ellipse_is_symmetric_in_both_axes():
    """The property a centring error breaks and an oracle sharing that error
    would not: an off-by-one centre still round-trips against itself."""
    mask = ellipse_mask(Rect(0, 0, 13, 9))
    assert np.array_equal(mask, mask[:, ::-1])
    assert np.array_equal(mask, mask[::-1, :])


def test_an_ellipse_fills_its_rect_at_the_middle_and_misses_the_corners():
    mask = ellipse_mask(Rect(0, 0, 20, 20))
    assert mask[10, 0] and mask[10, 19]
    assert mask[0, 10] and mask[19, 10]
    assert not mask[0, 0] and not mask[19, 19]


def test_an_ellipse_does_not_move_when_its_rect_does():
    """Rasterised in local coordinates, so where the rect sits in the image
    cannot change which of its cells are in."""
    assert np.array_equal(
        ellipse_mask(Rect(0, 0, 11, 7)), ellipse_mask(Rect(97, 43, 11, 7))
    )


def test_an_empty_rect_gives_an_empty_mask():
    assert ellipse_mask(Rect(4, 4, 0, 5)).shape == (5, 0)
    assert not ellipse_mask(Rect(4, 4, 0, 5)).any()


@pytest.mark.parametrize(
    "rect, window",
    [
        # Dragged half off the right edge, where the window's offset into the
        # shape is zero, and half off the left, where it is not.
        (Rect(0, 0, 20, 10), Rect(0, 0, 10, 10)),
        (Rect(-10, 0, 20, 10), Rect(0, 0, 10, 10)),
        # And off the top, putting the same offset on the other axis.
        (Rect(0, -6, 10, 12), Rect(0, 0, 10, 6)),
    ],
)
def test_a_window_crops_the_ellipse_rather_than_squashing_it(rect, window):
    """An ellipse dragged off the canvas must show the part of the real one
    that fits, not a narrower whole one.

    Inscribing in the clipped rect is the failure this separates out: it
    returns a complete, squashed ellipse, which in outline mode also draws a
    false straight edge along the document boundary where the curve was cut.
    Rectangles cannot detect any of it, since a clipped rect and a cropped
    rect are the same thing, so it would ship looking fine.
    """
    whole = ellipse_mask(rect)
    cropped = ellipse_mask(rect, window=window)
    assert cropped.shape == (window.h, window.w)
    rows = slice(window.y - rect.y, window.y - rect.y + window.h)
    cols = slice(window.x - rect.x, window.x - rect.x + window.w)
    assert np.array_equal(cropped, whole[rows, cols])
    assert not np.array_equal(cropped, ellipse_mask(window)), "not the squashed one"


def test_a_window_larger_than_the_rect_leaves_false_outside_the_shape():
    """The case an outline band depends on: eroding a shape near the window's
    edge samples a window expanded by the band width and crops afterwards."""
    rect = Rect(4, 4, 8, 8)
    mask = ellipse_mask(rect, window=rect.expanded(3))
    assert mask.shape == (14, 14)
    assert not mask[:3, :].any() and not mask[-3:, :].any()
    assert not mask[:, :3].any() and not mask[:, -3:].any()
    assert np.array_equal(mask[3:11, 3:11], ellipse_mask(rect))


def test_an_empty_window_gives_an_empty_mask_rather_than_raising():
    """A shape dragged entirely off the canvas clips to nothing, which is a
    gesture that produced no pixels rather than an error."""
    empty = ellipse_mask(Rect(0, 0, 10, 10), window=Rect(20, 20, 0, 0))
    assert empty.shape == (0, 0)
    assert not outline_of(empty, 3).any()


# ----------------------------------------------------------------------
# Erosion, and the outline band built on it
# ----------------------------------------------------------------------


def component_count(mask: np.ndarray, *, connectivity: int = 4) -> int:
    """Connected components of a boolean mask, by flood fill in plain Python
    so the count cannot come out of the same code it is checking."""
    neighbours = ((-1, 0), (1, 0), (0, -1), (0, 1))
    if connectivity == 8:
        neighbours += ((-1, -1), (-1, 1), (1, -1), (1, 1))
    height, width = mask.shape
    seen = np.zeros_like(mask)
    count = 0
    for start in map(tuple, np.argwhere(mask)):
        if seen[start]:
            continue
        count += 1
        seen[start] = True
        queue = deque([start])
        while queue:
            row, col = queue.popleft()
            for drow, dcol in neighbours:
                next_row, next_col = row + drow, col + dcol
                if not (0 <= next_row < height and 0 <= next_col < width):
                    continue
                if mask[next_row, next_col] and not seen[next_row, next_col]:
                    seen[next_row, next_col] = True
                    queue.append((next_row, next_col))
    return count


RING_ELLIPSES = [Rect(0, 0, 40, 9), Rect(0, 0, 64, 7), Rect(0, 0, 31, 5), Rect(0, 0, 20, 20)]


@pytest.mark.parametrize("width", range(1, 9))
@pytest.mark.parametrize("rect", RING_ELLIPSES, ids=lambda r: f"{r.w}x{r.h}")
def test_an_ellipse_outline_is_one_closed_ring(rect, width):
    """Why the band is morphological rather than the difference of two
    inscribed ellipses.

    That difference is a closed annulus in the continuous domain and comes
    apart under sampling wherever it falls thinner than a pixel: measured at
    width 1, the 40x9 case breaks into eight pieces and the 20x20 into
    sixteen 4-connected ones. These are the shapes that tell the two
    constructions apart, and a wide thin ellipse is ordinary sprite work.
    """
    filled = ellipse_mask(rect)
    outline = outline_of(filled, width)
    assert outline.any()
    assert not (outline & ~filled).any(), "the band never leaves the shape"
    assert component_count(outline) == 1


@pytest.mark.parametrize("rect", RING_ELLIPSES, ids=lambda r: f"{r.w}x{r.h}")
def test_a_band_past_half_the_smaller_extent_is_the_whole_shape(rect):
    """There is no interior left to leave unpainted, so the outline degrades
    to the filled shape rather than to nothing."""
    filled = ellipse_mask(rect)
    width = (min(rect.w, rect.h) + 1) // 2
    assert np.array_equal(outline_of(filled, width), filled)


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_the_erosion_agrees_with_the_one_in_operations(width):
    """Two implementations of one primitive, pinned so they cannot drift.

    `ops`' version clamps at its array's own edges where this one pads with
    False, so the comparison runs on a mask padded by `width`: that puts every
    cell of the original out of the clamp's reach, on both separable passes,
    leaving the two answering the same question.
    """
    rng = np.random.default_rng(20260911)
    for _ in range(5):
        mask = rng.random((17, 23)) < 0.7
        mask[4:14, 6:18] = True
        assert mask[0].any() and mask[-1].any(), "the pad has to be exercised"
        padded = np.zeros((17 + 2 * width, 23 + 2 * width), dtype=bool)
        padded[width : width + 17, width : width + 23] = mask
        expected = erode_mask(padded, width=2 * width + 1, height=2 * width + 1)
        # A random field alone erodes to all-False by width 3, where the two
        # implementations then agree for free. The solid block keeps it honest.
        assert expected.any(), "an empty erosion would agree trivially"
        assert np.array_equal(
            erode_mask_square(mask, width),
            expected[width : width + 17, width : width + 23],
        )


@pytest.mark.parametrize("width", [1, 2, 3])
def test_the_dilation_agrees_with_the_one_in_operations(width):
    """The erosion's pin, for the dual. A False pad is what the clamped one
    reads past a mask padded by `width`, so the two answer the same question."""
    rng = np.random.default_rng(20260921)
    for _ in range(5):
        mask = rng.random((17, 23)) < 0.1
        mask[0, 5] = mask[-1, 9] = mask[8, 0] = mask[3, -1] = True
        padded = np.zeros((17 + 2 * width, 23 + 2 * width), dtype=bool)
        padded[width : width + 17, width : width + 23] = mask
        expected = dilate_mask(padded, width=2 * width + 1, height=2 * width + 1)
        assert not expected.all(), "a full dilation would agree trivially"
        assert np.array_equal(
            dilate_mask_square(mask, width),
            expected[width : width + 17, width : width + 23],
        )


def test_the_dilation_pads_with_false_so_nothing_grows_in_from_the_edge():
    mask = np.zeros((5, 5), dtype=bool)
    assert not dilate_mask_square(mask, 2).any()
    mask[2, 2] = True
    assert dilate_mask_square(mask, 1)[1:4, 1:4].all()
    assert not dilate_mask_square(mask, 1)[0].any()


def test_the_erosion_pads_with_false_so_an_edge_cell_never_survives():
    """The polarity that decides whether a shape's own rim counts as outline.
    An ellipse's extreme pixels genuinely are on its outline."""
    assert not erode_mask_square(np.ones((5, 5), dtype=bool), 1)[0, 0]
    assert erode_mask_square(np.ones((5, 5), dtype=bool), 1)[2, 2]


def test_eroding_an_empty_mask_is_empty_rather_than_a_raise():
    assert not erode_mask_square(np.zeros((4, 4), dtype=bool), 2).any()
    assert erode_mask_square(np.zeros((0, 5), dtype=bool), 3).shape == (0, 5)


def test_the_erosion_refuses_a_non_boolean_mask():
    with pytest.raises(TypeError):
        erode_mask_square(np.zeros((4, 4), dtype=np.uint8), 1)


# ----------------------------------------------------------------------
# Spans: the same shapes and erosion, one run per row
# ----------------------------------------------------------------------

#: Odd and even extents mixed on both axes, from a single pixel up to ~200.
SPAN_SIZES = [
    (1, 1), (2, 1), (1, 2), (3, 3), (40, 9), (9, 40), (7, 8), (8, 7),
    (33, 64), (64, 33), (101, 100), (200, 199), (199, 200),
]  # fmt: skip

SPAN_WIDTHS = [1, 2, 4, 8, 16, 32]


def span_windows(rect: Rect) -> list[Rect]:
    """The rect itself, the rect grown past every side, and windows shifted
    into and past it on each side and at each corner."""
    windows = [rect, rect.expanded(3)]
    for shift_x in (-(rect.w // 2 + 2), 0, rect.w // 3 + 1):
        for shift_y in (-(rect.h // 2 + 2), 0, rect.h // 3 + 1):
            if shift_x or shift_y:
                windows.append(Rect(rect.x + shift_x, rect.y + shift_y, rect.w, rect.h))
    return windows


def solid_reference(rect: Rect, window: Rect, ellipse: bool) -> np.ndarray:
    """The mask `shape_spans` stands in for, built the full-array way."""
    if ellipse:
        return ellipse_mask(rect, window=window)
    mask = np.zeros((window.h, window.w), dtype=bool)
    covered = rect.intersect(window)
    if not covered.is_empty:
        mask[
            covered.y - window.y : covered.bottom - window.y,
            covered.x - window.x : covered.right - window.x,
        ] = True
    return mask


@pytest.mark.parametrize("ellipse", [True, False], ids=["ellipse", "rectangle"])
@pytest.mark.parametrize("size", SPAN_SIZES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_shape_spans_draw_exactly_the_full_array_mask(size, ellipse):
    rect = Rect(50, 60, *size)
    for window in span_windows(rect):
        left, right = shape_spans(rect, window, ellipse=ellipse)
        assert left.shape == right.shape == (window.h,)
        got = spans_to_mask(left, right, window.w)
        expected = solid_reference(rect, window, ellipse)
        assert np.array_equal(got, expected), (rect, window)


@pytest.mark.parametrize("ellipse", [True, False], ids=["ellipse", "rectangle"])
@pytest.mark.parametrize("size", SPAN_SIZES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_span_erosion_is_exactly_the_full_array_erosion(size, ellipse):
    """Against `erode_mask_square` and `outline_of`, which stay as the slow
    reference, at every width the tool offers a stop of."""
    rect = Rect(50, 60, *size)
    for window in span_windows(rect):
        spans = shape_spans(rect, window, ellipse=ellipse)
        solid = spans_to_mask(*spans, window.w)
        for width in SPAN_WIDTHS:
            eroded = spans_to_mask(*erode_spans(*spans, width), window.w)
            where = (rect, window, width)
            assert np.array_equal(eroded, erode_mask_square(solid, width)), where
            assert np.array_equal(solid & ~eroded, outline_of(solid, width)), where


def test_an_empty_row_anywhere_in_reach_empties_the_eroded_row():
    """Two solid blocks with one empty row between them: every row within
    `width` of the gap or of either end loses its run, and the rest keep
    theirs, shrunk by `width` each side."""
    left = np.array([2, 2, 2, 2, 0, 2, 2, 2, 2])
    right = np.array([9, 9, 9, 9, 0, 9, 9, 9, 9])
    eroded_left, eroded_right = erode_spans(left, right, 1)
    kept = eroded_left < eroded_right
    assert kept.tolist() == [False, True, True, False, False, False, True, True, False]
    assert (eroded_left[kept] == 3).all() and (eroded_right[kept] == 8).all()
    # And an empty row comes back as (0, 0), whatever it went in as.
    assert eroded_left[~kept].tolist() == [0] * 5
    assert eroded_right[~kept].tolist() == [0] * 5


def test_spans_to_mask_adds_runs_into_a_mask_it_is_given():
    mask = spans_to_mask(np.array([0, 3]), np.array([2, 3]), 6)
    same = spans_to_mask(np.array([4, 1]), np.array([6, 5]), 6, out=mask)
    assert same is mask
    assert mask.tolist() == [
        [True, True, False, False, True, True],
        [False, True, True, True, True, False],
    ]


# ----------------------------------------------------------------------
# Area-sampled ellipse coverage
# ----------------------------------------------------------------------

#: Samples per pixel per axis in the brute-force reference.
REFERENCE_SAMPLES = 64


def _inside_ellipse(xs, ys, rect: Rect):
    a, b = rect.w / 2.0, rect.h / 2.0
    return ((xs - rect.x - a) / a) ** 2 + ((ys - rect.y - b) / b) ** 2 <= 1.0


def reference_coverage(rect: Rect, window: Rect, width: int):
    """Supersampled `E` and `E` less its erosion by the max-norm square of
    half-width `width`, written from the definition: a sample survives the
    erosion when all four corners of its square are inside (exact for a
    convex shape). Returns (solid, ring) in 0..1 over `window`."""
    n = REFERENCE_SAMPLES
    steps = (np.arange(n, dtype=np.float64) + 0.5) / n
    xs = (np.arange(window.w)[:, None] + window.x + steps[None, :]).reshape(-1)[None, :]
    ys = (np.arange(window.h)[:, None] + window.y + steps[None, :]).reshape(-1)[:, None]
    solid = _inside_ellipse(xs, ys, rect)
    eroded = solid.copy()
    for sx in (-width, width):
        for sy in (-width, width):
            eroded &= _inside_ellipse(xs + sx, ys + sy, rect)

    def down(mask):
        return mask.reshape(window.h, n, window.w, n).mean(axis=(1, 3))

    return down(solid), down(solid & ~eroded)


def _hard_ring(rect: Rect, width: int):
    return outline_of(ellipse_mask(rect), width)


@pytest.mark.parametrize(
    ("rect", "window", "width"),
    [
        (Rect(0, 0, 40, 9), None, 1),
        (Rect(0, 0, 40, 9), None, 3),
        (Rect(0, 0, 9, 40), None, 1),
        (Rect(0, 0, 64, 64), None, 4),
        (Rect(0, 0, 120, 20), None, 2),
        (Rect(-7, 3, 50, 21), Rect(0, 0, 30, 30), 2),
    ],
)
def test_ellipse_coverage_matches_the_supersampled_set(rect, window, width):
    window = rect if window is None else window
    ring, inner, _ = ellipse_coverage(rect, window, width)
    solid, expected_ring = reference_coverage(rect, window, width)
    # 16 sub-rows bound the vertical error at 1/32 of a pixel: well inside 9/255.
    assert np.abs(ring / 255.0 - expected_ring).max() <= 9 / 255
    total = (ring.astype(np.int32) + inner) / 255.0
    assert np.abs(total - solid).max() <= 9 / 255


def test_filled_coverage_is_the_solid_with_no_ring():
    rect = Rect(0, 0, 40, 9)
    ring, inner, _ = ellipse_coverage(rect, rect, 0)
    solid, _ = reference_coverage(rect, rect, 1)
    assert not ring.any()
    assert np.abs(inner / 255.0 - solid).max() <= 9 / 255


@pytest.mark.parametrize("width", [0, 1, 3])
def test_ellipse_coverage_is_window_independent(width):
    rect = Rect(5, -4, 47, 23)
    full_window = Rect(0, -10, 70, 40)
    ring, inner, partial = ellipse_coverage(rect, full_window, width)
    for window in (Rect(12, 0, 20, 9), Rect(0, -10, 70, 40), Rect(40, 10, 30, 10)):
        sub_ring, sub_inner, sub_partial = ellipse_coverage(rect, window, width)
        crop = Rect(window.x - full_window.x, window.y - full_window.y, window.w, window.h)
        assert np.array_equal(sub_ring, ring[crop.slices()])
        assert np.array_equal(sub_inner, inner[crop.slices()])
        between = ((sub_ring > 0) & (sub_ring < 255)) | ((sub_inner > 0) & (sub_inner < 255))
        assert sorted(sub_partial.tolist()) == np.flatnonzero(between).tolist()


def _sector_ratios(coverage, hard, rect: Rect, sectors=16):
    ys, xs = np.mgrid[0 : rect.h, 0 : rect.w]
    u = (xs + 0.5 - rect.w / 2) / (rect.w / 2)
    v = (ys + 0.5 - rect.h / 2) / (rect.h / 2)
    which = ((np.arctan2(v, u) + np.pi) / (2 * np.pi) * sectors).astype(int) % sectors
    ratios = []
    for sector in range(sectors):
        count = hard[which == sector].sum()
        if count:
            ratios.append(coverage[which == sector].sum() / 255.0 / count)
    return ratios


@pytest.mark.parametrize(
    ("w", "h", "width"), [(40, 9, 1), (120, 20, 2), (200, 30, 8)]
)
def test_the_ring_keeps_the_hard_rings_weight_all_the_way_round(w, h, width):
    """An inset-ellipse ring thins to about half weight at an eccentric
    ellipse's shoulders (0.47 to 0.58 here); this one does not."""
    rect = Rect(0, 0, w, h)
    ring, _, _ = ellipse_coverage(rect, rect, width)
    hard = _hard_ring(rect, width)
    assert 0.97 <= ring.sum() / 255.0 / hard.sum() <= 1.03
    ratios = _sector_ratios(ring, hard, rect)
    assert 0.95 <= min(ratios) and max(ratios) <= 1.35, ratios


@pytest.mark.parametrize(
    ("w", "h", "width"), [(40, 9, 1), (40, 9, 3), (64, 64, 4), (120, 20, 2), (200, 30, 8)]
)
def test_the_rings_half_threshold_is_the_hard_ring(w, h, width):
    """Measured over the union of the two, not the whole window, whose empty
    exterior would let a much worse ring pass."""
    rect = Rect(0, 0, w, h)
    ring, _, _ = ellipse_coverage(rect, rect, width)
    hard = _hard_ring(rect, width)
    soft = ring >= 128
    union = soft | hard
    assert (soft == hard)[union].mean() >= 0.97


@pytest.mark.parametrize(
    ("rect", "width"),
    [
        (Rect(0, 0, 40, 9), 1),
        (Rect(0, 0, 64, 64), 4),
        (Rect(0, 0, 1, 1), 1),
        (Rect(0, 0, 2, 7), 1),
        (Rect(0, 0, 7, 2), 3),
        (Rect(0, 0, 10, 10), 9),
        (Rect(0, 0, 13, 5), 0),
    ],
)
def test_ellipse_coverage_invariants(rect, width):
    ring, inner, partial = ellipse_coverage(rect, rect, width)
    assert ring.dtype == inner.dtype == np.uint8
    assert (ring.astype(np.int32) + inner <= 255).all()
    between = ((ring > 0) & (ring < 255)) | ((inner > 0) & (inner < 255))
    assert sorted(partial.tolist()) == np.flatnonzero(between).tolist()
    if 2 * width >= min(rect.w, rect.h) and width:
        assert not inner.any()


def test_ellipse_coverage_of_an_empty_window_is_empty():
    ring, inner, partial = ellipse_coverage(Rect(0, 0, 10, 10), Rect(50, 50, 5, 5), 2)
    assert not ring.any() and not inner.any() and partial.size == 0


# ----------------------------------------------------------------------
# Area-sampled polygon coverage
# ----------------------------------------------------------------------

#: Convex, reflex-vertexed and axis-aligned figures: the heart's cusp and the
#: stars' inner vertices are where a convex-only erosion goes wrong.
ORACLE_SHAPES = ("heart", "star_4", "star_5", "star_6", "triangle", "arrow_right", "cross")
ORACLE_CASES = [
    (Rect(0, 0, 17, 9), 1),
    (Rect(3, -5, 24, 24), 0),
    (Rect(-6, 2, 40, 31), 2),
    (Rect(5, 5, 30, 22), 3),
    (Rect(0, 0, 64, 50), 4),
]


@pytest.mark.parametrize("shape", ORACLE_SHAPES)
def test_polygon_coverage_matches_the_reference(shape):
    """Against a sampled square-meets-edge oracle at the same sub-rows. Worst
    measured is 1.7/255, all of it the oracle's 64 columns per pixel; a
    four-corner erosion in place of the blocked intervals misses by 100+."""
    failures = []
    for rect, width in ORACLE_CASES:
        if shape == "heart" and rect.w > 40:
            continue  # Its 256 edges cost a second a case at 64x50.
        points = shape_points(shape, rect)
        ring, inner, _ = polygon_coverage(points, rect, width)
        solid, expected_ring = reference_polygon_coverage(points, rect, width)
        total = (ring.astype(np.int32) + inner) / 255.0
        error = max(np.abs(ring / 255.0 - expected_ring).max(), np.abs(total - solid).max())
        if error > 2 / 255:
            failures.append((rect, width, round(error * 255, 1)))
    assert not failures


@pytest.mark.parametrize("width", [0, 2])
def test_an_inscribed_2048_gon_is_the_ellipse(width):
    """Two independent rasterisers agreeing: measured identical."""
    rect = Rect(0, 0, 120, 20)
    t = np.linspace(0, 2 * np.pi, 2048, endpoint=False)
    points = np.column_stack((60 * (1 + np.cos(t)), 10 * (1 + np.sin(t))))
    ring, inner, _ = polygon_coverage(points, rect, width)
    expected_ring, expected_inner, _ = ellipse_coverage(rect, rect, width)
    assert np.abs(ring.astype(np.int32) - expected_ring).max() <= 1
    assert np.abs(inner.astype(np.int32) - expected_inner).max() <= 1


@pytest.mark.parametrize("shape", ["star_5", "heart"])
@pytest.mark.parametrize("width", [0, 1, 3])
def test_polygon_coverage_is_window_independent(shape, width):
    """Byte-exact crops cutting the shape on each side, and ones at a negative
    origin: a shape dragged off the canvas is cropped."""
    points = shape_points(shape, Rect(5, -4, 47, 23))
    full = Rect(-10, -10, 80, 40)
    ring, inner, _ = polygon_coverage(points, full, width)
    for window in (
        Rect(12, 0, 20, 9),
        Rect(40, 10, 30, 10),
        Rect(-10, -10, 9, 40),
        Rect(-3, -6, 11, 7),
        Rect(30, 2, 40, 28),
        full,
    ):
        sub_ring, sub_inner, sub_partial = polygon_coverage(points, window, width)
        crop = Rect(window.x - full.x, window.y - full.y, window.w, window.h)
        assert np.array_equal(sub_ring, ring[crop.slices()]), window
        assert np.array_equal(sub_inner, inner[crop.slices()]), window
        between = ((sub_ring > 0) & (sub_ring < 255)) | ((sub_inner > 0) & (sub_inner < 255))
        assert sorted(sub_partial.tolist()) == np.flatnonzero(between).tolist()


#: Every figure Shapes anti-aliases through this function, snapped as it ships.
COVERAGE_SHAPES = [*SHAPE_UNIT_POLYGONS, "rounded_rectangle"]


def _soft_and_hard_rings(shape, w, h, width):
    rect = Rect(0, 0, w, h)
    points = shape_points(shape, rect)
    ring, _, _ = polygon_coverage(snapped_to_pixels(points), rect, width)
    return ring, outline_of(closed_polygon_mask(points, rect), width)


@pytest.mark.parametrize("shape", COVERAGE_SHAPES)
def test_the_polygon_ring_keeps_the_hard_rings_weight(shape):
    """Measured 0.94 (diamond, width 4) to 1.05 (heart) at boxes of 24 and up:
    a diagonal's lattice ring and its area ring differ a little either way.
    The half threshold is the coin flip a one-pixel diagonal ring makes, at
    worst 0.86 (six-point star, up and down arrows, width 1)."""
    failures = []
    for (w, h), width in product([(24, 24), (40, 31), (31, 40), (64, 50)], [1, 2, 4]):
        ring, hard = _soft_and_hard_rings(shape, w, h, width)
        weight = ring.sum() / 255.0 / hard.sum()
        soft = ring >= 128
        agreement = (soft == hard)[soft | hard].mean()
        if not (0.93 <= weight <= 1.06 and agreement >= 0.85):
            failures.append((w, h, width, round(weight, 3), round(agreement, 3)))
    assert not failures


@pytest.mark.parametrize(
    ("rect", "width"),
    [
        (Rect(0, 0, 40, 9), 1),
        (Rect(0, 0, 64, 64), 4),
        (Rect(0, 0, 1, 1), 1),
        (Rect(0, 0, 2, 7), 1),
        (Rect(0, 0, 7, 2), 3),
        (Rect(0, 0, 10, 10), 9),
        (Rect(0, 0, 13, 5), 0),
    ],
)
@pytest.mark.parametrize("shape", ["star_5", "heart", "cross", "triangle"])
def test_polygon_coverage_invariants(shape, rect, width):
    ring, inner, partial = polygon_coverage(shape_points(shape, rect), rect, width)
    assert ring.dtype == inner.dtype == np.uint8
    assert (ring.astype(np.int32) + inner <= 255).all()
    between = ((ring > 0) & (ring < 255)) | ((inner > 0) & (inner < 255))
    assert sorted(partial.tolist()) == np.flatnonzero(between).tolist()
    if 2 * width >= min(rect.w, rect.h) and width:
        assert not inner.any()
    if not width:
        assert not ring.any()


def test_polygon_coverage_of_an_empty_window_or_a_point_list_is_empty():
    star = shape_points("star_5", Rect(0, 0, 10, 10))
    for points, window in ((star, Rect(50, 50, 5, 5)), (star[:2], Rect(0, 0, 10, 10))):
        ring, inner, partial = polygon_coverage(points, window, 2)
        assert not ring.any() and not inner.any() and partial.size == 0


@pytest.mark.parametrize(
    ("shape", "axes"),
    [
        ("star_5", (1,)),
        ("star_6", (0, 1)),
        ("heart", (1,)),
        ("arrow_up", (1,)),
        ("diamond", (0, 1)),
    ],
)
def test_a_mirrored_shape_covers_its_mirror_within_a_step(shape, axes):
    """Each edge's crossings come from its own endpoints, so a mirror pair can
    round one step apart; never more."""
    for (w, h), width in product([(17, 17), (24, 31), (40, 40)], [0, 1, 3]):
        rect = Rect(0, 0, w, h)
        ring, inner, _ = polygon_coverage(
            snapped_to_pixels(shape_points(shape, rect)), rect, width
        )
        for axis in axes:
            for steps in (ring, inner):
                difference = np.abs(steps.astype(np.int32) - np.flip(steps, axis=axis))
                assert difference.max() <= 1, (w, h, width, axis)
