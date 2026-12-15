"""Zoom ladder and overscroll arithmetic. Pure Python: no Qt anywhere in
this file, matching the module it tests."""

import math
from fractions import Fraction

import pytest

from daubed.core.geometry import Point, Rect, Size, ring_pixel
from daubed.render.viewport import (
    ACTUAL_SIZE_INDEX,
    ANTS_WINDOW_MARGIN,
    ANTS_WINDOW_TILE,
    FRACTIONAL_STEPS,
    MAX_PIXEL_ASPECT,
    MIN_PIXEL_ASPECT,
    PIXEL_ASPECT_PRESETS,
    PIXEL_ASPECT_SQUARE,
    PIXEL_ASPECT_TALL,
    ZOOM_STEPS,
    ZoomLadder,
    axis_factors,
    cell_window,
    describe_pixel_aspect,
    displayed_size,
    largest_fitting,
    nearest_index,
    overscroll_margin,
    parse_pixel_aspect,
    parse_zoom_text,
    row_prescale,
    tile_origins,
    tiled_extent,
    trace_reduction,
)


def test_ladder_is_strictly_ascending():
    assert list(ZOOM_STEPS) == sorted(ZOOM_STEPS)
    assert len(set(ZOOM_STEPS)) == len(ZOOM_STEPS)


def test_ladder_ships_the_approved_steps():
    """The ladder was an approved open question (question 6, 'ship as
    proposed, unchanged'). Pinning it here means changing it is a deliberate
    act with a failing test attached, not a drive-by edit.

    Extended on 2026-08-14 after the first hands-on look: 3200% was not enough,
    so 40, 48 and 64 were added, then 9, 14, 28 and 56 for finer control high
    up. The zoomed-out half was then filled in the same way, taking the bottom
    from 1/16 to 1/32 and adding 1/24, 1/20, 1/10, 1/5, 2/5, 2/3 and 3/4.
    21 steps -> 36. Extended again on 2026-09-01, closing the 1/2 -> 1 -> 2
    gap with 1.25, 1.5 and 1.75 now that the nearest-vs-smoothed setting
    exists to render them: 36 steps -> 39. Extended the same day with 2.5 and
    3.5, closing the two next-largest gaps the same way: 39 steps -> 41.
    """
    assert len(ZOOM_STEPS) == 41
    assert ZOOM_STEPS[0] == 1 / 32
    assert ZOOM_STEPS[-1] == 64.0  # 6400%
    assert ZOOM_STEPS[ACTUAL_SIZE_INDEX] == 1.0


def test_every_step_at_or_above_one_to_one_is_an_integer_or_an_approved_fraction():
    """The property the ladder exists for, and the one that is strict, with a
    named exemption rather than a weakened rule.

    An integer scale maps every image pixel onto exactly N by N device pixels,
    which is what keeps sprite work crisp and evenly ruled. A fractional step
    above 1:1 renders periodic uneven cells (150% would be 2,1,2,1) unless
    something resamples it, which is what `daubed.ui.settings`'s
    `zoom_interpolation` setting does for exactly the steps in
    `FRACTIONAL_STEPS`, under its default and "smooth" modes. Under "nearest"
    those render uneven on purpose, the same trade forcing that setting made
    everywhere else.
    """
    for scale in ZOOM_STEPS:
        if scale >= 1.0 and scale not in FRACTIONAL_STEPS:
            assert float(scale).is_integer(), f"{scale} is not an integer"


def test_fractional_steps_are_the_five_approved_values():
    assert FRACTIONAL_STEPS == (1.25, 1.5, 1.75, 2.5, 3.5)
    for scale in FRACTIONAL_STEPS:
        assert scale in ZOOM_STEPS
        assert not float(scale).is_integer()


def test_every_step_below_one_to_one_is_a_small_rational():
    """Below 1:1 the rule is deliberately looser than "reciprocal integers".

    A p/q step maps q image pixels onto p device pixels exactly and repeats
    with period q. That costs nothing here because smoothing is already on
    below 1.0: pixels are being resampled either way, so per-cell evenness
    is not a property this range has or needs. Keeping the denominator small
    still bounds how long the repeat is.
    """
    for scale in ZOOM_STEPS:
        if scale >= 1.0:
            continue
        fraction = Fraction(scale).limit_denominator(64)
        assert abs(float(fraction) - scale) < 1e-12, f"{scale} is not a clean ratio"
        assert fraction.numerator <= 3, f"{scale} has numerator {fraction.numerator}"
        assert fraction.denominator <= 32, (
            f"{scale} has denominator {fraction.denominator}; the repeat period "
            "would be longer than the eye can track as regular"
        )


def test_default_position_is_actual_size():
    assert ZoomLadder().scale == 1.0


# ----------------------------------------------------------------------
# Stepping and clamping
# ----------------------------------------------------------------------


def test_stepping_walks_the_whole_ladder_in_both_directions():
    ladder = ZoomLadder(index=0)
    seen = [ladder.scale]
    while ladder.zoom_in():
        seen.append(ladder.scale)
    assert seen == list(ZOOM_STEPS)

    back = [ladder.scale]
    while ladder.zoom_out():
        back.append(ladder.scale)
    assert back == list(reversed(ZOOM_STEPS))


def test_clamps_at_both_ends_rather_than_returning_early():
    """An earlier prototype of this view `return`ed when
    already at the end, which makes the boundary step unreachable from an
    overshooting request. Clamping reaches it; returning early does not."""
    ladder = ZoomLadder(index=len(ZOOM_STEPS) - 3)
    assert ladder.step(99) is True
    assert ladder.at_maximum
    assert ladder.scale == ZOOM_STEPS[-1]
    assert ladder.step(99) is False  # now genuinely no-op

    assert ladder.step(-99) is True
    assert ladder.at_minimum
    assert ladder.scale == ZOOM_STEPS[0]
    assert ladder.step(-99) is False


def test_construction_out_of_range_clamps_rather_than_raising():
    assert ZoomLadder(index=-50).index == 0
    assert ZoomLadder(index=5000).index == len(ZOOM_STEPS) - 1


def test_step_reports_whether_anything_moved():
    ladder = ZoomLadder()
    assert ladder.step(0) is False
    assert ladder.step(1) is True
    assert ladder.set_index(ladder.index) is False


def test_to_actual_size():
    ladder = ZoomLadder(index=0)
    assert ladder.to_actual_size() is True
    assert ladder.scale == 1.0
    assert ladder.to_actual_size() is False


# ----------------------------------------------------------------------
# Snapping
# ----------------------------------------------------------------------


@pytest.mark.parametrize("scale", ZOOM_STEPS)
def test_nearest_index_is_exact_on_every_ladder_step(scale):
    assert ZOOM_STEPS[nearest_index(scale)] == scale


def test_nearest_index_clamps_outside_the_ladder():
    assert nearest_index(0.0001) == 0
    assert nearest_index(10_000.0) == len(ZOOM_STEPS) - 1


def test_nearest_index_measures_in_log_space():
    """0.75 -> 1.0 is the ladder's largest remaining gap (1.333x), now that
    2.5 and 3.5 have closed the two that used to be bigger. Linearly, the
    midpoint is 0.875, so a linear argmin sends 0.87 to 0.75. Log space
    disagrees: sqrt(0.75) ~= 0.866 is the exact geometric midpoint, and 0.87
    sits above it, so the perceptually-correct answer is 1.0."""
    assert math.isclose(math.sqrt(0.75), 0.86603, rel_tol=1e-4)
    assert ZOOM_STEPS[nearest_index(0.86)] == 0.75
    assert ZOOM_STEPS[nearest_index(0.87)] == 1.0


def test_set_nearest_moves_the_ladder():
    ladder = ZoomLadder()
    assert ladder.set_nearest(7.6) is True
    assert ladder.scale == 8.0


# ----------------------------------------------------------------------
# Typed zoom levels
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "scale"),
    [
        ("800", 8.0),
        ("800%", 8.0),
        (" 12.5 % ", 0.125),
        ("8x", 8.0),
        ("8X", 8.0),
        (" 0.5 x", 0.5),
        ("3.12%", 0.0312),
        ("100", 1.0),
        (".5x", 0.5),
    ],
)
def test_a_typed_zoom_level_reads_as_a_scale(text, scale):
    assert math.isclose(parse_zoom_text(text), scale)


@pytest.mark.parametrize(
    "text",
    [
        "", "   ", "%", "x", "0", "0%", "0x", "-50", "-50%", "abc", "50%%",
        "8x%", "1e3", "nan", "inf", "-inf", "nan%", "infx", "1" * 400,
        "1" * 308 + "x",
        "1.2.3", ".", "50 percent",
    ],
)
def test_anything_else_is_not_a_zoom_level(text):
    assert parse_zoom_text(text) is None


@pytest.mark.parametrize(
    ("text", "step"),
    [("333", 3.5), ("1", 1 / 32), ("10000", 64.0), ("800%", 8.0)],
)
def test_a_typed_level_snaps_onto_the_ladder(text, step):
    """Between steps it lands on the nearest; past either end, on that end."""
    assert ZOOM_STEPS[nearest_index(parse_zoom_text(text))] == step


# ----------------------------------------------------------------------
# Fit
# ----------------------------------------------------------------------


def test_largest_fitting_returns_a_ladder_index_that_really_fits():
    image, viewport = Size(100, 80), Size(640, 480)
    index = largest_fitting(image, viewport)
    scale = ZOOM_STEPS[index]
    assert image.w * scale <= viewport.w and image.h * scale <= viewport.h
    # ...and the next step up genuinely does not fit, or it is the top.
    if index < len(ZOOM_STEPS) - 1:
        bigger = ZOOM_STEPS[index + 1]
        assert image.w * bigger > viewport.w or image.h * bigger > viewport.h


@pytest.mark.parametrize(
    "image, viewport",
    [
        (Size(1, 1), Size(640, 480)),
        (Size(64, 64), Size(640, 480)),
        (Size(5000, 5000), Size(640, 480)),
        (Size(2048, 1536), Size(1100, 750)),
        (Size(320, 200), Size(321, 201)),
    ],
)
def test_largest_fitting_never_returns_a_step_that_overflows(image, viewport):
    scale = ZOOM_STEPS[largest_fitting(image, viewport)]
    assert image.w * scale <= viewport.w or scale == ZOOM_STEPS[0]
    assert image.h * scale <= viewport.h or scale == ZOOM_STEPS[0]


def test_the_bottom_of_the_ladder_shows_a_huge_canvas_whole():
    """1/16 was chosen so a 5000px canvas is viewable whole in a modest
    window. If the ladder's bottom ever stops satisfying that, this is where
    it shows up.

    Note this is *not* the same as claiming fit picks 1/16 for such an image:
    at 640x480 the largest fitting step is 1/12, because 5000/12 = 417 still
    fits in 480. The guarantee is that the bottom exists and is low enough.
    """
    assert 5000 * ZOOM_STEPS[0] <= 480
    fitted = ZOOM_STEPS[largest_fitting(Size(5000, 5000), Size(640, 480))]
    assert 5000 * fitted <= 480


def test_zero_extents_give_the_bottom_of_the_ladder():
    assert largest_fitting(Size(0, 0), Size(640, 480)) == 0
    assert largest_fitting(Size(64, 64), Size(0, 0)) == 0


# ----------------------------------------------------------------------
# Overscroll
# ----------------------------------------------------------------------


def test_overscroll_margin_is_the_viewport_in_scene_units():
    assert overscroll_margin(Size(400, 300), 1.0) == (400, 300)
    assert overscroll_margin(Size(400, 300), 2.0) == (200, 150)
    assert overscroll_margin(Size(400, 300), 0.5) == (800, 600)


def test_overscroll_margin_rounds_up():
    """Rounding down would leave the far corner a fraction of a pixel short of
    reachable, which is exactly the case the margin exists for."""
    assert overscroll_margin(Size(400, 300), 3.0) == (134, 100)
    assert 400 / 3.0 == pytest.approx(133.33, abs=0.01)


def test_overscroll_margin_is_always_at_least_one_scene_unit():
    """Even at the top of the ladder the margin must not collapse to zero, or
    the image would be pinned with no room to scroll past its edge."""
    for scale in ZOOM_STEPS:
        mx, my = overscroll_margin(Size(400, 300), scale)
        assert mx >= 1 and my >= 1


def test_overscroll_margin_shrinks_as_scale_grows():
    """Documented behaviour with a measured consequence, see the module
    docstring and the step 1 spike result. Pinned so the shrinking is a stated
    property rather than a surprise to whoever next debugs the anchor."""
    margins = [overscroll_margin(Size(400, 300), s)[0] for s in ZOOM_STEPS]
    assert margins == sorted(margins, reverse=True)


def test_overscroll_margin_rejects_a_non_positive_scale():
    with pytest.raises(ValueError, match="positive"):
        overscroll_margin(Size(400, 300), 0.0)


# ----------------------------------------------------------------------
# Pixel aspect
# ----------------------------------------------------------------------


def test_the_tall_aspect_is_a_320x200_mode_on_a_4_by_3_screen():
    # 320 columns span 4 screen units and 200 rows span 3.
    assert PIXEL_ASPECT_TALL == Fraction(3, 200) / Fraction(4, 320)
    assert PIXEL_ASPECT_SQUARE == 1


def test_the_displayed_size_stretches_the_height_alone_and_rounds_up():
    assert displayed_size(Size(320, 200), PIXEL_ASPECT_TALL) == Size(320, 240)
    assert displayed_size(Size(64, 41), PIXEL_ASPECT_TALL) == Size(64, 50)
    assert displayed_size(Size(320, 200)) == Size(320, 200)


def test_a_tall_view_fits_on_the_displayed_size():
    """5x square fits 320x200 into 1600x1100 as 1600x1000; tall, 5x would be
    1200 high, so the fit drops to 4x (1280x960)."""
    viewport = Size(1600, 1100)
    square = largest_fitting(displayed_size(Size(320, 200)), viewport)
    tall = largest_fitting(displayed_size(Size(320, 200), PIXEL_ASPECT_TALL), viewport)
    assert ZOOM_STEPS[square] == 5.0
    assert ZOOM_STEPS[tall] == 4.0


def test_the_vertical_overscroll_margin_follows_the_aspect():
    assert overscroll_margin(Size(400, 480), 4.0, PIXEL_ASPECT_TALL) == (100, 100)
    assert overscroll_margin(Size(400, 480), 4.0) == (100, 120)


def test_overscroll_margin_rejects_a_non_positive_aspect():
    with pytest.raises(ValueError, match="positive"):
        overscroll_margin(Size(400, 300), 1.0, Fraction(0))


def test_the_zoom_names_the_short_side_of_the_pixel():
    assert axis_factors(PIXEL_ASPECT_TALL) == (1, Fraction(6, 5))
    assert axis_factors(Fraction(3, 5)) == (Fraction(5, 3), 1)
    assert axis_factors(PIXEL_ASPECT_SQUARE) == (1, 1)
    for preset in PIXEL_ASPECT_PRESETS:
        assert min(axis_factors(preset.aspect)) == 1
    with pytest.raises(ValueError, match="positive"):
        axis_factors(Fraction(-1, 2))


def test_the_displayed_size_stretches_the_width_of_a_wide_pixel():
    assert displayed_size(Size(160, 200), Fraction(3, 5)) == Size(267, 200)


def test_a_wide_view_fits_on_the_displayed_size():
    """320x100 at 3/5 is 534 wide at 100%: 2.5x is 1335, 3x would be 1602.
    Square, 4x is 1280. The viewport is 1590 rather than 1600 because at 1600
    the exact width at 3x is 1600 and the rounded-up 534 makes it 1602, one
    step lost at an exact boundary; the test stays off it."""
    viewport = Size(1590, 1100)
    square = largest_fitting(displayed_size(Size(320, 100)), viewport)
    wide = largest_fitting(displayed_size(Size(320, 100), Fraction(3, 5)), viewport)
    assert ZOOM_STEPS[square] == 4.0
    assert ZOOM_STEPS[wide] == 2.5


def test_the_horizontal_overscroll_margin_follows_a_wide_aspect():
    assert overscroll_margin(Size(490, 490), 4.0, Fraction(3, 5)) == (74, 123)
    assert overscroll_margin(Size(490, 490), 4.0) == (123, 123)


def test_the_presets_are_each_modes_pixel_on_a_4_by_3_screen():
    for preset in PIXEL_ASPECT_PRESETS:
        columns, rows = (int(n) for n in preset.mode.split(" ")[0].split("x"))
        assert preset.aspect == Fraction(3, rows) / Fraction(4, columns)
    assert PIXEL_ASPECT_PRESETS[0].aspect == PIXEL_ASPECT_TALL


@pytest.mark.parametrize(
    "aspect, expected",
    [
        (PIXEL_ASPECT_TALL, "1.2 tall"),
        (Fraction(6, 7), "1.17 wide"),
        (Fraction(3, 5), "1.67 wide"),
        (Fraction(4, 15), "3.75 wide"),
        (Fraction(2), "2 tall"),
        (PIXEL_ASPECT_SQUARE, ""),
    ],
)
def test_a_pixel_aspect_is_described_by_its_long_side(aspect, expected):
    assert describe_pixel_aspect(aspect) == expected


@pytest.mark.parametrize(
    "text",
    ["1", "0", "6/0", "-6/5", "9/2", "x", "", "1/5", "1.2", " 6/5", "1000/999", "1e100000000"],
)
def test_parse_pixel_aspect_refuses_what_the_view_would_not_show(text):
    """The exponent case hangs in `Fraction` if it ever reaches it."""
    assert parse_pixel_aspect(text) is None


def test_parse_pixel_aspect_round_trips_every_preset_and_the_range_ends():
    for preset in PIXEL_ASPECT_PRESETS:
        assert parse_pixel_aspect(str(preset.aspect)) == preset.aspect
    assert parse_pixel_aspect(str(MIN_PIXEL_ASPECT)) == MIN_PIXEL_ASPECT
    assert parse_pixel_aspect(str(MAX_PIXEL_ASPECT)) == MAX_PIXEL_ASPECT


@pytest.mark.parametrize(
    "device_sy, expected",
    [(4.8, 5), (6.0, None), (9.6, 10), (3.6, 4), (1.2, 2), (2.4, 3), (5.0, None)],
)
def test_row_prescale_is_none_when_rows_are_already_whole(device_sy, expected):
    assert row_prescale(device_sy) == expected


def test_row_prescale_treats_float_noise_as_whole():
    """5x tall at dpr 1 is `5 * 1.2`, which floats can hand over as
    6.000000000000001; that is a whole row height, not a 7-row enlargement."""
    assert row_prescale(5.0 * float(PIXEL_ASPECT_TALL)) is None
    assert row_prescale(6.0 + 1e-12) is None


# ----------------------------------------------------------------------
# Overlay windows
# ----------------------------------------------------------------------


def test_a_cell_window_rounds_outward_rather_than_truncating():
    """`int()` truncates toward zero, so it drops the cell a rectangle
    actually touches on the negative side. The canvas overscroll margin makes
    negative scene coordinates reachable, so this is a real case rather than a
    defensive one."""
    bounds = Rect(-10, -10, 40, 40)
    window = cell_window(-0.5, -0.5, 2.5, 2.5, bounds)
    assert (window.x, window.y) == (-1, -1)
    assert (window.x + window.w, window.y + window.h) == (3, 3)


def test_a_cell_window_is_clipped_to_the_bounds_it_is_asked_about():
    bounds = Rect(0, 0, 8, 8)
    window = cell_window(-5.0, -5.0, 100.0, 100.0, bounds)
    assert window == bounds


def test_a_cell_window_that_misses_the_bounds_is_empty():
    window = cell_window(50.0, 50.0, 60.0, 60.0, Rect(0, 0, 8, 8))
    assert window.w == 0 or window.h == 0


def test_the_margin_grows_the_window_before_the_tile_quantises_it():
    """Order matters. Quantising first and growing after would put the seam
    back on a tile line, which is the thing the margin exists to move off
    screen."""
    bounds = Rect(0, 0, 4096, 4096)
    plain = cell_window(300.0, 300.0, 400.0, 400.0, bounds)
    grown = cell_window(300.0, 300.0, 400.0, 400.0, bounds, margin=ANTS_WINDOW_MARGIN)
    tiled = cell_window(
        300.0,
        300.0,
        400.0,
        400.0,
        bounds,
        margin=ANTS_WINDOW_MARGIN,
        tile=ANTS_WINDOW_TILE,
    )
    assert (plain.x, plain.y) == (300, 300)
    assert (grown.x, grown.y) == (300 - ANTS_WINDOW_MARGIN, 300 - ANTS_WINDOW_MARGIN)
    # 292 floors to 256; 408 ceilings to 512.
    assert (tiled.x, tiled.y) == (256, 256)
    assert (tiled.x + tiled.w, tiled.y + tiled.h) == (512, 512)


def test_a_pan_inside_one_tile_gives_the_same_window():
    """What the tile quantum is for: the traced path's cache key only moves
    when a pan crosses a tile line, so an ordinary scroll reuses it."""
    bounds = Rect(0, 0, 4096, 4096)
    first = cell_window(
        300.0,
        300.0,
        400.0,
        400.0,
        bounds,
        margin=ANTS_WINDOW_MARGIN,
        tile=ANTS_WINDOW_TILE,
    )
    second = cell_window(
        310.0,
        305.0,
        410.0,
        405.0,
        bounds,
        margin=ANTS_WINDOW_MARGIN,
        tile=ANTS_WINDOW_TILE,
    )
    assert first == second


@pytest.mark.parametrize("size", [1024, 5000])
def test_the_window_is_bounded_by_the_viewport_not_the_document(size):
    """The invariant the whole overlay change is built toward: what the band
    costs per repaint depends on how much is on screen, not on how big the
    document is or how ragged the mask is.

    Pinned here rather than on a render, because through the widget it would be
    either a timing test (a flake) or a cell-count seam that does not exist.
    """
    bounds = Rect(0, 0, size, size)
    # A 1000x800 viewport at 1:1, somewhere in the middle of the document.
    window = cell_window(
        400.0,
        400.0,
        1400.0,
        1200.0,
        bounds,
        margin=ANTS_WINDOW_MARGIN,
        tile=ANTS_WINDOW_TILE,
    )
    assert window.w * window.h <= 4 * 1000 * 800


@pytest.mark.parametrize("scale", [1.0, 2.0, 4.0, 8.0, 16.0])
def test_no_reduction_at_or_above_one_to_one(scale):
    """Sprite work lives at 400-800%, so the reduction must be incapable of
    reaching it."""
    assert trace_reduction(scale) == 1


@pytest.mark.parametrize(
    ("scale", "expected"), [(0.5, 2), (0.25, 4), (1 / 32, 32), (2 / 3, 2)]
)
def test_the_reduction_covers_the_cells_one_device_pixel_stands_for(scale, expected):
    assert trace_reduction(scale) == expected


# ----------------------------------------------------------------------
# Tile copy ring geometry
# ----------------------------------------------------------------------


def test_the_tiled_extent_surrounds_the_image_with_one_ring():
    assert tiled_extent(Size(128, 96)) == Rect(-128, -96, 384, 288)


def test_the_tiled_extent_corners_are_the_outer_copies_own_corners():
    """The ring is copies of the document, so the extent's corners have to be
    the top-left of the north-west copy and the bottom-right of the south-east
    one, exactly."""
    extent = tiled_extent(Size(64, 48))
    assert (extent.x, extent.y) == (-64, -48)
    assert (extent.right, extent.bottom) == (128, 96)


def test_an_empty_size_tiles_to_the_plain_image_rect():
    """Nothing to ring, and a negative origin around nothing would push the
    scene rect out for a document that is not there."""
    assert tiled_extent(Size(0, 0)) == Rect(0, 0, 0, 0)
    assert tiled_extent(Size(0, 32)) == Rect(0, 0, 0, 32)


def test_two_rings_span_five_documents():
    assert tiled_extent(Size(10, 20), rings=2) == Rect(-20, -40, 50, 100)


def test_one_ring_gives_nine_origins_with_the_document_first():
    origins = tile_origins(Size(16, 8))
    assert len(origins) == 9
    assert origins[0] == (0, 0)
    assert set(origins) == {(x, y) for x in (-16, 0, 16) for y in (-8, 0, 8)}


def test_one_axis_rings_the_image_along_that_axis_only():
    """Horizontal is a 1x3 row, Vertical a 3x1 column, neither the image
    alone; the origins cover the same cells, the document first."""
    size = Size(16, 8)
    assert tiled_extent(size, axes=(True, False)) == Rect(-16, 0, 48, 8)
    assert tiled_extent(size, axes=(False, True)) == Rect(0, -8, 16, 24)
    assert tiled_extent(size, axes=(False, False)) == Rect(0, 0, 16, 8)
    assert tile_origins(size, axes=(True, False)) == ((0, 0), (-16, 0), (16, 0))
    assert tile_origins(size, axes=(False, True)) == ((0, 0), (0, -8), (0, 8))
    assert tile_origins(size, axes=(False, False)) == ((0, 0),)


def test_two_rings_give_twenty_five_origins():
    origins = tile_origins(Size(4, 4), rings=2)
    assert len(origins) == 25
    assert origins[0] == (0, 0)
    assert len(set(origins)) == 25


def test_an_empty_size_has_the_origin_alone():
    assert tile_origins(Size(0, 0)) == ((0, 0),)


def test_every_origin_lies_inside_the_tiled_extent():
    """The two are one shape described twice: an origin outside the extent
    would paint a copy Qt was told the item would never reach."""
    size = Size(37, 23)
    extent = tiled_extent(size)
    for x, y in tile_origins(size):
        assert extent.x <= x and x + size.w <= extent.right
        assert extent.y <= y and y + size.h <= extent.bottom


@pytest.mark.parametrize("size", [Size(5, 3), Size(1, 4), Size(0, 3)])
@pytest.mark.parametrize("rings", [1, 2])
def test_a_ring_pixel_exists_exactly_over_the_tiled_extent(size, rings):
    """`ring_pixel` lives in `core/` so the eyedropper can reach it, which
    makes it a second statement of the extent drawn here; the two must agree
    on every point, a step past the edge included."""
    extent = tiled_extent(size, rings)
    reach = (rings + 2) * max(size.w, size.h, 1)
    wrong = [
        (x, y)
        for y in range(-reach, reach)
        for x in range(-reach, reach)
        if (ring_pixel(x, y, size, rings) is not None) != extent.contains(Point(x, y))
    ]
    assert wrong == []
