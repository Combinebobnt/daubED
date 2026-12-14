"""Text styling as pure functions: outline, shadow and glow pass geometry,
the hollow knockout and the truecolour stack, on synthetic glyph coverage.

Qt-free and font-free: every glyph here is a hand-built coverage array, so a
result depends on the styling alone, never on what a font rasterises.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.geometry import Point
from daubed.ops.morphology import dilate_mask, dilate_mask_cross
from daubed.tools.text_style import (
    CORNERS_ROUND,
    CORNERS_SQUARE,
    OPTION_DEFAULTS,
    PASS_FILL,
    PASS_GLOW,
    PASS_OUTLINE,
    PASS_SHADOW,
    POSITION_CENTRE,
    POSITION_INSIDE,
    POSITION_OUTSIDE,
    Paint,
    TextStyle,
    blur_coverage,
    coverage_u8,
    knockout,
    stack,
    style,
)

FILL = Paint.rgba((200, 0, 0, 255))
OUTLINE = Paint.rgba((0, 0, 200, 255))
SHADOW = Paint.rgba((0, 0, 0, 255))
GLOW = Paint.rgba((255, 255, 0, 255))
CLEAR = Paint.rgba((10, 20, 30, 0))

#: Where the anchor sits on the test canvas, far enough in for every reach used here.
ANCHOR = 40
CANVAS = 120


def _style(**values) -> TextStyle:
    paints = {
        "fill_paint": FILL,
        "outline_paint": OUTLINE,
        "shadow_paint": SHADOW,
        "glow_paint": GLOW,
    }
    paints.update({key: values.pop(key) for key in list(values) if key.endswith("_paint")})
    return TextStyle(**paints, **values)


def _square(side: int = 10) -> np.ndarray:
    """A hard glyph: a solid square, float 0..1 as the glyph render returns it."""
    return np.ones((side, side), dtype=np.float32)


def _on_canvas(array: np.ndarray, at: Point) -> np.ndarray:
    """`array` placed with its top-left `at` the anchor's offset on a blank canvas."""
    canvas = np.zeros((CANVAS, CANVAS), dtype=array.dtype)
    y, x = ANCHOR + at.y, ANCHOR + at.x
    canvas[y : y + array.shape[0], x : x + array.shape[1]] = array
    return canvas


def _pass(styled, name) -> np.ndarray:
    """Pass `name` of `styled` on the canvas, zeros when it is absent."""
    for layer in styled.passes:
        if layer.name == name:
            return _on_canvas(layer.coverage, styled.offset)
    return np.zeros((CANVAS, CANVAS), dtype=np.uint8)


def _names(styled) -> tuple[str, ...]:
    return tuple(layer.name for layer in styled.passes)


def _glyph(coverage, offset=Point(0, 0)) -> np.ndarray:
    return _on_canvas(coverage, offset) > 0


# ----------------------------------------------------------------------
# Outline geometry
# ----------------------------------------------------------------------


def test_a_round_width_one_outline_is_the_four_neighbour_ring():
    glyph = np.zeros((6, 7), dtype=np.float32)
    glyph[1:5, 2:4] = 1.0
    glyph[3, 4:6] = 1.0
    styled = style(glyph, Point(0, 0), _style(outline=True, outline_corners=CORNERS_ROUND))

    inked = _glyph(glyph)
    ring = (_pass(styled, PASS_OUTLINE) == 255) & (_pass(styled, PASS_FILL) == 0)
    np.testing.assert_array_equal(ring, dilate_mask_cross(inked, 1) & ~inked)
    np.testing.assert_array_equal(_pass(styled, PASS_OUTLINE) > 0, dilate_mask_cross(inked, 1))


def test_a_square_width_one_outline_adds_the_diagonals():
    glyph = np.zeros((6, 7), dtype=np.float32)
    glyph[1:5, 2:4] = 1.0
    glyph[3, 4:6] = 1.0
    styled = style(glyph, Point(0, 0), _style(outline=True, outline_corners=CORNERS_SQUARE))

    inked = _glyph(glyph)
    square = dilate_mask(inked, width=3, height=3)
    np.testing.assert_array_equal(_pass(styled, PASS_OUTLINE) > 0, square)
    diagonals = square & ~dilate_mask_cross(inked, 1)
    assert diagonals.any()


@pytest.mark.parametrize("corners", [CORNERS_SQUARE, CORNERS_ROUND])
@pytest.mark.parametrize(
    "position,outward,inward",
    [(POSITION_OUTSIDE, 3, 0), (POSITION_INSIDE, 0, 3), (POSITION_CENTRE, 2, 1)],
)
def test_outline_band_widths_on_a_hard_square(position, outward, inward, corners):
    styled = style(
        _square(10),
        Point(0, 0),
        _style(
            outline=True,
            outline_width=3,
            outline_position=position,
            outline_corners=corners,
        ),
    )
    fill = _pass(styled, PASS_FILL)
    expected_fill = np.zeros_like(fill)
    expected_fill[
        ANCHOR + inward : ANCHOR + 10 - inward, ANCHOR + inward : ANCHOR + 10 - inward
    ] = 255
    # A square eroded by a disc or a square is the same square, shrunk.
    np.testing.assert_array_equal(fill, expected_fill)

    outline = _pass(styled, PASS_OUTLINE) > 0
    low, high = ANCHOR - outward, ANCHOR + 10 + outward
    # Along each side's middle the band reaches exactly `outward` out.
    middle = ANCHOR + 5
    assert outline[middle, low] and not outline[middle, low - 1]
    assert outline[middle, high - 1] and not outline[middle, high]
    assert outline[low, middle] and not outline[low - 1, middle]
    if corners == CORNERS_SQUARE:
        expected = np.zeros_like(outline)
        expected[low:high, low:high] = True
        np.testing.assert_array_equal(outline, expected)


def test_hard_input_stays_exactly_zero_or_full_through_every_outline():
    rng = np.random.default_rng(7)
    glyph = (rng.random((12, 15)) < 0.45).astype(np.float32)
    for position in (POSITION_OUTSIDE, POSITION_CENTRE, POSITION_INSIDE):
        for corners in (CORNERS_SQUARE, CORNERS_ROUND):
            for width in (1, 2, 4):
                styled = style(
                    glyph,
                    Point(0, 0),
                    _style(
                        outline=True,
                        outline_width=width,
                        outline_position=position,
                        outline_corners=corners,
                        shadow=True,
                        shadow_x=3,
                        shadow_y=1,
                    ),
                )
                for layer in styled.passes:
                    assert set(np.unique(layer.coverage)) <= {0, 255}, (position, corners, width)


def test_anti_aliased_input_keeps_its_partial_edge_under_an_outside_outline():
    glyph = np.zeros((5, 5), dtype=np.float32)
    glyph[1:4, 1:4] = 1.0
    glyph[2, 0] = 100 / 255
    styled = style(glyph, Point(0, 0), _style(outline=True))
    fill = _pass(styled, PASS_FILL)
    assert fill[ANCHOR + 2, ANCHOR] == 100
    # Drawn under the glyph, the outline is full where the glyph is.
    assert _pass(styled, PASS_OUTLINE)[ANCHOR + 2, ANCHOR + 2] == 255


# ----------------------------------------------------------------------
# Shadow and glow
# ----------------------------------------------------------------------


def test_the_shadow_moves_by_its_offset_x_right_and_y_down():
    glyph = np.ones((1, 1), dtype=np.float32)
    styled = style(glyph, Point(0, 0), _style(shadow=True, shadow_x=3, shadow_y=-2))
    assert _names(styled) == (PASS_SHADOW, PASS_FILL)
    shadow = np.argwhere(_pass(styled, PASS_SHADOW) > 0)
    np.testing.assert_array_equal(shadow, [[ANCHOR - 2, ANCHOR + 3]])
    assert styled.offset == Point(0, -2)


def test_the_shadow_is_cast_from_the_outlined_shape():
    glyph = np.zeros((5, 5), dtype=np.float32)
    glyph[1:4, 2] = 1.0
    styled = style(glyph, Point(4, -3), _style(outline=True, shadow=True, shadow_x=5, shadow_y=0))
    assert _names(styled) == (PASS_SHADOW, PASS_OUTLINE, PASS_FILL)
    outline = _pass(styled, PASS_OUTLINE)
    np.testing.assert_array_equal(_pass(styled, PASS_SHADOW), np.roll(outline, 5, axis=1))


def test_shadow_opacity_scales_its_coverage():
    styled = style(_square(4), Point(0, 0), _style(shadow=True, shadow_opacity=50))
    shadow = _pass(styled, PASS_SHADOW)
    assert set(np.unique(shadow)) == {0, 128}


def test_the_glow_spreads_then_blurs_around_the_glyph():
    glyph = np.zeros((3, 3), dtype=np.float32)
    glyph[1, 1] = 1.0
    styled = style(glyph, Point(0, 0), _style(glow=True, glow_spread=2, glow_radius=3))
    assert _names(styled) == (PASS_GLOW, PASS_FILL)
    glow = _pass(styled, PASS_GLOW)
    centre = (ANCHOR + 1, ANCHOR + 1)
    # Past the spread disc, softening outward, nothing past spread plus radius.
    assert glow[centre] > glow[centre[0], centre[1] + 3] > glow[centre[0], centre[1] + 4] > 0
    ys, xs = np.nonzero(glow)
    assert max(abs(ys - centre[0]).max(), abs(xs - centre[1]).max()) <= 5


def _blur_subject(name: str) -> np.ndarray:
    from daubed.core import text_render

    if name == "block":
        block = np.zeros((90, 140), dtype=np.uint8)
        block[10:80, 10:130] = 255
        return block
    wording, size = ("The quick brown foxy", 256) if name == "line" else ("Shadow & Glow", 64)
    coverage, _ = text_render.render(
        wording, text_render.BUILTIN_FACE, size, rendering="smooth" if name == "aa" else "hard"
    )
    return np.pad(coverage_u8(coverage), 2)


@pytest.mark.parametrize(
    "subject,radius",
    [
        (subject, radius)
        for subject in ("hard", "aa", "block")
        for radius in (3, 8, 15, 16, 17, 23, 24, 31, 32)
    ]
    + [("line", 32)],
)
def test_blur_coverage_stays_within_three_levels_of_the_exact_blur(subject, radius):
    """The float32 blur, and from radius 16 the downsampled one, against the
    Blur effect's exact float64 separable Gaussian: rendered glyphs, a solid
    block, and a 256 px line (the worst measured, 3 levels at radius 32). A
    bound rather than exact values: the downsampled blur is an approximation.
    Revert: keep a reduced radius of 4 instead of 8 (red)."""
    from daubed.ops.blur import gaussian_weights
    from daubed.ops.kernel import separable

    glyph = _blur_subject(subject)
    exact = separable(gaussian_weights(radius))(np.pad(glyph, radius)[:, :, None])[:, :, 0]
    blurred = blur_coverage(glyph, radius)
    assert blurred.shape == exact.shape and blurred.dtype == np.uint8
    error = np.abs(blurred.astype(int) - exact.astype(int))
    assert error.max() <= 3, (radius, int(error.max()))
    assert error.mean() < 0.5, (radius, float(error.mean()))


def test_blur_coverage_grows_by_its_radius_and_keeps_the_mass():
    coverage = np.zeros((5, 5), dtype=np.uint8)
    coverage[2, 2] = 255
    assert np.array_equal(blur_coverage(coverage, 0), coverage)
    blurred = blur_coverage(coverage, 3)
    assert blurred.shape == (11, 11) and blurred.dtype == np.uint8
    np.testing.assert_array_equal(blurred, blurred[::-1, ::-1])
    np.testing.assert_array_equal(blurred, blurred.T)
    assert abs(int(blurred.sum()) - 255) <= 20


# ----------------------------------------------------------------------
# Dropped passes, styled or not, the crop
# ----------------------------------------------------------------------


def test_text_with_no_style_on_is_unstyled():
    assert style(_square(), Point(0, 0), _style()) is None


def test_a_transparent_outline_is_dropped_and_leaves_the_text_unstyled():
    assert style(_square(), Point(0, 0), _style(outline=True, outline_paint=CLEAR)) is None


def test_a_transparent_palette_index_is_dropped_like_a_clear_colour():
    alphas = np.full(256, 255, dtype=np.uint8)
    alphas[5] = 0
    styled_style = _style(
        fill_paint=Paint.index(9, alphas),
        outline=True,
        outline_paint=Paint.index(5, alphas),
    )
    assert style(_square(), Point(0, 0), styled_style) is None


def test_a_transparent_pass_drops_out_of_a_styled_block():
    styled = style(
        _square(),
        Point(0, 0),
        _style(
            outline=True,
            outline_paint=CLEAR,
            outline_position=POSITION_INSIDE,
            outline_width=3,
            shadow=True,
        ),
    )
    assert _names(styled) == (PASS_SHADOW, PASS_FILL)
    # A dropped Inside outline does not erode the fill either.
    np.testing.assert_array_equal(_pass(styled, PASS_FILL) > 0, _glyph(_square()))


def test_a_zero_opacity_shadow_alone_leaves_the_text_unstyled():
    assert style(_square(), Point(0, 0), _style(shadow=True, shadow_opacity=0)) is None


def test_the_block_is_cropped_to_the_union_of_what_lands():
    styled = style(_square(4), Point(7, 9), _style(shadow=True, shadow_x=-30, shadow_y=-7))
    assert styled.offset == Point(7 - 30, 9 - 7)
    assert styled.shape == (4 + 7, 4 + 30)
    for layer in styled.passes:
        assert layer.coverage.shape == styled.shape
    union = styled.union > 0
    assert union[0].any() and union[-1].any() and union[:, 0].any() and union[:, -1].any()
    np.testing.assert_array_equal(
        styled.union, np.maximum(*(layer.coverage for layer in styled.passes))
    )


def test_a_blurred_glow_is_cropped_where_its_tail_rounds_to_nothing():
    styled = style(_square(2), Point(0, 0), _style(glow=True, glow_spread=0, glow_radius=8))
    union = styled.union > 0
    assert union[0].any() and union[-1].any() and union[:, 0].any() and union[:, -1].any()


# ----------------------------------------------------------------------
# Hollow text
# ----------------------------------------------------------------------


def test_hollow_text_knocks_the_glyph_out_of_every_pass_below():
    """A clear fill drops its pass and cuts the glyph out of the outline and
    the shadow, so the interior keeps the layer's own pixels."""
    values = dict(outline=True, outline_width=2, shadow=True, shadow_x=3, shadow_y=3)
    styled = style(_square(10), Point(0, 0), _style(fill_paint=CLEAR, **values))
    solid = style(_square(10), Point(0, 0), _style(**values))
    assert styled.hollow and not solid.hollow
    assert _names(styled) == (PASS_SHADOW, PASS_OUTLINE)
    inked = _glyph(_square(10))
    for name in (PASS_SHADOW, PASS_OUTLINE):
        hollow, kept = _pass(styled, name), _pass(solid, name)
        assert kept[inked].any() and not hollow[inked].any(), name
        np.testing.assert_array_equal(hollow[~inked], kept[~inked])


def test_a_clear_fill_with_no_style_stays_unstyled():
    assert style(_square(), Point(0, 0), _style(fill_paint=CLEAR)) is None


def test_the_knockout_scales_by_what_the_fill_leaves():
    coverage = np.array([[200, 255, 255, 0]], dtype=np.uint8)
    fill = np.array([[100, 255, 0, 255]], dtype=np.uint8)
    np.testing.assert_array_equal(knockout(coverage, fill), [[122, 0, 255, 0]])


# ----------------------------------------------------------------------
# The truecolour stack
# ----------------------------------------------------------------------


def test_a_feathered_selection_scales_the_stack_once():
    """Two full passes at half selection land half, not the 0.75 that
    scaling each pass before stacking gives."""
    full = np.full((2, 3), 255, dtype=np.uint8)
    selection = np.full((2, 3), 128, dtype=np.uint8)
    stacked = stack((full, full), ((0, 0, 200, 255), (200, 0, 0, 255)), selection)
    assert (stacked.source()[..., 3] == 128).all()
    assert (stacked.coverage() == 128).all()
    assert (stacked.colour()[..., 3] == 255).all()
    assert (stacked.source()[..., :3] == (200, 0, 0)).all()


def test_the_union_is_one_minus_the_product_of_what_each_pass_leaves():
    a = np.array([[128, 0, 64]], dtype=np.uint8)
    b = np.array([[64, 0, 255]], dtype=np.uint8)
    stacked = stack((a, b), ((0, 0, 0, 255), (255, 255, 255, 255)))
    expected = 1 - (1 - a / 255) * (1 - b / 255)
    np.testing.assert_array_equal(stacked.coverage(), np.rint(expected * 255).astype(np.uint8))
    assert stacked.source()[0, 1, 3] == 0 and stacked.colour()[0, 1, 3] == 0


def test_hard_opaque_text_stacks_to_its_own_colours_verbatim():
    outline = np.array([[255, 255]], dtype=np.uint8)
    fill = np.array([[0, 255]], dtype=np.uint8)
    stacked = stack((outline, fill), (OUTLINE.value, FILL.value))
    np.testing.assert_array_equal(stacked.colour(), [[OUTLINE.value, FILL.value]])
    np.testing.assert_array_equal(stacked.coverage(), [[255, 255]])


def test_a_translucent_fill_shows_the_outline_through_it():
    full = np.full((1, 1), 255, dtype=np.uint8)
    stacked = stack((full, full), ((0, 0, 200, 255), (200, 0, 0, 128)))
    colour = stacked.colour()[0, 0]
    assert colour[3] == 255
    np.testing.assert_allclose(colour[:3], (200 * 128 / 255, 0, 200 * (1 - 128 / 255)), atol=1)


def test_a_per_pixel_colour_stacks_as_the_same_flat_colour():
    rng = np.random.default_rng(3)
    a = rng.integers(0, 256, (4, 5), dtype=np.uint8)
    b = rng.integers(0, 256, (4, 5), dtype=np.uint8)
    flat = stack((a, b), ((10, 20, 30, 255), (200, 100, 50, 180)))
    per_pixel = np.broadcast_to(np.array((200, 100, 50, 180), dtype=np.uint8), (4, 5, 4))
    varied = stack((a, b), ((10, 20, 30, 255), per_pixel))
    np.testing.assert_array_equal(flat.source(), varied.source())
    np.testing.assert_array_equal(flat.colour(), varied.colour())


def test_the_stack_refuses_a_float_selection():
    full = np.full((1, 1), 255, dtype=np.uint8)
    with pytest.raises(TypeError):
        stack((full,), ((0, 0, 0, 255),), np.ones((1, 1), dtype=np.float32))


# ----------------------------------------------------------------------
# From a tool's options
# ----------------------------------------------------------------------


def test_from_options_reads_every_style_option():
    stored = {
        **OPTION_DEFAULTS,
        "outline": True,
        "outline_width": 4,
        "outline_position": POSITION_INSIDE,
        "shadow_colour": (1, 2, 3, 4),
    }
    built = TextStyle.from_options(stored.__getitem__, fill=FILL, outline=OUTLINE)
    assert built.outline and built.outline_width == 4
    assert built.outline_position == POSITION_INSIDE
    assert not built.shadow and not built.glow
    assert built.shadow_paint == Paint.rgba((1, 2, 3, 4))
    assert built.glow_paint == Paint.rgba(OPTION_DEFAULTS["glow_colour"])


@pytest.mark.parametrize("missing", sorted(OPTION_DEFAULTS))
def test_from_options_raises_on_an_option_it_cannot_read(missing):
    """No silent default: a name the lookup lacks (a misspelling, say) raises.
    Each colour or index half is read only on its own kind of image."""
    stored = {name: value for name, value in OPTION_DEFAULTS.items() if name != missing}
    alphas = np.full(16, 255, dtype=np.uint8) if missing.endswith("_index") else None
    with pytest.raises(KeyError):
        TextStyle.from_options(
            stored.__getitem__, fill=FILL, outline=OUTLINE, palette_alphas=alphas
        )


def test_from_options_takes_the_index_options_on_an_indexed_image():
    alphas = np.full(16, 255, dtype=np.uint8)
    alphas[7] = 0
    stored = {
        **OPTION_DEFAULTS,
        "shadow": True,
        "shadow_index": 7,
        "glow_index": 3,
        "shadow_colour": (1, 2, 3, 4),
    }
    built = TextStyle.from_options(
        stored.__getitem__,
        fill=Paint.index(1, alphas),
        outline=Paint.index(2, alphas),
        palette_alphas=alphas,
    )
    assert built.shadow_paint == Paint(7, 0) and built.shadow_paint.clear
    assert built.glow_paint == Paint(3, 255)
