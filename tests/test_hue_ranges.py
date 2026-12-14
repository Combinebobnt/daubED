"""Per-hue-range HSL shifts: `hue_range_weights` and `hsl_shift_ranges_rgb`.

Qt-free maths behind Hue / Saturation's range mode. The six default ranges
tile the hue circle, a range reaches only its own hues, greys and near-greys
stay put under any range edit, and master-only input stays byte-identical to
`hsl_shift_rgb`, so macros recorded before ranges existed replay unchanged.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.palette_ops import (
    ANY_BAND,
    CHROMA_RAMP,
    DEFAULT_RANGE_BOUNDS,
    RANGE_NAMES,
    BandBounds,
    HueRangeBounds,
    HueRangeEdit,
    band_weights,
    hsl_shift_ranges_rgb,
    hsl_shift_rgb,
    hue_range_weights,
    normalised_bounds,
)

REDS = DEFAULT_RANGE_BOUNDS["reds"]


def _grid(step: int) -> np.ndarray:
    """Every colour on a `step` lattice through the 24-bit cube, greys included."""
    levels = np.arange(0, 256, step)
    cube = np.stack(np.meshgrid(levels, levels, levels, indexing="ij"), axis=-1)
    return cube.reshape(-1, 3).astype(np.uint8)


def _saturated(rgb: np.ndarray) -> np.ndarray:
    """The colours whose chroma is at or above the ramp, so their gate is 1."""
    chroma = rgb.max(axis=-1).astype(int) - rgb.min(axis=-1)
    return rgb[chroma >= np.ceil(CHROMA_RAMP * 255)]


def _all_six(hue=0, saturation=0, lightness=0) -> list[HueRangeEdit]:
    return [
        HueRangeEdit(DEFAULT_RANGE_BOUNDS[name], hue, saturation, lightness)
        for name in RANGE_NAMES
    ]


MASTER_DELTAS = [(0, 0, 0), (37, 0, 0), (-180, 0, 0), (0, 50, 0), (0, 0, -40), (90, -30, 20)]


def test_default_bounds_are_photoshops_and_tile_the_circle_in_order():
    assert tuple(DEFAULT_RANGE_BOUNDS) == RANGE_NAMES
    assert REDS == HueRangeBounds(345, 15, 30, 30)
    for position, name in enumerate(RANGE_NAMES):
        bounds = DEFAULT_RANGE_BOUNDS[name]
        assert bounds.core_width == 30
        assert bounds.core_start == (345 + 60 * position) % 360


def test_default_weights_sum_to_one_at_every_integer_hue():
    hues = np.arange(360, dtype=np.float64)
    total = sum(hue_range_weights(hues, DEFAULT_RANGE_BOUNDS[name]) for name in RANGE_NAMES)
    np.testing.assert_allclose(total, 1.0, rtol=0, atol=1e-12)


def test_reds_wraps_through_zero():
    weights = hue_range_weights(np.array([350.0, 10.0, 0.0, 180.0]), REDS)
    np.testing.assert_array_equal(weights, [1.0, 1.0, 1.0, 0.0])


def test_reds_falloffs_ramp_linearly_on_both_sides_of_zero():
    hues = np.array([315.0, 330.0, 345.0, 15.0, 30.0, 45.0, 60.0])
    np.testing.assert_allclose(
        hue_range_weights(hues, REDS), [0.0, 0.5, 1.0, 1.0, 0.5, 0.0, 0.0]
    )


def test_hues_outside_0_to_360_are_read_modulo_360():
    hues = np.array([10.0, 30.0, 180.0])
    np.testing.assert_array_equal(
        hue_range_weights(hues + 720.0, REDS), hue_range_weights(hues, REDS)
    )
    np.testing.assert_array_equal(
        hue_range_weights(hues - 360.0, REDS), hue_range_weights(hues, REDS)
    )


def test_a_zero_falloff_is_a_hard_edge_and_never_nan():
    bounds = HueRangeBounds(100, 140, 0, 0)
    hues = np.arange(0, 360, 0.5)
    weights = hue_range_weights(hues, bounds)
    assert not np.isnan(weights).any()
    np.testing.assert_array_equal(weights, ((hues >= 100) & (hues <= 140)).astype(float))


def test_oversize_core_and_falloffs_shrink_the_falloffs_to_fill_the_circle():
    """300 of core plus 120 and 80 of falloff laps the circle by 140. The
    falloffs shrink in proportion to 36 and 24, and the weight falls from the
    core to 0 and climbs back without a jump where the two ramps meet.

    Control: without the shrink the right ramp covers the whole 60-degree
    gap, reaches only 1 - 60/80 = 0.25, then jumps straight back to the core's 1."""
    bounds = HueRangeBounds(0, 300, 120, 80)
    fixed = normalised_bounds(bounds)
    assert fixed.falloff_left == pytest.approx(36.0)
    assert fixed.falloff_right == pytest.approx(24.0)
    assert fixed.core_width + fixed.falloff_left + fixed.falloff_right == pytest.approx(360.0)

    hues = np.arange(0.0, 360.0, 0.25)
    weights = hue_range_weights(np.append(hues, 360.0), bounds)
    assert weights.min() >= 0.0
    assert weights.max() <= 1.0
    steepest = 0.25 / min(fixed.falloff_left, fixed.falloff_right)
    assert np.abs(np.diff(weights)).max() <= steepest + 1e-9


def test_bounds_that_fit_are_left_alone():
    assert normalised_bounds(REDS) == REDS
    assert normalised_bounds(HueRangeBounds(0, 180, 90, 90)) == HueRangeBounds(0, 180, 90, 90)


@pytest.mark.parametrize("hue,saturation,lightness", MASTER_DELTAS)
def test_master_only_is_byte_identical_to_hsl_shift_rgb(hue, saturation, lightness):
    rgb = _grid(5)
    expected = hsl_shift_rgb(rgb, hue=hue, saturation=saturation, lightness=lightness)
    for ranges in ((), _all_six()):
        actual = hsl_shift_ranges_rgb(
            rgb, hue=hue, saturation=saturation, lightness=lightness, ranges=ranges
        )
        np.testing.assert_array_equal(actual, expected)


def test_hsl_shift_rgb_takes_one_delta_per_colour():
    """An array of deltas gives each colour what that colour's own scalar call
    would, so the range path's arithmetic is the master path's arithmetic."""
    rgb = np.array([[[200, 40, 40], [40, 200, 90]], [[10, 10, 240], [128, 128, 128]]], np.uint8)
    hue = np.array([[30.0, -90.0], [180.0, 45.0]])
    saturation = np.array([[-50.0, 20.0], [0.0, 100.0]])
    lightness = np.array([[10.0, 0.0], [-25.0, 5.0]])
    actual = hsl_shift_rgb(rgb, hue=hue, saturation=saturation, lightness=lightness)
    for y in range(2):
        for x in range(2):
            np.testing.assert_array_equal(
                actual[y, x],
                hsl_shift_rgb(
                    rgb[y, x],
                    hue=hue[y, x],
                    saturation=saturation[y, x],
                    lightness=lightness[y, x],
                ),
            )


@pytest.mark.parametrize("hue,saturation,lightness", [(37, 0, 0), (0, 50, 0), (90, -30, 20)])
def test_the_same_delta_on_all_six_ranges_matches_master(hue, saturation, lightness):
    """Over saturated colours (gate 1), where the six weights sum to 1. Not
    byte-exact: a weight sum of 1 - 1e-16 tips the odd .5 rounding by a level."""
    rgb = _saturated(_grid(5))
    as_ranges = hsl_shift_ranges_rgb(rgb, ranges=_all_six(hue, saturation, lightness))
    as_master = hsl_shift_rgb(rgb, hue=hue, saturation=saturation, lightness=lightness)
    assert np.abs(as_ranges.astype(int) - as_master).max() <= 1


@pytest.mark.parametrize(
    "edit",
    [(90, 0, 0), (0, 100, 0), (0, -100, 0), (0, 0, 60), (0, 0, -60), (-120, 80, 40)],
)
@pytest.mark.parametrize("master", [(0, 0, 0), (37, 20, -10)])
def test_greys_are_untouched_by_any_range_edit(edit, master):
    """Range lightness never reaches a grey by design; master lightness does,
    so with a master set the greys must match master alone."""
    greys = np.repeat(np.arange(256, dtype=np.uint8)[:, np.newaxis], 3, axis=1)
    hue, saturation, lightness = master
    actual = hsl_shift_ranges_rgb(
        greys, hue=hue, saturation=saturation, lightness=lightness, ranges=_all_six(*edit)
    )
    np.testing.assert_array_equal(
        actual, hsl_shift_rgb(greys, hue=hue, saturation=saturation, lightness=lightness)
    )


def test_a_near_grey_moves_only_a_few_levels_under_reds_lightness_100():
    """`(129,128,128)` has hue 0, so it sits fully in Reds, and an ungated
    +100 lightness would turn it white beside an untouched `(128,128,128)`.
    The chroma gate (1/255 of chroma, weight 0.04) holds it to a few levels.
    This is the gate's control; saturation cannot be, since scaling a chroma
    of 1/255 even fourfold moves it only about 3 levels with or without it."""
    rgb = np.array([[129, 128, 128], [128, 128, 128]], dtype=np.uint8)
    out = hsl_shift_ranges_rgb(rgb, ranges=[HueRangeEdit(REDS, lightness=100)])
    np.testing.assert_array_equal(out[1], [128, 128, 128])
    assert np.abs(out[0].astype(int) - rgb[0]).max() <= 8


def test_the_gate_reaches_full_strength_at_the_chroma_ramp():
    """At chroma 26/255 (just past 0.1) a Reds edit lands exactly as the same
    master edit does; halfway up the ramp it lands about half as far."""
    full = np.array([[154, 128, 128]], dtype=np.uint8)
    np.testing.assert_array_equal(
        hsl_shift_ranges_rgb(full, ranges=[HueRangeEdit(REDS, hue=40)]),
        hsl_shift_rgb(full, hue=40),
    )
    half = np.array([[141, 128, 128]], dtype=np.uint8)
    np.testing.assert_array_equal(
        hsl_shift_ranges_rgb(half, ranges=[HueRangeEdit(REDS, lightness=20)]),
        hsl_shift_rgb(half, lightness=20 * (13 / 255) / CHROMA_RAMP),
    )


def test_a_range_edit_reaches_only_its_own_hues():
    """Reds hue +60 moves pure red and leaves green and blue alone."""
    rgb = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [0, 255, 255]], dtype=np.uint8)
    out = hsl_shift_ranges_rgb(rgb, ranges=[HueRangeEdit(REDS, hue=60)])
    np.testing.assert_array_equal(out[0], [255, 255, 0])
    np.testing.assert_array_equal(out[1:], rgb[1:])


def test_weights_follow_the_original_hue_not_the_shifted_one():
    """Master +120 carries red to green; a Greens edit must still not touch it,
    and a Reds edit must still reach it."""
    red = np.array([[255, 0, 0]], dtype=np.uint8)
    greens = HueRangeEdit(DEFAULT_RANGE_BOUNDS["greens"], lightness=-50)
    np.testing.assert_array_equal(
        hsl_shift_ranges_rgb(red, hue=120, ranges=[greens]), hsl_shift_rgb(red, hue=120)
    )
    reds = HueRangeEdit(REDS, lightness=-50)
    np.testing.assert_array_equal(
        hsl_shift_ranges_rgb(red, hue=120, ranges=[reds]),
        hsl_shift_rgb(red, hue=120, lightness=-50),
    )


def test_overlapping_ranges_add():
    """Hue 30 sits halfway down Reds' right falloff and halfway up Yellows'
    left one, so +40 on each adds to +40 there."""
    orange = np.array([[255, 128, 0]], dtype=np.uint8)
    edits = [
        HueRangeEdit(REDS, hue=40),
        HueRangeEdit(DEFAULT_RANGE_BOUNDS["yellows"], hue=40),
    ]
    assert np.abs(
        hsl_shift_ranges_rgb(orange, ranges=edits).astype(int) - hsl_shift_rgb(orange, hue=40)
    ).max() <= 1


def test_the_output_keeps_the_input_shape_and_dtype():
    rgb = np.zeros((3, 4, 3), dtype=np.uint8)
    rgb[..., 0] = 200
    out = hsl_shift_ranges_rgb(rgb, ranges=[HueRangeEdit(REDS, hue=10)])
    assert out.shape == rgb.shape
    assert out.dtype == np.uint8


#: `hsl_shift_ranges_rgb` over the every-15th-level grid with all six ranges
#: edited at default bounds, digested before saturation and lightness bands
#: existed. Unlimited bands must reproduce it byte for byte.
PRE_BAND_EDITS = [
    (-25, 15, -7),
    (-15, -30, 14),
    (-5, 45, -21),
    (5, -60, 28),
    (15, 75, -35),
    (25, -90, 42),
]
PRE_BAND_GOLDENS = {
    "perceptual": "e687b48cf64590e4290edaa67e862c0c5d7973cdb0214d7d2c70be8e8e048ae4",
    "hsl": "06c80c211178667f1e67bb54b89fddd5ea3bdd677f95dca554560b46e15b15e9",
}


def pre_band_edits(**bands) -> list[HueRangeEdit]:
    return [
        HueRangeEdit(DEFAULT_RANGE_BOUNDS[name], *amounts, **bands)
        for name, amounts in zip(RANGE_NAMES, PRE_BAND_EDITS)
    ]


@pytest.mark.parametrize("method", sorted(PRE_BAND_GOLDENS))
def test_unlimited_bands_reproduce_the_pre_band_output(method):
    import hashlib

    out = hsl_shift_ranges_rgb(
        _grid(15),
        ranges=pre_band_edits(saturation_band=ANY_BAND, lightness_band=BandBounds(0, 100, 5, 5)),
        method=method,
    )
    assert hashlib.sha256(out.tobytes()).hexdigest() == PRE_BAND_GOLDENS[method]


def test_band_weights_shape():
    band = BandBounds(40, 60, 10, 20)
    values = [0, 29, 30, 35, 40, 50, 60, 70, 80, 81, 100]
    expected = [0, 0, 0, 0.5, 1, 1, 1, 0.5, 0, 0, 0]
    np.testing.assert_allclose(band_weights(values, band), expected)
    hard = BandBounds(40, 60)
    np.testing.assert_array_equal(band_weights([39.9, 40, 60, 60.1], hard), [0, 1, 1, 0])
    np.testing.assert_array_equal(
        band_weights(values, BandBounds(60, 40, 10, 20)), band_weights(values, band)
    )
    assert np.all(band_weights(np.linspace(-5, 105, 111), ANY_BAND) == 1.0)


def test_a_measured_value_over_100_by_float_error_is_clipped_into_the_band():
    """Without the clip a 60..100 band with no falloff gives this value 0."""
    assert band_weights([100.00000000000003], BandBounds(60, 100))[0] == 1.0
    assert band_weights([-1e-14], BandBounds(0, 40))[0] == 1.0


def test_a_lightness_band_limits_reds_to_its_dark_colours():
    """Lightness 0..40 with 20 above: dark red moves, light red does not, and
    a red at lightness exactly 50, halfway down the falloff, gets half."""
    edit = HueRangeEdit(REDS, lightness=-40, lightness_band=BandBounds(0, 40, 0, 20))
    dark = np.array([[120, 10, 10]], dtype=np.uint8)
    light = np.array([[255, 150, 150]], dtype=np.uint8)
    middle = np.array([[191, 64, 64]], dtype=np.uint8)
    np.testing.assert_array_equal(
        hsl_shift_ranges_rgb(dark, ranges=[edit]), hsl_shift_rgb(dark, lightness=-40)
    )
    assert not np.array_equal(hsl_shift_rgb(dark, lightness=-40), dark)
    np.testing.assert_array_equal(hsl_shift_ranges_rgb(light, ranges=[edit]), light)
    np.testing.assert_array_equal(
        hsl_shift_ranges_rgb(middle, ranges=[edit]), hsl_shift_rgb(middle, lightness=-20)
    )


def test_a_saturation_band_measures_chroma():
    """Blues saturation 60..100: a vivid blue moves; a greyish blue and a pale
    blue, which HLS saturation would call 100 %, do not."""
    edit = HueRangeEdit(
        DEFAULT_RANGE_BOUNDS["blues"], hue=60, saturation_band=BandBounds(60, 100)
    )
    vivid = np.array([[20, 20, 240]], dtype=np.uint8)
    others = np.array([[110, 110, 140], [200, 200, 255]], dtype=np.uint8)
    np.testing.assert_array_equal(
        hsl_shift_ranges_rgb(vivid, ranges=[edit]), hsl_shift_rgb(vivid, hue=60)
    )
    np.testing.assert_array_equal(hsl_shift_ranges_rgb(others, ranges=[edit]), others)


def test_bands_never_open_the_grey_gate():
    rgb = _grid(15)
    greys = rgb[rgb.max(axis=-1) == rgb.min(axis=-1)]
    edits = pre_band_edits(
        saturation_band=BandBounds(0, 10, 0, 5), lightness_band=BandBounds(20, 80, 10, 10)
    )
    np.testing.assert_array_equal(hsl_shift_ranges_rgb(greys, ranges=edits), greys)
