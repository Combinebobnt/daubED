"""Tone curves: the two interpolation styles and the shared validity rule."""

from __future__ import annotations

import colorsys
import functools
import warnings

import numpy as np
import pytest

from daubed.core import tone_curve
from daubed.core.levels import levels_transform
from daubed.core.posterize import luminance_posterize
from daubed.core.tone_curve import (
    ALPHA_MODE,
    CHANNELS,
    IDENTITY,
    MODE_CHANNELS,
    MODES,
    STYLES,
    alpha_lut,
    apply_mode,
    build_lut,
    curve_luts,
    default_curves,
    rescale_to_luma,
    rgb_transform,
    validate_points,
)

# ----------------------------------------------------------------------
# validate_points
# ----------------------------------------------------------------------


def test_the_identity_is_valid():
    assert validate_points(IDENTITY) is None


def test_a_single_point_is_valid_and_means_a_constant():
    assert validate_points(((128, 40),)) is None
    lut = build_lut(((128, 40),), "line")
    assert set(lut.tolist()) == {40}


def test_an_empty_point_set_is_refused():
    assert validate_points(()) == "a curve needs at least one control point"


@pytest.mark.parametrize(
    "points",
    [
        ((200, 0), (0, 255)),
        ((0, 0), (10, 5), (5, 200)),
    ],
)
def test_unsorted_x_is_refused(points):
    assert validate_points(points) == (
        "control points must be sorted by x with no duplicate x"
    )


def test_duplicate_x_is_refused():
    assert validate_points(((10, 0), (10, 255))) == (
        "control points must be sorted by x with no duplicate x"
    )


@pytest.mark.parametrize(
    "point", [(-1, 0), (256, 0), (0, -1), (0, 256), (0.5, 0), ("0", 0), (True, 0)]
)
def test_out_of_range_or_non_integer_coordinates_are_refused(point):
    reason = validate_points((point, (255, 255)))
    assert reason is not None
    assert "integers in 0..255" in reason or "must be (x, y)" in reason


def test_a_point_that_is_not_a_pair_is_refused():
    assert "must be (x, y)" in validate_points(((0, 0, 0), (255, 255)))


# ----------------------------------------------------------------------
# build_lut, both styles
# ----------------------------------------------------------------------


@pytest.mark.parametrize("style", STYLES)
def test_the_identity_is_the_identity_in_both_styles(style):
    np.testing.assert_array_equal(
        build_lut(IDENTITY, style), np.arange(256, dtype=np.uint8)
    )


@pytest.mark.parametrize("style", STYLES)
def test_a_lut_is_256_uint8_entries(style):
    lut = build_lut(((0, 0), (64, 20), (192, 220), (255, 255)), style)
    assert lut.shape == (256,)
    assert lut.dtype == np.uint8


@pytest.mark.parametrize("style", STYLES)
def test_both_styles_hold_flat_outside_the_control_points(style):
    lut = build_lut(((50, 10), (200, 200)), style)
    assert lut[0] == 10
    assert lut[49] == 10
    assert lut[255] == 200
    assert lut[201] == 200


@pytest.mark.parametrize("style", STYLES)
def test_both_styles_pass_through_their_control_points(style):
    points = ((0, 8), (37, 90), (150, 40), (255, 250))
    lut = build_lut(points, style)
    for x, y in points:
        assert lut[x] == y


def test_an_unknown_style_is_refused():
    with pytest.raises(ValueError, match="unknown curve style"):
        build_lut(IDENTITY, "pencil")


def test_build_lut_raises_on_points_validate_would_refuse():
    with pytest.raises(ValueError, match="sorted by x"):
        build_lut(((200, 0), (0, 255)), "line")


# ----------------------------------------------------------------------
# The two styles are genuinely different, and the spline is monotone
# ----------------------------------------------------------------------


def test_the_spline_differs_from_the_line_on_a_curved_point_set():
    points = ((0, 0), (64, 20), (192, 235), (255, 255))
    assert not np.array_equal(build_lut(points, "line"), build_lut(points, "spline"))


def test_the_spline_never_overshoots_a_monotone_point_set():
    """Fritsch-Carlson's whole reason for being chosen over Catmull-Rom.

    The unconstrained interpolant rises above 235 between the third and
    fourth points here and is then clipped flat at 255, which draws as a
    plateau the user's curve does not have.
    """
    points = ((0, 0), (32, 4), (64, 200), (255, 255))
    lut = build_lut(points, "spline")
    assert np.all(np.diff(lut.astype(int)) >= 0)
    assert lut.max() == 255
    # Between the two named points the curve stays inside their y range.
    assert lut[33:64].max() <= 200


def test_the_spline_is_flat_across_a_flat_segment():
    """A pair of points at the same level pins both tangents to zero, so the
    curve does not leave that level and come back."""
    lut = build_lut(((0, 0), (80, 128), (160, 128), (255, 255)), "spline")
    assert set(lut[80:161].tolist()) == {128}


def test_a_descending_curve_stays_descending_in_the_spline():
    points = ((0, 255), (64, 240), (192, 20), (255, 0))
    lut = build_lut(points, "spline")
    assert np.all(np.diff(lut.astype(int)) <= 0)


# ----------------------------------------------------------------------
# The delegation `ops/json_op.py` now makes
# ----------------------------------------------------------------------


def test_the_json_tier_still_interpolates_linearly_over_three_or_more_points():
    """The JSON tier's real positive control, and it has to be phrased
    against an independent `np.interp` rather than against
    `build_lut(points, "line")`.

    Two things make the obvious phrasing useless. Comparing the delegating
    caller to the delegate is a tautology that stays green whatever either
    one does. And every LUT case that existed before this module did uses
    **two** control points, where Fritsch-Carlson's end tangents are both the
    segment slope and the cubic collapses onto exactly the straight line: a
    two-point case cannot tell the styles apart at all. Three or more points
    and a reference computed here are what make a spline leaking into the
    JSON tier show up, which it must not, since the tier's existing addons
    were written against linear output.
    """
    from daubed.ops import json_op

    points = [[0, 0], [64, 20], [192, 235], [255, 255]]
    expected = np.clip(
        np.round(np.interp(np.arange(256), [0, 64, 192, 255], [0, 20, 235, 255])), 0, 255
    ).astype(np.uint8)
    np.testing.assert_array_equal(json_op._build_lut(points), expected)


# ----------------------------------------------------------------------
# Modes
# ----------------------------------------------------------------------

def _dense_sample() -> np.ndarray:
    """Every grey, the whole 6-level colour cube, a deterministic random
    spread, and the singularities named alongside each mode.

    Denser than any one palette, and deliberately so: an identity round trip
    that holds on a hand-picked colour says nothing, and the two conversions
    that can break are worst exactly at the edges (a grey has no hue, pure
    black has no ink triple).
    """
    greys = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    levels = np.array([0, 51, 102, 153, 204, 255], dtype=np.uint8)
    cube = np.stack(np.meshgrid(levels, levels, levels, indexing="ij"), axis=-1).reshape(
        -1, 3
    )
    rng = np.random.default_rng(20260920)
    spread = rng.integers(0, 256, size=(20000, 3), dtype=np.uint8)
    corners = np.array(
        [
            [0, 0, 0],  # CMYK's k == 1 singularity
            [255, 255, 255],
            [1, 1, 1],
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [0, 255, 255],
            [255, 0, 255],
            [255, 255, 0],
            [128, 128, 128],  # HSV's saturation == 0 singularity
        ],
        dtype=np.uint8,
    )
    return np.concatenate([greys, cube, spread, corners])


SAMPLE = _dense_sample()

COLOUR_MODES = tuple(mode for mode in MODES if mode != ALPHA_MODE)


def test_the_declared_channels_are_the_union_of_every_mode_s():
    declared = [channel for pairs in MODE_CHANNELS.values() for channel, _ in pairs]
    assert set(CHANNELS) == set(declared)
    assert len(CHANNELS) == len(set(CHANNELS))


def test_every_mode_declares_at_least_one_channel():
    assert set(MODE_CHANNELS) == set(MODES)
    assert all(MODE_CHANNELS[mode] for mode in MODES)


def test_the_default_curves_cover_every_channel_at_the_identity():
    curves = default_curves()
    assert set(curves) == set(CHANNELS)
    assert set(curves.values()) == {IDENTITY}


def test_default_curves_hands_back_a_fresh_dict_each_time():
    first = default_curves()
    first["red"] = ((0, 0), (128, 200), (255, 255))
    assert default_curves()["red"] == IDENTITY


@pytest.mark.parametrize("mode", COLOUR_MODES)
@pytest.mark.parametrize("style", STYLES)
def test_the_identity_curve_leaves_every_colour_bit_identical(mode, style):
    """The positive control for the curve modes.

    Over a dense sample rather than one colour, and with no identity
    short-circuit in the mode path: a mode that skipped its round trip when
    every table is the diagonal would pass this while proving nothing about
    the HSV or CMYK conversions at all, which is the whole thing it is here
    to check.
    """
    luts = curve_luts(default_curves(), mode, style)
    np.testing.assert_array_equal(apply_mode(SAMPLE, mode, luts), SAMPLE)


@pytest.mark.parametrize("mode", COLOUR_MODES)
def test_every_mode_is_shape_agnostic(mode):
    """`(256, 3)` from a palette preview, `(H, W, 3)` from a whole layer and
    `(N, 3)` from a selection all reach the same function."""
    transform = rgb_transform(default_curves(), mode, "line")
    flat = SAMPLE[:256]
    np.testing.assert_array_equal(transform(flat), flat)
    block = flat.reshape(16, 16, 3)
    np.testing.assert_array_equal(transform(block), block)
    single = flat[:1]
    np.testing.assert_array_equal(transform(single), single)


@pytest.mark.parametrize("mode", COLOUR_MODES)
def test_a_transform_never_leaves_the_uint8_range_or_dtype(mode):
    curves = default_curves() | {
        channel: ((0, 40), (128, 250), (255, 10)) for channel in CHANNELS
    }
    out = rgb_transform(curves, mode, "spline")(SAMPLE)
    assert out.dtype == np.uint8
    assert out.shape == SAMPLE.shape


def test_the_alpha_mode_is_refused_as_a_colour_transform():
    with pytest.raises(ValueError, match="rewrites alpha"):
        rgb_transform(default_curves(), ALPHA_MODE, "line")
    with pytest.raises(ValueError, match="rewrites alpha"):
        apply_mode(SAMPLE, ALPHA_MODE, {})


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="unknown curve mode"):
        curve_luts(default_curves(), "advanced", "line")


def test_curve_luts_builds_only_the_named_mode_s_channels():
    assert set(curve_luts(default_curves(), "cmyk", "line")) == {
        "cyan",
        "magenta",
        "yellow",
        "key",
    }


def test_the_alpha_mode_s_table_is_a_plain_gather():
    curves = default_curves() | {"alpha": ((0, 255), (255, 0))}
    np.testing.assert_array_equal(
        alpha_lut(curves, "line"), np.arange(255, -1, -1, dtype=np.uint8)
    )


# ----------------------------------------------------------------------
# Each mode against an independent reference, so the identity control above
# cannot be green for the wrong reason
# ----------------------------------------------------------------------

_REFERENCE_SAMPLE = SAMPLE[::37]


def _curve_at(lut, x):
    return np.interp(np.clip(x, 0.0, 255.0), np.arange(256), lut.astype(float))


def test_rgb_mode_is_three_independent_gathers():
    curves = default_curves() | {
        "red": ((0, 255), (255, 0)),
        "green": ((0, 0), (128, 200), (255, 255)),
    }
    luts = curve_luts(curves, "rgb", "line")
    out = apply_mode(_REFERENCE_SAMPLE, "rgb", luts)
    np.testing.assert_array_equal(out[:, 0], luts["red"][_REFERENCE_SAMPLE[:, 0]])
    np.testing.assert_array_equal(out[:, 1], luts["green"][_REFERENCE_SAMPLE[:, 1]])
    np.testing.assert_array_equal(out[:, 2], _REFERENCE_SAMPLE[:, 2])


def test_hsv_matches_a_colorsys_reference_on_a_non_identity_curve():
    """Per-pixel `colorsys`, which shares no code with the vectorised
    conversion under test."""
    curves = default_curves() | {
        "hue": ((0, 20), (255, 235)),
        "saturation": ((0, 0), (128, 200), (255, 255)),
        "value": ((0, 30), (255, 240)),
    }
    luts = curve_luts(curves, "hsv", "line")
    out = apply_mode(_REFERENCE_SAMPLE, "hsv", luts)

    expected = []
    for red, green, blue in _REFERENCE_SAMPLE.astype(float) / 255.0:
        hue, saturation, value = colorsys.rgb_to_hsv(red, green, blue)
        hue = float(_curve_at(luts["hue"], hue * 255.0)) / 255.0
        saturation = float(_curve_at(luts["saturation"], saturation * 255.0)) / 255.0
        value = float(_curve_at(luts["value"], value * 255.0)) / 255.0
        expected.append(colorsys.hsv_to_rgb(hue % 1.0, saturation, value))
    expected = np.clip(
        np.floor(np.array(expected) * 255.0 + 0.5), 0, 255
    ).astype(np.uint8)
    np.testing.assert_array_equal(out, expected)


def test_cmyk_matches_a_per_pixel_reference_on_a_non_identity_curve():
    curves = default_curves() | {
        "cyan": ((0, 10), (255, 200)),
        "magenta": ((0, 0), (128, 180), (255, 255)),
        "yellow": ((0, 5), (255, 250)),
        "key": ((0, 0), (255, 220)),
    }
    luts = curve_luts(curves, "cmyk", "line")
    out = apply_mode(_REFERENCE_SAMPLE, "cmyk", luts)

    expected = []
    for pixel in _REFERENCE_SAMPLE.astype(float) / 255.0:
        key = 1.0 - max(pixel)
        if key >= 1.0:
            inks = [0.0, 0.0, 0.0]
        else:
            inks = [(1.0 - channel - key) / (1.0 - key) for channel in pixel]
        curved = [
            float(_curve_at(luts[name], ink * 255.0)) / 255.0
            for name, ink in zip(("cyan", "magenta", "yellow"), inks)
        ]
        new_key = float(_curve_at(luts["key"], key * 255.0)) / 255.0
        expected.append([(1.0 - ink) * (1.0 - new_key) for ink in curved])
    expected = np.clip(
        np.floor(np.array(expected) * 255.0 + 0.5), 0, 255
    ).astype(np.uint8)
    np.testing.assert_array_equal(out, expected)


def test_luminosity_rescales_the_triple_and_keeps_the_hue():
    from daubed.core.palette_ops import luma_values

    curves = default_curves() | {"luminosity": ((0, 0), (128, 160), (255, 255))}
    luts = curve_luts(curves, "luminosity", "line")
    # A mid saturated colour, well clear of the clip at the top end.
    colour = np.array([[90, 40, 20]], dtype=np.uint8)
    out = apply_mode(colour, "luminosity", luts)
    old = float(luma_values(colour)[0])
    factor = float(_curve_at(luts["luminosity"], np.array([old]))[0]) / old
    expected = np.clip(
        np.floor(colour.astype(float) * factor + 0.5), 0, 255
    ).astype(np.uint8)
    np.testing.assert_array_equal(out, expected)


def test_luminosity_lifts_pure_black_to_a_uniform_grey():
    """The singularity: black has no luma to scale, so it takes the level the
    curve asks for rather than dividing by zero and staying black."""
    curves = default_curves() | {"luminosity": ((0, 64), (255, 255))}
    luts = curve_luts(curves, "luminosity", "line")
    out = apply_mode(np.zeros((1, 3), dtype=np.uint8), "luminosity", luts)
    np.testing.assert_array_equal(out, np.array([[64, 64, 64]], dtype=np.uint8))


def _hue_degrees(rgb):
    return np.array([colorsys.rgb_to_hsv(*(c / 255.0))[0] * 360.0 for c in rgb.astype(float)])


def test_an_overflowing_rescale_pulls_toward_grey_so_luma_lands_and_hue_holds():
    """Lifting saturated colours past what fits: every target luma lands
    within rounding, the hue holds wherever the result keeps enough chroma
    to have one, and no channel darkens. Clamping each channel instead lands
    the luma short (about 64 levels on the red here) and turns hues by up to
    tens of degrees; scaling the triple back down darkens."""
    from daubed.core.palette_ops import luma_values

    rng = np.random.default_rng(378)
    colours = rng.integers(0, 256, (4000, 3), dtype=np.uint8)
    colours[:4] = ((255, 30, 10), (70, 10, 10), (255, 140, 140), (10, 200, 255))
    old = luma_values(colours)
    targets = np.minimum(255.0, old + rng.uniform(0.0, 160.0, len(colours)))
    targets[:4] = (175.0, 120.0, 220.0, 200.0)
    out = rescale_to_luma(colours, lambda _old: targets)

    assert np.abs(luma_values(out) - targets).max() <= 0.5
    assert np.all(out >= colours)
    chroma = out.max(axis=-1).astype(int) - out.min(axis=-1)
    keep = chroma >= 40
    turn = np.abs(_hue_degrees(colours[keep]) - _hue_degrees(out[keep]))
    assert np.minimum(turn, 360.0 - turn).max() < 2.0
    assert keep[:4].all()  # the named cases are all judged


@pytest.mark.parametrize("mode", ["curves", "levels", "posterize"])
@pytest.mark.parametrize("layout", ["gather", "crop", "wide"])
def test_luma_transforms_bound_float_scratch_without_changing_pixels(monkeypatch, mode, layout):
    """Force chunk boundaries in a hard-selection gather or an RGBA view.

    The unchunked path is the same float64 arithmetic with no slicing. The
    size guard also goes red if any caller puts luma back outside the loop.
    """
    rgba = np.random.default_rng(381).integers(0, 256, (5, 23, 4), dtype=np.uint8)
    rgba[..., 1, :3] = (0, 0, 0)
    rgba[..., 3, :3] = (255, 32, 1)
    if layout == "gather":
        rgb = rgba[:, :3, :3].copy().reshape(-1, 3)
    elif layout == "crop":
        rgb = rgba[::-1, 1:6:2, :3]
    else:
        rgb = rgba[:2, 1::2, :3]
    before = rgb.copy()

    if mode == "curves":
        curves = {"luminosity": ((0, 64), (96, 176), (255, 255))}
        transform = rgb_transform(curves, "luminosity", "spline")
    elif mode == "levels":
        transform = levels_transform({
            "brightness_only": True, "rgb_gamma": 0.5,
            "red_in_white": 192, "rgb_out_black": 16,
        })
    else:
        transform = functools.partial(luminance_posterize, n=7)
    expected = transform(rgb)
    assert not np.array_equal(expected, before)

    luma_values = tone_curve.luma_values
    sizes = []

    def bounded_luma(chunk):
        sizes.append(chunk.size // 3)
        assert sizes[-1] <= 8
        return luma_values(chunk)

    monkeypatch.setattr(tone_curve, "_LUMA_CHUNK", 8)
    monkeypatch.setattr(tone_curve, "luma_values", bounded_luma)
    np.testing.assert_array_equal(transform(rgb), expected)
    assert sum(sizes) == rgb.size // 3
    np.testing.assert_array_equal(rgb, before)


def test_a_grey_has_no_hue_so_a_hue_curve_leaves_it_grey():
    """HSV's singularity: at saturation 0 the hue is undefined, so curving it
    must not invent a colour."""
    curves = default_curves() | {"hue": ((0, 200), (255, 200))}
    luts = curve_luts(curves, "hsv", "line")
    greys = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    out = apply_mode(greys, "hsv", luts)
    np.testing.assert_array_equal(out, greys)


def test_pure_black_survives_a_cmyk_ink_curve_without_a_zero_division():
    """CMYK's singularity: at `k == 1`, `c = (1 - r - k) / (1 - k)` divides by
    zero and the ink triple is genuinely undefined.

    **The value assertion alone is not enough, and that is measured rather
    than assumed.** With the branch removed, the division produces a NaN, and
    casting a NaN to `uint8` is undefined in numpy: on this platform it lands
    on 0, so black comes out black and the obvious check passes while the
    arithmetic is broken. Turning numpy's own invalid-value warning into an
    error is what actually pins the branch, since that warning is raised
    whether or not the garbage that follows happens to look right.
    """
    curves = default_curves() | {
        "cyan": ((0, 200), (255, 255)),
        "magenta": ((0, 200), (255, 255)),
        "yellow": ((0, 200), (255, 255)),
    }
    luts = curve_luts(curves, "cmyk", "line")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with np.errstate(all="warn"):
            out = apply_mode(np.zeros((1, 3), dtype=np.uint8), "cmyk", luts)
    np.testing.assert_array_equal(out, np.zeros((1, 3), dtype=np.uint8))


# ----------------------------------------------------------------------
# The same identity control over the corpus palettes
# ----------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _corpus_palette_entries() -> np.ndarray:
    """Every corpus palette's entries, stacked into one `(N, 3)` array.

    Decoded once and cached, not once per mode: the decode is the whole cost
    of this leg, and four passes over the corpus to run the same comparison
    on the same bytes buys nothing. Stacked rather than yielded per file for
    the same reason, since the check is elementwise anyway.
    """
    from daubed.io import png_codec
    from tools.make_corpus import corpus_files

    palettes = []
    for file in corpus_files():
        image = png_codec.decode(file.data)
        if image.palette:
            palettes.append(np.frombuffer(image.palette, dtype=np.uint8).reshape(-1, 3))
    return np.concatenate(palettes) if palettes else np.empty((0, 3), dtype=np.uint8)


@pytest.mark.parametrize("mode", COLOUR_MODES)
def test_the_identity_curve_leaves_every_corpus_palette_bit_identical(mode):
    entries = _corpus_palette_entries()
    assert len(entries) > 0, "the corpus yielded no indexed images to read a palette from"
    luts = curve_luts(default_curves(), mode, "spline")
    np.testing.assert_array_equal(apply_mode(entries, mode, luts), entries)
