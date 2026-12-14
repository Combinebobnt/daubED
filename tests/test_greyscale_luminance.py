"""Luminance greys: Y weighted in linear light, then encoded back to sRGB.

The operation that offers them (Greyscale Mix's Method) is covered in
`test_black_and_white_mix.py`; this file holds the maths.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.greyscale import hue_weighted_luminance_rgb, luminance_rgb
from daubed.core.palette_ops import RANGE_NAMES, hue_weighted_luma_rgb


def _srgb_to_lin(levels):
    v = levels / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(linear):
    v = np.clip(linear, 0.0, 1.0)
    return 255.0 * np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)


def _reference(rgb):
    """Written out in float64 with no lookup table: babl's D50 Y."""
    lin = _srgb_to_lin(rgb.astype(np.float64))
    y = 0.22248840 * lin[..., 0] + 0.71690369 * lin[..., 1] + 0.06060791 * lin[..., 2]
    return np.floor(_lin_to_srgb(y) + 0.5).astype(np.uint8)


def _planes():
    axis = np.arange(256, dtype=np.uint8)
    green, blue = np.meshgrid(axis, axis, indexing="ij")
    for red in range(256):
        yield red, np.stack([np.full_like(green, red), green, blue], axis=-1)


def _offsets(**named):
    return tuple(named.get(name, 0) for name in RANGE_NAMES)


def _grey(rgb, **named):
    out = hue_weighted_luminance_rgb(np.array(rgb, dtype=np.uint8), _offsets(**named))
    assert out[0] == out[1] == out[2]
    return int(out[0])


def test_luminance_matches_the_written_out_formula_on_every_colour():
    """Exhaustive over all 2^24 colours, one red plane at a time."""
    wrong = []
    for red, rgb in _planes():
        out = luminance_rgb(rgb)
        assert (out[..., 0] == out[..., 1]).all() and (out[..., 1] == out[..., 2]).all()
        bad = np.argwhere(out[..., 0] != _reference(rgb))
        wrong.extend((red, int(g), int(b)) for g, b in bad[:3])
    assert not wrong, f"first mismatches: {wrong[:10]}"


@pytest.mark.parametrize(
    "rgb, grey",
    [((255, 0, 0), 130), ((0, 255, 0), 220), ((0, 0, 255), 70)],
)
def test_pure_primaries_land_on_their_d50_luminance(rgb, grey):
    """D65 Rec.709 weights would give 127, 220 and 76."""
    assert tuple(luminance_rgb(np.array(rgb, dtype=np.uint8))) == (grey,) * 3


def test_every_grey_is_a_fixed_point():
    greys = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    np.testing.assert_array_equal(luminance_rgb(greys), greys)


def test_zero_offsets_equal_plain_luminance_on_every_colour():
    zero = (0,) * 6
    wrong = []
    for red, rgb in _planes():
        bad = np.argwhere(
            (hue_weighted_luminance_rgb(rgb, zero) != luminance_rgb(rgb)).any(axis=-1)
        )
        wrong.extend((red, int(g), int(b)) for g, b in bad[:3])
    assert not wrong, f"first mismatches: {wrong[:10]}"


def test_greys_never_move_under_any_offsets():
    rng = np.random.default_rng(456)
    greys = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    for _ in range(20):
        offsets = tuple(int(v) for v in rng.integers(-200, 201, 6))
        np.testing.assert_array_equal(hue_weighted_luminance_rgb(greys, offsets), greys)


@pytest.mark.parametrize("weighted", [hue_weighted_luma_rgb, hue_weighted_luminance_rgb],
                         ids=["rec601_luma", "luminance"])
def test_pure_red_answers_to_reds_only(weighted):
    red = np.array([255, 0, 0], dtype=np.uint8)
    base = int(weighted(red, _offsets())[0])
    assert int(weighted(red, _offsets(reds=20))[0]) > base
    for other in ("greens", "blues", "magentas", "yellows", "cyans"):
        assert int(weighted(red, _offsets(**{other: 100}))[0]) == base


def test_pure_red_under_luminance_gains_a_fifth_of_its_linear_share():
    """Y_lin of pure red is 0.2225; +20 % of the red width (1.0) adds 0.2."""
    expected = int(np.floor(_lin_to_srgb(np.array(0.22248840 + 0.2)) + 0.5))
    assert _grey((255, 0, 0), reds=20) == expected


@pytest.mark.parametrize("weighted", [hue_weighted_luma_rgb, hue_weighted_luminance_rgb],
                         ids=["rec601_luma", "luminance"])
def test_pure_yellow_answers_to_yellows_and_not_to_reds(weighted):
    yellow = np.array([255, 255, 0], dtype=np.uint8)
    base = int(weighted(yellow, _offsets())[0])
    assert int(weighted(yellow, _offsets(yellows=-50))[0]) < base
    assert int(weighted(yellow, _offsets(reds=100, greens=-100))[0]) == base


@pytest.mark.parametrize("weighted", [hue_weighted_luma_rgb, hue_weighted_luminance_rgb],
                         ids=["rec601_luma", "luminance"])
def test_a_two_channel_tie_ignores_both_primaries(weighted):
    colour = np.array([200, 200, 40], dtype=np.uint8)
    base = int(weighted(colour, _offsets())[0])
    for reds, greens in ((100, -100), (-200, 200), (50, 50)):
        assert int(weighted(colour, _offsets(reds=reds, greens=greens))[0]) == base


def test_luminance_offsets_clip_at_both_ends():
    assert _grey((255, 0, 0), reds=200) == 255
    assert _grey((255, 0, 0), reds=-200) == 0


def test_luminance_result_does_not_depend_on_chunking():
    rng = np.random.default_rng(8)
    image = rng.integers(0, 256, (300, 1000, 4), dtype=np.uint8)
    offsets = (40, -30, 20, -60, 80, -10)
    whole = hue_weighted_luminance_rgb(image[..., :3], offsets)
    rows = np.concatenate(
        [hue_weighted_luminance_rgb(image[i:i + 1, :, :3], offsets) for i in range(300)]
    )
    np.testing.assert_array_equal(whole, rows)
