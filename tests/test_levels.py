"""`core/levels.py`: the tonal remap's LUT maths, with no Qt and no operation.

Every expected value here is a literal derived by hand from the published
formula rather than read back out of the implementation, since the two errors
this module is most exposed to (the gamma convention flip, and a rounding
drift in the ramp) both survive a test that compares the code against itself.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.hsv import rgb_to_hsv
from daubed.core.levels import (
    BRIGHTNESS_ONLY,
    DEFAULTS,
    IDENTITY_LUTS,
    compose_luts,
    is_identity,
    levels_lut,
    levels_transform,
    luts_from_values,
)


def test_the_identity_is_the_ramp_exactly():
    """Exact equality, so a wrong span or a stray output offset shows up as an
    off-by-one in the ramp rather than as something an eyes-on pass would
    shrug at.

    **It does not pin the rounding convention**, which is worth stating
    because it looks as though it should. Measured: at the identity
    `(x / 255) * 255` reproduces `x` with an error of exactly 0.0 at all 256
    levels, so `floor(y + 0.5)`, plain `floor` and half-to-even round are
    indistinguishable here, in float32 as well as float64. The two tests below
    that carry literal midtone values are what catch a rounding change.
    """
    lut = levels_lut(0, 255, 1.0, 0, 255)
    assert lut.dtype == np.uint8
    assert np.array_equal(lut, np.arange(256, dtype=np.uint8))


def test_gamma_two_darkens_the_midtones_by_the_paint_net_convention():
    """Pinned with literals, because both conventions exist in the wild and a
    relational assertion ("gamma 2 is darker") passes under either one.

    `t ** gamma` gives `lut[x] = round(x * x / 255)`; the Photoshop
    `t ** (1 / gamma)` gives `round(sqrt(255 * x))`, which the second block
    rules out. The direction is Paint.NET 3.36's formula, which current
    Paint.NET was measured to match within 2 levels on 2026-11-27 (its grey
    128 at gamma 2.00 reads 62).
    """
    lut = levels_lut(0, 255, 2.0, 0, 255)
    assert lut[0] == 0
    assert lut[1] == 0
    assert lut[64] == 16
    assert lut[128] == 64
    assert lut[255] == 255

    # What the Photoshop convention would have produced at the same inputs.
    assert lut[1] != 16
    assert lut[64] != 128
    assert lut[128] != 181


def test_gamma_below_one_brightens_the_midtones():
    lut = levels_lut(0, 255, 0.5, 0, 255)
    # t ** 0.5, so lut[128] = round(sqrt(255 * 128)) = 181.
    assert lut[128] == 181


def test_the_input_range_clips_outside_the_black_and_white_points():
    lut = levels_lut(64, 192, 1.0, 0, 255)
    assert lut[0] == 0
    assert lut[64] == 0
    assert lut[192] == 255
    assert lut[255] == 255
    # Halfway between the two points lands halfway up the output range.
    assert lut[128] == 128


def test_the_output_range_compresses_rather_than_clips():
    lut = levels_lut(0, 255, 1.0, 32, 224)
    assert lut[0] == 32
    assert lut[255] == 224


def test_an_inverted_output_range_inverts_the_channel():
    """Legal, deliberate, and pinned so nobody "fixes" it into a refusal."""
    lut = levels_lut(0, 255, 1.0, 255, 0)
    assert lut[0] == 255
    assert lut[255] == 0
    assert np.array_equal(lut, np.arange(255, -1, -1, dtype=np.uint8))


def test_a_collapsed_input_range_is_a_step_rather_than_a_division_by_zero():
    """Reachable only through `apply(document, {...})` with a literal dict,
    since the dialog's markers refuse to cross, and it must not raise."""
    lut = levels_lut(128, 128, 1.0, 0, 255)
    assert lut[127] == 0
    assert lut[128] == 0
    assert lut[129] == 255
    assert lut[255] == 255


def test_an_inverted_input_range_is_the_same_step():
    lut = levels_lut(128, 64, 1.0, 0, 255)
    assert lut[128] == 0
    assert lut[129] == 255


def test_compose_applies_the_channel_lut_first_then_the_master():
    """The order does not commute, so it is pinned rather than left to read
    off whichever call site happened to be written first."""
    master = np.clip(np.arange(256) + 10, 0, 255).astype(np.uint8)
    channel = np.clip(np.arange(256) * 2, 0, 255).astype(np.uint8)
    composed = compose_luts(master, channel)
    # x -> 2x -> 2x + 10, not x -> x + 10 -> 2x + 20.
    assert composed[100] == 210
    assert composed[100] != 220


def test_luts_from_values_reads_the_channel_prefixed_names():
    luts = luts_from_values({"red_out_white": 128})
    assert luts.shape == (3, 256)
    assert luts[0][255] == 128
    assert luts[1][255] == 255
    assert luts[2][255] == 255


def test_luts_from_values_falls_back_to_the_defaults_for_missing_names():
    assert np.array_equal(luts_from_values({}), IDENTITY_LUTS)
    assert DEFAULTS["gamma"] == 1.0


def test_luts_from_values_composes_the_master_over_each_channel():
    """A master knob has to reach all three channels, which is the thing a
    per-channel-only implementation gets wrong while looking right on the
    channel the tester happened to move."""
    luts = luts_from_values({"rgb_out_white": 128})
    for channel in range(3):
        assert luts[channel][255] == 128


def test_the_identity_luts_constant_is_the_three_channel_ramp():
    assert IDENTITY_LUTS.shape == (3, 256)
    assert IDENTITY_LUTS.dtype == np.uint8
    for channel in range(3):
        assert np.array_equal(IDENTITY_LUTS[channel], np.arange(256, dtype=np.uint8))


@pytest.mark.parametrize("gamma", [0.1, 0.5, 1.0, 2.0, 10.0])
def test_every_gamma_stays_inside_the_byte_range(gamma):
    lut = levels_lut(0, 255, gamma, 0, 255)
    assert lut.min() >= 0
    assert lut.max() <= 255


# ----------------------------------------------------------------------
# Brightness only: the master's input stage on luma
# ----------------------------------------------------------------------

ON = {BRIGHTNESS_ONLY: True}


def _one(values, colour):
    return tuple(int(x) for x in levels_transform(values)(np.array([colour], np.uint8))[0])


def test_brightening_by_brightness_keeps_saturation():
    """Gamma 0.5 scales an in-gamut colour by one factor: `(100, 50, 25)` has
    luma 62.85, lifted to 125.6, so every channel doubles. Per channel it
    would be `(160, 113, 80)`, saturation 0.75 down to 0.5."""
    values = {**ON, "rgb_gamma": 0.5}
    assert _one(values, (100, 50, 25)) == (203, 102, 51)
    _h, before, _v = rgb_to_hsv(np.array([100, 50, 25]) / 255.0)
    _h, after, _v = rgb_to_hsv(np.array([203, 102, 51]) / 255.0)
    assert abs(float(after) - float(before)) < 0.01
    assert _one(values, (90, 90, 90)) == _one({"rgb_gamma": 0.5}, (90, 90, 90))[:1] * 3


def test_a_colour_scaled_out_of_gamut_pales_toward_grey_keeping_its_hue():
    """Red would be 287, so the triple is pulled toward grey until it fits:
    hue 20 degrees holds. Clamping red alone gives `(255, 143, 72)`, about
    23 degrees, with its luma 10 levels short."""
    assert _one({**ON, "rgb_gamma": 0.5}, (200, 100, 50)) == (255, 154, 103)


def test_the_output_stage_stays_per_channel_and_continuous_at_black():
    """Output black 64 fades: near-black red stays near the black it fades
    to. Through luma it would send `(1, 0, 0)` to `(215, 0, 0)`."""
    values = {**ON, "rgb_out_black": 64}
    assert _one(values, (0, 0, 0)) == (64, 64, 64)
    assert _one(values, (1, 0, 0)) == (65, 64, 64)
    assert _one(values, (47, 0, 0)) == (99, 64, 64)


def test_an_inverted_output_still_inverts_in_brightness_mode():
    """Through luma this gives `(255, 155, 78)`, not an inversion at all."""
    values = {**ON, "rgb_out_black": 255, "rgb_out_white": 0}
    assert _one(values, (100, 50, 25)) == (155, 205, 230)


def test_the_channel_tables_run_before_the_brightness_stage():
    """Red output white 128 halves red to 50 first, then gamma 0.5 scales
    `(50, 50, 25)` by its luma. The other order, brightness then red, gives
    `(102, 102, 51)`, computed below rather than assumed."""
    values = {**ON, "red_out_white": 128, "rgb_gamma": 0.5}
    assert _one(values, (100, 50, 25)) == (116, 116, 58)
    other = _one({"red_out_white": 128}, _one({**ON, "rgb_gamma": 0.5}, (100, 50, 25)))
    assert other == (102, 102, 51)


def test_brightness_mode_with_the_master_at_defaults_is_the_per_channel_result():
    """Guards that the channel tables still apply in brightness mode: with
    nothing on the master, ticking the box must change nothing."""
    steps = np.arange(0, 256, 17, dtype=np.uint8)
    cube = np.stack(np.meshgrid(steps, steps, steps, indexing="ij"), -1).reshape(-1, 3)
    knobs = {"red_gamma": 1.6, "green_in_black": 30, "blue_out_white": 190}
    np.testing.assert_array_equal(
        levels_transform({**knobs, **ON})(cube), levels_transform(knobs)(cube)
    )


def test_identity_is_the_same_answer_in_both_modes():
    """All three channels inverted under an inverted master is the identity,
    and in brightness mode too: an identity composite forces the master's
    input stage to identity, which skips luma."""
    values = {"rgb_out_black": 255, "rgb_out_white": 0}
    for channel in ("red", "green", "blue"):
        values.update({f"{channel}_out_black": 255, f"{channel}_out_white": 0})
    steps = np.arange(0, 256, 17, dtype=np.uint8)
    cube = np.stack(np.meshgrid(steps, steps, steps, indexing="ij"), -1).reshape(-1, 3)
    for mode in ({}, ON):
        assert is_identity({**values, **mode})
        np.testing.assert_array_equal(levels_transform({**values, **mode})(cube), cube)
    assert not is_identity({**ON, "rgb_gamma": 0.5})
    assert is_identity(ON)


@pytest.mark.parametrize("mode", [{}, ON], ids=["per_channel", "brightness"])
def test_the_transform_closes_over_its_tables_not_the_values(mode):
    """The dialog mutates its dict in place while a transform may still be
    with the preview worker."""
    values = {**mode, "rgb_gamma": 0.5}
    transform = levels_transform(values)
    colour = np.array([[100, 50, 25]], np.uint8)
    before = transform(colour).copy()
    values["rgb_gamma"] = 2.0
    values[BRIGHTNESS_ONLY] = not values.get(BRIGHTNESS_ONLY, False)
    np.testing.assert_array_equal(transform(colour), before)


def test_a_missing_brightness_key_is_per_channel():
    """So a preset, macro step or script from before the option keeps its
    meaning: each channel through the gamma 0.5 table on its own."""
    assert _one({"rgb_gamma": 0.5}, (100, 50, 25)) == (160, 113, 80)
