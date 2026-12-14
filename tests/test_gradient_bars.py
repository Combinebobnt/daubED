"""`daubed.ui.gradient_bars`: the colour ramps drawn behind slider-bearing
options.

No `qapp` fixture: the module imports only `numpy` and
`daubed.core.palette_ops` at module scope (each operation's formula is
imported function-locally inside the module itself), so nothing here needs a
Qt event loop.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.options import GRADIENT_NAMES
from daubed.ops import brightness_contrast, color_balance, glow, outline, sepia, tint
from daubed.ui import gradient_bars
from daubed.ui.gradient_bars import (
    COLOR_BALANCE_REFERENCES,
    GREY_REFERENCE_RGB,
    LIVE_GRADIENTS,
    RAMP_STOPS,
    REFERENCE_RGB,
    ramp_stops,
    slider_gradient_css,
)

HUE_RANGE = (-180, 180)
SATURATION_RANGE = (-100, 100)
LIGHTNESS_RANGE = (-100, 100)
MIDTONES_RANGE = (-100, 100)
#: Every operation drawing these bars, at its own ranges.
BRIGHTNESS_RANGES = (brightness_contrast.BRIGHTNESS_RANGE, glow.OPTION_RANGE)
CONTRAST_RANGES = (brightness_contrast.CONTRAST_RANGE, glow.OPTION_RANGE)

def test_every_declared_gradient_name_has_a_ramp():
    assert set(gradient_bars._RAMP_BUILDERS) == set(GRADIENT_NAMES)


def test_the_hue_ramp_ends_meet():
    stops = ramp_stops("hue-delta", *HUE_RANGE)
    assert stops[0] == stops[-1]


def test_the_perceptual_saturation_ramp_starts_grey_and_clamps_at_the_top():
    """-100 is the reference's luma grey; +100 (four times the chroma) has
    already run every channel into 0 or 255 before the last stop."""
    stops = ramp_stops("saturation-delta", *SATURATION_RANGE)
    assert len(set(stops[0])) == 1
    assert stops[-2] == stops[-1]
    assert all(channel in (0, 255) for channel in stops[-1])


def test_the_perceptual_lightness_ramp_never_plateaus_and_ends_at_black_and_white():
    """A straight blend to black and to white, so every stop is new."""
    stops = ramp_stops("lightness-delta", *LIGHTNESS_RANGE)
    for earlier, later in zip(stops, stops[1:]):
        assert earlier != later
    assert stops[0] == (0, 0, 0) and stops[-1] == (255, 255, 255)


def test_the_hsl_lightness_ramp_stops_short_of_white():
    """HSL's Lightness goes half way, so its bar must not borrow Perceptual's."""
    stops = ramp_stops("lightness-delta", *LIGHTNESS_RANGE, {"method": "hsl"})
    assert stops[-1] != (255, 255, 255) and stops[0] != (0, 0, 0)


def test_the_midtones_ramp_is_dark_red_to_pink_under_either_method():
    stops = ramp_stops("midtones-delta", *MIDTONES_RANGE)
    assert stops == ramp_stops("midtones-delta", *MIDTONES_RANGE, {"method": "hsl"})
    assert 0 < min(stops[0]) < max(stops[0]) < min(REFERENCE_RGB)
    assert max(REFERENCE_RGB) < min(stops[-1]) < max(stops[-1]) < 255
    assert all(sum(earlier) < sum(later) for earlier, later in zip(stops, stops[1:]))


def test_the_saturation_ramp_follows_the_method():
    perceptual = ramp_stops("saturation-delta", *SATURATION_RANGE, {"method": "perceptual"})
    hsl = ramp_stops("saturation-delta", *SATURATION_RANGE, {"method": "hsl"})
    assert perceptual == ramp_stops("saturation-delta", *SATURATION_RANGE)
    assert perceptual != hsl


@pytest.mark.parametrize("value_range", CONTRAST_RANGES)
def test_the_contrast_ramp_never_plateaus(value_range):
    stops = ramp_stops("contrast-delta", *value_range)
    for earlier, later in zip(stops, stops[1:]):
        assert earlier != later


@pytest.mark.parametrize("value_range", BRIGHTNESS_RANGES)
def test_the_brightness_ramp_rises_until_mid_grey_clips(value_range):
    """Past ±128 mid-grey is already black or white, so only stops strictly
    between the two may not repeat, and at least five must be there: a bar
    stepping straight from black to mid-grey to white would hide the ramp."""
    greys = [stop[0] for stop in ramp_stops("brightness-delta", *value_range)]
    for earlier, later in zip(greys, greys[1:]):
        assert earlier <= later
        if 0 < earlier and later < 255:
            assert earlier < later
    assert len({grey for grey in greys if 0 < grey < 255}) >= 5


def test_the_absolute_hue_ramp_sweeps_the_whole_circle_back_to_the_reference():
    """Colorize's hue knob is absolute over 0..359, so its bar starts at the
    reference's own hue and comes back round to it, rather than being a
    signed sweep either side of a centre."""
    stops = ramp_stops("hue-absolute", 0, 359)
    assert stops[0] == REFERENCE_RGB
    red, green, blue = stops[-1]
    assert abs(red - REFERENCE_RGB[0]) <= 2
    assert abs(green - REFERENCE_RGB[1]) <= 2
    assert abs(blue - REFERENCE_RGB[2]) <= 2
    assert len(set(stops)) > RAMP_STOPS // 2, "a hue sweep must not plateau"


def test_the_absolute_saturation_ramp_runs_from_grey_to_vivid():
    """0 means grey and 100 means fully saturated, both absolute, so unlike
    the delta bar this one plateaus at neither end."""
    stops = ramp_stops("saturation-absolute", 0, 100)
    low_r, low_g, low_b = stops[0]
    assert low_r == low_g == low_b, "saturation 0 is grey"
    high_r, high_g, high_b = stops[-1]
    assert high_r > 0 and min(high_g, high_b) == 0, "saturation 100 is vivid"
    for earlier, later in zip(stops, stops[1:]):
        assert earlier != later


def test_the_absolute_ramps_differ_from_their_delta_namesakes():
    """The reason two more names were added rather than reusing the delta
    bars: the same knob position pictures a different colour."""
    assert ramp_stops("hue-absolute", 0, 359) != ramp_stops("hue-delta", *HUE_RANGE)
    assert ramp_stops("saturation-absolute", 0, 100) != ramp_stops(
        "saturation-delta", *SATURATION_RANGE
    )


def test_the_centre_stop_is_the_reference():
    stops = ramp_stops("hue-delta", *HUE_RANGE)
    assert stops[RAMP_STOPS // 2] == REFERENCE_RGB


def test_brightness_and_contrast_bars_are_neutral_grey():
    """User feedback: a coloured reference made both grooves read as a red
    slider. Both knobs act on every channel alike, so every stop is a grey.
    Glow's two sliders use the same names and are covered by this too."""
    cases = [("brightness-delta", r) for r in BRIGHTNESS_RANGES]
    cases += [("contrast-delta", r) for r in CONTRAST_RANGES]
    for name, value_range in cases:
        for red, green, blue in ramp_stops(name, *value_range):
            assert red == green == blue, f"{name} stop is not grey"


@pytest.mark.parametrize("value_range", CONTRAST_RANGES)
def test_the_contrast_ramp_is_not_flat(value_range):
    """Contrast pivots on mid-grey, so a mid-grey reference would give a bar
    with the same colour at both ends. Its ends must differ: flattened (-100)
    is exactly mid-grey, fully stretched is near white."""
    stops = ramp_stops("contrast-delta", *value_range)
    assert stops[0] != stops[-1]
    assert stops[0] == (128, 128, 128)
    assert stops[-1][0] > 240


@pytest.mark.parametrize(
    "brightness_range, contrast_range", list(zip(BRIGHTNESS_RANGES, CONTRAST_RANGES))
)
def test_brightness_and_contrast_bars_read_as_distinct_from_each_other(
    brightness_range, contrast_range
):
    """"Never plateaus" alone does not tell the two apart. Brightness runs
    dark to light through mid-grey; contrast never goes below mid-grey,
    starting exactly there."""
    brightness = ramp_stops("brightness-delta", *brightness_range)
    contrast = ramp_stops("contrast-delta", *contrast_range)
    assert brightness[0][0] < 64 and brightness[-1][0] > 192
    assert brightness[RAMP_STOPS // 2] == (128, 128, 128)
    assert min(stop[0] for stop in contrast) == 128
    assert brightness != contrast


def test_the_hue_and_saturation_bars_keep_the_coloured_reference():
    """Only brightness and contrast went grey: every hue/saturation-family
    bar still pictures `REFERENCE_RGB`, at its centre stop where the knob is
    a delta and at its first stop for the absolute hue sweep."""
    for name, value_range in (
        ("hue-delta", HUE_RANGE),
        ("saturation-delta", SATURATION_RANGE),
        ("lightness-delta", LIGHTNESS_RANGE),
        ("midtones-delta", MIDTONES_RANGE),
    ):
        assert ramp_stops(name, *value_range)[RAMP_STOPS // 2] == REFERENCE_RGB
    assert ramp_stops("hue-absolute", 0, 359)[0] == REFERENCE_RGB
    red, green, blue = ramp_stops("saturation-absolute", 0, 100)[-1]
    assert red > green and red > blue, "full saturation of the red reference"


def test_the_slider_handle_stays_colour_independent_of_its_own_gradient():
    """The module's own stated reason for styling the handle at all: a
    handle painted from one of its own gradient's colours can go invisible
    against that exact stop. Pin the handle rule as a fixed, non-gradient
    colour rather than reading it back off a render, since a QSlider under
    `offscreen` cannot be screenshotted for a real pixel check here."""
    css = slider_gradient_css([(0, 0, 0), (255, 255, 255), (128, 0, 0)])
    handle_rule = css.split("QSlider::handle")[1]
    assert "rgb(0, 0, 0)" not in handle_rule
    assert "rgb(255, 255, 255)" not in handle_rule
    assert "rgb(128, 0, 0)" not in handle_rule
    assert "palette(button)" in handle_rule
    assert "border" in handle_rule


# ----------------------------------------------------------------------
# Color Balance, Tint, Sepia and Darken
# ----------------------------------------------------------------------

COLOR_BALANCE_AXES = ("cyan_red", "magenta_green", "yellow_blue")
COLOR_BALANCE_RANGE = (-100, 100)
PERCENT_RANGE = (0, 100)


def _color_balance_name(axis: str) -> str:
    return "color-balance-" + axis.replace("_", "-")


def _spread(rgb) -> int:
    return max(rgb) - min(rgb)


def _pixel(rgb):
    return np.array([[rgb]], dtype=np.uint8)


def _as_tuple(pixel) -> tuple[int, int, int]:
    return tuple(int(channel) for channel in pixel[0, 0, :3])


def test_every_live_gradient_is_a_declared_name():
    assert LIVE_GRADIENTS <= set(GRADIENT_NAMES)


@pytest.mark.parametrize("axis", COLOR_BALANCE_AXES)
@pytest.mark.parametrize("tone_range", ("shadows", "midtones", "highlights"))
@pytest.mark.parametrize("preserve", (True, False))
def test_every_color_balance_range_has_coloured_ends(axis, tone_range, preserve):
    """One fixed grey through the op's own maths is a flat bar for two
    ranges out of three, since each range's mask barely touches the others'
    greys. Each range sweeps its own reference, so both ends are coloured."""
    values = {"range": tone_range, "preserve_luminosity": preserve}
    stops = ramp_stops(_color_balance_name(axis), *COLOR_BALANCE_RANGE, values)
    assert stops[RAMP_STOPS // 2] == COLOR_BALANCE_REFERENCES[tone_range]
    assert _spread(stops[0]) > 40, stops[0]
    assert _spread(stops[-1]) > 40, stops[-1]


@pytest.mark.parametrize("axis", COLOR_BALANCE_AXES)
@pytest.mark.parametrize("tone_range", ("shadows", "midtones", "highlights"))
@pytest.mark.parametrize("preserve", (True, False))
def test_color_balance_ends_are_the_operations_own_answer(axis, tone_range, preserve):
    settings = {"range": tone_range, "preserve_luminosity": preserve}
    stops = ramp_stops(_color_balance_name(axis), *COLOR_BALANCE_RANGE, settings)
    reference = _pixel(COLOR_BALANCE_REFERENCES[tone_range])
    for amount, stop in ((-100, stops[0]), (100, stops[-1])):
        direct = color_balance.transform({**settings, axis: amount})(reference)
        assert stop == _as_tuple(direct)


@pytest.mark.parametrize("axis", COLOR_BALANCE_AXES)
@pytest.mark.parametrize("tone_range", ("shadows", "highlights"))
def test_a_simple_color_balance_bar_sweeps_mid_grey_whatever_the_range(axis, tone_range):
    """Simple shifts every tone alike, so its bar uses one grey and ignores
    Range; its ends are still the operation's own answer."""
    settings = {"method": "simple", "range": tone_range}
    stops = ramp_stops(_color_balance_name(axis), *COLOR_BALANCE_RANGE, settings)
    assert stops[RAMP_STOPS // 2] == GREY_REFERENCE_RGB
    assert stops == ramp_stops(
        _color_balance_name(axis), *COLOR_BALANCE_RANGE, {"method": "simple"}
    )
    reference = _pixel(GREY_REFERENCE_RGB)
    for amount, stop in ((-100, stops[0]), (100, stops[-1])):
        assert stop == _as_tuple(color_balance.transform({**settings, axis: amount})(reference))
    assert _spread(stops[0]) > 40 and _spread(stops[-1]) > 40


def test_a_color_balance_bar_follows_range_and_preserve_luminosity():
    name = _color_balance_name("cyan_red")
    seen = {
        tuple(ramp_stops(name, *COLOR_BALANCE_RANGE, {"range": r, "preserve_luminosity": p}))
        for r in ("shadows", "midtones", "highlights")
        for p in (True, False)
    }
    assert len(seen) == 6


def test_a_color_balance_bar_ignores_the_other_sliders():
    """Each bar holds its sibling axes at 0, so dragging one slider cannot
    move another's bar."""
    name = _color_balance_name("cyan_red")
    plain = ramp_stops(name, *COLOR_BALANCE_RANGE, {"range": "shadows"})
    busy = ramp_stops(
        name,
        *COLOR_BALANCE_RANGE,
        {"range": "shadows", "cyan_red": 60, "magenta_green": -80, "yellow_blue": 40},
    )
    assert busy == plain


def test_a_color_balance_bar_without_values_shows_the_defaults():
    name = _color_balance_name("yellow_blue")
    defaults = {
        "range": color_balance.DEFAULT_RANGE,
        "preserve_luminosity": color_balance.DEFAULT_PRESERVE_LUMINOSITY,
    }
    assert ramp_stops(name, *COLOR_BALANCE_RANGE) == ramp_stops(
        name, *COLOR_BALANCE_RANGE, defaults
    )


def test_the_tint_bar_runs_from_grey_to_the_chosen_colour():
    blue = ramp_stops("tint-amount", *PERCENT_RANGE, {"colour": (0, 0, 255, 255)})
    green = ramp_stops("tint-amount", *PERCENT_RANGE, {"colour": (0, 200, 0, 255)})
    assert blue[0] == GREY_REFERENCE_RGB
    assert blue[-1] == (0, 0, 255)
    assert green[-1] == (0, 200, 0)
    assert blue != green
    reference = _pixel(GREY_REFERENCE_RGB)
    assert blue[-1] == _as_tuple(tint.adjust(reference, (0, 0, 255, 255), 100))


def test_the_tint_bar_without_values_ends_at_the_default_colour():
    assert ramp_stops("tint-amount", *PERCENT_RANGE)[-1] == tint.DEFAULT_COLOUR[:3]


def test_the_sepia_bar_runs_from_grey_to_warm():
    stops = ramp_stops("sepia-intensity", *PERCENT_RANGE)
    assert stops[0] == GREY_REFERENCE_RGB
    red, green, blue = stops[-1]
    assert red > green > blue
    assert stops[-1] == _as_tuple(sepia.adjust(_pixel(GREY_REFERENCE_RGB), 100))


def test_the_sepia_bar_follows_the_method():
    assert "sepia-intensity" in LIVE_GRADIENTS
    grey = _pixel(GREY_REFERENCE_RGB)
    matrix = ramp_stops("sepia-intensity", *PERCENT_RANGE, {"method": "matrix"})
    assert matrix[-1] == _as_tuple(sepia.adjust(grey, 100, "matrix"))
    assert matrix[-1] != ramp_stops("sepia-intensity", *PERCENT_RANGE)[-1]


def test_the_darken_bar_runs_from_grey_to_black_through_outlines_own_function():
    stops = ramp_stops("darken", *PERCENT_RANGE)
    assert stops[0] == GREY_REFERENCE_RGB
    assert stops[-1] == (0, 0, 0)
    middle = _as_tuple(outline.darkened(_pixel(GREY_REFERENCE_RGB), 50))
    assert stops[RAMP_STOPS // 2] == middle
    for red, green, blue in stops:
        assert red == green == blue


# The Aim row's target bars: the colour each figure names.


def _measured(stop):
    from daubed.core.palette_ops import measure_colours

    hue, chroma, lightness = measure_colours(np.array([stop], dtype=np.uint8))
    return float(hue[0]), 100 * float(chroma[0]), 100 * float(lightness[0])


def _hue_gap(one, other):
    gap = abs(one - other) % 360
    return min(gap, 360 - gap)


def test_the_aim_hue_bar_is_the_wheel_meeting_at_red():
    stops = gradient_bars.aim_target_stops("hue", 123)
    assert stops[0] == stops[-1] == (255, 0, 0)
    assert len(set(stops)) == RAMP_STOPS - 1


@pytest.mark.parametrize("hue", [0, 37, 200, 359])
def test_the_aim_saturation_bar_measures_as_the_chroma_it_names(hue):
    stops = gradient_bars.aim_target_stops("saturation", hue)
    assert len(stops) == RAMP_STOPS
    for k, stop in enumerate(stops):
        measured_hue, chroma, _lightness = _measured(stop)
        assert abs(chroma - 100 * k / (RAMP_STOPS - 1)) <= 1, (k, stop)
        if k >= 2:
            assert _hue_gap(measured_hue, hue) <= 2, (k, stop)


@pytest.mark.parametrize("hue", [0, 200])
def test_the_aim_lightness_bar_runs_black_through_the_hue_to_white(hue):
    stops = gradient_bars.aim_target_stops("lightness", hue)
    assert stops[0] == (0, 0, 0) and stops[-1] == (255, 255, 255)
    for k, stop in enumerate(stops[1:-1], start=1):
        measured_hue, _chroma, lightness = _measured(stop)
        assert abs(lightness - 100 * k / (RAMP_STOPS - 1)) <= 1
        assert _hue_gap(measured_hue, hue) <= 2


def test_only_the_hue_target_moves_the_aim_bars():
    for name in ("saturation", "lightness"):
        assert gradient_bars.aim_target_stops(name, 10) != gradient_bars.aim_target_stops(name, 200)
