"""Hue / Saturation's two methods, Perceptual (Paint.NET's maths) and HSL
(GIMP's), against the per-pixel port in `tests/hue_saturation_reference.py`
and against literal outputs of GIMP 2.10 itself.

The Perceptual port was scored against Paint.NET 4.2's own output over a
40960-colour fixture at nine settings (worst setting: max 3 levels, mean 0.47,
all of it Paint.NET's integer rounding), and the HSL port against GIMP 2.10's
at the same nine (max 1 level), so matching the port is matching the program.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from daubed import preset_store
from daubed.core import palette_ops
from daubed.core.palette_ops import (
    DEFAULT_RANGE_BOUNDS,
    METHOD_HSL,
    METHOD_PERCEPTUAL,
    UPPER_GAIN,
    BandBounds,
    HueRangeEdit,
    hsl_shift_ranges_rgb,
    hsl_shift_rgb,
    lightness_amount,
    luma_rgb,
    saturation_factor,
)
from daubed.ops.hue_saturation import HueSaturationOperation
from daubed.ops.hue_saturation import adjust as hue_saturation_adjust
from daubed.ops.macro import Macro, MacroStep, replay
from tests import hue_saturation_reference as reference
from tests.ops_fixtures import rgba_doc

METHODS = (METHOD_PERCEPTUAL, METHOD_HSL)
PORTS = {
    METHOD_PERCEPTUAL: reference.apply_perceptual,
    METHOD_HSL: reference.apply_hsl,
}

#: `(hue, saturation, lightness, midtones)`, including interactions with
#: hue (a stale HLS cache would undo the rotation) and Lightness (order matters).
SETTINGS = [
    *((0, s, 0, 0) for s in (-100, -50, -1, 1, 25, 50, 100)),
    *((0, 0, v, 0) for v in (-100, -50, 25, 50, 100)),
    (37, 50, -25, 0),
    (-120, -60, 40, 0),
    (90, 100, 100, 0),
    (37, 0, 0, 50),
    (0, 0, 30, 50),
    (-120, -60, 40, -50),
]


def _cube() -> np.ndarray:
    levels = np.arange(0, 256, 17, dtype=np.uint8)
    r, g, b = np.meshgrid(levels, levels, levels, indexing="ij")
    return np.stack([r, g, b], axis=-1).reshape(64, 64, 3)


CUBE = _cube()
GREYS = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1).reshape(16, 16, 3)


def _max_difference(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.abs(a.astype(int) - b.astype(int)).max())


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("setting", SETTINGS, ids=str)
def test_each_method_matches_its_port_within_one_level(setting, method):
    values = dict(zip(("hue", "saturation", "lightness", "midtones"), setting))
    expected = PORTS[method](CUBE, **values)
    plain = hsl_shift_rgb(CUBE, **values, method=method)
    master_only = hsl_shift_ranges_rgb(CUBE, **values, method=method)
    assert _max_difference(plain, expected) <= 1
    np.testing.assert_array_equal(master_only, plain)


@pytest.mark.parametrize("method", METHODS)
def test_midtones_plus_50_turns_a_shaded_red_ramp_pink(method):
    ramp = np.array(
        [[70, 10, 10], [116, 42, 42], [162, 75, 75], [209, 108, 108], [255, 140, 140]],
        dtype=np.uint8,
    )
    assert hsl_shift_rgb(ramp, midtones=50, method=method).tolist() == [
        [177, 25, 25], [195, 89, 89], [204, 144, 144], [229, 173, 173], [255, 194, 194],
    ]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("midtones,grey", [(-100, 16), (-50, 64), (50, 181), (100, 215)])
def test_master_midtones_pins_black_and_white_but_moves_grey(method, midtones, grey):
    rgb = np.array([[0, 0, 0], [128, 128, 128], [255, 255, 255]], dtype=np.uint8)
    assert hsl_shift_ranges_rgb(rgb, midtones=midtones, method=method).tolist() == [
        [0, 0, 0], [grey, grey, grey], [255, 255, 255],
    ]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("midtones", [-100, -50, 50, 100])
def test_midtones_preserves_the_order_of_unrounded_lightness(monkeypatch, method, midtones):
    # Byte rounding can swap near-equivalent colours by half a lightness level.
    grid = np.stack(np.meshgrid(*(np.arange(0, 256, 15),) * 3), axis=-1).reshape(-1, 3)
    grid = grid[np.argsort(grid.max(axis=1) + grid.min(axis=1))].astype(np.uint8)
    levels = []
    convert = palette_ops._hls_to_rgb

    def record_lightness(h, lightness, s):
        levels.append(lightness)
        return convert(h, lightness, s)

    monkeypatch.setattr(palette_ops, "_hls_to_rgb", record_lightness)
    hsl_shift_rgb(grid, midtones=midtones, method=method)
    (lightness,) = levels
    assert np.all(np.diff(lightness) >= -1e-15)


@pytest.mark.parametrize("method", METHODS)
def test_reds_midtones_honours_the_original_hue_chroma_and_lightness_band(method):
    rgb = np.array([[70, 10, 10], [230, 25, 25], [0, 255, 0], [128, 128, 128]], dtype=np.uint8)
    values = {"method": method, "reds_midtones": 50, "reds_lightness_high": 40}
    got = HueSaturationOperation().preview_transform(values, None)(rgb)
    assert got[0].tolist() == [177, 25, 25]
    np.testing.assert_array_equal(got[1:], rgb[1:])
    unbanded = HueSaturationOperation().preview_transform(
        {**values, "reds_lightness_high": 100}, None
    )(rgb)
    assert not np.array_equal(unbanded[1], rgb[1])
    np.testing.assert_array_equal(unbanded[2:], rgb[2:])


@pytest.mark.parametrize("method", METHODS)
def test_range_falloff_adds_to_master_in_slider_units_before_gamma(method):
    # This red has L exactly 0.5 and full hue/chroma weights, halfway down the band ramp.
    red = np.array([[191, 64, 64]], dtype=np.uint8)
    edit = HueRangeEdit(
        DEFAULT_RANGE_BOUNDS["reds"], lightness_band=BandBounds(0, 25, 0, 50), midtones=50
    )
    got = hsl_shift_ranges_rgb(red, midtones=25, ranges=(edit,), method=method)
    np.testing.assert_array_equal(got, PORTS[method](red, midtones=50))


def test_perceptual_range_midtones_leaves_zero_weight_colours_byte_exact():
    # The last four colours hit half-byte ties after Perceptual Saturation.
    # A needless HLS round trip can round those ties differently outside Reds.
    rgb = np.array([[70, 10, 10], [35, 203, 216], [38, 216, 14], [39, 11, 238], [19, 49, 29]],
                   dtype=np.uint8)
    bounds = DEFAULT_RANGE_BOUNDS["reds"]
    before = hsl_shift_rgb(rgb, saturation=-40)
    after = hsl_shift_ranges_rgb(rgb, saturation=-40, ranges=(HueRangeEdit(bounds, midtones=50),))
    assert not np.array_equal(after[0], before[0])
    np.testing.assert_array_equal(after[1:], before[1:])


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("saturation", [-100, -37, 1, 50, 100])
def test_saturation_leaves_greys_alone_under_either_method(saturation, method):
    """On All too: a grey has no colour to scale."""
    np.testing.assert_array_equal(
        hsl_shift_rgb(GREYS, saturation=saturation, method=method), GREYS
    )


def test_perceptual_saturation_minus_100_is_the_luma_grey():
    """The grey of the same perceived brightness, not HSL lightness's grey."""
    assert _max_difference(hsl_shift_rgb(CUBE, saturation=-100), luma_rgb(CUBE)) <= 1


def test_perceptual_lightness_ends_are_white_and_black():
    assert (hsl_shift_rgb(CUBE, lightness=100) == 255).all()
    assert (hsl_shift_rgb(CUBE, lightness=-100) == 0).all()


def test_hsl_lightness_ends_are_only_half_way():
    """GIMP's Lightness at 100 goes half way: mid grey lands on 192 or 64."""
    grey = np.array([[[128, 128, 128]]], dtype=np.uint8)
    assert hsl_shift_rgb(grey, lightness=100, method=METHOD_HSL).tolist() == [[[192, 192, 192]]]
    assert hsl_shift_rgb(grey, lightness=-100, method=METHOD_HSL).tolist() == [[[64, 64, 64]]]


#: Six colours through GIMP 2.10's Hue-Saturation (`gimp-drawable-hue-saturation`,
#: HUE-RANGE-ALL, overlap 0), one knob at a time, as GIMP itself wrote them.
GIMP_COLOURS = [
    (200, 60, 60), (128, 128, 128), (40, 80, 160), (100, 150, 90), (230, 200, 40), (20, 30, 25),
]
#: `(saturation, lightness)`: GIMP's output for each of `GIMP_COLOURS`.
HSL_GOLDENS = {
    (-50, 0): [
        (165, 95, 95), (128, 128, 128), (70, 90, 130), (110, 135, 105), (183, 168, 88),
        (23, 28, 25),
    ],
    (25, 0): [
        (218, 43, 43), (128, 128, 128), (25, 75, 175), (95, 158, 83), (254, 216, 16), (19, 31, 25),
    ],
    (50, 0): [
        (235, 25, 25), (128, 128, 128), (10, 70, 190), (90, 165, 75), (255, 217, 15), (18, 32, 25),
    ],
    (-100, 0): [
        (130, 130, 130), (128, 128, 128), (100, 100, 100), (120, 120, 120), (135, 135, 135),
        (25, 25, 25),
    ],
    (0, 50): [
        (214, 109, 109), (160, 160, 160), (69, 116, 209), (137, 179, 128), (236, 214, 94),
        (66, 99, 83),
    ],
    (0, -50): [
        (152, 43, 43), (96, 96, 96), (30, 60, 120), (75, 113, 68), (181, 156, 21), (15, 23, 19),
    ],
    (0, 25): [
        (207, 84, 84), (144, 144, 144), (48, 96, 191), (117, 166, 107), (233, 207, 67),
        (43, 64, 54),
    ],
}


@pytest.mark.parametrize("knobs", list(HSL_GOLDENS), ids=str)
def test_hsl_method_matches_gimps_own_output(knobs):
    saturation, lightness = knobs
    colours = np.array([GIMP_COLOURS], dtype=np.uint8)
    got = hsl_shift_rgb(colours, saturation=saturation, lightness=lightness, method=METHOD_HSL)
    expected = np.array([HSL_GOLDENS[knobs]], dtype=np.uint8)
    assert _max_difference(got, expected) <= 1


#: Perceptual lightness is left out: past 100 its blend overshoots white or
#: black and clips back onto it, so no clamp could show there.
CLAMP_CASES = [
    (METHOD_PERCEPTUAL, "saturation"),
    (METHOD_HSL, "saturation"),
    (METHOD_HSL, "lightness"),
    (METHOD_PERCEPTUAL, "midtones"),
    (METHOD_HSL, "midtones"),
]


@pytest.mark.parametrize("method,knob", CLAMP_CASES)
def test_master_and_a_range_add_then_clamp_to_100(method, knob):
    """Master 80 plus a full-weight Reds 80 is 100, not 160. A weak red, so
    neither 100 nor 160 runs it into the 0..1 clip."""
    red = np.array([[[140, 110, 110]]], dtype=np.uint8)
    reds = HueRangeEdit(DEFAULT_RANGE_BOUNDS["reds"], **{knob: 80})
    summed = hsl_shift_ranges_rgb(red, **{knob: 80}, ranges=(reds,), method=method)
    alone = hsl_shift_ranges_rgb(red, **{knob: 100}, method=method)
    np.testing.assert_array_equal(summed, alone)


def test_the_perceptual_mappers_hit_their_ends_and_clamp():
    assert saturation_factor(-100) == 0.0 and saturation_factor(0) == 1.0
    assert saturation_factor(100) == 1.0 + UPPER_GAIN == saturation_factor(160)
    assert lightness_amount(-100) == -1.0 and lightness_amount(160) == 1.0


def test_an_unknown_method_in_a_literal_dict_reads_as_perceptual():
    operation = HueSaturationOperation()
    sample = CUBE[:4]
    unknown = operation.preview_transform({"saturation": 30, "method": "gimp"}, None)(sample)
    default = operation.preview_transform({"saturation": 30}, None)(sample)
    np.testing.assert_array_equal(unknown, default)


def test_the_two_methods_preview_differently():
    operation = HueSaturationOperation()
    pixels = CUBE
    perceptual = operation.preview_transform({"saturation": 50}, None)(pixels)
    hsl = operation.preview_transform({"saturation": 50, "method": "hsl"}, None)(pixels)
    assert not np.array_equal(perceptual, hsl)


def test_a_macro_recorded_without_method_replays_as_perceptual():
    macro = Macro("m", "M", (MacroStep("hue_saturation", {"saturation": 50}),))
    document = rgba_doc()
    before = document.layers[0].pixels[:, :, :3].copy()
    assert replay(macro, document).completed
    expected = hue_saturation_adjust(before, 0, 50, 0, method=METHOD_PERCEPTUAL)
    np.testing.assert_array_equal(document.layers[0].pixels[:, :, :3], expected)
    assert not np.array_equal(expected, hue_saturation_adjust(before, 0, 50, 0, method=METHOD_HSL))


def test_a_preset_saved_without_method_applies_as_perceptual(tmp_path):
    """Applied while the dialog shows HSL, a preset holding only Saturation
    still lands on Perceptual, since that is what made it."""
    name = HueSaturationOperation.name
    folder = tmp_path / name
    folder.mkdir()
    (folder / "old.json").write_text(
        json.dumps(
            {
                "format": preset_store.FORMAT,
                "version": preset_store.VERSION,
                "operation": name,
                "name": "Old",
                "values": {"saturation": 50},
            }
        ),
        encoding="utf-8",
    )
    (preset,), failures = preset_store.load_all(tmp_path, name)
    assert not failures
    showing = {**HueSaturationOperation().options, "method": METHOD_HSL}
    assert {**showing, **preset.values}["method"] == METHOD_PERCEPTUAL
