"""Aim rows' solves for Hue / Saturation and Recolour Entries (`ops/aim.py`)."""

from __future__ import annotations

import colorsys

import numpy as np
import pytest

from daubed.core import target_solve as ts
from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.ops import aim
from daubed.ops.hue_saturation import HueSaturationOperation
from daubed.ops.shift_to_target import samples_of

OPERATION = HueSaturationOperation()


def _defaults() -> dict:
    return {option.name: option.default for option in OPERATION.options_schema()}


def _hls(hue, lightness=0.5, saturation=0.8):
    return [round(v * 255) for v in colorsys.hls_to_rgb(hue / 360.0, lightness, saturation)]


#: Reds either side of 0 deg and blues near 240, three of each.
REDS = [_hls(350), _hls(0, 0.4), _hls(10, 0.6)]
BLUES = [_hls(230), _hls(240, 0.4), _hls(250, 0.6)]


def _samples(rgb, weights=None) -> ts.Samples:
    rgb = np.asarray(rgb, dtype=np.uint8).reshape(-1, 3)
    w = np.ones(len(rgb)) if weights is None else np.asarray(weights, dtype=np.float64)
    return ts.Samples(rgb, w)


def _applied(values, rgb):
    """What OK would apply: the operation's own transform, integers and all."""
    return OPERATION.preview_transform(values, None)(np.asarray(rgb, dtype=np.uint8))


def test_a_range_narrows_the_region_and_moves_only_its_colours():
    values = _defaults()
    samples = _samples(REDS + BLUES)
    changed, solution = aim.hue_saturation_aim(values, "reds", samples, ts.Target(hue=20))
    assert set(changed) == {"reds_hue"}
    assert isinstance(changed["reds_hue"], int) and -180 <= changed["reds_hue"] <= 180
    out = _applied({**values, **changed}, samples.rgb)
    np.testing.assert_array_equal(out[3:], samples.rgb[3:])
    reds_after = ts.statistics(_samples(out[:3]))
    assert abs(ts._wrap(solution.after.hue - 20)) <= ts.HUE_OFF_TARGET
    # The range region is weighted, the reds' plain mean less so, but both moved to near 20.
    assert abs(ts._wrap(reds_after.hue - 20)) < 5


def test_the_rest_of_the_edit_is_held_and_counted_in_before():
    values = {**_defaults(), "saturation": -30, "greens_hue": 40, "reds_lightness": 12}
    samples = _samples(REDS + BLUES)
    now = aim.hue_saturation_now(values, "reds", samples, ts.MEAN)
    raw = ts.statistics(aim.hue_saturation_region(values, "reds", samples))
    assert now != raw
    changed, solution = aim.hue_saturation_aim(values, "reds", samples, ts.Target(saturation=40))
    assert solution.before == now
    assert set(changed) <= {"reds_saturation"}
    # The float search agrees with the operation's integer transform at the answer.
    final = {**values, **changed}
    region = aim.hue_saturation_region(values, "reds", samples)
    applied = ts.statistics(ts.Samples(_applied(final, region.rgb), region.weights))
    assert applied == solution.after
    assert final["reds_lightness"] == 12 and final["saturation"] == -30


def _indexed_document():
    entries = np.array([
        [10, 40, 90, 255], [20, 77, 12, 255], [90, 52, 11, 255], [200, 60, 50, 255],
        [71, 53, 31, 255], [200, 10, 10, 0], [3, 4, 5, 255],
    ], dtype=np.uint8)
    pixels = np.array([[0, 1, 2, 3], [3, 3, 4, 5], [6, 5, 0, 1]], dtype=np.uint8)
    return Document(size=Size(4, 3), kind=PixelKind.INDEX8, palette=Palette(entries),
                    layers=[Layer(pixels=pixels, name="L")], active_index=0)


def test_all_on_an_indexed_image_aims_the_whole_palette():
    doc = _indexed_document()
    samples = samples_of(doc)
    values = _defaults()
    target = ts.Target(ts.MEAN, saturation=30, lightness=40)
    changed, solution = aim.hue_saturation_aim(values, aim.MASTER, samples, target)
    assert set(changed) <= {"saturation", "lightness"} and changed
    shifted = _applied({**values, **changed}, samples.rgb)
    after = ts.statistics(ts.Samples(shifted, samples.weights))
    assert after == solution.after
    assert abs(after.saturation - 30) <= ts.OFF_TARGET
    assert abs(after.lightness - 40) <= ts.OFF_TARGET


def test_an_empty_range_has_nothing_to_measure():
    greys = _samples([[40, 40, 40], [200, 200, 200]])
    assert aim.hue_saturation_region(_defaults(), "reds", greys).is_empty
    assert not aim.hue_saturation_region(_defaults(), aim.MASTER, greys).is_empty


def test_grey_only_hue_says_there_is_none():
    greys = _samples([[40, 40, 40], [200, 200, 200]])
    changed, solution = aim.hue_saturation_aim(_defaults(), aim.MASTER, greys, ts.Target(hue=90))
    assert changed == {}
    assert solution.notes == (ts.NO_HUE_NOTE,)


def _palette(alpha_at=5):
    entries = np.array([[40, 40, 40, 255]] * 8, dtype=np.uint8)
    entries[1] = (30, 30, 30, 255)
    entries[2] = (220, 220, 220, 255)
    entries[alpha_at] = (250, 250, 250, 0)
    return Palette(entries)


def test_entries_are_weighted_by_use():
    """Plain mean lightness of the three is about 37 %, use-weighted about 24 %."""
    palette = _palette()
    counts = np.array([0, 50, 2, 0, 0, 9, 0, 0])
    samples, note = aim.entries_region(palette, (1, 2), counts)
    assert note == ""
    weighted = ts.statistics(samples).lightness
    plain = ts.statistics(_samples(palette.entries[[1, 2], :3])).lightness
    assert abs(weighted - plain) > ts.DEAD_BAND
    changed, solution = aim.entries_aim(samples, {}, ts.Target(lightness=50))
    assert set(changed) == {"lightness"}
    assert abs(solution.after.lightness - 50) <= ts.OFF_TARGET
    assert solution.after == aim.entries_now(samples, changed, ts.MEAN)


def test_a_transparent_entry_never_counts():
    palette = _palette(alpha_at=5)
    counts = np.array([0, 3, 3, 0, 0, 1000, 0, 0])
    with_it, _ = aim.entries_region(palette, (1, 2, 5), counts)
    without, _ = aim.entries_region(palette, (1, 2), counts)
    assert len(with_it.weights) == 2
    assert ts.statistics(with_it) == ts.statistics(without)


def test_all_unused_entries_count_once_each_and_say_so():
    palette = _palette()
    samples, note = aim.entries_region(palette, (1, 2, 3), np.zeros(8, dtype=np.int64))
    assert note == aim.UNUSED_NOTE
    np.testing.assert_array_equal(samples.weights, [1.0, 1.0, 1.0])
    empty, note = aim.entries_region(palette, (5,), np.zeros(8, dtype=np.int64))
    assert empty.is_empty and note == ""


@pytest.mark.parametrize("start", ({}, {"hue": 170, "saturation": 90, "lightness": -95}))
def test_entries_results_are_whole_numbers_within_the_sliders(start):
    samples = _samples([[200, 30, 40], [180, 60, 30]])
    target = ts.Target(ts.MEDIAN, hue=200, saturation=90, lightness=80)
    changed, _solution = aim.entries_aim(samples, start, target)
    for knob, value in changed.items():
        low, high = (-180, 180) if knob == "hue" else (-100, 100)
        assert isinstance(value, int) and low <= value <= high
