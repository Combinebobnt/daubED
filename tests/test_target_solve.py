"""Shift to Target's solver: gathering, statistics and the amount search."""

from __future__ import annotations

import colorsys
import time
import tracemalloc
from functools import partial

import numpy as np
import pytest

from daubed.core import target_solve as ts
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.palette_ops import (
    METHOD_HSL,
    METHOD_PERCEPTUAL,
    HueRangeBounds,
    HueRangeEdit,
    hsl_shift_ranges_rgb,
    hsl_shift_rgb,
    measure_colours,
    range_weights,
)
from daubed.core.selection import Selection

METHODS = (METHOD_PERCEPTUAL, METHOD_HSL)


def _samples(rgb, weights=None) -> ts.Samples:
    rgb = np.asarray(rgb, dtype=np.uint8).reshape(-1, 3)
    w = np.ones(len(rgb)) if weights is None else np.asarray(weights, dtype=np.float64)
    return ts.Samples(rgb, w)


def _rgba_document(pixels) -> Document:
    pixels = np.asarray(pixels, dtype=np.uint8)
    h, w = pixels.shape[:2]
    return Document(size=Size(w, h), kind=PixelKind.RGBA8,
                    layers=[Layer(pixels=pixels.copy(), name="L")], active_index=0)


#: A 12-colour shaded sprite palette: two ramps, a skin tone, a near-black outline.
SPRITE = np.array([
    [12, 10, 14], [60, 30, 20], [110, 60, 35], [160, 100, 60], [205, 150, 105],
    [30, 60, 40], [50, 100, 60], [80, 150, 90], [130, 200, 140],
    [180, 120, 100], [220, 170, 150], [90, 90, 120],
], dtype=np.uint8)


def _shift(method):
    return partial(hsl_shift_rgb, method=method)


def test_circular_mean_of_350_and_10_is_0_not_180():
    # Pure-ish reds either side of 0 degrees, equal chroma and lightness.
    rgb = [[255, 0, 43], [255, 43, 0]]
    hue, _, _ = ts.measure(np.array(rgb, dtype=np.uint8))
    assert hue[0] == pytest.approx(350, abs=0.5) and hue[1] == pytest.approx(10, abs=0.5)
    stats = ts.statistics(_samples(rgb))
    assert abs(ts._wrap(stats.hue - 0.0)) < 0.5
    assert stats.resultant > 0.9


def test_weighted_mean_and_upper_median():
    # Greys with known lightness: 0, 50 %, 100 % lightness by HLS.
    rgb = [[0, 0, 0], [128, 128, 128], [255, 255, 255], [255, 255, 255]]
    hue, chroma, lightness = ts.measure(np.array(rgb, dtype=np.uint8))
    mean = ts.statistics(_samples(rgb, [1, 1, 1, 1]))
    assert mean.lightness == pytest.approx(lightness.mean())
    # Even split between 128 and 255 by weight: the upper value.
    median = ts.statistics(_samples(rgb[:3], [1, 1, 2]), ts.MEDIAN)
    assert median.lightness == pytest.approx(lightness[2])
    upper = ts.statistics(_samples(rgb[:2], [1, 1]), ts.MEDIAN)
    assert upper.lightness == pytest.approx(lightness[1])
    assert mean.hue is None and mean.hue_weight == 0


def test_greys_have_no_say_in_hue():
    coloured = [[200, 40, 40]]
    alone = ts.statistics(_samples(coloured))
    with_greys = ts.statistics(_samples(coloured + [[90, 90, 90]] * 50))
    assert with_greys.hue == pytest.approx(alone.hue)


def test_gather_narrows_to_a_feathered_selection_and_weights_by_coverage():
    pixels = np.zeros((2, 4, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    pixels[:, :2, :3] = (200, 30, 30)
    pixels[:, 2:, :3] = (30, 30, 200)
    pixels[1, 3, 3] = 0
    doc = _rgba_document(pixels)
    coverage = np.array([[255, 64], [255, 64]], dtype=np.uint8)
    doc.selection = Selection.from_coverage(Rect(1, 0, 2, 2), coverage)
    samples = ts.gather(doc)
    found = {tuple(int(v) for v in rgb): w for rgb, w in zip(samples.rgb, samples.weights)}
    assert found == {(200, 30, 30): pytest.approx(2.0), (30, 30, 200): pytest.approx(2 * 64 / 255)}
    doc.selection = None
    whole = ts.gather(doc)
    whole_found = {tuple(int(v) for v in rgb): w for rgb, w in zip(whole.rgb, whole.weights)}
    # Alpha 0 left out.
    assert whole_found == {(200, 30, 30): 4.0, (30, 30, 200): 3.0}
    assert ts.has_visible(doc)


def test_has_visible_agrees_with_gather():
    pixels = np.zeros((3, 3, 4), dtype=np.uint8)
    doc = _rgba_document(pixels)
    assert ts.gather(doc).is_empty and not ts.has_visible(doc)
    doc.layers[0].pixels[2, 2] = (5, 6, 7, 1)
    assert not ts.gather(doc).is_empty and ts.has_visible(doc)
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    assert ts.gather(doc).is_empty and not ts.has_visible(doc)


def _indexed_document():
    """Transparent index 5, an unused 7, two layers."""
    entries = np.array([
        [10, 40, 90, 255], [20, 77, 12, 255], [90, 52, 11, 255], [90, 52, 11, 255],
        [71, 53, 31, 255], [200, 10, 10, 0], [3, 4, 5, 255], [250, 128, 7, 255],
    ], dtype=np.uint8)
    layers = [
        Layer(pixels=np.array([[0, 2, 5], [3, 1, 5], [0, 0, 0]], dtype=np.uint8), name="Back"),
        Layer(pixels=np.array([[4, 5, 6], [2, 3, 0], [0, 0, 6]], dtype=np.uint8), name="Front"),
    ]
    return Document(size=Size(3, 3), kind=PixelKind.INDEX8, palette=Palette(entries),
                    layers=layers, active_index=1)


def test_indexed_weights_are_use_counts_without_the_transparent_index():
    doc = _indexed_document()
    samples = ts.gather(doc)
    pairs = sorted((tuple(int(v) for v in rgb), w) for rgb, w in zip(samples.rgb, samples.weights))
    assert pairs == sorted([
        ((10, 40, 90), 7.0), ((20, 77, 12), 1.0), ((90, 52, 11), 2.0), ((90, 52, 11), 2.0),
        ((71, 53, 31), 1.0), ((3, 4, 5), 2.0),
    ])
    assert ts.has_visible(doc)
    for layer in doc.layers:
        layer.pixels[...] = 5
    assert ts.gather(doc).is_empty and not ts.has_visible(doc)


def _pooled_vs_exact(monkeypatch, pixels):
    doc = _rgba_document(pixels)
    exact = ts.statistics(ts.gather(doc))
    monkeypatch.setattr(ts, "EXACT_COLOURS", 16)
    pooled_samples = ts.gather(doc)
    assert len(pooled_samples.weights) <= 1 << (3 * ts.POOL_BITS)
    return exact, ts.statistics(pooled_samples)


def test_pooling_a_smooth_gradient_stays_within_one_unit(monkeypatch):
    x = np.linspace(0, 1, 120)[None, :]
    y = np.linspace(0, 1, 80)[:, None]
    pixels = np.zeros((80, 120, 4), dtype=np.uint8)
    pixels[..., 0] = np.round(40 + 180 * x)
    pixels[..., 1] = np.round(60 + 120 * y)
    pixels[..., 2] = np.round(200 - 150 * x * y)
    pixels[..., 3] = 255
    exact, pooled = _pooled_vs_exact(monkeypatch, pixels)
    assert abs(ts._wrap(pooled.hue - exact.hue)) <= 1
    assert abs(pooled.saturation - exact.saturation) <= 1
    assert abs(pooled.lightness - exact.lightness) <= 1


def test_pooling_a_dither_stays_within_the_stated_bias(monkeypatch):
    """Two colours in one bin with opposite channel offsets: the bin's mean
    is near grey, so pooling really loses chroma here, unlike uniform noise
    whose bins hold about one pixel each."""
    pixels = np.zeros((40, 40, 4), dtype=np.uint8)
    checker = (np.add.outer(np.arange(40), np.arange(40)) % 2).astype(bool)
    pixels[checker, :3] = (103, 96, 99)
    pixels[~checker, :3] = (96, 103, 99)
    pixels[..., 3] = 255
    pixels[0, :20, :3] = np.arange(20)[:, None] * 12  # enough colours to pool
    exact, pooled = _pooled_vs_exact(monkeypatch, pixels)
    # The docstring's bound: about one bin width of chroma, 3 %.
    assert 2.0 < exact.saturation - pooled.saturation <= 3.2
    assert abs(pooled.lightness - exact.lightness) <= 1


def test_the_lookup_table_path_counts_exactly_what_sorting_does(monkeypatch):
    rng = np.random.default_rng(8)
    colours = rng.integers(0, 256, (300, 3), dtype=np.uint8)
    pixels = np.zeros((70, 90, 4), dtype=np.uint8)
    pixels[..., :3] = colours[rng.integers(0, 300, (70, 90))]
    pixels[..., 3] = rng.integers(0, 2, (70, 90)) * 255
    doc = _rgba_document(pixels)
    doc.selection = Selection.from_coverage(
        Rect(5, 3, 60, 50), rng.integers(0, 256, (50, 60), dtype=np.uint8))
    monkeypatch.setattr(ts, "_BAND_PIXELS", 500)
    sorted_path = ts.gather(doc)
    monkeypatch.setattr(ts, "_TABLE_PIXELS", 0)
    table_path = ts.gather(doc)
    np.testing.assert_array_equal(table_path.rgb, sorted_path.rgb)
    np.testing.assert_allclose(table_path.weights, sorted_path.weights)
    monkeypatch.setattr(ts, "EXACT_COLOURS", 50)
    assert len(ts.gather(doc).weights) <= 1 << (3 * ts.POOL_BITS)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", (ts.MEAN, ts.MEDIAN))
def test_targets_equal_to_the_current_figures_give_zero_amounts(method, kind):
    samples = _samples(SPRITE)
    now = ts.statistics(samples, kind)
    target = ts.Target(kind, hue=round(now.hue) % 360, saturation=round(now.saturation),
                       lightness=round(now.lightness))
    solution = ts.solve(samples, target, _shift(method))
    assert solution.amounts == ts.ZERO_AMOUNTS
    assert solution.is_identity


@pytest.mark.parametrize("method", METHODS)
def test_after_is_measured_from_the_rounded_amounts(method):
    samples = _samples(SPRITE)
    target = ts.Target(ts.MEAN, hue=200, saturation=25, lightness=60)
    solution = ts.solve(samples, target, _shift(method))
    assert all(round(v, 2) == v for v in solution.amounts.values())
    shifted = _shift(method)(samples.rgb, **solution.amounts)
    assert ts.statistics(ts.Samples(shifted, samples.weights)) == solution.after


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("knob", ("lightness", "midtones"))
@pytest.mark.parametrize("kind", (ts.MEAN, ts.MEDIAN))
@pytest.mark.parametrize(("figure", "value"), [("hue", 30), ("hue", 250), ("saturation", 15),
                                               ("saturation", 45), ("lightness", 30),
                                               ("lightness", 65)])
def test_each_single_target_lands_within_tolerance(method, knob, kind, figure, value):
    samples = _samples(SPRITE)
    target = ts.Target(kind, **{figure: value})
    solution = ts.solve(samples, target, _shift(method), lightness_knob=knob)
    after = solution.after
    if figure == "hue":
        assert abs(ts._wrap(after.hue - value)) <= ts.HUE_OFF_TARGET
    else:
        assert abs(getattr(after, figure) - value) <= ts.OFF_TARGET
    assert solution.notes == ()


def test_saturation_and_lightness_together_need_more_than_one_pass():
    samples = _samples(SPRITE)
    target = ts.Target(ts.MEAN, saturation=10, lightness=75)
    solution = ts.solve(samples, target, _shift(METHOD_PERCEPTUAL))
    assert abs(solution.after.saturation - 10) <= ts.OFF_TARGET
    assert abs(solution.after.lightness - 75) <= ts.OFF_TARGET


def test_one_pass_alone_misses_the_paired_target(monkeypatch):
    """The positive control for the passes: capped at one, the lightness
    blend leaves saturation off target."""
    monkeypatch.setattr(ts, "MAX_PASSES", 1)
    samples = _samples(SPRITE)
    target = ts.Target(ts.MEAN, saturation=10, lightness=75)
    solution = ts.solve(samples, target, _shift(METHOD_PERCEPTUAL))
    assert abs(solution.after.saturation - 10) > ts.OFF_TARGET


def test_a_grey_region_has_no_hue_to_aim():
    samples = _samples([[40, 40, 40], [120, 120, 120], [200, 200, 200]])
    solution = ts.solve(samples, ts.Target(ts.MEAN, hue=120), _shift(METHOD_PERCEPTUAL))
    assert solution.amounts["hue"] == 0
    assert solution.notes == (ts.NO_HUE_NOTE,)


def test_an_unreachable_saturation_stops_at_the_limit_and_says_so():
    pale = _samples([[200, 190, 185], [180, 175, 170], [220, 215, 205]])
    solution = ts.solve(pale, ts.Target(ts.MEAN, saturation=90), _shift(METHOD_PERCEPTUAL))
    assert solution.amounts["saturation"] == 100
    reached = round(solution.after.saturation)
    assert solution.notes == (f"Saturation reached {reached} %, the closest this can get.",)


def test_spread_hues_say_so():
    wheel = _samples([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0], [0, 255, 255],
                      [255, 0, 255]])
    solution = ts.solve(wheel, ts.Target(ts.MEAN, hue=90), _shift(METHOD_PERCEPTUAL))
    assert ts.SPREAD_NOTE in solution.notes


def _range_shift(bounds, *, other=None):
    """A closure moving one range's knobs, `other` (a fixed edit) applied beside it."""
    def shift(rgb, hue=0.0, saturation=0.0, lightness=0.0, midtones=0.0):
        edit = HueRangeEdit(bounds, hue=hue, saturation=saturation, lightness=lightness,
                            midtones=midtones)
        return hsl_shift_ranges_rgb(rgb, ranges=(edit,) if other is None else (edit, other))
    return shift


def _range_samples(hues, bounds) -> ts.Samples:
    rgb = np.array([[round(v * 255) for v in colorsys.hls_to_rgb(h / 360.0, 0.5, 0.8)]
                    for h in hues], dtype=np.uint8)
    hue, chroma, lightness = measure_colours(rgb)
    return ts.Samples(rgb, range_weights(hue, chroma, lightness, bounds))


#: No core, a half-circle falloff either side: colours near 90 deg weigh about 0.5.
HALF_REDS = HueRangeBounds(0, 0, 180, 180)
NEAR_90 = (84, 87, 90, 93, 96)


@pytest.mark.parametrize("search", ("seed", "bracket"))
def test_a_bracketed_hue_search_lands_a_range_the_seed_undershoots(search):
    samples = _range_samples(NEAR_90, HALF_REDS)
    solution = ts.solve(samples, ts.Target(ts.MEAN, hue=130), _range_shift(HALF_REDS),
                        start={}, integer=True, hue_search=search)
    miss = abs(ts._wrap(solution.after.hue - 130))
    if search == "bracket":
        assert miss <= ts.HUE_OFF_TARGET
        assert solution.notes == ()
    else:
        # The control: three passes of seeding at half weight leave an eighth of the way.
        assert miss > ts.HUE_OFF_TARGET


def test_a_bracketed_hue_search_clamps_rather_than_wrapping():
    """From +150 a seed toward 250 deg would wrap to about -125, turning the
    range the far way; the nearest a range can get is the +180 end."""
    samples = _range_samples(NEAR_90, HALF_REDS)
    solution = ts.solve(samples, ts.Target(ts.MEAN, hue=250), _range_shift(HALF_REDS),
                        start={"hue": 150}, integer=True, hue_search="bracket")
    assert solution.amounts["hue"] == ts.HUE_LIMIT
    assert abs(ts._wrap(solution.after.hue - 180)) <= ts.HUE_OFF_TARGET
    assert solution.notes == ("Hue reached 180 deg, the nearest these colours land.",)


@pytest.mark.parametrize("hue_amount", (-180.0, 180.0, 90.0))
@pytest.mark.parametrize("clamped", (True, False))
def test_a_hue_knob_at_180_is_a_limit_only_for_a_range(clamped, hue_amount):
    """A range's hue is held to -180..180, so the end is a limit; a whole
    image's wraps, so a miss there with other targets is their pull. Two
    figures aimed, so only the limit rule can choose "nearest"."""
    target = ts.Target(ts.MEAN, hue=60, saturation=50)
    after = ts.Stats(ts.MEAN, hue=240.0, saturation=50.0, lightness=50.0, resultant=1.0)
    amounts = {"hue": hue_amount, "saturation": 0.0, "lightness": 0.0}
    notes = ts._notes(target, amounts, after, False, "lightness", clamped_hue=clamped)
    limited = clamped and abs(hue_amount) == ts.HUE_LIMIT
    wording = (
        "the nearest these colours land." if limited else "the targets pull against each other."
    )
    assert notes == (f"Hue reached 240 deg{', ' if limited else '; '}{wording}",)


def test_whole_numbers_choose_floor_or_ceiling_by_the_miss():
    """Rounding the search's 11.27 gives 11, 0.65 % off; 12 lands within 0.01 %."""
    samples = _samples([[141, 138, 110], [160, 11, 65], [59, 86, 17]])
    target = ts.Target(ts.MEAN, saturation=43)
    shift = _shift(METHOD_PERCEPTUAL)
    loose = ts.solve(samples, target, shift)
    rounded = shift(samples.rgb, saturation=round(loose.amounts["saturation"]))
    assert abs(ts.statistics(ts.Samples(rounded, samples.weights)).saturation - 43) > ts.DEAD_BAND
    whole = ts.solve(samples, target, shift, integer=True)
    assert whole.amounts["saturation"] == int(whole.amounts["saturation"])
    assert abs(whole.after.saturation - 43) <= ts.DEAD_BAND


def test_the_whole_number_grid_has_its_own_note():
    """At 76 % chroma one Perceptual step moves about 2.3 %, so the best
    integer misses 77.5 by more than 1 %: that is the grid, not a limit."""
    samples = _samples([[200, 30, 120]])
    target = ts.Target(ts.MEAN, saturation=77.5)
    loose = ts.solve(samples, target, _shift(METHOD_PERCEPTUAL))
    assert abs(loose.after.saturation - 77.5) <= ts.OFF_TARGET
    solution = ts.solve(samples, target, _shift(METHOD_PERCEPTUAL), integer=True)
    reached = round(solution.after.saturation)
    assert solution.notes == (f"Saturation reached {reached} %, the nearest whole-number setting.",)


def test_a_start_means_zero_amounts_are_not_the_untouched_samples():
    """The showing range at zero, another range edited: `before` is what the
    closure gives, which is not the raw samples' figures."""
    samples = _samples(SPRITE)
    greens = HueRangeEdit(HueRangeBounds(105, 135, 30, 30), hue=60, lightness=30)
    shift = _range_shift(HueRangeBounds(345, 15, 30, 30), other=greens)
    target = ts.Target(ts.MEAN, hue=10)
    solution = ts.solve(samples, target, shift, start=dict(ts.ZERO_AMOUNTS), integer=True,
                        hue_search="bracket")
    edited = ts.statistics(ts.Samples(shift(samples.rgb), samples.weights))
    assert solution.before == edited
    assert solution.before != ts.statistics(samples)


def test_a_start_solving_to_zero_still_measures_after():
    """Lightness +30 set, then aimed back at where it was unedited: the
    answer is 0, and `after` must be measured there, not copied from
    `before`, which was measured at +30."""
    samples = _samples(SPRITE)
    shift = _shift(METHOD_HSL)
    figure = ts.statistics(samples).lightness
    solution = ts.solve(samples, ts.Target(ts.MEAN, lightness=figure), shift,
                        start={"lightness": 30}, integer=True)
    assert solution.is_identity
    assert solution.after == ts.statistics(samples)
    assert solution.after != solution.before


def test_an_empty_target_with_a_start_answers_the_start():
    samples = _samples(SPRITE)
    start = {"hue": 30, "saturation": 10}
    solution = ts.solve(samples, ts.Target(ts.MEAN), _shift(METHOD_PERCEPTUAL), start=start)
    assert solution.amounts == {**ts.ZERO_AMOUNTS, "hue": 30.0, "saturation": 10.0}
    shifted = _shift(METHOD_PERCEPTUAL)(samples.rgb, **solution.amounts)
    assert solution.before == ts.statistics(ts.Samples(shifted, samples.weights))


@pytest.mark.parametrize(("rgba", "expected"), [
    ((200, 40, 40, 255), {"hue": 0, "saturation": 63, "lightness": 47}),
    ((120, 124, 120, 255), {"hue": None, "saturation": 2, "lightness": 48}),
    ((200, 40, 40), {"hue": 0, "saturation": 63, "lightness": 47}),
    ((200, 40, 40, 0), None),
])
def test_targets_from_colour(rgba, expected):
    assert ts.targets_from_colour(rgba) == expected


def test_a_full_size_solve_meets_its_time_budget():
    rng = np.random.default_rng(5)
    rgb = rng.integers(0, 256, (1 << (3 * ts.POOL_BITS), 3), dtype=np.uint8)
    samples = ts.Samples(rgb, rng.random(len(rgb)) + 0.5)
    target = ts.Target(ts.MEAN, hue=200, saturation=30, lightness=60)
    shift = _shift(METHOD_PERCEPTUAL)
    best = min(_timed(lambda: ts.solve(samples, target, shift)) for _ in range(2))
    # The gate is 0.3 s on the development machine; the suite shares the CPU.
    assert best < 1.0


def _timed(call) -> float:
    start = time.perf_counter()
    call()
    return time.perf_counter() - start


def test_gather_on_a_large_layer_stays_within_its_memory_bound():
    rng = np.random.default_rng(6)
    pixels = rng.integers(0, 256, (4000, 4000, 4), dtype=np.uint8)
    doc = _rgba_document(pixels)
    tracemalloc.start()
    try:
        samples = ts.gather(doc)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # One float64 plane of this layer is 128 MB; the colour table and bands stay under half.
    assert peak < 4000 * 4000 * 8 / 2
    assert len(samples.weights) <= 1 << (3 * ts.POOL_BITS)

