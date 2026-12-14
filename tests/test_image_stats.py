"""`core/image_stats.py`: whole-image statistics, Qt-free.

The numbers are worked by hand against tiny documents rather than compared
with a second implementation, since the rules worth pinning (what is
excluded, how a feather weights, which way a tie or an even split goes) are
exactly what a self-comparison cannot see.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from daubed.core import histogram, image_stats
from daubed.core.document import Document, save_flatten
from daubed.core.geometry import Rect, Size
from daubed.core.image_stats import compute, report_text
from daubed.core.layer import BlendMode, Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.progress import CancelAfter, Cancelled, RecordingProgress
from daubed.core.selection import Selection


def _rgba(*layers) -> Document:
    built = [
        Layer(pixels=np.asarray(p, dtype=np.uint8), name=f"L{i}") for i, p in enumerate(layers)
    ]
    h, w = built[0].pixels.shape[:2]
    return Document(size=Size(w, h), kind=PixelKind.RGBA8, layers=built)


def _indexed(entries, *layers) -> Document:
    entries = np.asarray(entries, dtype=np.uint8)
    built = [
        Layer(pixels=np.asarray(p, dtype=np.uint8), name=f"L{i}") for i, p in enumerate(layers)
    ]
    h, w = built[0].pixels.shape
    return Document(
        size=Size(w, h),
        kind=PixelKind.INDEX8,
        layers=built,
        palette=Palette(entries=entries, trns_length=len(entries)),
    )


#: Red 10, 20, 30, 40; green 0, 0, 100, 200; every pixel fully saturated.
FOUR = [
    [[10, 0, 0, 255], [20, 0, 0, 255]],
    [[30, 100, 0, 255], [40, 200, 0, 255]],
]


def test_a_hand_worked_truecolour_image():
    stats = compute(_rgba(FOUR))
    red = stats.channel("red")
    assert (red.minimum, red.maximum, red.mean) == (10, 40, 25.0)
    # An even split takes the upper level, not np.median's 25.
    assert red.median == 30
    assert red.std == pytest.approx(math.sqrt(125))
    green = stats.channel("green")
    assert (green.minimum, green.maximum, green.mean, green.median) == (0, 200, 75.0, 100)
    alpha = stats.channel("alpha")
    assert (alpha.minimum, alpha.maximum, alpha.std) == (255, 255, 0.0)
    lumas = [0.299 * r + 0.587 * g for r, g in ((10, 0), (20, 0), (30, 100), (40, 200))]
    assert stats.channel("luma").mean == pytest.approx(sum(lumas) / 4)
    assert stats.channel("luma").median == round(lumas[2])
    assert stats.channel("luma").std == pytest.approx(np.std(lumas))
    assert stats.darkest.rgba == (10, 0, 0, 255)
    assert stats.brightest.rgba == (40, 200, 0, 255)
    # All four have saturation 1, so the tie goes to the highest value.
    assert stats.most_saturated.rgba == (40, 200, 0, 255)
    # All four occur once, so the lowest packed RGB wins.
    assert stats.most_common.rgba == (10, 0, 0, 255)
    assert (stats.visible, stats.transparent, stats.distinct) == (4, 0, 4)
    assert stats.mean_rgba == (25.0, 75.0, 0.0, 255.0)
    assert stats.median_rgba == (30, 100, 0, 255)
    assert (stats.scope, stats.feathered, stats.palette_size) == ("image", False, None)


def test_fully_transparent_pixels_are_counted_apart_and_left_out():
    pixels = np.array(FOUR, dtype=np.uint8)
    pixels[0, 0] = (250, 250, 250, 0)
    stats = compute(_rgba(pixels))
    assert (stats.visible, stats.transparent) == (3, 1)
    assert stats.channel("red").minimum == 20


def test_partial_alpha_counts_in_full_and_reports_its_own_row():
    pixels = np.array(FOUR, dtype=np.uint8)
    pixels[0, 0, 3] = 1
    stats = compute(_rgba(pixels))
    assert stats.visible == 4
    assert stats.channel("alpha").minimum == 1


#: Index 5 is transparent, index 3 duplicates index 1's RGB, index 4 is half alpha.
PALETTE = [
    (0, 0, 0, 255),
    (255, 0, 0, 255),
    (0, 255, 0, 255),
    (255, 0, 0, 255),
    (0, 0, 255, 128),
    (9, 9, 9, 0),
]


def test_an_indexed_image_counts_by_index_with_the_transparent_index_at_5():
    stats = compute(_indexed(PALETTE, [[5, 1, 3], [1, 2, 5]]))
    assert (stats.visible, stats.transparent) == (4, 2)
    assert stats.channel("red").mean == pytest.approx((255 * 3) / 4)
    assert (stats.palette_used, stats.palette_size, stats.distinct) == (3, 6, None)
    # Index 1 is used twice; its duplicate at 3 is a separate sample.
    assert stats.most_common == image_stats.Found((255, 0, 0, 255), 1)
    # 1 and 3 tie on luma; the lower index wins.
    assert stats.darkest.index == 1
    assert stats.brightest.index == 2
    assert stats.most_saturated.index == 1


def test_a_palette_with_two_transparent_indices_excludes_both():
    entries = [(0, 0, 0, 0), (1, 1, 1, 0), (200, 0, 0, 255)]
    stats = compute(_indexed(entries, [[0, 1, 2]]))
    assert (stats.visible, stats.transparent) == (1, 2)
    assert stats.channel("red").minimum == 200


def test_an_index_past_the_palettes_end_counts_as_transparent():
    entries = [(10, 0, 0, 255), (20, 0, 0, 255), (30, 0, 0, 255)]
    stats = compute(_indexed(entries, [[0, 7, 2]]))
    assert (stats.visible, stats.transparent) == (2, 1)


def test_an_indexed_selection_narrows_too():
    doc = _indexed(PALETTE, [[5, 1, 3], [1, 2, 5]])
    stats = compute(doc, selection=Selection.from_rect(Rect(1, 1, 1, 1)))
    assert stats.visible == 1
    assert stats.most_common.index == 2


def test_a_hidden_layer_is_excluded_and_a_blend_layer_counts_as_composited():
    rng = np.random.default_rng(3)
    doc = _rgba(*(rng.integers(0, 256, (5, 7, 4), dtype=np.uint8) for _ in range(3)))
    doc.layers[1].blend_mode = BlendMode.MULTIPLY
    doc.layers[2].visible = False
    assert compute(doc) == compute(_rgba(save_flatten(doc)))


def test_frame_samples_that_layer_alone():
    rng = np.random.default_rng(4)
    a, b = (rng.integers(0, 256, (4, 6, 4), dtype=np.uint8) for _ in range(2))
    stats = compute(_rgba(a, b), frame=1)
    assert dataclasses.replace(stats, frame=None) == compute(_rgba(b))
    assert stats.frame == 1


def test_a_rectangular_selection_narrows():
    stats = compute(_rgba(FOUR), selection=Selection.from_rect(Rect(0, 0, 1, 2)))
    assert stats.scope == "selection"
    assert stats.visible == 2
    assert stats.channel("red").mean == 20.0


def test_a_feathered_selection_weights_by_coverage():
    doc = _rgba([[[0, 0, 0, 255], [200, 0, 0, 255]]])
    feather = Selection.from_coverage(Rect(0, 0, 2, 1), np.array([[255, 128]], dtype=np.uint8))
    stats = compute(doc, selection=feather)
    share = 128 / 255
    assert stats.feathered
    assert stats.visible == 2
    assert stats.channel("red").mean == pytest.approx(200 * share / (1 + share))


def test_the_document_selection_is_the_default_and_none_means_the_whole_image():
    doc = _rgba(FOUR)
    doc.selection = Selection.from_rect(Rect(0, 0, 1, 1))
    assert compute(doc).visible == 1
    assert compute(doc, selection=None).visible == 4


def test_nothing_visible_gives_none():
    assert compute(_rgba(np.zeros((3, 3, 4), dtype=np.uint8))) is None
    pixels = np.zeros((3, 3, 4), dtype=np.uint8)
    pixels[0, 0] = (1, 2, 3, 255)
    doc = _rgba(pixels)
    assert compute(doc, selection=Selection.from_rect(Rect(1, 1, 2, 2))) is None
    assert compute(doc, selection=Selection.from_rect(Rect(10, 10, 2, 2))) is None
    assert compute(_indexed(PALETTE, [[5, 5]])) is None


def test_ties_go_to_the_earliest_pixel_whatever_the_banding(monkeypatch):
    # Green and red share saturation 1 and value 1; green comes first.
    doc = _rgba([[[0, 255, 0, 255]], [[255, 0, 0, 255]]])
    assert compute(doc).most_saturated.rgba == (0, 255, 0, 255)
    monkeypatch.setattr(image_stats, "BAND_PIXELS", 1)
    assert compute(doc).most_saturated.rgba == (0, 255, 0, 255)
    assert compute(doc) == compute(doc)


def _assert_same(one, other):
    """Equal field by field, floats to rounding: banding changes the order a
    weighted sum adds up in, and so its last bits."""
    a, b = dataclasses.asdict(one), dataclasses.asdict(other)
    for key in a:
        if key in ("channels", "mean_rgba"):
            assert np.allclose(
                np.array(
                    [list(row.values()) if isinstance(row, dict) else row for row in a[key]],
                    dtype=float,
                ),
                np.array(
                    [list(row.values()) if isinstance(row, dict) else row for row in b[key]],
                    dtype=float,
                ),
                rtol=1e-12,
                atol=1e-9,
            ), key
        else:
            assert a[key] == b[key], key


def test_band_boundaries_change_nothing(monkeypatch):
    rng = np.random.default_rng(5)
    layers = [rng.integers(0, 256, (23, 37, 4), dtype=np.uint8) for _ in range(2)]
    layers[0][rng.random((23, 37)) < 0.3, 3] = 0
    doc = _rgba(*layers)
    doc.layers[1].opacity = 0.5
    feather = Selection.from_coverage(
        Rect(2, 3, 30, 18), rng.integers(0, 256, (18, 30), dtype=np.uint8)
    )
    for selection in (None, feather):
        whole = compute(doc, selection=selection)
        with monkeypatch.context() as patch:
            patch.setattr(image_stats, "BAND_PIXELS", 1)
            banded = compute(doc, selection=selection)
        _assert_same(whole, banded)


def test_both_colour_count_paths_agree(monkeypatch):
    rng = np.random.default_rng(6)
    pixels = rng.integers(0, 4, (30, 40, 4), dtype=np.uint8) * 60
    pixels[:, :, 3] = 255
    doc = _rgba(pixels)
    monkeypatch.setattr(image_stats, "SMALL_COUNT_PIXELS", 10**9)
    small = compute(doc)
    monkeypatch.setattr(image_stats, "SMALL_COUNT_PIXELS", 0)
    # Several bands, so the large path's counts merge across them.
    monkeypatch.setattr(image_stats, "BAND_PIXELS", 40 * 7)
    large = compute(doc)
    assert (small.distinct, small.most_common) == (large.distinct, large.most_common)
    assert small.distinct == len(np.unique(pixels[:, :, :3].reshape(-1, 3), axis=0))


def test_progress_hears_one_report_per_band_and_cancel_propagates(monkeypatch):
    doc = _rgba(np.full((5, 4, 4), 200, dtype=np.uint8))
    monkeypatch.setattr(image_stats, "BAND_PIXELS", 4)
    recorder = RecordingProgress()
    compute(doc, progress=recorder)
    assert [(done, total) for done, total, _ in recorder.calls] == [(n, 5) for n in range(1, 6)]
    with pytest.raises(Cancelled):
        compute(doc, progress=CancelAfter(2))


def test_every_value_handed_out_is_a_python_int():
    for stats in (compute(_rgba(FOUR)), compute(_indexed(PALETTE, [[5, 1, 3], [1, 2, 5]]))):
        for found in (stats.darkest, stats.brightest, stats.most_saturated, stats.most_common):
            assert all(type(c) is int for c in found.rgba)
            assert found.index is None or type(found.index) is int
    assert type(compute(_indexed(PALETTE, [[1]])).most_common.index) is int


def test_cost_units_is_scope_pixels_times_visible_layers():
    doc = _rgba(*(np.zeros((4, 5, 4), dtype=np.uint8) for _ in range(3)))
    doc.layers[0].visible = False
    assert image_stats.cost_units(doc) == 40
    assert image_stats.cost_units(doc, frame=1) == 20
    assert image_stats.cost_units(doc, selection=Selection.from_rect(Rect(0, 0, 2, 2))) == 8


def test_report_text_names_each_item_once_in_a_fixed_order():
    text = report_text(compute(_rgba(FOUR)))
    labels = [
        "Whole image, 4 visible pixels",
        "Red\t10\t40\t25.0\t30\t11.2",
        "Green", "Blue", "Alpha", "Luma",
        "Mean colour", "Median colour", "Darkest", "Brightest",
        "Most saturated", "Most common (RGB): #0A0000",
        "Distinct colours: 4",
    ]
    positions = [text.index(label) for label in labels]
    assert positions == sorted(positions)
    for label in labels[6:]:
        assert text.count(label) == 1
    indexed = report_text(compute(_indexed(PALETTE, [[5, 1, 3], [1, 2, 5]])))
    assert "Palette entries used: 3 of 6" in indexed
    assert "2 transparent pixels not counted" in indexed
    assert "(index 1)" in indexed


def test_an_l_shaped_selection_counts_only_its_shape():
    mask = np.array([[True, False], [True, True]])
    stats = compute(_rgba(FOUR), selection=Selection.from_mask(Rect(0, 0, 2, 2), mask))
    assert stats.visible == 3
    assert stats.channel("red").mean == pytest.approx((10 + 30 + 40) / 3)
    mask = np.array([[False, True, False], [True, True, False]])
    doc = _indexed(PALETTE, [[5, 1, 3], [1, 2, 5]])
    stats = compute(doc, selection=Selection.from_mask(Rect(0, 0, 3, 2), mask))
    assert (stats.visible, stats.transparent) == (3, 0)
    assert stats.most_common.index == 1


def test_an_indexed_feather_weights_by_coverage():
    doc = _indexed(PALETTE, [[1, 2]])
    feather = Selection.from_coverage(Rect(0, 0, 2, 1), np.array([[255, 128]], dtype=np.uint8))
    stats = compute(doc, selection=feather)
    share = 128 / 255
    assert stats.feathered
    assert stats.channel("red").mean == pytest.approx(255 / (1 + share))


def test_a_feather_weights_the_luma_row_too():
    doc = _rgba([[[0, 0, 0, 255], [200, 0, 0, 255]]])
    feather = Selection.from_coverage(Rect(0, 0, 2, 1), np.array([[255, 128]], dtype=np.uint8))
    share = 128 / 255
    luma = compute(doc, selection=feather).channel("luma")
    mean = 0.299 * 200 * share / (1 + share)
    assert luma.mean == pytest.approx(mean)
    assert luma.std == pytest.approx(
        math.sqrt((mean**2 + share * (59.8 - mean) ** 2) / (1 + share))
    )


def test_the_luma_row_agrees_with_the_curves_luma_histogram():
    rng = np.random.default_rng(7)
    pixels = rng.integers(0, 256, (9, 11, 4), dtype=np.uint8)
    pixels[:, :, 3] = 255
    doc = _rgba(pixels)
    counts = histogram.tone_histograms(doc)[histogram.LUMA_ROW]
    used = np.flatnonzero(counts)
    luma = compute(doc).channel("luma")
    assert (luma.minimum, luma.maximum) == (used[0], used[-1])
    assert luma.median == histogram.percentile_level(counts, 0.5)


GREY = (128, 128, 128, 255)


def test_each_extreme_ties_to_the_earlier_pixel_across_band_rows(monkeypatch):
    """Each tied pair sits at (1, y) then (0, y + 1): one band per row, the
    second of a pair has the lower column, so only the band's row offset
    keeps the first one first."""
    first_dark, second_dark = (11, 1, 4, 255), (0, 0, 38, 255)
    first_bright, second_bright = (254, 255, 221, 255), (243, 254, 255, 255)
    first_sat, second_sat = (0, 255, 0, 255), (255, 0, 0, 255)
    rows = [
        [GREY, first_dark], [second_dark, GREY],
        [GREY, first_bright], [second_bright, GREY],
        [GREY, first_sat], [second_sat, GREY],
    ]
    doc = _rgba(rows)
    monkeypatch.setattr(image_stats, "BAND_PIXELS", 1)
    stats = compute(doc)
    assert stats.darkest.rgba == first_dark
    assert stats.brightest.rgba == first_bright
    assert stats.most_saturated.rgba == first_sat
