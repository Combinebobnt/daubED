"""Threshold pixel, history and histogram contracts independent of the dialog."""

import numpy as np
import pytest

from daubed import preset_store
from daubed.core import threshold
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.preview import LayersPreview, WindowPreview, preview_for
from daubed.core.selection import Selection
from daubed.core.threshold import ThresholdHistogramCache, resolve_indexed_endpoints
from daubed.ops.macro import Macro, MacroStep, replay
from daubed.ops.over_layers import apply_over_layers, layers_refusal
from daubed.ops.threshold import ThresholdOperation

LOW = (1, 5, 9, 255)
HIGH = (240, 210, 180, 255)
RGB_OUTPUTS = {"low_colour": (*LOW[:3], 0), "high_colour": (*HIGH[:3], 23)}
INDEX_OUTPUTS = {"low_index": 1, "high_index": 2}


def _indexed_palette():
    return Palette(np.array([
        [12, 12, 12, 255], [80, 80, 80, 255], [80, 80, 80, 255], [255, 255, 255, 64],
        [15, 15, 15, 0], [230, 230, 230, 0], [0, 218, 0, 255], [199, 199, 199, 255],
    ], dtype=np.uint8), trns_length=7)


def _doc(*layers, palette=None, active=0):
    h, w = np.asarray(layers[0]).shape[:2]
    return Document(
        size=Size(w, h),
        kind=PixelKind.RGBA8 if palette is None else PixelKind.INDEX8,
        layers=[Layer(np.array(pixels, dtype=np.uint8), name=f"Layer {i}")
                for i, pixels in enumerate(layers)],
        palette=palette, active_index=active,
    )


@pytest.mark.parametrize("cutoff, expected", [
    (0, [HIGH] * 5),
    (128, [LOW, LOW, HIGH, HIGH, HIGH]),
    (255, [LOW, LOW, LOW, LOW, HIGH]),
])
def test_cutoff_includes_equality(cutoff, expected):
    doc = _doc([[(v, v, v, 255) for v in (0, 127, 128, 129, 255)]])
    assert ThresholdOperation().apply(doc, {"cutoff": cutoff, **RGB_OUTPUTS})
    np.testing.assert_array_equal(doc.active_layer.pixels[0], expected)


@pytest.mark.parametrize("source, expected", [
    ("luma", [LOW, HIGH, LOW, HIGH]),
    ("red", [HIGH, LOW, LOW, LOW]),
    ("green", [LOW, HIGH, LOW, HIGH]),
    ("blue", [LOW, LOW, HIGH, LOW]),
])
def test_sources_read_channels_or_rounded_luma(source, expected):
    # G=218 is exactly the high bin after rounding (127.966 before rounding).
    doc = _doc([[(255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255), (0, 218, 0, 255)]])
    assert ThresholdOperation().apply(doc, {"source": source, **RGB_OUTPUTS})
    np.testing.assert_array_equal(doc.active_layer.pixels[0], expected)


@pytest.mark.parametrize("source", ["luma", "red", "green", "blue"])
def test_truecolour_classifies_straight_colour_and_preserves_alpha(source):
    doc = _doc([[(255, 255, 255, 64), (171, 2, 193, 0)]])
    assert ThresholdOperation().apply(doc, {"source": source, **RGB_OUTPUTS})
    np.testing.assert_array_equal(
        doc.active_layer.pixels[0], [(*HIGH[:3], 64), (171, 2, 193, 0)],
    )


def test_alpha_includes_fully_transparent_truecolour_and_makes_both_outputs_opaque():
    doc = _doc([[(255, 255, 255, 0), (0, 0, 0, 127), (0, 0, 0, 128)]])
    assert ThresholdOperation().apply(doc, {"source": "alpha", **RGB_OUTPUTS})
    np.testing.assert_array_equal(doc.active_layer.pixels[0], [LOW, LOW, HIGH])


def test_alpha_feather_uses_premultiplied_coverage_not_straight_rgba():
    original = (255, 255, 255, 64)
    doc = _doc([[original] * 6] * 5)
    doc.selection = Selection.from_coverage(
        Rect(2, 1, 3, 3), np.array([[255, 255, 255], [0, 128, 255], [255, 255, 255]], np.uint8),
    )
    assert ThresholdOperation().apply(doc, {"source": "alpha"})
    np.testing.assert_array_equal(doc.active_layer.pixels[2], [
        original, original, original, (51, 51, 51, 160), (0, 0, 0, 255), original,
    ])


@pytest.mark.parametrize("source, expected", [
    ("luma", [1, 2, 4, 5, 2, 200]),
    ("red", [1, 2, 4, 5, 1, 200]),
    ("green", [1, 2, 4, 5, 2, 200]),
    ("blue", [1, 2, 4, 5, 1, 200]),
    ("alpha", [2, 1, 1, 1, 2, 200]),
])
def test_indexed_outputs_are_literal_bytes_not_palette_colours(source, expected):
    palette = _indexed_palette()
    plte, trns = palette.to_rgb_bytes(), palette.to_alpha_bytes()
    doc = _doc([[0, 3, 4, 5, 6, 200]], palette=palette)
    assert ThresholdOperation().apply(doc, {"source": source, **INDEX_OUTPUTS})
    np.testing.assert_array_equal(doc.active_layer.pixels[0], expected)
    assert doc.palette is palette
    assert palette.to_rgb_bytes() == plte and palette.to_alpha_bytes() == trns
    assert not palette.entries.flags.writeable and palette.trns_length == 7


def test_indexed_output_uses_its_own_alpha_including_zero():
    doc = _doc([[0, 3, 6]], palette=_indexed_palette())
    assert ThresholdOperation().apply(doc, {"low_index": 5, "high_index": 3})
    np.testing.assert_array_equal(doc.active_layer.pixels, [[5, 3, 3]])
    np.testing.assert_array_equal(doc.palette.alphas[doc.active_layer.pixels], [[0, 64, 64]])


@pytest.mark.parametrize("entries, expected", [
    ([(0, 240), (80, 255), (80, 255), (210, 255), (210, 255), (255, 240)], (1, 3)),
    ([(0, 0), (200, 90), (20, 40), (240, 0), (200, 190)], (2, 1)),
    ([(255, 0), (10, 0), (255, 0)], (1, 0)),
    ([(81, 47)], (0, 0)),
])
def test_auto_resolves_palette_local_extrema_with_lowest_index_ties(entries, expected):
    palette = Palette(np.array([(v, v, v, a) for v, a in entries], dtype=np.uint8))
    assert resolve_indexed_endpoints(palette, -1, -1) == expected
    assert resolve_indexed_endpoints(palette, 0, -1) == (0, expected[1])
    assert resolve_indexed_endpoints(palette, -1, 0) == (expected[0], 0)
    assert resolve_indexed_endpoints(palette, 0, 0) == (0, 0)


@pytest.mark.parametrize("field, label", [
    ("low_index", "Below cutoff"), ("high_index", "At or above cutoff"),
])
def test_invalid_index_refuses_but_does_not_prevent_opening(field, label):
    doc = _doc([[0, 3]], palette=_indexed_palette())
    op = ThresholdOperation()
    op.set_option(field, 200)
    chosen = op.options
    assert op.can_open(doc).enabled and op.option(field) == 200
    availability = op.can_run(doc)
    assert not availability.enabled
    assert availability.reason == (
        f"{label} index 200 is not in this palette. Use Auto or an index from 0 to 7."
    )
    assert preview_for(op, chosen, doc) is None
    assert not op.apply(doc, chosen)
    assert not doc.history.undo_items()
    np.testing.assert_array_equal(doc.active_layer.pixels, [[0, 3]])
    assert preview_for(op, {**chosen, field: -1}, doc) is not None


def test_standalone_macro_refuses_a_missing_explicit_index():
    doc = _doc([[0, 3]], palette=_indexed_palette())
    macro = Macro("cutout", "Cutout", (MacroStep("threshold", {"high_index": 200}),))
    result = replay(macro, doc, {"threshold": ThresholdOperation})
    assert result.refused_at == 0 and result.applied == 0
    assert "At or above cutoff index 200" in result.reason and "0 to 7" in result.reason
    assert not doc.history.undo_items()
    np.testing.assert_array_equal(doc.active_layer.pixels, [[0, 3]])


def test_inactive_outputs_are_greyed_with_reasons_and_do_not_block_other_kind():
    rgb = _doc([[LOW, HIGH]])
    indexed = _doc([[0, 3]], palette=_indexed_palette())
    op = ThresholdOperation()
    op.set_option("high_index", 200)
    for name in ("low_index", "high_index"):
        state = op.option_state(name, rgb)
        assert not state.enabled
        assert state.reason == "Index outputs are only used on indexed images."
        assert op.option_state(name, indexed).enabled
    for name in ("low_colour", "high_colour"):
        state = op.option_state(name, indexed)
        assert not state.enabled
        assert state.reason == "RGB outputs are only used on truecolour images."
        assert op.option_state(name, rgb).enabled
    assert op.can_run(rgb).enabled and op.apply(rgb, op.options)
    assert op.apply(indexed, {"low_colour": object(), **INDEX_OUTPUTS})
    np.testing.assert_array_equal(indexed.active_layer.pixels, [[1, 2]])


def test_schema_and_preset_round_trip_keep_auto_and_discard_swatch_alpha(tmp_path):
    op = ThresholdOperation()
    source = op.find_option("source")
    assert source.choices == tuple(zip(
        ("luma", "red", "green", "blue", "alpha"), ("Brightness", "Red", "Green", "Blue", "Alpha"),
    ))
    assert "rounded Rec.601 luma" in source.tip and "writes opaque colours" in source.tip
    assert "Zero-alpha output is transparent" in op.find_option("high_index").tip
    op.set_option("high_colour", RGB_OUTPUTS["high_colour"])
    op.set_option("high_index", 4)
    assert op.option("high_colour") == HIGH
    operations = {op.name: type(op)}
    preset = preset_store.save("Cutout", op.name, op.options, tmp_path, operations)
    loaded, errors = preset_store.load_all(tmp_path, op.name, operations)
    assert not errors
    assert loaded[0].values == preset.values == op.options
    assert loaded[0].values["low_index"] == -1
    assert loaded[0].values["high_index"] == 4 and loaded[0].values["high_colour"] == HIGH


def test_same_output_is_legal_and_unchanged_pixels_add_no_undo():
    doc = _doc([[1, 1, 4, 5]], palette=_indexed_palette())
    assert not ThresholdOperation().apply(doc, {"low_index": 1, "high_index": 1})
    assert not doc.history.undo_items()


@pytest.mark.parametrize("field, value, reason", [
    ("locked", True, "locked"), ("visible", False, "hidden"),
])
def test_hidden_or_locked_layer_refuses_direct_and_multi_layer_calls(field, value, reason):
    doc = _doc([[0, 3]], [[3, 0]], palette=_indexed_palette(), active=1)
    setattr(doc.active_layer, field, value)
    op = ThresholdOperation()
    gate = op.can_open(doc)
    assert not gate.enabled and reason in gate.reason.lower()
    assert op.can_run(doc, INDEX_OUTPUTS) == gate
    assert not op.apply(doc, INDEX_OUTPUTS)
    assert layers_refusal(op, doc, [0, 1], INDEX_OUTPUTS) == gate.reason
    assert preview_for(op, INDEX_OUTPUTS, doc, layers=[0, 1]) is None
    assert not doc.history.undo_items()
    np.testing.assert_array_equal(doc.layers[0].pixels, [[0, 3]])
    np.testing.assert_array_equal(doc.layers[1].pixels, [[3, 0]])


def test_hard_selection_with_a_hole_previews_selected_layers_and_undoes_together():
    layers = [[[0] * 5] * 4, [[7] * 5] * 4, [[3] * 5] * 4]
    doc = _doc(*layers, palette=_indexed_palette(), active=2)
    mask = np.ones((3, 3), dtype=bool)
    mask[1, 1] = False
    selection = Selection.from_mask(Rect(1, 1, 3, 3), mask)
    doc.selection = selection
    op = ThresholdOperation()
    spec = preview_for(op, INDEX_OUTPUTS, doc, layers=[2, 0])
    assert isinstance(spec, LayersPreview)
    assert op.can_open(doc).enabled and op.can_run(doc, INDEX_OUTPUTS).enabled
    views = []
    for part, i, selected in zip(spec.parts, (0, 2), (1, 2)):
        expected = np.array(layers[i], dtype=np.uint8)
        expected[1:, 1:4][mask] = selected
        assert isinstance(part, WindowPreview) and part.pointwise
        assert part.layer_uid == doc.layers[i].uid
        np.testing.assert_array_equal(part.render(doc.rect), expected)
        cropped = Rect(1, 1, 4, 3)
        np.testing.assert_array_equal(part.render(cropped, step=2), expected[1:4:2, 1:5:2])
        views.append(expected)
    for layer, pixels in zip(doc.layers, layers):
        np.testing.assert_array_equal(layer.pixels, pixels)
    assert not doc.history.undo_items()

    outcome = apply_over_layers(
        op, doc, [2, 0], INDEX_OUTPUTS, describe=lambda n: f"Threshold ({n})",
    )
    assert outcome.changed == 2 and doc.active_index == 2 and doc.selection is selection
    assert [item.description for item in doc.history.undo_items()] == ["Threshold (2)"]
    applied = [views[0], layers[1], views[1]]
    for layer, pixels in zip(doc.layers, applied):
        np.testing.assert_array_equal(layer.pixels, pixels)
    assert doc.history.undo(doc)
    for layer, pixels in zip(doc.layers, layers):
        np.testing.assert_array_equal(layer.pixels, pixels)
    assert doc.history.redo(doc)
    for layer, pixels in zip(doc.layers, applied):
        np.testing.assert_array_equal(layer.pixels, pixels)


def test_off_origin_feather_preview_is_stepped_and_captures_its_options():
    original = np.random.default_rng(384).integers(0, 256, (12, 14, 4), dtype=np.uint8)
    doc = _doc(original)
    rect = Rect(4, 3, 7, 6)
    coverage = (np.arange(42).reshape(6, 7) * 127 % 256).astype(np.uint8)
    doc.selection = Selection.from_coverage(rect, coverage)
    values = {"source": "alpha", "low_colour": list(LOW), "high_colour": list(HIGH)}
    op = ThresholdOperation()
    spec = preview_for(op, values, doc)
    assert isinstance(spec, WindowPreview) and spec.pointwise
    values["low_colour"][0] = 255
    values["cutoff"] = 0
    full = spec.render(doc.rect)
    cropped = Rect(3, 2, 10, 9)
    step_view = spec.render(cropped, step=3)
    np.testing.assert_array_equal(doc.active_layer.pixels, original)
    assert not doc.history.undo_items()
    assert op.apply(doc, {"source": "alpha", "low_colour": LOW, "high_colour": HIGH})
    np.testing.assert_array_equal(full, doc.active_layer.pixels)
    np.testing.assert_array_equal(step_view, doc.active_layer.pixels[2:11:3, 3:13:3])


def _bins(data):
    result = np.zeros(256)
    for level, count in data.items():
        result[level] = count
    return result


def test_indexed_histogram_counts_only_selected_active_indices_then_folds_once(monkeypatch):
    active = [[0, 0, 0, 0, 0], [0, 3, 4, 6, 0], [0, 1, 5, 200, 0], [0, 0, 0, 0, 0]]
    doc = _doc([[7] * 5] * 4, active, palette=_indexed_palette(), active=1)
    doc.selection = Selection.from_mask(
        Rect(1, 1, 3, 2), np.array([[True, True, True], [False, True, True]]),
    )
    cache = ThresholdHistogramCache(doc)
    calls = []
    count = threshold.count_active_indices

    def counted(document):
        calls.append(document)
        return count(document)

    monkeypatch.setattr(threshold, "count_active_indices", counted)
    luma = cache.counts("luma")
    np.testing.assert_array_equal(luma, _bins({128: 1, 255: 1}))
    np.testing.assert_array_equal(cache.counts("green"), _bins({218: 1, 255: 1}))
    np.testing.assert_array_equal(cache.counts("alpha"), _bins({0: 2, 64: 1, 255: 1}))
    assert cache.counts("luma") is luma and not luma.flags.writeable
    assert calls == [doc]


def test_truecolour_histogram_keeps_coverage_weights_and_caches_each_source(monkeypatch):
    monkeypatch.setattr(threshold, "_COUNT_TILE", 2)  # Count across a tile boundary.
    pixels = np.full((4, 6, 4), (199, 199, 199, 255), dtype=np.uint8)
    pixels[1, 2:5] = [(0, 218, 0, 255), (51, 51, 51, 0), (255, 255, 255, 64)]
    pixels[2, 2:5] = [(0, 218, 0, 255), (9, 9, 9, 64), (100, 100, 100, 0)]
    doc = _doc(pixels)
    doc.selection = Selection.from_coverage(
        Rect(2, 1, 3, 2), np.array([[128, 64, 255], [255, 0, 128]], dtype=np.uint8),
    )
    cache = ThresholdHistogramCache(doc)
    calls = []
    count = threshold.count_truecolour_levels

    def counted(document, source, **kwargs):
        calls.append(source)
        return count(document, source, **kwargs)

    monkeypatch.setattr(threshold, "count_truecolour_levels", counted)
    luma = cache.counts("luma")
    np.testing.assert_allclose(luma, _bins({128: 383 / 255, 255: 1}))
    np.testing.assert_allclose(cache.counts("alpha"), _bins({0: 192 / 255, 64: 1, 255: 383 / 255}))
    assert cache.counts("luma") is luma and not luma.flags.writeable
    assert calls == ["luma", "alpha"]


def test_large_plot_sampling_stays_bounded_and_aligned_with_selection():
    pixels = np.full((38, 54, 4), 255, dtype=np.uint8)
    bounds = Rect(3, 5, 44, 30)
    coverage = np.full((30, 44), 128, dtype=np.uint8)
    coverage[1:8, 7:17] = 0
    pixels[bounds.slices()][coverage == 0, 0] = 210
    pixels[bounds.slices()][coverage != 0, 0] = 100
    doc = _doc(pixels)
    doc.selection = Selection.from_coverage(bounds, coverage)
    cache = ThresholdHistogramCache(doc, max_samples=180)
    assert cache.sampled
    counts = cache.counts("red")
    assert np.flatnonzero(counts).tolist() == [100]
    assert 70 < counts[100] < 180 * 128 / 255
    np.testing.assert_array_equal(
        counts, ThresholdHistogramCache(doc, max_samples=180).counts("red")
    )
    assert not ThresholdHistogramCache(doc, max_samples=1320).sampled


@pytest.mark.parametrize("period, budget", [(3, 262144), (11, 2500)])
def test_large_plot_does_not_alias_a_periodic_texture(period, budget):
    pixels = np.full((513, 513, 4), 255, dtype=np.uint8)
    pixels[:, ::period, :3] = 0
    cache = ThresholdHistogramCache(_doc(pixels), max_samples=budget)
    assert cache.sampled
    counts = cache.counts("luma")
    assert np.flatnonzero(counts).tolist() == [0, 255]
    assert counts.sum() == pytest.approx(budget)
    assert counts[0] / counts.sum() == pytest.approx(1 / period, abs=0.02)


@pytest.mark.parametrize("feathered", [False, True])
def test_sampled_plot_weights_unequal_strata_by_area_and_coverage(feathered):
    doc = _doc([[LOW, HIGH, HIGH, LOW, HIGH, HIGH]])
    if feathered:
        doc.selection = Selection.from_coverage(
            Rect(0, 0, 6, 1), np.array([[255, 128, 128, 255, 128, 128]], dtype=np.uint8),
        )
    counts = ThresholdHistogramCache(doc, max_samples=4).counts("red")
    # Two one-pixel strata hold the low colour; two two-pixel strata hold the high one.
    assert counts[LOW[0]] == pytest.approx(4 / 3)
    assert counts[HIGH[0]] == pytest.approx(8 / 3 * (128 / 255 if feathered else 1))
