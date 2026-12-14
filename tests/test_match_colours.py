"""Match Colours: exact moments, the matching map, the operation and its dialog."""

from __future__ import annotations

import json

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from PyQt5.QtWidgets import QDialog, QDialogButtonBox

from daubed import preset_store
from daubed.core import colour_stats
from daubed.core.colour_stats import (
    Moments,
    accumulate,
    match_matrix,
    match_transform,
    moments_of_palette,
    moments_of_rgba,
    value_from_moments,
)
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.image_source import SourceChoice, SourceSnapshot, snapshot_document, snapshot_layer
from daubed.core.layer import Layer, PixelKind
from daubed.core.options import ColourStatsOption
from daubed.core.palette import Palette
from daubed.core.palette_ops import luma_values
from daubed.core.preview import preview_for, previewed_window
from daubed.core.selection import Selection
from daubed.io import formats
from daubed.ops import macro as macro_module
from daubed.ops.macro import Macro, MacroStep, describe_steps, replay, short_description
from daubed.ops.match_colours import (
    NO_REFERENCE_REASON,
    NOTHING_TO_MEASURE_REASON,
    MatchColoursOperation,
    target_moments,
)
from daubed.ops.palette_space import SELECTION_ON_INDEXED_REASON
from daubed.ui import preset_row
from daubed.ui.match_colours_dialog import (
    LOAD_FAILED,
    NO_VISIBLE_PIXEL,
    STORED_REFERENCE,
    MatchColoursDialog,
)
from daubed.ui.operation_dialog import OperationDialog
from daubed.ui.source_combo import PROMPT
from daubed.ui.transfer_steps_dialog import step_text

OPTION = ColourStatsOption("reference", "Source")


def _reference_value(rgba) -> tuple:
    return OPTION.clamp(value_from_moments(moments_of_rgba(np.asarray(rgba, dtype=np.uint8))))


def _float_moments(rgb, weights):
    w = np.asarray(weights, dtype=np.float64)
    x = np.asarray(rgb, dtype=np.float64)
    mean = (x * w[:, None]).sum(0) / w.sum()
    centred = x - mean
    return mean, (centred * w[:, None]).T @ centred / w.sum()


def _rgba_document(pixels, *others) -> Document:
    pixels = np.array(pixels, dtype=np.uint8)
    h, w = pixels.shape[:2]
    return Document(size=Size(w, h), kind=PixelKind.RGBA8,
                    layers=[Layer(pixels=pixels.copy(), name="Target"), *others], active_index=0)


def _shown(operation, values, doc):
    """What the preview shows of the active layer alone, over the whole image."""
    single = Document(
        size=doc.size,
        kind=PixelKind.RGBA8,
        layers=[
            Layer(pixels=doc.active_layer.pixels.copy(), name="Only", uid=doc.active_layer.uid)
        ],
    )
    single.selection = doc.selection
    return previewed_window(single, preview_for(operation, values, doc), single.rect)


def _random_rgba(seed, h=9, w=13, *, opaque=False):
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
    if opaque:
        pixels[..., 3] = 255
    return pixels


def _warm_reference():
    """A reference with clearly different, correlated statistics."""
    rng = np.random.default_rng(99)
    base = rng.integers(0, 80, (8, 8, 1))
    pixels = np.concatenate(
        [180 + base // 2, 90 + base, 30 + base // 4, np.full((8, 8, 1), 255)], axis=2
    )
    return _reference_value(pixels)


# Moments.


def test_moments_are_exact_and_independent_of_chunking():
    pixels = _random_rgba(1)
    # A hidden colour under alpha 0 must count for nothing.
    pixels[0, 0] = (255, 0, 255, 0)
    rgb = pixels[..., :3].reshape(-1, 3)
    weights = pixels[..., 3].reshape(-1).astype(np.int64)
    mean, cov = _float_moments(rgb, weights)

    whole = accumulate(rgb, weights)
    rows = accumulate(rgb, weights, chunk=1)
    from_rgba = moments_of_rgba(pixels)
    for moments in (whole, rows, from_rgba):
        np.testing.assert_allclose(moments.mean_array(), mean, rtol=1e-12)
        np.testing.assert_allclose(moments.cov_array(), cov, rtol=1e-10, atol=1e-9)
    assert whole == rows == from_rgba
    assert whole.weight == weights.sum()


def test_coverage_multiplies_the_alpha_weight():
    pixels = _random_rgba(2)
    coverage = np.random.default_rng(3).integers(0, 256, pixels.shape[:2], dtype=np.uint8)
    weights = pixels[..., 3].astype(np.int64) * coverage
    mean, cov = _float_moments(pixels[..., :3].reshape(-1, 3), weights.reshape(-1))
    moments = moments_of_rgba(pixels, coverage)
    np.testing.assert_allclose(moments.mean_array(), mean, rtol=1e-12)
    np.testing.assert_allclose(moments.cov_array(), cov, rtol=1e-10, atol=1e-9)


def test_an_image_with_no_visible_pixel_has_no_moments():
    pixels = _random_rgba(4)
    pixels[..., 3] = 0
    assert moments_of_rgba(pixels).is_empty
    assert value_from_moments(moments_of_rgba(pixels)) == ()


# The map.


def _positive_definite(draw):
    raw = np.array(draw(st.lists(st.floats(-40, 40), min_size=9, max_size=9))).reshape(3, 3)
    return raw @ raw.T + np.eye(3) * draw(st.floats(0.0, 50.0))


@settings(max_examples=60, deadline=None)
@given(st.data())
def test_the_map_carries_the_floored_target_covariance_onto_the_reference(data):
    target = _positive_definite(data.draw)
    reference = _positive_definite(data.draw)
    matrix = match_matrix(target, reference)
    floor = np.eye(3) * colour_stats.COVARIANCE_FLOOR
    np.testing.assert_allclose(
        matrix @ (target + floor) @ matrix.T, reference + floor,
        rtol=1e-6, atol=1e-6 * np.abs(reference + floor).max(),
    )
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)


def test_a_correlated_pair_needs_more_than_per_channel_scaling():
    target = np.array([[400.0, 300.0, 0.0], [300.0, 400.0, 0.0], [0.0, 0.0, 100.0]])
    reference = np.diag([100.0, 900.0, 100.0])
    matrix = match_matrix(target, reference)
    floor = np.eye(3)
    np.testing.assert_allclose(
        matrix @ (target + floor) @ matrix.T, reference + floor, rtol=1e-6, atol=1e-9
    )
    assert abs(matrix[0, 1]) > 0.01


def test_the_literal_floored_scale_and_strength():
    target = Moments(1.0, (100.0, 50.0, 50.0), ((1.0, 0, 0), (0, 0, 0), (0, 0, 0)))
    reference = Moments(1.0, (150.0, 50.0, 50.0), ((9.0, 0, 0), (0, 0, 0), (0, 0, 0)))
    np.testing.assert_allclose(match_matrix(target.cov_array(), reference.cov_array())[0, 0],
                               np.sqrt(10 / 2), rtol=1e-12)
    colour = np.array([[110, 50, 50]], dtype=np.uint8)
    assert match_transform(target, reference)(colour).tolist() == [[172, 50, 50]]
    assert match_transform(target, reference, 50)(colour).tolist() == [[141, 50, 50]]


@pytest.mark.parametrize("case", ["one colour", "grey", "two entries", "indefinite"])
def test_degenerate_inputs_give_a_finite_map(case):
    if case == "one colour":
        target = moments_of_rgba(np.full((3, 3, 4), (200, 10, 10, 255), dtype=np.uint8)).cov_array()
    elif case == "grey":
        grey = np.repeat(np.arange(9, dtype=np.uint8).reshape(3, 3, 1) * 20, 4, axis=2)
        grey[..., 3] = 255
        target = moments_of_rgba(grey).cov_array()
    elif case == "two entries":
        palette = Palette(np.array([[0, 0, 0, 255], [255, 255, 255, 255]], dtype=np.uint8))
        target = moments_of_palette(palette, np.array([5, 5])).cov_array()
    else:
        target = np.array([[1.0, 50.0, 0.0], [50.0, 1.0, 0.0], [0.0, 0.0, -30.0]])
    with np.errstate(all="raise"):
        matrix = match_matrix(target, np.diag([100.0, 50.0, 25.0]))
    assert np.isfinite(matrix).all()


def test_keep_brightness_keeps_each_colours_luma():
    rng = np.random.default_rng(5)
    colours = rng.integers(70, 180, (64, 3), dtype=np.uint8)
    target = accumulate(colours, np.ones(64, dtype=np.int64))
    reference = Moments(1.0, (120.0, 110.0, 100.0), ((300.0, 0, 0), (0, 200.0, 0), (0, 0, 150.0)))
    kept = match_transform(target, reference, 100, True)(colours)
    free = match_transform(target, reference, 100, False)(colours)
    assert np.abs(luma_values(kept) - luma_values(colours)).max() <= 1.0
    assert np.abs(luma_values(free) - luma_values(colours)).max() > 3.0
    assert not np.array_equal(kept, colours)


# The operation.


def test_a_reference_taken_from_the_target_itself_changes_nothing():
    pixels = _random_rgba(6)
    doc = _rgba_document(pixels)
    values = {"reference": _reference_value(pixels), "strength": 100, "keep_brightness": False}
    operation = MatchColoursOperation()
    assert not operation.apply(doc, values)
    np.testing.assert_array_equal(doc.active_layer.pixels, pixels)
    assert not doc.history.undo_items() and not doc.history.redo_items()


def test_no_reference_is_refused_with_a_reason_and_still_opens():
    doc = _rgba_document(_random_rgba(7))
    operation = MatchColoursOperation()
    assert operation.can_open(doc).enabled
    refusal = operation.can_run(doc, operation.options)
    assert not refusal.enabled and refusal.reason == NO_REFERENCE_REASON
    assert not operation.apply(doc, operation.options)


def _indexed_document():
    """4-bit, transparent index 5, a duplicate RGB (2 and 3), an unused 7,
    an explicit `trns_length`, two layers."""
    entries = np.array([
        [10, 40, 90, 255], [20, 77, 12, 64], [90, 52, 11, 255], [90, 52, 11, 255],
        [71, 53, 31, 255], [200, 10, 10, 0], [3, 4, 5, 255], [250, 128, 7, 255],
    ], dtype=np.uint8)
    palette = Palette(entries, trns_length=7)
    layers = [
        Layer(pixels=np.array([[0, 2, 5], [3, 1, 5], [0, 0, 0]], dtype=np.uint8), name="Back"),
        Layer(pixels=np.array([[4, 5, 6], [2, 3, 0], [0, 0, 6]], dtype=np.uint8), name="Front"),
    ]
    doc = Document(size=Size(3, 3), kind=PixelKind.INDEX8, palette=palette, layers=layers,
                   active_index=1)
    doc.save_bit_depth = 4
    return doc


def test_indexed_targets_change_the_palette_from_usage_weighted_moments(tmp_path):
    doc = _indexed_document()
    before = doc.palette
    indices = [layer.pixels.copy() for layer in doc.layers]
    reference = _warm_reference()
    values = {"reference": reference, "strength": 100, "keep_brightness": False}

    # Every visible pixel of every layer, once each: usage weighting by hand.
    used = np.concatenate([layer.pixels.ravel() for layer in doc.layers])
    used = used[before.opaque_lut[used]]
    mean, cov = _float_moments(before.entries[used, :3], np.ones(len(used)))
    target = Moments(1.0, tuple(mean), tuple(map(tuple, cov)))
    expected = before.entries.copy()
    expected[:, :3] = match_transform(target, colour_stats.moments_from_value(reference))(
        before.entries[:, :3]
    )

    assert MatchColoursOperation().apply(doc, values)
    np.testing.assert_array_equal(doc.palette.entries, expected)
    assert not np.array_equal(expected, before.entries)
    assert doc.palette.trns_length == 7 and len(doc.palette) == 8
    for layer, original in zip(doc.layers, indices):
        np.testing.assert_array_equal(layer.pixels, original)
    after = doc.palette
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.palette.entries, before.entries)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.palette.entries, after.entries)

    png = tmp_path / "matched.png"
    formats.save_any(doc, png)
    back = formats.load_any(png)
    np.testing.assert_array_equal(back.palette.entries, after.entries)


def test_an_indexed_selection_is_refused_even_by_a_direct_apply():
    doc = _indexed_document()
    doc.selection = Selection.from_rect(Rect(0, 0, 1, 1))
    values = {"reference": _warm_reference(), "strength": 100, "keep_brightness": False}
    operation = MatchColoursOperation()
    refusal = operation.can_run(doc, values)
    assert not refusal.enabled and refusal.reason == SELECTION_ON_INDEXED_REASON
    before = doc.palette.entries.copy()
    assert not operation.apply(doc, values)
    np.testing.assert_array_equal(doc.palette.entries, before)


def test_a_hard_selection_measures_and_changes_only_the_selected_pixels():
    pixels = _random_rgba(8, h=4, w=6, opaque=True)
    other = Layer(pixels=_random_rgba(9, h=4, w=6), name="Other")
    doc = _rgba_document(pixels, other)
    mask = np.zeros((4, 6), dtype=bool)
    mask[1:3, 1:5] = True
    doc.selection = Selection.from_mask(doc.rect, mask)
    values = {"reference": _warm_reference(), "strength": 100, "keep_brightness": False}
    operation = MatchColoursOperation()

    target = accumulate(pixels[mask][:, :3], np.full(mask.sum(), 255))
    transform = match_transform(target, colour_stats.moments_from_value(values["reference"]))
    expected = pixels.copy()
    expected[mask, :3] = transform(pixels[mask][:, :3])

    shown = _shown(operation, values, doc)
    assert operation.apply(doc, values)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    np.testing.assert_array_equal(shown, doc.active_layer.pixels)
    np.testing.assert_array_equal(doc.layers[1].pixels, other.pixels)


def test_an_offset_feathered_selection_measures_through_its_coverage():
    from daubed.core.stamp import blend_through

    pixels = _random_rgba(10, h=3, w=6, opaque=True)
    doc = _rgba_document(pixels)
    coverage = np.array([[0, 255, 128, 64], [255, 255, 1, 0], [128, 128, 128, 128]], dtype=np.uint8)
    doc.selection = Selection.from_coverage(Rect(2, 0, 4, 3), coverage)
    values = {"reference": _warm_reference(), "strength": 100, "keep_brightness": False}
    operation = MatchColoursOperation()

    window = pixels[:, 2:]
    weights = (window[..., 3].astype(np.int64) * coverage).reshape(-1)
    target = accumulate(window[..., :3].reshape(-1, 3), weights)
    candidate = window.copy()
    candidate[..., :3] = match_transform(
        target, colour_stats.moments_from_value(values["reference"])
    )(window[..., :3])

    shown = _shown(operation, values, doc)
    assert operation.apply(doc, values)
    np.testing.assert_array_equal(doc.active_layer.pixels[:, :2], pixels[:, :2])
    np.testing.assert_array_equal(
        doc.active_layer.pixels[:, 2:], blend_through(window, candidate, coverage)
    )
    np.testing.assert_array_equal(shown, doc.active_layer.pixels)


def test_target_moments_are_recounted_after_an_edit():
    pixels = _random_rgba(11, opaque=True)
    doc = _rgba_document(pixels)

    first = target_moments(doc)
    assert target_moments(doc) is first
    doc.active_layer.pixels[0, 0, :3] = (
        (0, 0, 0) if tuple(pixels[0, 0, :3]) != (0, 0, 0) else (9, 9, 9)
    )
    doc.active_layer.touch()
    assert target_moments(doc) != first


# The option and the text surfaces.


def test_the_option_rounds_takes_json_and_refuses_what_it_cannot_repair():
    value = OPTION.clamp([1.234567, 2, 3, 4.00004, 0, 0, 5, 0, 6])
    assert value == (1.2346, 2.0, 3.0, 4.0, 0.0, 0.0, 5.0, 0.0, 6.0)
    assert OPTION.clamp(()) == ()
    for bad in (
        [1, 2, 3],
        [float("nan")] * 9,
        [True] * 9,
        "stored",
        [300] + [0] * 8,
        [0, 0, 0, 20000, 0, 0, 0, 0, 0],
    ):
        with pytest.raises(ValueError):
            OPTION.clamp(bad)
    resolved, reason = macro_module.resolve_value(OPTION, [1, 2, 3, 4, 0, 0, 5, 0, 6], "step 1")
    assert resolved == (1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 5.0, 0.0, 6.0) and reason == ""
    resolved, reason = macro_module.resolve_value(OPTION, [1, 2], "step 1")
    assert resolved is None and "colour statistics" in reason


def test_every_text_surface_prints_the_reference_as_one_word():
    reference = _warm_reference()
    step = MacroStep("match_colours", {"reference": reference, "strength": 60})
    macro = Macro("m", "M", (step,))
    line = describe_steps(macro)[0]
    assert "Source stored" in line and str(reference[0]) not in line
    assert "Source stored" in short_description(step)
    assert "Source: stored" in step_text(step) and str(reference[0]) not in step_text(step)
    empty = MacroStep("match_colours", {"reference": ()})
    assert "Source none" in describe_steps(Macro("e", "E", (empty,)))[0]


def test_a_macro_round_trips_and_matches_each_document_to_its_own_statistics():
    reference = _warm_reference()
    macro = Macro("m", "M", (MacroStep("match_colours", {"reference": reference}),))
    loaded = Macro.from_json_ready(json.loads(json.dumps(macro.to_json_ready())), "m")
    assert loaded.steps[0].values["reference"] == list(reference) or tuple(
        loaded.steps[0].values["reference"]) == reference

    for seed in (12, 13):
        pixels = _random_rgba(seed, opaque=True)
        doc = _rgba_document(pixels)
        own = match_transform(moments_of_rgba(pixels), colour_stats.moments_from_value(reference))
        assert replay(loaded, doc).applied
        np.testing.assert_array_equal(doc.active_layer.pixels[..., :3], own(pixels[..., :3]))


# Sources and the dialog.


def test_snapshots_are_owned_copies_and_expand_an_indexed_source():
    doc = _indexed_document()
    snap = snapshot_document(doc)
    assert snap.is_indexed and snap.rgba.shape == (3, 3, 4)
    assert (snap.rgba[..., 3] == 255).all()
    layer = snapshot_layer(doc, doc.layers[0])
    # Index 5 is the transparent one: alpha 0 there, 255 elsewhere.
    assert layer.rgba[0, 2, 3] == 0 and layer.rgba[0, 1, 3] == 255
    doc.layers[0].pixels[0, 0] = 7
    assert layer.indices[0, 0] == 0
    np.testing.assert_array_equal(layer.palette_entries, doc.palette.entries)


def _choice(label, rgba):
    rgba = np.array(rgba, dtype=np.uint8)
    return SourceChoice(label, lambda: SourceSnapshot(rgba=rgba.copy()))


def _ok(dialog):
    return dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok)


def _pick(dialog, label):
    combo = dialog.source
    row = combo.findText(label)
    assert row >= 0
    combo.setCurrentIndex(row)
    combo.activated.emit(row)


def test_choosing_a_source_fills_the_reference_and_enables_ok(qapp):
    doc = _rgba_document(_random_rgba(14, opaque=True))
    warm = np.full((4, 4, 4), (200, 120, 40, 255), dtype=np.uint8)
    hidden = np.zeros((2, 2, 4), dtype=np.uint8)
    specs = []
    dialog = MatchColoursDialog(
        MatchColoursOperation(), doc, preview=specs.append,
        sources=[_choice("Warm", warm), _choice("Hidden", hidden)],
    )
    assert [dialog.source.itemText(i) for i in range(dialog.source.count())] == [
        PROMPT,
        "Warm",
        "Hidden",
    ]
    assert dialog.fields["strength"].slider is not None
    assert not _ok(dialog).isEnabled()
    assert specs == [None]

    _pick(dialog, "Warm")
    assert dialog.values()["reference"] == _reference_value(warm)
    assert _ok(dialog).isEnabled()
    assert specs[-1] is not None

    _pick(dialog, "Hidden")
    assert dialog.values()["reference"] == ()
    assert not _ok(dialog).isEnabled()
    assert dialog.refusal.text() == NO_VISIBLE_PIXEL
    assert specs[-1] is None


def test_a_saved_preset_applies_with_no_source_open(qapp, monkeypatch, preset_dir):
    warm = np.full((4, 4, 4), (200, 120, 40, 255), dtype=np.uint8)
    operation = MatchColoursOperation()
    first = MatchColoursDialog(operation, sources=[_choice("Warm", warm)])
    _pick(first, "Warm")
    monkeypatch.setattr(preset_row, "ask_preset_name", lambda _parent: "Warm look")
    assert first.preset_row.save_current()

    doc = _rgba_document(_random_rgba(15, opaque=True))
    second = MatchColoursDialog(operation, doc, sources=[])
    assert not _ok(second).isEnabled()
    combo = second.preset_row.combo
    row = combo.findText("Warm look")
    combo.setCurrentIndex(row)
    combo.activated.emit(row)
    assert second.values()["reference"] == _reference_value(warm)
    assert second.source.currentText() == STORED_REFERENCE
    assert _ok(second).isEnabled()
    assert operation.apply(doc, second.values())


def test_a_held_reference_opens_on_the_stored_row(qapp):
    operation = MatchColoursOperation()
    operation.set_option("reference", _warm_reference())
    dialog = MatchColoursDialog(
        operation, sources=[_choice("Warm", np.full((1, 1, 4), 255, np.uint8))]
    )
    assert dialog.source.currentText() == STORED_REFERENCE
    assert _ok(dialog).isEnabled()


def _adopt(window, doc):
    window._adopt_document(doc, None, append=True)
    return doc


def test_the_window_lists_other_images_then_other_layers_and_clears_the_preview(
    window, monkeypatch
):
    def generated(_dialog):
        pytest.fail("Match Colours opened a generated dialog")

    other = _adopt(window, _rgba_document(np.full((2, 2, 4), (200, 120, 40, 255), np.uint8)))
    second = Layer(pixels=np.full((3, 3, 4), (10, 200, 10, 255), np.uint8), name="Grass")
    doc = _adopt(window, _rgba_document(_random_rgba(16, h=3, w=3, opaque=True), second))
    assert window._document is doc
    seen = {}

    def interact(dialog):
        labels = [dialog.source.itemText(i) for i in range(dialog.source.count())]
        seen["labels"] = labels
        _pick(dialog, labels[1])
        seen["preview"] = window.canvas.preview
        dialog.reject()
        return QDialog.Rejected

    monkeypatch.setattr(OperationDialog, "exec_", generated)
    monkeypatch.setattr(MatchColoursDialog, "exec_", interact)
    window.run_operation("match_colours")
    name = window._docset.display_name(next(e for e in window._docset if e.document is other))
    assert seen["labels"] == [PROMPT, name, "Layer 1 of 2: Grass"]
    assert seen["preview"] is not None
    assert window.canvas.preview is None
    assert not doc.history.undo_items()

    # A stand-in (the Recolour Wizard's) still lists the live document's sources.
    standin = _rgba_document(_random_rgba(17, h=2, w=2))
    dialog = window.operation_dialog(
        window._operation("match_colours"), standin, window, preview=lambda _s: None
    )
    assert [dialog.source.itemText(i) for i in range(dialog.source.count())] == seen["labels"]
    dialog.deleteLater()


def test_target_moments_follow_a_new_selection_and_a_new_palette():
    doc = _rgba_document(_random_rgba(18, opaque=True))
    doc.selection = Selection.from_rect(Rect(0, 0, 4, 4))
    first = target_moments(doc)
    doc.selection = Selection.from_rect(Rect(5, 2, 6, 5))
    assert target_moments(doc) != first

    indexed = _indexed_document()
    before = target_moments(indexed)
    values = {"reference": _warm_reference(), "strength": 100, "keep_brightness": False}
    assert MatchColoursOperation().apply(indexed, values)
    assert target_moments(indexed) != before


def test_a_layer_with_nothing_visible_is_refused_with_a_reason():
    pixels = _random_rgba(19)
    pixels[..., 3] = 0
    doc = _rgba_document(pixels)
    values = {"reference": _warm_reference(), "strength": 100, "keep_brightness": False}
    refusal = MatchColoursOperation().can_run(doc, values)
    assert not refusal.enabled and refusal.reason == NOTHING_TO_MEASURE_REASON


def test_a_cancelled_or_failed_load_keeps_the_previous_choice(qapp, monkeypatch):
    from daubed.core.progress import Cancelled

    warm = np.full((2, 2, 4), (200, 120, 40, 255), dtype=np.uint8)

    def cancelled():
        raise Cancelled

    def failed():
        raise MemoryError("out of memory")

    dialog = MatchColoursDialog(MatchColoursOperation(), sources=[
        _choice("Warm", warm), SourceChoice("Cancelled", cancelled), SourceChoice("Broken", failed),
    ])
    _pick(dialog, "Warm")
    kept = dialog.values()["reference"]
    for label in ("Cancelled", "Broken"):
        _pick(dialog, label)
        assert dialog.source.currentText() == "Warm"
        assert dialog.values()["reference"] == kept
    assert dialog.refusal.text().startswith(LOAD_FAILED)


def test_a_preset_without_a_reference_returns_the_combo_to_the_prompt(qapp, preset_dir):
    preset_store.save("Half", "match_colours", {"reference": [], "strength": 50}, preset_dir)
    operation = MatchColoursOperation()
    operation.set_option("reference", _warm_reference())
    dialog = MatchColoursDialog(operation, sources=[])
    assert dialog.source.currentText() == STORED_REFERENCE
    combo = dialog.preset_row.combo
    row = combo.findText("Half")
    combo.setCurrentIndex(row)
    combo.activated.emit(row)
    assert dialog.values()["reference"] == ()
    assert dialog.source.currentText() == PROMPT
