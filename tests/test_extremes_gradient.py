"""Extremes Gradient output, window rendering, history and generated controls."""

import numpy as np
import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QDialog

from daubed import preset_store
from daubed.core import extremes_gradient as core
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history.pixel_diff import PixelDiffItem
from daubed.core.history.stack import HistoryStack
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.preview import LayersPreview, _stand_ins, preview_for
from daubed.core.progress import NULL_PROGRESS, Cancelled, CancelToken, cancel_scope
from daubed.core.selection import Selection
from daubed.core.stamp import stipple_mask
from daubed.ops.extremes_gradient import ExtremesGradientOperation
from daubed.ops.macro import Macro, MacroStep, replay
from daubed.ops.over_layers import apply_over_layers
from daubed.ops.provenance import apply_tagged
from daubed.ui.operation_dialog import OperationDialog


def _doc(pixels, *, palette=None, selection=None, under=None):
    h, w = pixels.shape[:2]
    layers = [] if under is None else [Layer(under.copy())]
    layers.append(Layer(pixels.copy()))
    kind = PixelKind.RGBA8 if palette is None else PixelKind.INDEX8
    return Document(Size(w, h), kind, layers, active_index=len(layers) - 1,
                    palette=palette, selection=selection)


def _line(grey, alpha=255):
    pixels = np.empty((1, len(grey), 4), np.uint8)
    pixels[0, :, :3] = np.asarray(grey)[:, None]
    pixels[0, :, 3] = alpha
    return pixels


def _indexed(length=8):
    entries = np.full((length, 4), 255, np.uint8)
    entries[:8] = [(c, c, c, a) for c, a in
                   [(0, 255), (104, 120), (0, 0), (250, 255),
                    (50, 120), (90, 255), (110, 64), (140, 120)]]
    pixels = np.full((7, 12), 2, np.uint8)
    pixels[2:6, 3:10] = [0, 5, 7, 6, 5, 3, 2]
    return _doc(pixels, palette=Palette(entries), selection=Selection.from_rect(Rect(3, 2, 7, 4)))


def test_seedless_crop_uses_global_seeds_and_one_analysis(monkeypatch):
    pixels = np.full((8, 12, 4), (127, 127, 127, 159), np.uint8)
    pixels[3, 2:9, :3] = np.array([0, 170, 170, 170, 170, 170, 200])[:, None]
    pixels[3, 10, :3] = 255  # outside the selection, not the high seed
    pixels[5, 4] = (5, 170, 222, 0)  # hidden RGB in a covered island
    coverage = np.zeros((3, 7), np.uint8)
    coverage[0] = [255, 255, 255, 64, 255, 255, 255]  # a soft bridge, not a break
    coverage[2, 2] = 255
    rect = Rect(2, 3, 7, 3)
    selection = Selection.from_coverage(rect, coverage)
    under = np.full_like(pixels, 34)
    doc = _doc(pixels, selection=selection, under=under)
    op = ExtremesGradientOperation()
    count = []
    analyze = core.analyze

    def counted(*args, **kwargs):
        count.append(args[0].shape)
        return analyze(*args, **kwargs)

    monkeypatch.setattr(core, "analyze", counted)
    spec = preview_for(op, {"tolerance": 0, "strength": 50}, doc)
    assert count == [] and not spec.pointwise
    crop = Rect(3, 3, 4, 1)
    # t=1/6, 1/3, 1/2, 2/3, then 50% RGB mix, and at the bridge 64/255 more.
    preview_crop = spec.render(crop).copy()
    assert preview_crop[0, :, 0].tolist() == [102, 118, 161, 152]
    assert count == [(3, 7, 4)]
    full = spec.render(doc.rect)
    shifted = Rect(1, 0, 10, 7)  # step-3 grid and write rect have different origins
    stand_ins, _size = _stand_ins(doc, spec, shifted, 3, indexed=False)
    np.testing.assert_array_equal(stand_ins[-1].pixels, full[shifted.slices()][::3, ::3])
    assert count == [(3, 7, 4)]
    assert apply_tagged(op, doc, {"tolerance": 0, "strength": 50})
    np.testing.assert_array_equal(doc.active_layer.pixels, full)
    np.testing.assert_array_equal(doc.active_layer.pixels[..., 3], pixels[..., 3])
    np.testing.assert_array_equal(doc.active_layer.pixels[4:], pixels[4:])
    np.testing.assert_array_equal(doc.active_layer.pixels[3, 9:], pixels[3, 9:])
    np.testing.assert_array_equal(doc.layers[0].pixels, under)
    assert doc.selection is selection
    assert doc.history.undo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, pixels)
    assert doc.history.redo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, full)


def test_alpha_metric_with_custom_midpoint_and_hard_stop_preserves_source_alpha():
    pixels = _line([80] * 7, [1, 20, 40, 60, 80, 100, 254])
    # The first interval's midpoint is at byte 42.5 (t=1/6); 85 is a hard stop.
    values = {"metric": "alpha", "output": "gradient", "tolerance": 0, "gradient": (
        (0, (0, 0, 0), 0.5), (85, (200, 0, 0)), (85, (0, 255, 0)), (255, (0, 0, 255)),
    )}
    doc = _doc(pixels)
    op = ExtremesGradientOperation()
    assert op.apply(doc, values, NULL_PROGRESS)
    rgb = doc.active_layer.pixels[0, :, :3].tolist()
    assert rgb == [[0, 0, 0], [100, 0, 0], [0, 255, 0], [0, 191, 64],
                   [0, 128, 128], [0, 64, 191], [0, 0, 255]]
    np.testing.assert_array_equal(doc.active_layer.pixels[..., 3], pixels[..., 3])
    assert not op.apply(_doc(_line([0, 100, 250])), values, NULL_PROGRESS)


def test_custom_hard_stop_at_exact_distance_with_asymmetric_radial_term():
    pixels = _line([0] + [130] * 254 + [250] + [130] * 294)
    doc = _doc(pixels)
    values = {"output": "gradient", "tolerance": 0, "gradient": (
        (0, (0, 0, 0)), (5, (0, 0, 0)), (5, (255, 255, 255)),
    )}
    render = ExtremesGradientOperation().preview_window(values, doc)
    np.testing.assert_array_equal(render(Rect(4, 0, 2, 1))[0, :, 0], [0, 255])


def test_custom_hard_stop_at_exact_distance_in_high_only_component():
    pixels = _line([0, 0] + [128] * 255 + [255])
    pixels[0, 1, 3] = 0
    doc = _doc(pixels)
    values = {"output": "gradient", "tolerance": 0, "gradient": (
        (0, (0, 0, 0)), (1, (0, 0, 0)), (1, (255, 255, 255)),
    )}
    render = ExtremesGradientOperation().preview_window(values, doc)
    np.testing.assert_array_equal(render(Rect(2, 0, 2, 1))[0, :, 0], [0, 255])


@pytest.mark.parametrize("low, high, expected", [(0, 48, [0, 1, 2]), (48, 0, [48, 47, 46])])
@pytest.mark.parametrize("dark_anchor, radial_source", [(100, 0), (0, 0), (0, 100), (37, 61)])
def test_palette_ramp_takes_the_next_index_at_an_exact_rank(
    low, high, expected, dark_anchor, radial_source
):
    entries = np.full((49, 4), 255, dtype=np.uint8)
    entries[0, :3] = 0
    entries[1:48, :3] = 128
    doc = _doc(np.array([[0] + [2] * 48 + [48]], np.uint8), palette=Palette(entries))
    values = {"tolerance": 0, "index_low": low, "index_high": high,
              "dark_anchor": dark_anchor, "radial_source": radial_source}
    assert ExtremesGradientOperation().apply(doc, values, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels[0, :3], expected)


@pytest.mark.parametrize("low, high, expected", [
    (0, 4, [0, 0, 1, 6, 3, 3, 2]),
    (4, 0, [3, 3, 4, 6, 0, 0, 2]),
    (4, 4, [0, 5, 4, 6, 5, 3, 2]),
    (211, 250, [0, 5, 7, 6, 5, 3, 2]),
])
@pytest.mark.parametrize("strength", [100, 50])
def test_index_ramp_keeps_alpha_and_uses_document_anchored_strength(low, high, expected, strength):
    doc = _indexed()
    palette, selection = doc.palette, doc.selection
    before = doc.active_layer.pixels.copy()
    wanted = before.copy()
    rect = selection.bounds
    pattern = stipple_mask(np.full((rect.h, rect.w), strength / 100), rect.x, rect.y)
    wanted[rect.slices()] = np.where(pattern, expected, before[rect.slices()])
    # Disablement is enforced in rendering too, even with imported truecolour values.
    values = {"index_low": low, "index_high": high, "strength": strength,
              "metric": "alpha", "output": "gradient", "tolerance": 0}
    op = ExtremesGradientOperation()
    spec = preview_for(op, values, doc)
    np.testing.assert_array_equal(spec.render(doc.rect), wanted)
    assert op.apply(doc, values, NULL_PROGRESS) == bool(np.any(wanted != before))
    np.testing.assert_array_equal(doc.active_layer.pixels, wanted)
    np.testing.assert_array_equal(palette.lut_straight[before, 3], palette.lut_straight[wanted, 3])
    assert doc.palette is palette and doc.selection is selection


@pytest.mark.parametrize("checkpoint", ["traverse", "last"])
def test_cancelled_run_keeps_redo_revision_provenance_and_pixels(checkpoint):
    pixels = _line([0, 130, 130, 130, 250])
    doc = _doc(pixels)
    op = ExtremesGradientOperation()
    assert apply_tagged(op, doc, {}) and doc.history.undo(doc)
    revision = doc.active_layer.revision
    redo = doc.history.redo_items()
    assert redo[0].provenance is not None
    token = CancelToken()

    class Reporter:
        def report(self, done, total, note=""):
            if checkpoint == "last" and note == "Preparing edit":
                token.cancel()  # Deliberately returns, to exercise the final explicit check.
            elif checkpoint == "traverse" and 200 <= done < 750:
                token.cancel()

    with cancel_scope(token), pytest.raises(Cancelled):
        apply_tagged(op, doc, {}, Reporter())
    assert not doc.history.undo_items() and doc.history.redo_items() == redo
    assert doc.active_layer.revision == revision
    np.testing.assert_array_equal(doc.active_layer.pixels, pixels)


def test_tiny_edit_records_only_changed_pixels_and_packed_bounds(monkeypatch):
    pixels = np.zeros((1024, 1024, 4), np.uint8)
    pixels[750, 503:509] = _line([0, 100, 100, 150, 100, 250])[0]
    selection = Selection.from_rect(Rect(503, 750, 6, 1))
    doc = _doc(pixels, selection=selection)

    def refuse_snapshot(*args):
        pytest.fail("a small edit must not clone the layer")

    monkeypatch.setattr(Layer, "clone_content", refuse_snapshot)
    assert apply_tagged(ExtremesGradientOperation(), doc, {})
    (item,) = doc.history.undo_items()
    assert isinstance(item, PixelDiffItem) and item.bounds == Rect(504, 750, 4, 1)
    assert item.stored.nbytes == 8 and item.packed.nbytes == 1
    assert doc.history.undo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, pixels)


@pytest.mark.parametrize("mode", ["undo", "cancel", "eviction", "cancel_after_eviction"])
def test_group_analyzes_each_member_and_inherits_history_cap(mode):
    top = _line([200, 130, 130, 130, 10])
    under = _line([0, 100, 100, 100, 255])
    doc = _doc(top, under=under)
    # A third layer lets cancellation see the eviction after two changed members.
    if mode == "cancel_after_eviction":
        doc.layers.append(Layer(_line([255, 90, 90, 90, 0])))
    members = list(range(len(doc.layers)))
    sources = [layer.pixels.copy() for layer in doc.layers]
    op = ExtremesGradientOperation()
    if mode in ("eviction", "cancel_after_eviction"):
        doc.history = HistoryStack(max_bytes=1)
    expected = [part.render(doc.rect) for part in preview_for(op, {}, doc, members).parts]
    assert expected[0][0, 1, 0] == 64 and expected[1][0, 1, 0] == 152
    second = doc.active_index

    class Reporter:
        def report(self, done, total, note=""):
            if mode == "cancel" and note == "Layer 2 of 2":
                np.testing.assert_array_equal(doc.layers[0].pixels, expected[0])
                raise Cancelled
            if mode == "cancel_after_eviction" and note == "Layer 3 of 3":
                np.testing.assert_array_equal(doc.layers[1].pixels, expected[1])
                raise Cancelled

    def run():
        return apply_over_layers(op, doc, members, {}, progress=Reporter(),
                                 describe=lambda count: f"Extremes Gradient ({count} layers)")

    if mode.startswith("cancel"):
        with pytest.raises(Cancelled):
            run()
        assert not doc.history.undo_items()
    else:
        assert run().changed == 2
        for layer, shaded in zip(doc.layers, expected, strict=True):
            np.testing.assert_array_equal(layer.pixels, shaded)
        assert len(doc.history.undo_items()) == 1 and doc.history.undo(doc)
    if mode in ("eviction", "cancel_after_eviction"):
        sources[0] = expected[0]
    for layer, source in zip(doc.layers, sources, strict=True):
        np.testing.assert_array_equal(layer.pixels, source)
    assert doc.active_index == second


def test_group_preview_includes_no_op_member_and_zero_strength_skips_analysis(monkeypatch):
    top, under = _line([50] * 3), _line([0, 200, 250])
    doc = _doc(top, under=under)
    op = ExtremesGradientOperation()
    spec = preview_for(op, {}, doc, [0, 1])
    assert isinstance(spec, LayersPreview)
    np.testing.assert_array_equal(spec.parts[1].render(doc.rect), top)
    assert spec.parts[0].render(doc.rect)[0, 1, 0] == 125
    assert not op.apply(doc, {}, NULL_PROGRESS) and not doc.history.undo_items()

    def must_not_analyze(*args, **kwargs):
        pytest.fail("Strength 0 should return before analysis")

    monkeypatch.setattr(core, "analyze", must_not_analyze)
    np.testing.assert_array_equal(op.preview_window({"strength": 0}, doc)(doc.rect), top)
    assert not op.apply(doc, {"strength": 0}, NULL_PROGRESS)


def test_short_palette_editor_bounds_do_not_narrow_accepted_or_preset_values(
    window, monkeypatch, tmp_path
):
    doc = _indexed()
    window._adopt_document(doc, None)
    op = window._operation("extremes_gradient")
    op.set_option("index_high", 16)
    previews = []
    monkeypatch.setattr(window, "_set_operation_preview", previews.append)
    action = window._operation_actions[op.name]
    assert action.isEnabled()

    def accept(dialog):
        assert not dialog.preview_box.isChecked()
        field = dialog._resettable["index_high"][1]
        assert (field.maximum(), field.value(), dialog.values()["index_high"]) == (7, 7, 16)
        dialog.preview_box.setChecked(True)
        assert previews[-1] is not None
        return QDialog.Accepted

    monkeypatch.setattr(OperationDialog, "exec_", accept)
    action.trigger()
    assert previews[-1] is None and op.option("index_high") == 16
    for kind, allowed in [("locked", True), ("visible", False)]:
        setattr(doc.active_layer, kind, allowed)
        window._update_operation_actions()
        assert not action.isEnabled()
        setattr(doc.active_layer, kind, not allowed)

    preset_store.save("Wider ramp", op.name, op.options, tmp_path)
    (preset,), errors = preset_store.load_all(tmp_path, op.name)
    assert not errors and preset.values["index_high"] == 16
    short = OperationDialog(op, doc)
    long = OperationDialog(op, _indexed(24))
    try:
        short.show()
        short.tabs.setCurrentIndex(1)
        field = short._resettable["index_high"][1]
        assert not short._resettable["output"][1].isEnabled()
        assert "Low index" in short._resettable["output"][1].toolTip()
        QTest.keyClick(field, Qt.Key_Up)
        assert field.value() == 7 and short.values()["index_high"] == 16
        field.selectAll()
        QTest.keyClicks(field, "49")
        short.preview_box.setFocus()
        assert 0 <= field.value() <= 7
        field.selectAll()
        QTest.keyClicks(field, "5")
        short.preview_box.setFocus()
        assert field.value() == short.values()["index_high"] == 5
        short._apply_preset(preset.values)
        assert field.value() == 7 and short.values()["index_high"] == 16
        short._restore_defaults()
        assert field.value() == 7 and short.values()["index_high"] == 15
        assert long._resettable["index_high"][1].value() == 16
        long._apply_preset(preset.values)
        long._restore_defaults()
        assert long._resettable["index_high"][1].value() == 15
    finally:
        short.close()
        long.close()


def test_batch_and_macro_replay_resolve_options_per_document(window):
    indexed = _indexed()
    rgba = _doc(_line([70] * 5, [20, 50, 100, 150, 200]))
    values = {"metric": "alpha", "output": "gradient", "index_high": 200,
              "gradient": ((0, (200, 0, 0)), (255, (0, 0, 200)))}
    window._adopt_document(indexed, None)
    window._adopt_document(rgba, None, append=True)
    window._apply_operation_to(list(window._docset), "extremes_gradient", values)
    assert rgba.active_layer.pixels[0, 2].tolist() == [100, 0, 100, 100]
    assert indexed.active_layer.pixels[3, 4] != 5
    macro = Macro("extremes", "Extremes", (MacroStep("extremes_gradient", values),))
    for doc in (indexed, rgba):
        expected = doc.active_layer.pixels.copy()
        assert doc.history.undo(doc) and replay(macro, doc).completed
        np.testing.assert_array_equal(doc.active_layer.pixels, expected)
