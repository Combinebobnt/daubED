"""Absolute pixel landmarks and undo/preview contracts for the integer shifts."""

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialog

from daubed import macro_store, preset_store
from daubed.core.document import Document, PixelKind
from daubed.core.geometry import Point, Rect, Size
from daubed.core.layer import Layer
from daubed.core.palette import Palette
from daubed.core.preview import preview_for
from daubed.core.progress import NULL_PROGRESS, CancelAfter, Cancelled, CancelToken, cancel_scope
from daubed.core.selection import Selection
from daubed.ops import panel_shift, warp
from daubed.ops.macro import Macro, MacroStep, replay
from daubed.ops.over_layers import apply_over_layers
from daubed.ops.panel_shift import PanelShiftOperation, RgbSplitOperation
from daubed.ui.operation_dialog import OperationDialog

SLICES = dict(mode="slices", seed=1, max_thickness=3, max_shift=2)


def _document(source):
    h, w = source.shape[:2]
    if source.ndim == 3:
        return Document(size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(source.copy())])
    entries = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 4, axis=1)
    entries[:, 3] = 255
    entries[9, :3] = entries[2, :3]  # same RGB, one transparent
    entries[[5, 9], 3] = 0
    palette = Palette(entries=entries[:16] if source.max() < 16 else entries, trns_length=10)
    return Document(size=Size(w, h), kind=PixelKind.INDEX8, palette=palette,
                    save_bit_depth=4 if len(palette) == 16 else 8, layers=[Layer(source.copy())])


@pytest.mark.parametrize("h,w", [(3, 5), (1, 5), (3, 1), (1, 1)])
def test_wrap_reads_full_canvas_at_signed_multi_period_offsets(h, w):
    source = np.arange(h * w, dtype=np.uint8).reshape(h, w)
    doc = _document(source)
    op = PanelShiftOperation()
    values = {"dx": 6, "dy": -4, "max_shift": 0}
    expected = [[source[(y + 4) % h, (x - 6) % w] for x in range(w)] for y in range(h)]
    np.testing.assert_array_equal(op.preview_window(values, doc)(doc.rect), expected)
    doc.selection = Selection.from_rect(Rect(0, 0, 1, 1))
    pixel = op.preview_window(values, doc)(Rect(0, 0, 1, 1)).item()
    assert pixel == (9 if (h, w) == (3, 5) else expected[0][0])


def test_indexed_duplicate_and_transparent_ids_survive_packed_mask_and_history():
    source = np.arange(15, dtype=np.uint8).reshape(3, 5)
    doc = _document(source)
    # Donors at (4,1) and (0,1) are the two distinct transparent IDs.
    mask = np.array([[True, True, False], [False, True, True]])
    doc.selection = selection = Selection.from_mask(Rect(0, 0, 3, 2), mask)
    doc.offsets = Point(-3, 17)
    op = PanelShiftOperation()
    want = source.copy()
    for y, x in zip(*np.where(mask)):
        want[y, x] = source[(y + 1) % 3, (x - 1) % 5]
    assert tuple(want[0, :2]) == (9, 5)
    render = op.preview_window({"dx": 6, "dy": -4}, doc)
    rendered = render(doc.rect)
    np.testing.assert_array_equal(rendered, want)
    assert not np.shares_memory(rendered, doc.active_layer.pixels)
    np.testing.assert_array_equal(doc.active_layer.pixels, source)
    assert op.apply(doc, {"dx": 6, "dy": -4}, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, want)
    assert doc.history.undo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, source)
    assert doc.history.redo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, want)
    np.testing.assert_array_equal(doc.palette.entries, _document(source).palette.entries)
    assert doc.palette.trns_length == 10 and doc.save_bit_depth == 4
    assert doc.offsets == Point(-3, 17) and doc.selection is selection


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("rgba", [False, True], ids=["indexed", "rgba"])
def test_seed_one_slices_clip_last_band_but_never_restart_on_crop_or_stride(
    vertical, rgba, monkeypatch
):
    monkeypatch.setattr(panel_shift, "_TILE", 4)
    source = np.arange(42, dtype=np.uint8).reshape(6, 7)
    source = source.T if vertical else source
    if rgba:
        source = np.stack((source + 1, 240 - source, 3 * source, (source % 3) * 95), axis=-1)
    doc = _document(source)
    op = PanelShiftOperation()
    values = {**SLICES, "bands": "vertical" if vertical else "horizontal", "dx": 100, "dy": 100}
    render = op.preview_window(values, doc)
    shifts = (-1, -1, 1, 1, 2, 2)
    expected = np.empty_like(source)
    for y, x in np.ndindex(source.shape[:2]):
        expected[y, x] = (
            source[(y - shifts[x]) % 7, x] if vertical else source[y, (x - shifts[y]) % 7]
        )
    crop = Rect(3, 0, 3, 7) if vertical else Rect(0, 3, 7, 3)
    np.testing.assert_array_equal(render(crop)[0, 0], source[6, 3] if vertical else source[3, 6])
    sub = Rect(1, 0, 5, 7) if vertical else Rect(0, 1, 7, 5)
    step = render(sub, 3)
    if vertical:
        np.testing.assert_array_equal(step[0, 1], source[5, 4])
    else:
        np.testing.assert_array_equal(step[1, 0], source[4, 5])
    np.testing.assert_array_equal(step, expected[sub.slices()][::3, ::3])
    np.testing.assert_array_equal(render(doc.rect), expected)
    assert op.apply(doc, values, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)


def test_rgba_wrap_copies_hidden_colour_and_feathers_only_selected_destinations(monkeypatch):
    monkeypatch.setattr(panel_shift, "_TILE", 4)
    source = np.zeros((7, 8, 4), dtype=np.uint8)
    source[...] = (200, 50, 50, 255)
    source[3, 5] = (4, 15, 99, 0)
    source[3, 6] = (71, 21, 77, 0)
    doc = _document(source)
    coverage = np.full((4, 5), 128, dtype=np.uint8)
    coverage[1, 1] = 255
    doc.selection = Selection.from_coverage(Rect(2, 2, 5, 4), coverage)
    values = {"dx": -3}
    op = PanelShiftOperation()
    render = op.preview_window(values, doc)
    full = render(doc.rect)
    np.testing.assert_array_equal(full[3, 2], (200, 50, 50, 127))
    np.testing.assert_array_equal(full[3, 3], source[3, 6])
    rect = Rect(1, 0, 7, 7)  # selection begins between step-3 samples on both axes
    np.testing.assert_array_equal(render(rect, 3), full[rect.slices()][::3, ::3])
    assert op.apply(doc, values, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, full)


def test_rgb_split_discards_hidden_donors_but_keeps_partial_donors_and_destination_alpha():
    row = [(44, 55, 66, 128), (77, 88, 99, 0), (11, 22, 33, 255)]
    source = np.array([row, row], dtype=np.uint8)
    doc = _document(source)
    op = RgbSplitOperation()
    values = {"red_shift": 1, "green_shift": 2, "blue_shift": -1, "scanlines": 50}
    wanted = np.array([
        [(11, 55, 66, 128), row[1], (11, 55, 66, 255)],
        [(6, 28, 33, 128), row[1], (6, 28, 33, 255)],
    ], dtype=np.uint8)
    render = op.preview_window(values, doc)
    np.testing.assert_array_equal(render(doc.rect), wanted)
    np.testing.assert_array_equal(render(Rect(0, 1, 3, 1)), wanted[1:])
    assert op.apply(doc, values, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, wanted)
    vertical = _document(source.transpose(1, 0, 2))
    np.testing.assert_array_equal(
        op.preview_window({**values, "direction": "vertical", "scanlines": 0}, vertical)(
            vertical.rect
        ),
        wanted[[0, 0]].transpose(1, 0, 2),
    )
    scan_only = op.preview_window({"scanlines": 100}, _document(source))(doc.rect)
    np.testing.assert_array_equal(scan_only[0], source[0])
    np.testing.assert_array_equal(scan_only[1], [(0, 0, 0, 128), row[1], (0, 0, 0, 255)])


def test_cancellation_between_tiles_never_publishes_or_advances_history(monkeypatch):
    monkeypatch.setattr(panel_shift, "_TILE", 4)
    doc = _document(np.arange(55, dtype=np.uint8).reshape(5, 11))
    op = PanelShiftOperation()
    values = {"dx": 1}
    assert op.apply(doc, values, NULL_PROGRESS) and doc.history.undo(doc)
    layer = doc.active_layer
    before, revision = layer.pixels.copy(), layer.revision
    redo = doc.history.redo_items()
    real = op._renderer
    token = CancelToken()
    tiles = []

    def spy(settings, size):
        gather = real(settings, size)

        def render(source, rect, step):
            tiles.append(rect)
            output = gather(source, rect, step)
            assert not np.array_equal(output, source[rect.slices()])
            token.cancel()
            return output

        return render

    monkeypatch.setattr(op, "_renderer", spy)
    for run in (lambda: op.preview_window(values, doc)(doc.rect),
                lambda: op.apply(doc, values, NULL_PROGRESS)):
        tiles.clear()
        token = CancelToken()
        with cancel_scope(token), pytest.raises(Cancelled):
            run()
        assert len(tiles) == 1
        np.testing.assert_array_equal(layer.pixels, before)
        assert (
            layer.revision == revision
            and not doc.history.can_undo
            and doc.history.redo_items() == redo
        )
    progress = CancelAfter(2)
    with pytest.raises(Cancelled):
        op.apply(doc, values, progress)
    assert [(done, total) for done, total, _ in progress.calls] == [(0, 6), (1, 6)]
    np.testing.assert_array_equal(layer.pixels, before)
    assert layer.revision == revision and doc.history.redo_items() == redo


def test_repeating_result_and_neutral_settings_leave_redo_alone():
    doc = _document(np.tile([1, 2, 1, 2], (3, 1)).astype(np.uint8))
    op = PanelShiftOperation()
    assert op.apply(doc, {"dx": 1}, NULL_PROGRESS) and doc.history.undo(doc)
    before = doc.active_layer.revision, doc.history.redo_items()
    for values in ({}, {"dx": -12, "dy": 9}, {"dx": 2}, {**SLICES, "max_shift": 0}):
        assert not op.apply(doc, values, NULL_PROGRESS)
        assert (doc.active_layer.revision, doc.history.redo_items()) == before
        assert not doc.history.can_undo


def test_cancel_during_snapshot_cannot_publish(monkeypatch):
    original = np.arange(15, dtype=np.uint8).reshape(3, 5)
    doc = _document(original)
    layer = doc.active_layer
    clone = layer.clone_content
    token = CancelToken()

    def cancel_after_clone():
        before = clone()
        token.cancel()
        return before

    monkeypatch.setattr(layer, "clone_content", cancel_after_clone)
    with cancel_scope(token), pytest.raises(Cancelled):
        PanelShiftOperation().apply(doc, {"dx": 1}, NULL_PROGRESS)
    np.testing.assert_array_equal(layer.pixels, original)
    assert not doc.history.can_undo


def test_large_step_uses_bounded_sample_aligned_tiles(monkeypatch):
    op = PanelShiftOperation()
    doc = _document(np.arange(549, dtype=np.uint8).reshape(1, 549))
    real = warp.masked_candidate
    rects = []

    def spy(original, candidate, selection, rect, step):
        rects.append(rect)
        return real(original, candidate, selection, rect, step)

    monkeypatch.setattr(warp, "masked_candidate", spy)
    out = op.preview_window({"dx": 1}, doc)(Rect(2, 0, 547, 1), 270)
    assert rects == [Rect(2, 0, 1, 1), Rect(272, 0, 1, 1), Rect(542, 0, 1, 1)]
    np.testing.assert_array_equal(out, doc.active_layer.pixels[:, 1:548:270])


def test_selected_layers_gather_from_their_own_source_and_fold_undo():
    original = np.arange(15, dtype=np.uint8).reshape(3, 5)
    doc = _document(original)
    doc.layers.append(Layer(original[::-1].copy()))
    op = PanelShiftOperation()
    values = {"dx": 1}
    for field, value in [("locked", True), ("visible", False)]:
        setattr(doc.layers[1], field, value)
        with pytest.raises(ValueError, match="locked|hidden"):
            apply_over_layers(op, doc, [0, 1], values, describe=str)
        setattr(doc.layers[1], field, not value)
    spec = preview_for(op, values, doc, layers=[0, 1])
    rendered = {part.layer_uid: part.render(doc.rect) for part in spec.parts}
    assert apply_over_layers(op, doc, [0, 1], values, describe=str).changed == 2
    assert len(doc.history.undo_items()) == 1
    for layer, old in zip(doc.layers, (original, original[::-1]), strict=True):
        np.testing.assert_array_equal(layer.pixels, np.roll(old, 1, axis=1))
        np.testing.assert_array_equal(layer.pixels, rendered[layer.uid])
    assert doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, original)
    np.testing.assert_array_equal(doc.layers[1].pixels, original[::-1])


def test_indexed_refuses_rgb_split_in_direct_and_macro_paths(window):
    art = np.arange(15, dtype=np.uint8).reshape(3, 5)
    doc = _document(art)
    op = RgbSplitOperation()
    values = {"red_shift": 1}
    window._adopt_document(doc, None)
    assert window._operation_actions["panel_shift"].isEnabled()
    action = window._operation_actions["rgb_split"]
    assert not action.isEnabled() and "truecolour" in action.statusTip()
    assert op.preview_window(values, doc) is None and not op.apply(doc, values, NULL_PROGRESS)
    macro = Macro("fringe", "Fringe", (MacroStep(op.name, values),))
    rgba = _document(np.repeat(art[..., None] + 5, 4, axis=2))
    result = replay(macro, doc)
    assert result.refused_at == 0 and "truecolour" in result.reason
    window._adopt_document(rgba, None, append=True)
    results = window._apply_operation_to(list(window._docset), op.name, values)
    outcomes = {id(entry.document): outcome for entry, outcome in results}
    assert outcomes[id(rgba)].applied == 1
    assert outcomes[id(doc)].refused_at == 0 and "truecolour" in outcomes[id(doc)].reason
    assert len(rgba.history.undo_items()) == 1
    assert not doc.history.can_undo
    np.testing.assert_array_equal(doc.active_layer.pixels, art)


def test_dialog_retains_inactive_values_and_resets_to_opening_seed(qapp, preset_dir, monkeypatch):
    doc = _document(np.arange(42, dtype=np.uint8).reshape(6, 7))
    op = PanelShiftOperation()
    op.set_option("seed", 50000)  # draw 1234 without the exclusion remapping it
    specs, draws = [], []

    def draw(start, stop):
        draws.append((start, stop))
        return 1234

    monkeypatch.setattr("daubed.ui.operation_dialog._seed_rng.randrange", draw)
    dialog = OperationDialog(op, doc, None, preview=specs.append)
    def field(name):
        return dialog._resettable[name][1]

    assert dialog.preview_box.isChecked() and specs[-1] is not None
    assert not field("seed").isEnabled() and "Slices mode" in field("seed").toolTip()
    field("dx").setValue(3)
    field("mode").setCurrentIndex(1)
    assert field("seed").isEnabled() and not field("dx").isEnabled()
    assert "Wrap mode" in field("dx").toolTip()
    field("seed").setValue(21)
    field("mode").setCurrentIndex(0)
    assert field("dx").value() == 3
    field("mode").setCurrentIndex(1)
    assert dialog.values()["seed"] == 21
    dialog.preview_box.setChecked(False)
    assert specs[-1] is None
    dialog.preview_box.setChecked(True)
    np.testing.assert_array_equal(specs[-1].render(doc.rect),
                                  op.preview_window(dialog.values(), doc)(doc.rect))
    dialog._restore_defaults()
    assert dialog.values()["seed"] == 1234 and len(draws) == 1
    assert dialog.values()["mode"] == "wrap" and dialog.values()["dx"] == 0
    assert not field("seed").isEnabled()
    dialog.deleteLater()


def test_saved_seed_reopens_in_preset_and_replays_from_macro(qapp, preset_dir, tmp_path):
    original = np.arange(42, dtype=np.uint8).reshape(6, 7)
    doc = _document(original)
    op = PanelShiftOperation()
    values = {**SLICES, "bands": "vertical", "dx": -67, "seed": 376}
    preset_store.save("Bands", op.name, values, preset_dir)
    dialog = OperationDialog(op, doc)
    combo = dialog.preset_row.combo
    index = combo.findText("Bands")
    assert index >= 0
    combo.setCurrentIndex(index)
    combo.activated.emit(index)
    assert all(dialog.values()[key] == value for key, value in values.items())
    expected = op.preview_window(dialog.values(), doc)(doc.rect)
    assert not np.array_equal(original, expected)
    macro_store.save(Macro("bands", "Bands", (MacroStep(op.name, dialog.values()),)), tmp_path)
    macros, failures = macro_store.load_all(tmp_path)
    assert not failures and macros[0].steps[0].values == dialog.values()
    assert replay(macros[0], doc).applied == 1
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    dialog.deleteLater()


def test_dialog_cancel_leaves_pixels_history_and_redo(window, monkeypatch):
    doc = _document(np.arange(15, dtype=np.uint8).reshape(3, 5))
    assert PanelShiftOperation().apply(doc, {"dx": 1}, NULL_PROGRESS) and doc.history.undo(doc)
    window._adopt_document(doc, None)
    source = doc.active_layer.pixels.copy()
    redo = doc.history.redo_items()
    specs = []
    monkeypatch.setattr(window, "_set_operation_preview", specs.append)

    def reject(dialog):
        dialog._resettable["dx"][1].setValue(1)
        assert not np.array_equal(specs[-1].render(doc.rect), source)
        return QDialog.Rejected

    monkeypatch.setattr(OperationDialog, "exec_", reject)
    window.run_operation("panel_shift")
    assert specs[-1] is None and not doc.history.can_undo and doc.history.redo_items() == redo
    np.testing.assert_array_equal(doc.active_layer.pixels, source)
