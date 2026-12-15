"""The Render patterns through the generated dialog and window runners."""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialogButtonBox, QSpinBox

from daubed import preset_store
from daubed.core.geometry import Point, Rect
from daubed.core.history import GroupItem
from daubed.core.layer import Layer
from daubed.core.palette import Palette
from daubed.core.preview import previewed_indices, previewed_window
from daubed.core.selection import Selection
from daubed.ops import OPERATIONS
from daubed.ops.macro import MacroStep
from daubed.ui.operation_dialog import OperationDialog
from tests.ops_fixtures import indexed_doc, opaque_rgba_doc
from tests.test_layer_multi_select_menu import ctrl_select

PATTERNS = {
    "grid": ("line",),
    "checkerboard": ("a", "b"),
    "stripes": ("a", "b"),
    "maze": ("wall", "passage"),
}


def _field(dialog, key):
    return dialog._resettable[key][1]


def _button(dialog, button):
    return dialog.findChild(QDialogButtonBox).button(button)


def _choose_preset(dialog, name):
    combo = dialog.preset_row.combo
    index = combo.findText(name)
    assert index >= 0, name
    combo.setCurrentIndex(index)
    combo.activated.emit(index)


def _rect(document):
    return Rect(0, 0, document.size.w, document.size.h)


@pytest.fixture
def drive_dialog(window, monkeypatch):
    """Replace only the modal event loop, not construction, signals or Apply."""
    def run(name, interact, answer=QDialogButtonBox.Ok):
        opened = []

        def execute(dialog):
            opened.append(dialog.windowTitle())
            interact(dialog)
            _button(dialog, answer).click()
            return dialog.result()

        monkeypatch.setattr(OperationDialog, "exec_", execute)
        window._operation_actions[name].trigger()
        assert len(opened) == 1, opened

    return run


@pytest.mark.parametrize("name", PATTERNS)
@pytest.mark.parametrize("make_doc", [indexed_doc, opaque_rgba_doc], ids=["indexed", "rgba"])
def test_pattern_actions_require_an_editable_layer(window, name, make_doc):
    action = window._operation_actions[name]
    assert not action.isEnabled()
    window._adopt_document(make_doc(), None)
    assert action.isEnabled()

    window.toggle_layer_lock()
    assert not action.isEnabled()
    assert "locked" in action.statusTip().lower()
    window.toggle_layer_lock()
    assert action.isEnabled()

    window.toggle_layer_visibility()
    assert not action.isEnabled()
    assert "hidden" in action.statusTip().lower()
    window.toggle_layer_visibility()
    assert action.isEnabled()


@pytest.mark.parametrize("name", PATTERNS)
def test_pattern_preset_keeps_both_native_values_across_image_kinds(
    window, drive_dialog, preset_dir, preset_prompts, name,
):
    suffixes = PATTERNS[name]
    colours = {f"colour_{suffix}": (17 + i, 42, 83, 190) for i, suffix in enumerate(suffixes)}
    indices = {f"index_{suffix}": 25 + i for i, suffix in enumerate(suffixes)}
    preset_store.save("Colour source", name, colours, preset_dir)
    window._adopt_document(indexed_doc(), None)
    saved = {}

    def save_on_indexed(dialog):
        _choose_preset(dialog, "Colour source")
        for suffix in suffixes:
            index_key, colour_key = f"index_{suffix}", f"colour_{suffix}"
            index, colour = _field(dialog, index_key), _field(dialog, colour_key)
            assert isinstance(index, QSpinBox)
            assert index.isEnabled() and dialog._labels[index_key].isEnabled()
            tip = index.toolTip().lower()
            assert all(
                phrase in tip for phrase in ("palette index", "each destination", "last index")
            )
            assert not colour.isEnabled() and not dialog._labels[colour_key].isEnabled()
            assert "indexed" in colour.toolTip().lower()
            # The stored number is not bounded by the eight-entry document.
            index.setValue(indices[index_key])
            assert index.value() == indices[index_key]
        saved.update(dialog.values())
        assert {k: saved[k] for k in colours | indices} == colours | indices
        preset_prompts.name.answer = "Both kinds"
        assert dialog.preset_row.save_current()

    drive_dialog(name, save_on_indexed, QDialogButtonBox.Cancel)
    presets, failures = preset_store.load_all(preset_dir, name)
    assert not failures
    assert next(p.values for p in presets if p.name == "Both kinds") == saved

    window._adopt_document(opaque_rgba_doc(), None)

    def load_on_rgba(dialog):
        for suffix in suffixes:
            index_key, colour_key = f"index_{suffix}", f"colour_{suffix}"
            index, colour = _field(dialog, index_key), _field(dialog, colour_key)
            assert not index.isEnabled() and not dialog._labels[index_key].isEnabled()
            assert "truecolour" in index.toolTip().lower()
            assert colour.isEnabled() and dialog._labels[colour_key].isEnabled()
        _choose_preset(dialog, "Both kinds")
        assert dialog.values() == saved

    drive_dialog(name, load_on_rgba, QDialogButtonBox.Cancel)


def test_grid_dialog_reset_toggle_cancel_accept_and_remember(window, drive_dialog, monkeypatch):
    doc = opaque_rgba_doc(w=10, h=8)
    selection = Selection.from_rect(Rect(1, 1, 7, 5))
    doc.selection = selection
    window._adopt_document(doc, None)
    before = doc.active_layer.pixels.copy()
    revision = doc.active_layer.revision
    operation = window._operation("grid")
    defaults = operation.options
    previews = []
    apply = window._apply_operation

    def apply_without_preview(name, values, **kwargs):
        assert window.canvas.preview is None
        return apply(name, values, **kwargs)

    monkeypatch.setattr(window, "_apply_operation", apply_without_preview)

    def edit(dialog):
        width = _field(dialog, "cell_width")
        offset = _field(dialog, "offset_y")
        assert dialog.windowTitle() == "Grid..."
        assert dialog.preview_box.text() == "Preview"
        assert dialog.preview_box.isChecked()
        assert width.value() == 16 and offset.value() == 0
        width.setValue(11)
        reset = dialog.reset_buttons["cell_width"]
        assert "Reset Cell width to default (16" in reset.accessibleName()
        reset.click()
        assert width.value() == dialog.values()["cell_width"] == 16
        offset.setValue(2)
        _button(dialog, QDialogButtonBox.RestoreDefaults).click()
        assert dialog.values() == defaults
        width.setValue(3)
        offset.setValue(2)
        dialog.preview_box.setChecked(False)
        assert window.canvas.preview is None
        dialog.preview_box.setChecked(True)
        image = previewed_window(doc, window.canvas.preview, _rect(doc)).copy()
        # The offset moves a line through the selection, but never outside it.
        np.testing.assert_array_equal(image[2, 1], (0, 0, 0, 255))
        np.testing.assert_array_equal(image[2, 0], before[2, 0])
        assert not np.array_equal(image, before)
        previews.append(image)
        np.testing.assert_array_equal(doc.active_layer.pixels, before)
        assert doc.active_layer.revision == revision
        assert not doc.history.undo_items()

    drive_dialog("grid", edit, QDialogButtonBox.Cancel)
    assert window.canvas.preview is None
    assert operation.options == defaults
    assert not doc.history.undo_items()
    np.testing.assert_array_equal(doc.active_layer.pixels, before)

    drive_dialog("grid", edit)
    assert window.canvas.preview is None
    assert operation.options == {**defaults, "cell_width": 3, "offset_y": 2}
    np.testing.assert_array_equal(doc.active_layer.pixels, previews[-1])
    (item,) = doc.history.undo_items()
    assert item.description == "Grid"
    assert doc.active_layer.revision > revision
    assert doc.selection is selection

    def check_remembered(dialog):
        assert _field(dialog, "cell_width").value() == 3
        assert _field(dialog, "offset_y").value() == 2

    drive_dialog("grid", check_remembered, QDialogButtonBox.Cancel)
    assert window.canvas.preview is None
    window.undo()
    np.testing.assert_array_equal(doc.active_layer.pixels, before)
    window.redo()
    np.testing.assert_array_equal(doc.active_layer.pixels, previews[-1])


def test_stripes_applies_one_group_to_selected_layers_only(window, drive_dialog, progress_dialog):
    entries = [[31, 50, 70, 255], [89, 50, 12, 255], [89, 50, 12, 0]]
    palette = Palette(np.array(entries, dtype=np.uint8), trns_length=3)
    doc = indexed_doc(palette, w=6, h=4)
    doc.layers = [Layer(np.full((4, 6), i, dtype=np.uint8), f"Layer {i}") for i in range(3)]
    doc.save_bit_depth, doc.offsets = 2, Point(-3, 9)
    before = [layer.pixels.copy() for layer in doc.layers]
    revisions = [layer.revision for layer in doc.layers]
    window._adopt_document(doc, None)
    window.layers_panel.select_layer(2)
    ctrl_select(window, 0)
    assert window.layers_panel.selected_indices() == [0, 2]

    def set_stripes(dialog):
        assert dialog.windowTitle() == "Stripes (2 selected layers)"
        for key, value in {"angle": 90, "width_a": 2, "width_b": 1, "index_a": 2}.items():
            _field(dialog, key).setValue(value)

    drive_dialog("stripes", set_stripes)
    (item,) = doc.history.undo_items()
    assert isinstance(item, GroupItem)
    assert item.description == "Stripes (2 layers)"
    assert window.layers_panel.selected_indices() == [0, 2]
    assert [i for i, layer in enumerate(doc.layers) if layer.revision > revisions[i]] == [0, 2]
    expected = np.array([[2, 2, 1, 2, 2, 1]] * 4, dtype=np.uint8)
    after = [expected, before[1], expected]

    def check(stack):
        for layer, pixels in zip(doc.layers, stack, strict=True):
            np.testing.assert_array_equal(layer.pixels, pixels)
        assert doc.palette is palette and doc.save_bit_depth == 2 and doc.offsets == Point(-3, 9)
        np.testing.assert_array_equal(doc.palette.entries, entries)

    check(after)
    window.undo()
    check(before)
    window.redo()
    check(after)


def test_maze_strip_run_fits_each_canvas_and_clamps_each_palette(
    window, drive_dialog, selection_run_prompt, progress_dialog,
):
    def target(w, h, n):
        entries = np.full((n, 4), 255, dtype=np.uint8)
        entries[:, 0] = np.arange(n) * 29
        doc = indexed_doc(Palette(entries), w=w, h=h)
        doc.active_layer.pixels.fill(0)
        return doc

    wide, singleton, active = target(27, 21, 7), target(8, 5, 1), target(19, 14, 3)
    targets = [wide, singleton, active]
    ids = []
    for doc in targets:
        window._adopt_document(doc, None, append=bool(ids))
        ids.append(window._docset.active.uid)
    window._on_strip_select_requested([ids[-1], *ids[:-1]], "range")
    assert window.document is active and len(window._docset.selection()) == 3
    selection_run_prompt.answer = "all"
    window.start_macro_recording()
    chosen = {"cell_size": 5, "wall_width": 2, "seed": 237, "index_wall": 1, "index_passage": 5}
    preview = []

    def set_maze(dialog):
        for key, value in chosen.items():
            _field(dialog, key).setValue(value)
        rendered, palette = previewed_indices(active, window.canvas.preview, _rect(active))
        assert palette is active.palette
        preview.append(rendered.copy())

    drive_dialog("maze", set_maze)
    assert selection_run_prompt.asked == [("Maze", 3)]
    assert window.canvas.preview is None
    (step,) = window.macro_recorder.steps
    assert step == MacroStep("maze", {**OPERATIONS["maze"]().options, **chosen})
    np.testing.assert_array_equal(active.active_layer.pixels, preview[0])
    assert not singleton.history.undo_items()
    assert not singleton.active_layer.pixels.any()

    for doc, indices in ((active, {1, 2}), (wide, {1, 5})):
        assert set(np.unique(doc.active_layer.pixels)) == indices
        (item,) = doc.history.undo_items()
        assert item.description == "Maze" and item.provenance.step == step
        # A single-image run supplies its own size; the strip must do likewise.
        expected = target(doc.size.w, doc.size.h, len(doc.palette))
        assert OPERATIONS["maze"]().apply(expected, step.values)
        np.testing.assert_array_equal(doc.active_layer.pixels, expected.active_layer.pixels)

    wide_after = wide.active_layer.pixels.copy()
    window.undo()
    assert not active.active_layer.pixels.any()
    np.testing.assert_array_equal(wide.active_layer.pixels, wide_after)
    assert wide.history.undo(wide)
    assert not wide.active_layer.pixels.any()
    assert wide.history.redo(wide)
    np.testing.assert_array_equal(wide.active_layer.pixels, wide_after)
    window.redo()
    np.testing.assert_array_equal(active.active_layer.pixels, preview[0])
