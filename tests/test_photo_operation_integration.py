"""Photo corrections through the real preview, history and target runners."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialog, QDialogButtonBox

from daubed.core.document import Document
from daubed.core.geometry import Point, Rect, Size
from daubed.core.history import commands
from daubed.core.layer import FrameInfo, Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.preview import preview_for, previewed_indices, previewed_window
from daubed.core.progress import NULL_PROGRESS, CancelAfter, Cancelled
from daubed.core.selection import Selection
from daubed.core.stamp import blend_through
from daubed.ops import OPERATIONS
from daubed.ops.macro import Macro, MacroStep, check, replay
from daubed.render.buffers import pack_premultiplied
from daubed.ui.operation_dialog import OperationDialog
from tests.display_oracle import assert_display_close, assert_display_matches
from tests.test_layer_multi_select_menu import ctrl_select

VALUES = {
    "vibrance": {"amount": 80},
    "exposure": {"exposure": 1.0},
    "shadows_highlights": {"shadows": 80, "highlights": -70},
    "white_balance": {"temperature": 0.65, "tint": -0.30},
    "vignette": {"amount": -75, "size": 0, "softness": 70, "center_x": 35, "center_y": -30},
    "local_contrast": {"amount": 80, "radius": 4},
}
ADJUSTMENTS = ("vibrance", "exposure", "shadows_highlights", "white_balance")
EFFECTS = ("vignette", "local_contrast")


def _rgba(*, size=Size(17, 9), seed=1, count=3):
    rng = np.random.default_rng(seed)
    layers = []
    for i in range(count):
        pixels = np.empty((size.h, size.w, 4), dtype=np.uint8)
        pixels[..., :3] = rng.integers(20, 225, size=(*pixels.shape[:2], 3), dtype=np.uint8)
        pixels[..., 3] = np.resize([255, 171, 255, 51], size.w)
        pixels[1, 2:4] = (96, 64, 52, 0)
        layers.append(Layer(pixels, name=f"Frame {i}", opacity=1 - i / 5, frame=FrameInfo(70 + i)))
    return Document(size, PixelKind.RGBA8, layers, active_index=count - 1, offsets=Point(-3, 2))


def _indexed(variant=0):
    # Indices 0 and 2 share RGB but only 2 is transparent. Row 3 is unused, and
    # the explicit tRNS includes a trailing opaque byte.
    entries = np.array(
        [[104, 61, 43, 255], [70, 131, 92, 93], [104, 61, 43, 0], [154, 182, 136, 255]],
        dtype=np.uint8,
    )
    entries[:, :3] += variant
    indices = np.array([[0, 1, 2, 1, 0], [2, 0, 1, 2, 1]], dtype=np.uint8)
    doc = Document(
        Size(5, 2), PixelKind.INDEX8,
        [Layer(np.roll(indices, i, axis=1), name=f"Layer {i}") for i in range(3)],
        palette=Palette(entries, trns_length=4), save_bit_depth=2, active_index=1,
        offsets=Point(3, -2),
    )
    doc.validate()
    return doc


def _apply(operation, doc, values):
    if operation.long_running:
        return operation.apply(doc, values, NULL_PROGRESS)
    return operation.apply(doc, values)


def _pixels(doc):
    return tuple(layer.pixels.tobytes() for layer in doc.layers)


def _metadata(doc):
    return (doc.size, doc.kind, doc.save_bit_depth, doc.offsets, doc.active_index,
            doc.loop_count, tuple((layer.uid, layer.name, layer.visible, layer.locked,
                                   layer.opacity, layer.blend_mode, layer.frame)
                                  for layer in doc.layers))


def _unchanged(doc):
    assert doc.history.undo_items() == doc.history.redo_items() == ()
    assert doc.history.is_clean


def _select_images(window, docs):
    entries = []
    for doc in docs:
        window._adopt_document(doc, None, append=bool(entries))
        entries.append(window._docset.active)
    uids = [entry.uid for entry in entries]
    window._on_strip_select_requested(uids, "range")
    assert window._docset.selection() == entries
    assert window.document is docs[-1]
    return uids


def _set_values(dialog, values):
    for key, value in values.items():
        dialog._set_value(key, value)


def _accept_values(monkeypatch, values):
    def accept(dialog):
        _set_values(dialog, values)
        return QDialog.Accepted

    monkeypatch.setattr(OperationDialog, "exec_", accept)


@pytest.mark.parametrize("name", VALUES)
def test_preview_cancel_apply_undo_and_redo(window, monkeypatch, name):
    doc = _rgba()
    window._adopt_document(doc, None)
    compositor = window.canvas.compositor
    compositor.composite()  # Cache the original before the commit invalidates it.
    original = doc.active_layer.pixels.copy()
    before, metadata = _pixels(doc), _metadata(doc)
    revision = (doc.revision, tuple(layer.revision for layer in doc.layers))
    window.start_macro_recording()
    defaults = window._operation(name).options
    previews = []

    def edit(dialog):
        assert dialog.values() == defaults
        assert dialog.preview_box is not None and dialog.preview_box.isEnabled()
        dialog.preview_box.setChecked(True)
        _set_values(dialog, VALUES[name])
        spec = window.canvas.preview
        assert spec is not None
        frame = previewed_window(doc, spec, doc.rect, frame=doc.active_layer.uid)
        assert not np.array_equal(frame, original)
        previews.append((frame, pack_premultiplied(previewed_window(doc, spec, doc.rect))))
        assert _pixels(doc) == before
        assert _metadata(doc) == metadata
        assert (doc.revision, tuple(layer.revision for layer in doc.layers)) == revision
        _unchanged(doc)
        assert window.macro_recorder.steps == ()
        return QDialog.Rejected if len(previews) == 1 else QDialog.Accepted

    monkeypatch.setattr(OperationDialog, "exec_", edit)
    window.run_operation(name)
    assert len(previews) == 1 and window.canvas.preview is None
    assert _pixels(doc) == before
    assert window._operation(name).options == defaults
    assert window.macro_recorder.steps == ()
    assert not window._actions["edit-undo"].isEnabled()
    _unchanged(doc)

    window.run_operation(name)
    assert len(previews) == 2 and window.canvas.preview is None
    after = _pixels(doc)
    assert after[:-1] == before[:-1]
    np.testing.assert_array_equal(doc.active_layer.pixels, previews[1][0])
    compositor.composite()
    assert_display_matches(compositor._buffer.array, doc)
    assert_display_close(previews[1][1], compositor._buffer.array)
    np.testing.assert_array_equal(doc.active_layer.pixels[..., 3], original[..., 3])
    hidden = original[..., 3] == 0
    if name in EFFECTS:
        np.testing.assert_array_equal(doc.active_layer.pixels[hidden], original[hidden])
    else:
        assert not np.array_equal(doc.active_layer.pixels[hidden], original[hidden])
    assert _metadata(doc) == metadata and doc.selection is None
    (item,) = doc.history.undo_items()
    step = MacroStep(name, VALUES[name])
    assert item.provenance.step == step
    assert window.macro_recorder.stop() == (step,)
    assert not doc.history.is_clean
    assert window._actions["edit-undo"].isEnabled()

    window.undo()
    assert _pixels(doc) == before and doc.history.is_clean
    assert doc.history.redo_items() == (item,)
    window.redo()
    assert _pixels(doc) == after and not doc.history.is_clean
    assert doc.history.undo_items() == (item,)
    assert _metadata(doc) == metadata

    def restore_defaults(dialog):
        assert dialog.values() == VALUES[name], "the next dialog remembers accepted values"
        buttons = dialog.findChild(QDialogButtonBox)
        buttons.button(QDialogButtonBox.RestoreDefaults).click()
        assert dialog.values() == defaults
        return QDialog.Accepted

    # A neutral run must not discard an existing redo item.
    window.undo()
    monkeypatch.setattr(OperationDialog, "exec_", restore_defaults)
    window.run_operation(name)
    assert _pixels(doc) == before and doc.history.is_clean
    assert doc.history.undo_items() == () and doc.history.redo_items() == (item,)
    assert window._actions["edit-redo"].isEnabled()


@pytest.mark.parametrize("name", VALUES)
@pytest.mark.parametrize("feathered", [False, True], ids=["hard", "feathered"])
def test_selected_layers_mask_the_full_render_and_share_one_undo(
    window, monkeypatch, name, feathered
):
    doc, unmasked = _rgba(), _rgba()
    before, metadata = _pixels(doc), _metadata(doc)
    operation, values = OPERATIONS[name](), VALUES[name]
    bounds = Rect(1, 1, 7, 5)
    coverage = np.full((bounds.h, bounds.w), 255, dtype=np.uint8)
    if feathered:
        coverage[:, :2] = 103
        selection = Selection.from_coverage(bounds, coverage)
    else:
        selection = Selection.from_rect(bounds)
    doc.selection = selection
    window._adopt_document(doc, None)
    ctrl_select(window, 0)
    assert window.layers_panel.selected_indices() == [0, 2]
    expected = {}
    mix = selection.coverage_window(doc.rect)
    for index in (0, 2):
        unmasked.active_index = index
        original = doc.layers[index].pixels
        assert _apply(operation, unmasked, values)
        expected[index] = blend_through(original, unmasked.active_layer.pixels, mix)
        assert not np.array_equal(expected[index], original)

    def accept(dialog):
        _set_values(dialog, values)
        dialog.preview_box.setChecked(True)
        spec = window.canvas.preview
        assert spec is not None
        crop = Rect(0, 0, 7, 5)  # crosses selection edges; excludes the image centre
        for index, layer in enumerate(doc.layers):
            out = previewed_window(doc, spec, crop, frame=layer.uid)
            np.testing.assert_array_equal(out, expected.get(index, layer.pixels)[crop.slices()])
        assert _pixels(doc) == before
        return QDialog.Accepted

    monkeypatch.setattr(OperationDialog, "exec_", accept)
    window.run_operation(name)
    for index, pixels in expected.items():
        np.testing.assert_array_equal(doc.layers[index].pixels, pixels)
    assert _pixels(doc)[1] == before[1]
    assert _metadata(doc) == metadata and doc.selection is selection
    assert window.layers_panel.selected_indices() == [0, 2]
    assert len(doc.history.undo_items()) == 1 and not doc.history.is_clean
    window.undo()
    assert _pixels(doc) == before and doc.history.is_clean


@pytest.mark.parametrize("name", VALUES)
@pytest.mark.parametrize("blocked", ["locked", "hidden"])
def test_a_nonactive_selected_layer_can_refuse_the_whole_run(window, monkeypatch, name, blocked):
    doc = _rgba()
    doc.layers[0].locked = blocked == "locked"
    doc.layers[0].visible = blocked != "hidden"
    window._adopt_document(doc, None)
    action = window._operation_actions[name]
    assert action.isEnabled()
    ctrl_select(window, 0)
    assert not action.isEnabled() and blocked in action.statusTip().lower()
    before = _pixels(doc)
    opened = []
    monkeypatch.setattr(
        OperationDialog, "exec_", lambda dialog: opened.append(dialog) or QDialog.Rejected
    )

    window.run_operation(name)

    assert opened == []
    assert window.status_message == action.statusTip()
    assert _pixels(doc) == before
    _unchanged(doc)


@pytest.mark.parametrize("name", VALUES)
def test_selected_images_each_use_their_own_active_layer(
    window, monkeypatch, selection_run_prompt, name
):
    operation, values = OPERATIONS[name](), VALUES[name]
    first = {"size": Size(11, 7), "seed": 2}
    second = {"size": Size(25, 13), "seed": 3}
    docs = [_rgba(**first), _rgba(**second)]
    before = [_pixels(doc) for doc in docs]
    metadata = [_metadata(doc) for doc in docs]
    expected = [_rgba(**first), _rgba(**second)]
    for one in expected:
        assert _apply(operation, one, values)
    _select_images(window, docs)
    ctrl_select(window, 0)  # This Image Only would edit two layers; All must not.
    selection_run_prompt.answer = "all"
    _accept_values(monkeypatch, values)

    window.run_operation(name)

    assert [_pixels(doc) for doc in docs] == [_pixels(doc) for doc in expected]
    assert [_metadata(doc) for doc in docs] == metadata
    assert all(len(doc.history.undo_items()) == 1 and not doc.history.is_clean for doc in docs)
    assert window._actions["edit-undo-across"].isEnabled()
    window.undo_across()
    assert [_pixels(doc) for doc in docs] == before
    assert all(doc.history.is_clean for doc in docs)
    window.redo_across()
    assert [_pixels(doc) for doc in docs] == [_pixels(doc) for doc in expected]


@pytest.mark.parametrize("name", ADJUSTMENTS)
def test_indexed_preview_and_selected_images_change_each_shared_palette_once(
    window, monkeypatch, selection_run_prompt, name,
):
    operation, values = OPERATIONS[name](), VALUES[name]
    docs = [_indexed(), _indexed(9)]
    originals = [doc.palette for doc in docs]
    indices = [_pixels(doc) for doc in docs]
    metadata = [_metadata(doc) for doc in docs]
    expected = []
    for doc, original in zip(docs, originals):
        spec = preview_for(operation, values, doc, layers=[0, 1, 2])
        for layer in doc.layers:
            shown, palette = previewed_indices(doc, spec, doc.rect, frame=layer.uid)
            np.testing.assert_array_equal(shown, layer.pixels)
        assert palette != original and doc.palette is original
        np.testing.assert_array_equal(palette.entries[:, 3], original.entries[:, 3])
        np.testing.assert_array_equal(palette.entries[0, :3], palette.entries[2, :3])
        assert palette.transparent_index == 2 and palette.trns_length == 4 and len(palette) == 4
        assert not np.array_equal(palette.entries[2, :3], original.entries[2, :3])
        assert not np.array_equal(palette.entries[3, :3], original.entries[3, :3])
        assert not np.array_equal(spec.transform(palette.entries[:, :3]), palette.entries[:, :3])
        expected.append(palette)
        _unchanged(doc)

    uids = _select_images(window, docs)
    ctrl_select(window, 0, 2)
    assert window.layers_panel.selected_indices() == [0, 1, 2]
    _accept_values(monkeypatch, values)
    selection_run_prompt.answer = "one"
    window.run_operation(name)
    assert [doc.palette for doc in docs] == [originals[0], expected[1]]
    assert len(docs[1].history.undo_items()) == 1
    window.undo()
    assert [doc.palette for doc in docs] == originals

    window._on_strip_select_requested(uids, "range")
    selection_run_prompt.answer = "all"
    window.run_operation(name)
    assert selection_run_prompt.keywords == [{}, {}], "a palette edit has no per-layer run"
    assert [doc.palette for doc in docs] == expected
    assert [_pixels(doc) for doc in docs] == indices
    assert [_metadata(doc) for doc in docs] == metadata
    assert all(len(doc.history.undo_items()) == 1 and not doc.history.is_clean for doc in docs)
    window.undo_across()
    assert [doc.palette for doc in docs] == originals
    assert all(doc.history.is_clean for doc in docs)
    window.redo_across()
    assert [doc.palette for doc in docs] == expected and [_pixels(doc) for doc in docs] == indices


@pytest.mark.parametrize("name", VALUES)
@pytest.mark.parametrize("entry", ["menu", "preview", "apply", "macro"])
def test_indexed_refusal(window, monkeypatch, name, entry):
    doc = _indexed()
    selection = Selection.from_rect(Rect(0, 0, 2, 1)) if name in ADJUSTMENTS else None
    operation, values = OPERATIONS[name](), VALUES[name]
    reason = "Deselect first" if selection is not None else "Image > Convert to Truecolour"
    before, palette, metadata = _pixels(doc), doc.palette, _metadata(doc)

    if entry == "menu":
        window._adopt_document(doc, None)
        if selection is not None:
            assert window._operation_actions[name].isEnabled()
            commands.set_selection(doc, selection)
            window._after_selection_change()
        action = window._operation_actions[name]
        opened = []
        monkeypatch.setattr(
            OperationDialog, "exec_", lambda dialog: opened.append(dialog) or QDialog.Rejected
        )
        window.start_macro_recording()
        stack = doc.history.undo_items()
        doc.history.mark_clean()
        action.trigger()
        assert not action.isEnabled()
        assert reason in action.statusTip()
        window.run_operation(name)  # defensive refusal even if a stale caller reaches it
        assert reason in window.status_message
        assert not opened and window.canvas.preview is None
        assert window.macro_recorder.steps == ()
        assert doc.history.undo_items() == stack and doc.history.redo_items() == ()
    else:
        doc.selection = selection
        if entry == "preview":
            hook = operation.preview_transform if name in ADJUSTMENTS else operation.preview_window
            assert hook(values, doc) is None
            assert preview_for(operation, values, doc) is None
        elif entry == "apply":
            assert not _apply(operation, doc, values)
        else:
            macro = Macro("photo", "Photo", (MacroStep(name, values),))
            assert reason in check(macro, doc)
            outcome = replay(macro, doc)
            assert not outcome.completed and outcome.refused_at == 0
            assert reason in outcome.reason
        _unchanged(doc)
    assert doc.palette == palette and _pixels(doc) == before
    assert _metadata(doc) == metadata and doc.selection is selection and doc.history.is_clean


@pytest.mark.parametrize("name", EFFECTS)
def test_selected_images_report_indexed_refusal_without_converting(
    window, monkeypatch, selection_run_prompt, name
):
    indexed, rgba = _indexed(), _rgba()
    before, palette, metadata = _pixels(indexed), indexed.palette, _metadata(indexed)
    rgba_before = _pixels(rgba)
    _select_images(window, [indexed, rgba])
    selection_run_prompt.answer = "all"
    _accept_values(monkeypatch, VALUES[name])

    window.run_operation(name)

    assert "Image > Convert to Truecolour" in "\n".join(window.last_macro_summary)
    assert (
        indexed.palette == palette and _pixels(indexed) == before and _metadata(indexed) == metadata
    )
    _unchanged(indexed)
    assert _pixels(rgba) != rgba_before and len(rgba.history.undo_items()) == 1


@pytest.mark.parametrize("name", VALUES)
def test_an_accepted_byte_identical_result_records_values_that_replay_on_another_image(
    window, monkeypatch, macro_title_prompt, name,
):
    values = VALUES[name]
    blank = _rgba(count=1)
    blank.active_layer.pixels[..., :3] = 0
    window._adopt_document(blank, None)
    original = _pixels(blank)
    window.start_macro_recording()
    _accept_values(monkeypatch, values)

    window.run_operation(name)

    assert _pixels(blank) == original
    _unchanged(blank)
    assert window.macro_recorder.steps == (MacroStep(name, values),)
    macro_title_prompt.answer = "Photo correction"
    path = window.stop_macro_recording()
    assert path is not None
    wire = json.loads(path.read_text())
    assert wire["steps"] == [{"operation": name, "values": values}]
    macro = Macro.from_json_ready(wire, path.stem)
    fresh, expected = _rgba(), _rgba()
    assert _apply(OPERATIONS[name](), expected, values)
    outcome = replay(macro, fresh)
    assert outcome.completed and outcome.applied == 1
    assert _pixels(fresh) == _pixels(expected)


def test_a_cancelled_local_contrast_replay_leaves_no_partial_edit():
    name = "local_contrast"
    doc = _rgba()
    before = _pixels(doc)
    macro = Macro("photo", "Photo", (MacroStep(name, VALUES[name]),))

    outcome = replay(macro, doc, progress=CancelAfter(1))

    assert outcome.cancelled and outcome.refused_at == 0 and outcome.applied == 0
    assert _pixels(doc) == before
    _unchanged(doc)


def test_local_contrast_cancel_rolls_back_a_written_selected_layer(window, progress_dialog):
    name = "local_contrast"
    doc = _rgba()
    before, metadata = _pixels(doc), _metadata(doc)
    window._adopt_document(doc, None)
    ctrl_select(window, 0)
    window.start_macro_recording()

    class CancelAfterFirstLayer:
        cancelled = False

        def report(self, _done, _total, message=""):
            if message == "Layer 2 of 2":
                assert _pixels(doc)[0] != before[0]
                self.cancelled = True
                raise Cancelled

    progress_dialog.progress = CancelAfterFirstLayer()
    assert not window._apply_operation_over_layers(name, VALUES[name], [0, 2])
    assert progress_dialog.progress.cancelled
    assert _pixels(doc) == before and _metadata(doc) == metadata
    _unchanged(doc)
    assert window.macro_recorder.steps == ()
