"""Repeat targets the pixels there now, not the document that taught it."""

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialog

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.options import IntOption
from daubed.core.palette import Palette
from daubed.core.progress import NULL_PROGRESS, CancelAfter
from daubed.core.selection import Selection
from daubed.ops import OPERATIONS
from daubed.ops.macro import Macro, MacroStep
from daubed.ops.provenance import extract
from daubed.ui.levels_dialog import LevelsDialog
from daubed.ui.main_window import MainWindow
from daubed.ui.operation_dialog import OperationDialog
from tests.test_layer_multi_select_menu import ctrl_select

QUICK = "effects-repeat-last"
REOPEN = "effects-reopen-last"
BRIGHTNESS = {"brightness": 20, "contrast": -10}


def _rgba(value=100, *, layers=1):
    pixels = np.empty((16, 20, 4), dtype=np.uint8)
    pixels[..., :3] = value + np.arange(pixels.shape[1])[None, :, None]
    pixels[..., 3] = 255
    return Document(
        size=Size(20, 16), kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels.copy(), name=f"Layer {i}") for i in range(layers)],
    )


def _pixels(document):
    return document.active_layer.pixels.copy()


def _adopt(window, document):
    window._adopt_document(document, None, append=True)
    return window._docset.active


def _set_options(operation, values):
    for key, value in values.items():
        operation.set_option(key, value)


def _brightness_dialog(window, monkeypatch):
    def accept(dialog):
        for key, value in BRIGHTNESS.items():
            dialog._resettable[key][1].setValue(value)
        return QDialog.Accepted

    monkeypatch.setattr(OperationDialog, "exec_", accept)
    window.run_operation("brightness_contrast")


def _unexpected(*args, **kwargs):
    pytest.fail("Repeat opened a dialog or requested a strip batch")


def test_repeat_recomputes_on_the_active_images_feather_and_has_its_own_undo(window, monkeypatch):
    source, other, target, expected = _rgba(), _rgba(65), _rgba(119), _rgba(119)
    _adopt(window, source)
    assert not window._actions[QUICK].isEnabled() and not window._actions[REOPEN].isEnabled()
    assert "yet" in window._actions[QUICK].statusTip()
    source.selection = Selection.from_rect(Rect(10, 2, 4, 4))
    _brightness_dialog(window, monkeypatch)
    source_after = _pixels(source)
    assert window._actions[QUICK].text() == "Repeat Brightness / Contrast"
    assert window._actions[REOPEN].text() == "Reopen Brightness / Contrast..."
    assert "active image" in window._actions[QUICK].statusTip()

    other_entry = _adopt(window, other)
    _adopt(window, target)
    window._docset.toggle_selected(other_entry.uid)
    assert len(window._docset.selection()) == 2
    mask = np.array([[0, 128, 255], [255, 64, 0]], dtype=np.uint8)
    target.selection = expected.selection = Selection.from_coverage(Rect(1, 2, 3, 2), mask)
    window._after_selection_change()
    initial, other_initial = _pixels(target), _pixels(other)
    assert OPERATIONS["brightness_contrast"]().apply(expected, BRIGHTNESS)
    opened = []
    asked = []
    monkeypatch.setattr(window, "operation_dialog", lambda *a, **kw: opened.append(a))
    monkeypatch.setattr(window, "_ask_selection_run", lambda *a, **kw: asked.append(a))

    assert window._actions[QUICK].isEnabled()
    window.repeat_last_effect()

    assert not opened and not asked
    np.testing.assert_array_equal(_pixels(target), _pixels(expected))
    np.testing.assert_array_equal(_pixels(target)[5:], initial[5:])
    np.testing.assert_array_equal(_pixels(source), source_after)
    np.testing.assert_array_equal(_pixels(other), other_initial)
    assert len(target.history.undo_items()) == 1
    assert extract(target.history)[0].provenance.in_selection
    window.undo()
    np.testing.assert_array_equal(_pixels(target), initial)
    window.redo()
    np.testing.assert_array_equal(_pixels(target), _pixels(expected))


def test_repeat_survives_close_and_undo_but_is_local_to_the_window(window, monkeypatch):
    doc = _rgba()
    _adopt(window, doc)
    window.run_operation("invert")
    assert window._actions[QUICK].text() == "Repeat Invert Colours"
    assert not window._actions[REOPEN].isEnabled()
    assert "no options dialog" in window._actions[REOPEN].statusTip()
    window.undo()
    window.close_file()
    assert window.document is None
    assert not window._actions[QUICK].isEnabled()
    assert "Open an image" in window._actions[QUICK].statusTip()

    new_doc = _rgba(120)
    expected = _pixels(new_doc)
    expected[..., :3] = 255 - expected[..., :3]
    _adopt(window, new_doc)
    monkeypatch.setattr(window, "operation_dialog", _unexpected)
    window.repeat_last_effect()
    np.testing.assert_array_equal(_pixels(new_doc), expected)

    fresh = MainWindow()
    try:
        _adopt(fresh, _rgba())
        assert fresh._actions[QUICK].text() == "Repeat Last Effect"
        assert not fresh._actions[QUICK].isEnabled()
    finally:
        fresh.close()
        fresh.deleteLater()


def test_addon_title_is_literal_and_unbuilt_option_default_stays_in_repeat_values(
    window, register_addon_operation, monkeypatch,
):
    invert = OPERATIONS["invert"]()
    seen = []

    def apply(_self, doc, values):
        seen.append(dict(values))
        return invert.apply(doc, {})

    register_addon_operation(name="test_repeat_addon", title="Ink & Paper...", apply=apply,
                             options_schema=lambda self: (
                                 IntOption(name="future", label="Future", default=4,
                                           minimum=0, maximum=9, unbuilt_reason="Not built"),
                             ))
    doc = _rgba()
    _adopt(window, doc)
    initial = _pixels(doc)
    monkeypatch.setattr(OperationDialog, "exec_", lambda self: QDialog.Accepted)
    window.run_operation("test_repeat_addon")
    assert window._actions[QUICK].text() == "Repeat Ink && Paper"
    assert window._actions[REOPEN].text() == "Reopen Ink && Paper..."
    window.repeat_last_effect()
    np.testing.assert_array_equal(_pixels(doc), initial)
    assert seen == [{"future": 4}, {"future": 4}]


def test_repeat_inverts_the_shared_palette_once_even_with_two_layers_selected(window):
    _adopt(window, _rgba())
    window.run_operation("invert")
    entries = np.array([[10, 20, 40, 255], [1, 11, 21, 255], [115, 80, 71, 0]], dtype=np.uint8)
    indices = np.array([[0, 1], [2, 1]], dtype=np.uint8)
    doc = Document(size=Size(2, 2), kind=PixelKind.INDEX8,
                   layers=[Layer(pixels=indices.copy(), name=name) for name in ("A", "B")],
                   palette=Palette(entries=entries.copy(), trns_length=3))
    _adopt(window, doc)
    ctrl_select(window, 1)
    assert len(window.layers_panel.selected_indices()) == 2
    window.repeat_last_effect()
    np.testing.assert_array_equal(doc.palette.entries[:, :3], 255 - entries[:, :3])
    np.testing.assert_array_equal(doc.palette.entries[:, 3], entries[:, 3])
    for layer in doc.layers:
        np.testing.assert_array_equal(layer.pixels, indices)
    assert len(doc.history.undo_items()) == 1
    window.undo()
    np.testing.assert_array_equal(doc.palette.entries, entries)


def test_repeat_reuses_seed_records_one_real_step_and_transfers_its_provenance(window, monkeypatch):
    doc, expected, different = _rgba(), _rgba(), _rgba()
    source = _rgba()
    _adopt(window, source)
    values = {"seed": 718, "intensity": 77, "coverage": 100,
              "cell_mode": "stretched", "cell_stretch": 240, "cell_min": 3, "cell_max": 14}
    noise = window._operation("noise")
    assert window._apply_operation("noise", values)
    clamped = noise.options
    assert noise.apply(expected, clamped, NULL_PROGRESS)
    assert noise.apply(different, {**clamped, "seed": 827}, NULL_PROGRESS)
    assert not np.array_equal(_pixels(expected), _pixels(different))
    noise.set_option("seed", 827)
    entry = _adopt(window, doc)
    window.start_macro_recording()
    window.repeat_last_effect()
    np.testing.assert_array_equal(_pixels(doc), _pixels(expected))
    steps = window.macro_recorder.stop()
    assert len(steps) == 1 and steps[0].operation == "noise"
    assert steps[0].values == clamped
    assert extract(doc.history)[-1].provenance.step == steps[0]

    draws = []

    def draw(*args):
        draws.append(args)
        return 827

    monkeypatch.setattr("daubed.ui.operation_dialog.fresh_value", draw)
    openings = []

    def inspect(dialog):
        assert dialog.values()["cell_mode"] == "stretched"
        assert dialog.values()["cell_stretch"] == 240
        assert dialog.tabs.currentIndex() == 0 and dialog.tabs.isTabEnabled(1)
        field = dialog._resettable["seed"][1]
        openings.append(field.value())
        field.setValue(92)
        dialog.reset_buttons["seed"].click()
        assert field.value() == openings[-1]
        return QDialog.Rejected

    monkeypatch.setattr(OperationDialog, "exec_", inspect)
    window.repeat_last_effect(reopen=True)
    assert openings == [718] and draws == []
    window.run_operation("noise")
    assert openings == [718, 827] and len(draws) == 1

    replay_target = _rgba()
    replay_entry = _adopt(window, replay_target)
    window._run_macro_on(
        Macro(name="repeat", title="Repeat test", steps=steps), [replay_entry], None, 0
    )
    np.testing.assert_array_equal(_pixels(replay_target), _pixels(expected))
    window._run_macro_on(
        Macro(name="invert", title="Invert test", steps=(MacroStep("invert", {}),)),
        [entry],
        None,
        0,
    )
    assert window._actions[QUICK].text() == "Repeat Add Noise"


def test_legacy_macro_defaults_to_plain_grain_even_after_a_cell_edit(window):
    source, target, expected = _rgba(), _rgba(), _rgba()
    _adopt(window, source)
    values = {"seed": 51, "intensity": 91, "coverage": 83}
    assert window._apply_operation("noise", {**values, "cell_mode": "blocks"})
    assert OPERATIONS["noise"]().apply(expected, values, NULL_PROGRESS)
    assert not np.array_equal(_pixels(source), _pixels(expected))
    entry = _adopt(window, target)
    legacy = Macro(name="legacy", title="Old grain", steps=(MacroStep("noise", values),))
    window._run_macro_on(legacy, [entry], None, 0)
    np.testing.assert_array_equal(_pixels(target), _pixels(expected))


def test_reopen_seeds_real_custom_dialog_without_changing_cached_values_on_cancel(
    window, monkeypatch
):
    doc = _rgba()
    _adopt(window, doc)
    assert window._apply_operation("levels", {"rgb_in_black": 25})
    cached = window._operation("levels")
    cached.set_option("rgb_in_black", 70)
    before = _pixels(doc)
    preview = []
    monkeypatch.setattr(window, "_set_operation_preview", preview.append)

    def reject(dialog):
        assert dialog.fields["in_black"].value() == 25
        dialog.fields["in_black"].setValue(87)
        return QDialog.Rejected

    monkeypatch.setattr(LevelsDialog, "exec_", reject)
    window.repeat_last_effect(reopen=True)
    assert cached.option("rgb_in_black") == 70
    assert any(spec is not None for spec in preview) and preview[-1] is None
    np.testing.assert_array_equal(_pixels(doc), before)
    assert len(doc.history.undo_items()) == 1


def test_strip_batch_is_repeatable_but_no_op_and_cancelled_apply_arent(
    window, monkeypatch, progress_dialog,
):
    first, last = _rgba(), _rgba(121)
    earlier = _adopt(window, first)
    _adopt(window, last)
    window._docset.toggle_selected(earlier.uid)
    monkeypatch.setattr(window, "_ask_selection_run", lambda *args, **kwargs: "all")
    _brightness_dialog(window, monkeypatch)
    assert first.history.can_undo and last.history.can_undo
    assert window._actions[QUICK].text() == "Repeat Brightness / Contrast"
    before = _pixels(last)
    assert not window._apply_operation("brightness_contrast", {"brightness": 0, "contrast": 0})
    progress_dialog.progress = CancelAfter(1)
    assert not window._apply_operation("pastel", {"seed": 42})
    assert len(last.history.undo_items()) == 1
    np.testing.assert_array_equal(_pixels(last), before)
    window.repeat_last_effect()
    expected = _rgba(121)
    for _ in range(2):
        assert OPERATIONS["brightness_contrast"]().apply(expected, BRIGHTNESS)
    np.testing.assert_array_equal(_pixels(last), _pixels(expected))


def test_a_strip_run_cancelled_on_the_second_image_remembers_the_first(window, monkeypatch):
    from contextlib import nullcontext

    from daubed.core.progress import NULL_PROGRESS
    from daubed.ui import progress

    first, second = _rgba(), _rgba(121)
    first_entry = _adopt(window, first)
    window.run_operation("invert")
    second_entry = _adopt(window, second)
    before = _pixels(second)
    reporters = iter((NULL_PROGRESS, CancelAfter(1), NULL_PROGRESS))
    monkeypatch.setattr(progress, "open_progress", lambda *a: nullcontext(next(reporters)))

    results = window._apply_operation_to([first_entry, second_entry], "pastel", {"seed": 42})
    assert results[0][1].applied == 1 and results[1][1].cancelled
    assert window._actions[QUICK].text() == "Repeat Pastel"
    np.testing.assert_array_equal(_pixels(second), before)
    window.repeat_last_effect()
    assert not np.array_equal(_pixels(second), before)
    assert extract(second.history)[0].provenance.step.values["seed"] == 42


def test_repeat_refuses_a_released_but_floating_move_until_escape_or_finish(window, monkeypatch):
    doc = _rgba()
    _adopt(window, doc)
    assert window._apply_operation("brightness_contrast", BRIGHTNESS)
    doc.selection = Selection.from_rect(Rect(3, 3, 2, 2))
    window._after_selection_change()
    window.select_tool("move")
    old = _pixels(doc)
    old_history = doc.history.undo_items()

    def lift():
        context = window.canvas.tool_context()
        tool = window.canvas.tool
        tool.on_press(context, 3, 3)
        tool.on_move(context, 6, 3)
        tool.on_release(context, 6, 3)
        window.canvas.stroke_finished.emit()
        assert window.canvas.tool_has_uncommitted_change and not window.canvas.stroke_in_progress
        assert not np.array_equal(_pixels(doc), old)

    lift()
    window.start_macro_recording()
    monkeypatch.setattr(window, "operation_dialog", _unexpected)
    for command, reopen in ((QUICK, False), (REOPEN, True)):
        assert not window._actions[command].isEnabled()
        assert "Finish or cancel" in window._actions[command].statusTip()
        window.repeat_last_effect(reopen=reopen)
        assert "Finish or cancel" in window.status_message
    assert window.macro_recorder.steps == ()
    assert window.canvas.cancel_stroke()
    window.canvas.stroke_finished.emit()
    np.testing.assert_array_equal(_pixels(doc), old)
    assert doc.history.undo_items() == old_history

    lift()
    window.canvas.commit_tool()
    landed = _pixels(doc)
    assert window._actions[QUICK].isEnabled()
    window.repeat_last_effect()
    repeated = _pixels(doc)
    assert not np.array_equal(repeated, landed)
    assert len(doc.history.undo_items()) == len(old_history) + 2
    window.undo()
    np.testing.assert_array_equal(_pixels(doc), landed)
    window.undo()
    np.testing.assert_array_equal(_pixels(doc), old)
    window.redo()
    window.redo()
    np.testing.assert_array_equal(_pixels(doc), repeated)
