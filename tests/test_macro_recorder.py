"""Recording a macro: `MacroRecorder`, and the window's operation path feeding it
and saving what it held.

A separate file from `test_macro.py`, which stays headless: everything here
needs a `MainWindow`, since what is under test is which of the window's
operation runs reach the recorder and with which values.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialog

from daubed import macro_store
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.progress import CancelAfter
from daubed.core.selection import Selection
from daubed.ops import OPERATIONS
from daubed.ops.brightness_contrast import BRIGHTNESS_RANGE, CONTRAST_RANGE
from daubed.ops.macro import Macro, MacroCommandStep, MacroStep, replay
from daubed.ui import prompts
from daubed.ui.custom_dialogs import CUSTOM_DIALOGS
from daubed.ui.macro_recorder import MacroRecorder
from daubed.ui.operation_dialog import OperationDialog
from tests.ops_fixtures import RowFillOperation

# Taken at import, before `conftest.py`'s autouse recorder replaces it.
_real_ask_macro_title = prompts.ask_macro_title


@pytest.fixture
def dialog_answers(monkeypatch):
    """Accept every dialog, generated or hand-built, with the values stored
    here under the operation's name, so one test can run several operations in
    turn. Every registered custom dialog is stubbed too: one left out would
    open a real modal and hang the run."""
    answers: dict[str, dict] = {}
    for cls in (OperationDialog, *CUSTOM_DIALOGS.values()):
        monkeypatch.setattr(cls, "exec_", lambda self: QDialog.Accepted)
        monkeypatch.setattr(cls, "values", lambda self: dict(answers[self._operation.name]))
    return answers


def _rgba() -> Document:
    """A 4x4 truecolour ramp, so brightness clips on some pixels and not others."""
    pixels = np.zeros((4, 4, 4), dtype=np.uint8)
    pixels[:, :, 0] = np.arange(16, dtype=np.uint8).reshape(4, 4) * 16
    pixels[:, :, 1] = 90
    pixels[:, :, 2] = 200
    pixels[:, :, 3] = 255
    return Document(size=Size(4, 4), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


def _pixels(document) -> bytes:
    return b"".join(layer.pixels.tobytes() for layer in document.layers)


def _only_macro(root):
    macros, failures = macro_store.load_all(root)
    assert failures == []
    assert len(macros) == 1
    return macros[0]


# The recorder on its own.


def test_a_recorder_that_is_not_recording_ignores_notes():
    recorder = MacroRecorder()
    recorder.note("invert", {})
    recorder.note_command("layer-select-top")
    assert recorder.is_recording is False
    assert recorder.stop() == ()


def test_a_recorder_keeps_notes_in_order_and_stop_empties_it():
    recorder = MacroRecorder()
    recorder.start()
    recorder.note("invert", {})
    recorder.note("blur", {"radius": 2})
    assert recorder.stop() == (MacroStep("invert", {}), MacroStep("blur", {"radius": 2}))
    assert recorder.is_recording is False
    assert recorder.stop() == ()


def test_start_drops_an_unfinished_recording():
    recorder = MacroRecorder()
    recorder.start()
    recorder.note("invert", {})
    recorder.start()
    assert recorder.steps == ()


def test_a_note_does_not_share_the_callers_dict():
    recorder = MacroRecorder()
    recorder.start()
    values = {"radius": 2}
    recorder.note("blur", values)
    values["radius"] = 9
    assert recorder.stop()[0].values == {"radius": 2}


def test_command_notes_and_operations_keep_their_order_and_stop_clears_them():
    recorder = MacroRecorder()
    recorder.start()
    recorder.note_command("layer-select-top")
    recorder.note("invert", {})
    recorder.note_command("edit-deselect")
    expected = (
        MacroCommandStep("layer-select-top"),
        MacroStep("invert"),
        MacroCommandStep("edit-deselect"),
    )
    snapshot = recorder.steps
    assert snapshot == expected
    assert recorder.is_recording
    assert recorder.stop() == expected
    recorder.note_command("edit-select-all")
    assert recorder.steps == ()
    assert snapshot == expected
    assert not recorder.is_recording


def test_start_discards_command_notes_too():
    recorder = MacroRecorder()
    recorder.start()
    recorder.note_command("layer-select-bottom")
    recorder.start()
    assert recorder.stop() == ()


def test_a_recorded_boundary_command_still_moves_the_next_documents_layer():
    recorder = MacroRecorder()
    recorder.start()
    recorder.note_command("layer-select-top")
    recorder.note("invert", {})
    macro = Macro("top", "Top", recorder.stop())
    document = _rgba()
    document.layers.append(
        Layer(pixels=np.full((4, 4, 4), (10, 20, 30, 255), dtype=np.uint8), name="Top")
    )
    bottom = document.layers[0].pixels.copy()

    outcome = replay(macro, document)

    assert (outcome.applied, outcome.moved, outcome.no_ops) == (1, 1, 0)
    assert document.active_index == 1
    np.testing.assert_array_equal(document.layers[0].pixels, bottom)
    np.testing.assert_array_equal(
        document.layers[1].pixels, np.full((4, 4, 4), (245, 235, 225, 255), dtype=np.uint8)
    )


# The window's operation path feeding it.


def test_nothing_is_recorded_unless_recording(window):
    window._document = _rgba()
    window.run_operation("invert")
    assert window.macro_recorder.steps == ()


# Control: reverted by making `_apply_operation` note only when `apply` changed
# something; this goes red.
def test_a_step_that_changes_nothing_is_still_recorded_and_saved(
    window, dialog_answers, macro_title_prompt, macro_dir
):
    window._document = _rgba()
    dialog_answers["brightness_contrast"] = {"brightness": 0, "contrast": 0}
    window.start_macro_recording()
    window.run_operation("brightness_contrast")
    assert window._document.history.undo_items() == ()
    window.run_operation("invert")
    macro_title_prompt.answer = "Pass"
    path = window.stop_macro_recording()

    assert path is not None and path.parent == macro_dir
    macro = _only_macro(macro_dir)
    assert [step.operation for step in macro.steps] == ["brightness_contrast", "invert"]
    assert macro_title_prompt.counts == [2]


# Control: reverted by recording the dialog's own values instead of the
# operation's stored ones; this goes red.
def test_what_is_recorded_is_the_clamped_value_not_the_dialogs(window, dialog_answers):
    window._document = _rgba()
    dialog_answers["brightness_contrast"] = {"brightness": 999, "contrast": -999}
    window.start_macro_recording()
    window.run_operation("brightness_contrast")
    (step,) = window.macro_recorder.stop()
    assert step.values == {
        "method": "per_channel",
        "brightness": BRIGHTNESS_RANGE[1],
        "contrast": CONTRAST_RANGE[0],
    }


def test_every_declared_value_is_recorded_even_ones_the_dialog_left_out(window, dialog_answers):
    window._document = _rgba()
    dialog_answers["hue_saturation"] = {"hue": 37}
    window.start_macro_recording()
    window.run_operation("hue_saturation")
    (step,) = window.macro_recorder.stop()
    assert step.values["hue"] == 37
    assert set(step.values) == {o.name for o in OPERATIONS["hue_saturation"]().options_schema()}


# Control: reverted by noting before the dialog's Accepted check; this goes red.
def test_a_rejected_dialog_is_not_recorded(window, monkeypatch):
    monkeypatch.setattr(OperationDialog, "exec_", lambda self: QDialog.Rejected)
    window._document = _rgba()
    window.start_macro_recording()
    window.run_operation("brightness_contrast")
    assert window.macro_recorder.steps == ()


def test_a_refused_operation_is_not_recorded(window):
    """Invert refuses an indexed document with a selection."""
    entries = np.zeros((4, 4), dtype=np.uint8)
    entries[:, 3] = 255
    indexed = Document(
        size=Size(4, 4),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((4, 4), dtype=np.uint8), name="L0")],
        palette=Palette(entries=entries, trns_length=0),
    )
    indexed.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    window._document = indexed
    assert not window._operation("invert").availability(indexed).enabled
    window.start_macro_recording()
    window.run_operation("invert")
    assert window.macro_recorder.steps == ()


def test_a_cancelled_long_running_operation_is_not_recorded(window, progress_dialog):
    """Cancel withdraws the intent, unlike a step that ran and changed nothing."""
    operation = RowFillOperation()
    window._operations[operation.name] = operation
    window._document = _rgba()
    progress_dialog.progress = CancelAfter(2)
    window.start_macro_recording()
    window.run_operation(operation.name)
    assert window.macro_recorder.steps == ()


def test_a_completed_long_running_operation_is_recorded(window, progress_dialog):
    operation = RowFillOperation()
    window._operations[operation.name] = operation
    window._document = _rgba()
    window.start_macro_recording()
    window.run_operation(operation.name)
    assert [s.operation for s in window.macro_recorder.steps] == [operation.name]


def test_an_operation_that_raises_is_not_recorded(window):
    class _Broken(RowFillOperation):
        def apply(self, document, values, progress):
            raise RuntimeError("boom inside apply")

    window._operations[_Broken.name] = _Broken()
    window._document = _rgba()
    window.start_macro_recording()
    with pytest.raises(RuntimeError, match="boom"):
        window.run_operation(_Broken.name)
    assert window.macro_recorder.steps == ()


def test_apply_operation_records_without_a_dialog(window):
    window._document = _rgba()
    window.start_macro_recording()
    assert window._apply_operation("hue_saturation", {"hue": 12}) is True
    (step,) = window.macro_recorder.stop()
    assert step.operation == "hue_saturation" and step.values["hue"] == 12


# Stopping.


def test_stopping_an_empty_recording_saves_nothing_and_does_not_ask(
    window, macro_title_prompt, macro_dir
):
    window.start_macro_recording()
    macro_title_prompt.answer = "Never"
    assert window.stop_macro_recording() is None
    assert macro_title_prompt.calls == 0
    assert not macro_dir.exists()
    assert "Nothing was recorded" in window.status_message
    assert window.macro_recorder.is_recording is False


def test_cancelling_the_title_prompt_discards_the_recording(window, macro_title_prompt, macro_dir):
    window._document = _rgba()
    window.start_macro_recording()
    window.run_operation("invert")
    assert window.stop_macro_recording() is None
    assert macro_title_prompt.calls == 1
    assert not macro_dir.exists()
    assert window.macro_recorder.is_recording is False
    assert "discarded" in window.status_message


def test_stopping_when_not_recording_does_nothing(window, macro_title_prompt, macro_dir):
    assert window.stop_macro_recording() is None
    assert macro_title_prompt.calls == 0
    assert not macro_dir.exists()


def test_a_saved_macro_keeps_its_title_and_takes_a_free_name(window, macro_title_prompt, macro_dir):
    """Two different titles that slug to one stem: the second takes a free
    stem rather than overwriting the first."""
    window._document = _rgba()
    for title in ("Recolour-pass", "Recolour pass"):
        macro_title_prompt.answer = title
        window.start_macro_recording()
        window.run_operation("invert")
        window.stop_macro_recording()
    macros, failures = macro_store.load_all(macro_dir)
    assert failures == []
    assert sorted((m.name, m.title) for m in macros) == [
        ("recolour-pass", "Recolour-pass"),
        ("recolour-pass-2", "Recolour pass"),
    ]
    assert 'Saved macro "Recolour pass" (1 step)' in window.status_message
    data = json.loads((macro_dir / "recolour-pass.json").read_text())
    assert data["steps"] == [{"operation": "invert", "values": {}}]


def _record_one_invert(window):
    window._document = _rgba()
    window.start_macro_recording()
    window.run_operation("invert")
    return window.stop_macro_recording()


def _keep(macro_dir, name, title):
    macro_store.save(Macro(name, title, (MacroStep("sepia"),)), macro_dir)


# Control: reverted by having the prompt answer None to a blank OK; this goes red.
def test_a_blank_title_saves_under_the_first_free_default(window, macro_dir, monkeypatch):
    """The real prompt, with `getText` answering a blank OK. "Macro 1" and
    "macro 2" are taken (case aside), so the default offered and used is
    "Macro 3"."""
    from PyQt5.QtWidgets import QInputDialog

    _keep(macro_dir, "a", "Macro 1")
    _keep(macro_dir, "b", " macro 2 ")
    offered = []

    def blank_ok(parent, title, label, **kwargs):
        offered.append(kwargs.get("text"))
        return "   ", True

    monkeypatch.setattr(prompts, "ask_macro_title", _real_ask_macro_title)
    monkeypatch.setattr(QInputDialog, "getText", blank_ok)
    path = _record_one_invert(window)

    assert offered == ["Macro 3"]
    assert path is not None
    saved = Macro.from_json_ready(json.loads(path.read_text()), path.stem)
    assert saved.title == "Macro 3" and saved.steps == (MacroStep("invert"),)
    assert 'Saved macro "Macro 3"' in window.status_message


def test_the_title_prompt_is_offered_the_default(window, macro_title_prompt, macro_dir):
    _keep(macro_dir, "a", "Macro 1")
    _record_one_invert(window)
    assert macro_title_prompt.keywords == [{"default": "Macro 2", "text": None}]


# Control: reverted by never finding a clash in _save_new_macro; this goes red.
def test_a_duplicate_title_replaced_overwrites_that_macros_file(
    window, macro_title_prompt, macro_replace_prompt, macro_dir
):
    """Same stem kept, so the file is overwritten rather than joined by a
    second one."""
    _keep(macro_dir, "outline", "Outline")
    macro_title_prompt.answer = "OUTLINE"
    macro_replace_prompt.answer = "replace"
    path = _record_one_invert(window)

    assert macro_replace_prompt.asked == [("Outline",)]
    assert path == macro_dir / "outline.json"
    [macro], _failures = macro_store.load_all(macro_dir)
    assert (macro.name, macro.title) == ("outline", "OUTLINE")
    assert macro.steps == (MacroStep("invert"),)
    assert 'Replaced macro "OUTLINE" (1 step)' in window.status_message


# Control: reverted by having Replace save under a fresh stem; this goes red.
def test_a_key_bound_to_a_replaced_macro_runs_the_new_steps(
    window, macro_title_prompt, macro_replace_prompt, macro_dir
):
    """The old macro is Sepia and the new one Invert, so the bound action
    running the old steps cannot pass for running the new ones."""
    from PyQt5.QtGui import QKeySequence

    from daubed.ui import command_registry

    _keep(macro_dir, "outline", "Outline")
    window.reload_macros()
    command = command_registry.macro_command_id("outline")
    window.set_keybind(command, 0, "F9")
    action = window._actions[command]

    macro_title_prompt.answer = "OUTLINE"
    macro_replace_prompt.answer = "replace"
    assert _record_one_invert(window) == macro_dir / "outline.json"

    assert window._actions[command] is action
    assert window._macro_row_actions["outline"] is action
    assert action.shortcut() == QKeySequence("F9")
    assert action.text() == "OUTLINE"
    window._document = _rgba()
    action.trigger()
    expected = _rgba()
    OPERATIONS["invert"]().apply(expected, {})
    assert _pixels(window._document) == _pixels(expected)


def test_a_duplicate_title_cancelled_discards_and_leaves_the_other_alone(
    window, macro_title_prompt, macro_replace_prompt, macro_dir
):
    _keep(macro_dir, "outline", "Outline")
    before = (macro_dir / "outline.json").read_bytes()
    macro_title_prompt.answer = "outline"
    assert _record_one_invert(window) is None
    assert macro_replace_prompt.asked == [("Outline",)]
    assert macro_store.existing_names(macro_dir) == ["outline"]
    assert (macro_dir / "outline.json").read_bytes() == before
    assert "discarded" in window.status_message


def test_choose_another_name_reopens_the_prompt_with_the_typed_title(
    window, macro_replace_prompt, macro_dir, monkeypatch
):
    _keep(macro_dir, "outline", "Outline")
    answers = ["Outline", "Outline thick"]
    offered = []

    def ask(parent, step_count, **kwargs):
        offered.append(kwargs["text"])
        return answers.pop(0)

    monkeypatch.setattr(prompts, "ask_macro_title", ask)
    macro_replace_prompt.answer = "rename"
    path = _record_one_invert(window)

    assert offered == [None, "Outline"]
    assert macro_replace_prompt.asked == [("Outline",)]
    assert sorted((m.name, m.title) for m in macro_store.load_all(macro_dir)[0]) == [
        ("outline", "Outline"),
        ("outline-thick", "Outline thick"),
    ]
    assert path == macro_dir / "outline-thick.json"


# Recorded, then replayed.


# Control: reverted by having the recorder insert each note at the front; this
# goes red.
def test_a_recorded_macro_replays_the_hand_run_in_order(
    window, dialog_answers, macro_title_prompt, macro_dir
):
    """Brightness then Invert does not commute with Invert then Brightness, so
    a reversed recording cannot pass by accident."""
    window._document = _rgba()
    dialog_answers["brightness_contrast"] = {"brightness": 40, "contrast": 0}
    window.start_macro_recording()
    window.run_operation("brightness_contrast")
    window.run_operation("invert")
    macro_title_prompt.answer = "Order"
    window.stop_macro_recording()
    hand_run = _pixels(window._document)

    reversed_run = _rgba()
    OPERATIONS["invert"]().apply(reversed_run, {})
    OPERATIONS["brightness_contrast"]().apply(reversed_run, {"brightness": 40, "contrast": 0})
    assert _pixels(reversed_run) != hand_run

    fresh = _rgba()
    outcome = replay(_only_macro(macro_dir), fresh)
    assert outcome.completed and outcome.applied == 2
    assert _pixels(fresh) == hand_run


# Control: reverted by making `replay` ignore `step.values` and use the schema
# defaults; this goes red. Recorded at hue 37 because a default would not.
def test_a_recorded_macro_carries_its_values_into_the_replay(
    window, dialog_answers, macro_title_prompt, macro_dir
):
    window._document = _rgba()
    dialog_answers["hue_saturation"] = {"hue": 37, "saturation": 0, "lightness": 0}
    window.start_macro_recording()
    window.run_operation("hue_saturation")
    macro_title_prompt.answer = "Hue"
    window.stop_macro_recording()
    hand_run = _pixels(window._document)
    assert hand_run != _pixels(_rgba())

    fresh = _rgba()
    replay(_only_macro(macro_dir), fresh)
    assert _pixels(fresh) == hand_run
