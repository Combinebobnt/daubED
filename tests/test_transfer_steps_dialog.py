"""The Transfer Steps dialog, its menu row and the History dock's route to it."""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import QPoint, Qt

from daubed import macro_store
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.selection import Selection
from daubed.io import png_doc
from daubed.ops.macro import Macro, MacroStep
from daubed.ui.history_panel import BASE_ROW_EVICTED_TEXT
from daubed.ui.main_window import (
    MACRO_SCOPE_ENTRY,
    MACRO_SCOPE_GROUP,
    MACRO_SCOPE_OTHERS,
    MACRO_SCOPE_SELECTED,
    STOP_RECORDING_FIRST,
    TRANSFER_BUSY,
    TRANSFER_NEEDS_ANOTHER_IMAGE,
    TRANSFER_STEPS_TIP,
)
from daubed.ui.transfer_steps_dialog import (
    GROUP_HAS_NO_TARGET,
    IN_SELECTION_TIP,
    NO_CHECKED_STEP,
    NO_TRANSFERABLE_STEPS,
    UNTRANSFERABLE_TIP,
    VALUE_INDENT,
    TransferStepsDialog,
    step_text,
)


def _rgba() -> Document:
    pixels = np.zeros((6, 8, 4), dtype=np.uint8)
    pixels[:, :, 0] = np.arange(8, dtype=np.uint8) * 30 + 10
    pixels[:, :, 1] = 90
    pixels[:, :, 2] = 200
    pixels[:, :, 3] = 255
    return Document(size=Size(8, 6), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


def _open(window, tmp_path, *stems):
    for stem in stems:
        path = tmp_path / f"{stem}.png"
        png_doc.save(_rgba(), path)
        window.load_path(path)
    entries = {entry.path.stem: entry for entry in window._docset}
    window.activate_document(window._docset.index_of(entries[stems[0]]))
    return entries


def _pencil(document):
    layer = document.layers[0]
    before = layer.clone_content()
    layer.pixels[0, 0] = (1, 2, 3, 255)
    layer.touch()
    commands.record_snapshot(document, before, 0, description="Pencil")


@pytest.fixture
def dialogs():
    opened = []
    yield opened
    for dialog in opened:
        dialog.close()


def _dialog(window, dialogs) -> TransferStepsDialog:
    dialog = window.show_transfer_steps()
    assert isinstance(dialog, TransferStepsDialog)
    dialogs.append(dialog)
    return dialog


def _rows(dialog):
    return [dialog.step_list.item(row) for row in range(dialog.step_list.count())]


# The menu row.


def test_the_menu_row_greys_with_a_reason_until_an_image_is_open(window, tmp_path):
    action = window._actions["macro-transfer"]
    assert action.isEnabled() is False
    assert action.statusTip() == "Open an image to transfer steps from its history."
    _open(window, tmp_path, "src")
    assert action.isEnabled() is True
    assert action.statusTip() == TRANSFER_STEPS_TIP


def test_the_menu_row_greys_while_recording_and_the_dialog_is_refused(window, tmp_path):
    _open(window, tmp_path, "src")
    window.start_macro_recording()
    action = window._actions["macro-transfer"]
    assert action.isEnabled() is False
    assert action.statusTip() == STOP_RECORDING_FIRST
    assert window.show_transfer_steps() is None
    assert window.status_message == STOP_RECORDING_FIRST
    window.macro_recorder.stop()


def test_the_history_docks_menu_opens_the_dialog(window, tmp_path, dialogs):
    _open(window, tmp_path, "src")
    before = len(window.findChildren(TransferStepsDialog))
    window.history_panel.transfer_action.trigger()
    found = window.findChildren(TransferStepsDialog)
    dialogs.extend(d for d in found if d.isVisible())
    assert len(found) == before + 1


# The list.


def test_the_rows_are_the_history_with_untransferable_ones_disabled(window, tmp_path, dialogs):
    entries = _open(window, tmp_path, "src", "b")
    document = entries["src"].document
    window._apply_operation("brightness_contrast", {"brightness": 30})
    _pencil(document)
    commands.set_selection(document, Selection.from_rect(Rect(0, 0, 4, 3)))
    window._apply_operation("invert", {})

    dialog = _dialog(window, dialogs)
    rows = _rows(dialog)

    assert [item.text().splitlines()[0] for item in rows] == [
        "Brightness / Contrast",
        "Pencil",
        "Select",
        "Invert Colours (in a selection)",
    ]
    for row in (1, 2):
        assert not rows[row].flags() & Qt.ItemIsEnabled
        assert not rows[row].flags() & Qt.ItemIsUserCheckable
        assert rows[row].toolTip() == UNTRANSFERABLE_TIP
    for row in (0, 3):
        assert rows[row].flags() & Qt.ItemIsUserCheckable
        assert rows[row].checkState() == Qt.Checked
    assert rows[3].toolTip() == IN_SELECTION_TIP
    assert dialog.checked_steps() == (
        MacroStep(
            "brightness_contrast", {"method": "per_channel", "brightness": 30, "contrast": 0}
        ),
        MacroStep("invert", {}),
    )
    assert dialog.truncated_note.isHidden()


def test_each_step_is_one_row_with_its_values_on_lines_of_their_own(
    window, tmp_path, dialogs
):
    """A row per step, led by the operation's title alone; every value then
    stands on its own indented line, so one step's values cannot run into
    the next step's title. Unchecking a row still drops exactly that step."""
    _open(window, tmp_path, "src", "b")
    window._apply_operation("brightness_contrast", {"brightness": 30, "contrast": 7})
    window._apply_operation("invert", {})
    window._apply_operation("brightness_contrast", {"brightness": -5, "contrast": 12})

    dialog = _dialog(window, dialogs)
    rows = _rows(dialog)

    assert len(rows) == 3
    texts = [item.text().splitlines() for item in rows]
    assert [lines[0] for lines in texts] == [
        "Brightness / Contrast",
        "Invert Colours",
        "Brightness / Contrast",
    ]
    for lines in (texts[0], texts[2]):
        assert len(lines) == 4
        assert all(line.startswith(VALUE_INDENT) and ": " in line for line in lines[1:3])
        assert lines[3] == f"{VALUE_INDENT}1 more at its default"
    assert [line.strip().split(": ")[0] for line in texts[2][1:3]] == ["Brightness", "Contrast"]
    assert texts[1] == ["Invert Colours"]

    rows[0].setCheckState(Qt.Unchecked)
    assert dialog.checked_steps() == (
        MacroStep("invert", {}),
        MacroStep(
            "brightness_contrast", {"method": "per_channel", "brightness": -5, "contrast": 12}
        ),
    )


# Control: reverted by listing every value again; this goes red.
def test_a_row_lists_only_values_off_their_defaults_and_counts_the_rest(
    window, tmp_path, dialogs
):
    """Hue / Saturation has 101 values; three changed ones are listed and the
    other 98 are one counting line. A step with every value at its default
    shows only that line, and an operation with no values only its title."""
    _open(window, tmp_path, "src", "b")
    window._apply_operation("hue_saturation", {"hue": 20, "saturation": -10, "reds_hue": 5})
    window._apply_operation("invert", {})

    hue, invert = [item.text().splitlines() for item in _rows(_dialog(window, dialogs))]

    assert hue[0] == "Hue / Saturation"
    assert [line.strip().split(": ")[0] for line in hue[1:-1]] == [
        "Hue", "Saturation", "Reds hue",
    ]
    assert hue[-1] == f"{VALUE_INDENT}98 more at their defaults"
    assert invert == ["Invert Colours"]
    # An all-default step changes nothing here, so it is never in a history.
    assert step_text(MacroStep("brightness_contrast", {})).splitlines() == [
        "Brightness / Contrast", f"{VALUE_INDENT}3 more at their defaults",
    ]
    assert step_text(MacroStep("sepia", {})).splitlines()[1:] == [
        f"{VALUE_INDENT}2 more at their defaults",
    ]


def test_a_changed_choice_reads_as_its_combo_label():
    step = MacroStep("brightness_contrast", {"method": "together"})
    assert step_text(step).splitlines() == [
        "Brightness / Contrast", f"{VALUE_INDENT}Method: Shift together",
        f"{VALUE_INDENT}2 more at their defaults",
    ]


# Control: reverted by centring the box again, or by dropping the delegate's
# editorEvent so clicks are tested against the centred box; each goes red.
def test_a_tall_rows_check_box_sits_by_its_first_line_and_toggles_there(
    window, tmp_path, dialogs, qapp
):
    from PyQt5.QtTest import QTest

    _open(window, tmp_path, "src", "b")
    values = {"hue": 20, "saturation": -10, "lightness": 4, "reds_hue": 5, "yellows_hue": 3}
    window._apply_operation("hue_saturation", values)
    dialog = _dialog(window, dialogs)
    dialog.show()
    qapp.processEvents()
    view = dialog.step_list
    item = view.item(0)
    row = view.visualItemRect(item)
    option = view.viewOptions()
    option.rect = row
    delegate = view.itemDelegate()
    delegate.initStyleOption(option, view.model().index(0, 0))
    box = delegate.check_rect(option)
    line = option.fontMetrics.lineSpacing()
    assert row.height() > 4 * line
    assert row.top() <= box.top() and box.bottom() <= row.top() + line + 2

    QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=QPoint(box.center().x(), row.center().y()))
    assert item.checkState() == Qt.Checked
    QTest.mouseClick(view.viewport(), Qt.LeftButton, pos=box.center())
    assert item.checkState() == Qt.Unchecked
    assert dialog.checked_steps() == ()


def test_a_truncated_history_says_so(window, tmp_path, dialogs):
    entries = _open(window, tmp_path, "src", "b")
    document = entries["src"].document
    document.history._max_items = 1
    window._apply_operation("invert", {})
    window._apply_operation("invert", {})
    dialog = _dialog(window, dialogs)
    assert not dialog.truncated_note.isHidden()
    assert dialog.truncated_note.text() == f"{BASE_ROW_EVICTED_TEXT}."


def test_save_undo_apply_is_not_called_truncated(window, tmp_path, dialogs):
    """Permanently dirty with every step still on the stack."""
    entries = _open(window, tmp_path, "src", "b")
    document = entries["src"].document
    window._apply_operation("invert", {})
    document.history.mark_clean()
    window.undo()
    window._apply_operation("invert", {})
    assert document.history.permanently_dirty
    dialog = _dialog(window, dialogs)
    assert dialog.truncated_note.isHidden()


def test_the_targets_are_others_groups_and_each_other_image_never_the_source(
    window, tmp_path, dialogs
):
    entries = _open(window, tmp_path, "src", "b", "c")
    window.document_groups.add("Imps", paths=[entries["src"].path, entries["b"].path])
    window._apply_operation("invert", {})
    dialog = _dialog(window, dialogs)
    combo = dialog.target_combo
    offered = [(combo.itemText(i), combo.itemData(i)) for i in range(combo.count())]
    assert offered == [
        ("Other open images", (MACRO_SCOPE_OTHERS, None)),
        ('Group "Imps"', (MACRO_SCOPE_GROUP, "Imps")),
        ("b.png", (MACRO_SCOPE_ENTRY, entries["b"].uid)),
        ("c.png", (MACRO_SCOPE_ENTRY, entries["c"].uid)),
    ]


@pytest.mark.parametrize("selected_count", [1, 2, 3, 4])
def test_the_selected_target_counts_only_targets_and_is_offered_only_for_several(
    window, tmp_path, dialogs, selected_count,
):
    """The source is selected (it is active) but never a target, so it is not
    counted, and one selected target is already its own named entry."""
    entries = _open(window, tmp_path, "src", "b", "c", "d", "outside")
    window._apply_operation("invert", {})
    selected = [entries[stem] for stem in ("src", "b", "c", "d")[:selected_count]]
    window._docset.select_range([entry.uid for entry in selected], add=False)
    dialog = _dialog(window, dialogs)
    combo = dialog.target_combo
    offered = [(combo.itemText(i), combo.itemData(i)) for i in range(combo.count())]
    expected = [
        ("Other open images", (MACRO_SCOPE_OTHERS, None)),
        ("b.png", (MACRO_SCOPE_ENTRY, entries["b"].uid)),
        ("c.png", (MACRO_SCOPE_ENTRY, entries["c"].uid)),
        ("d.png", (MACRO_SCOPE_ENTRY, entries["d"].uid)),
        ("outside.png", (MACRO_SCOPE_ENTRY, entries["outside"].uid)),
    ]
    targets = selected_count - 1
    if targets > 1:
        expected.insert(0, (f"Selected images ({targets})", (MACRO_SCOPE_SELECTED, None)))
    assert offered == expected
    assert combo.currentData() == expected[0][1]
    assert dialog.apply_button.isEnabled()


def test_selected_transfer_dispatches_scope_and_source_to_the_window_without_confirming(
    window, tmp_path, dialogs, monkeypatch,
):
    from daubed.ui import prompts

    entries = _open(window, tmp_path, "src", "b", "c", "outside")
    window._apply_operation("invert", {})
    window._docset.toggle_selected(entries["b"].uid)
    window._docset.toggle_selected(entries["c"].uid)
    dialog = _dialog(window, dialogs)
    calls = []
    results = []

    def transfer(steps, scope, target, *, source):
        calls.append((steps, scope, target, source))
        window._show_status_message("Transfer summary", 5000)
        window.last_macro_summary = ["b.png: 1 step applied"]
        return results

    def unexpected_prompt(*args):
        pytest.fail("The target combo already specifies this transfer's scope.")

    monkeypatch.setattr(window, "transfer_steps", transfer)
    monkeypatch.setattr(prompts, "ask_selection_run", unexpected_prompt)
    assert dialog.apply() is results
    assert calls == [((MacroStep("invert", {}),), MACRO_SCOPE_SELECTED, None, entries["src"])]
    assert dialog.summary.text().splitlines() == ["Transfer summary", "b.png: 1 step applied"]
    assert window._docset.selection() == [entries["src"], entries["b"], entries["c"]]


# The buttons.


def test_both_actions_grey_with_no_checked_step(window, tmp_path, dialogs):
    _open(window, tmp_path, "src", "b")
    window._apply_operation("invert", {})
    dialog = _dialog(window, dialogs)
    assert dialog.apply_button.isEnabled() and dialog.save_button.isEnabled()

    dialog.step_list.item(0).setCheckState(Qt.Unchecked)

    assert not dialog.apply_button.isEnabled() and not dialog.save_button.isEnabled()
    assert dialog.apply_button.toolTip() == NO_CHECKED_STEP
    assert dialog.save_button.statusTip() == NO_CHECKED_STEP


def test_with_nothing_transferable_both_actions_say_why(window, tmp_path, dialogs):
    entries = _open(window, tmp_path, "src", "b")
    _pencil(entries["src"].document)
    dialog = _dialog(window, dialogs)
    assert not dialog.apply_button.isEnabled() and not dialog.save_button.isEnabled()
    assert dialog.apply_button.statusTip() == NO_TRANSFERABLE_STEPS
    assert dialog.save_button.toolTip() == NO_TRANSFERABLE_STEPS


def test_with_no_other_image_only_apply_greys_with_its_own_reason(window, tmp_path, dialogs):
    _open(window, tmp_path, "src")
    window._apply_operation("invert", {})
    dialog = _dialog(window, dialogs)
    assert not dialog.apply_button.isEnabled()
    assert dialog.apply_button.toolTip() == TRANSFER_NEEDS_ANOTHER_IMAGE
    assert dialog.save_button.isEnabled()


def test_a_group_with_no_open_member_but_the_source_greys_apply(window, tmp_path, dialogs):
    entries = _open(window, tmp_path, "src", "b")
    window.document_groups.add("Imps", paths=[entries["src"].path, tmp_path / "closed.png"])
    window._apply_operation("invert", {})
    dialog = _dialog(window, dialogs)
    assert dialog.apply_button.isEnabled()

    dialog.target_combo.setCurrentIndex(dialog.target_combo.findText('Group "Imps"'))

    assert not dialog.apply_button.isEnabled()
    assert dialog.apply_button.toolTip() == GROUP_HAS_NO_TARGET
    assert dialog.save_button.isEnabled()
    dialog.target_combo.setCurrentIndex(dialog.target_combo.findText("b.png"))
    assert dialog.apply_button.isEnabled()


def test_apply_while_an_operation_runs_says_why(window, tmp_path, dialogs):
    _open(window, tmp_path, "src", "b")
    window._apply_operation("invert", {})
    dialog = _dialog(window, dialogs)
    window._operation_running = True
    try:
        assert dialog.apply() is None
    finally:
        window._operation_running = False
    assert window.status_message == TRANSFER_BUSY
    assert dialog.summary.text() == TRANSFER_BUSY


# Acting.


def test_apply_transfers_shows_the_summary_and_stays_open(window, tmp_path, dialogs):
    entries = _open(window, tmp_path, "src", "b", "c")
    window._apply_operation("invert", {})
    dialog = _dialog(window, dialogs)
    before = entries["b"].document.layers[0].pixels.copy()

    results = dialog.apply()

    assert sorted(entry.path.stem for entry, _ in results) == ["b", "c"]
    assert not np.array_equal(entries["b"].document.layers[0].pixels, before)
    assert entries["b"].document.history.undo_description == 'Transfer from "src.png"'
    assert window.status_message == 'Transfer from "src.png" ran on 2 images: 2 changed'
    assert dialog.summary.text().splitlines() == [
        window.status_message,
        *window.last_macro_summary,
    ]
    assert dialog.isVisible()
    assert window._docset.active is entries["src"]


def test_apply_runs_only_the_checked_steps_on_the_chosen_image(window, tmp_path, dialogs):
    entries = _open(window, tmp_path, "src", "b", "c")
    window._apply_operation("invert", {})
    window._apply_operation("brightness_contrast", {"brightness": 20})
    dialog = _dialog(window, dialogs)
    dialog.step_list.item(0).setCheckState(Qt.Unchecked)
    dialog.target_combo.setCurrentIndex(dialog.target_combo.findText("c.png"))
    untouched = entries["b"].document.layers[0].pixels.copy()

    [(entry, outcome)] = dialog.apply()

    assert entry is entries["c"] and outcome.applied == 1
    assert np.array_equal(entries["b"].document.layers[0].pixels, untouched)


def test_save_as_macro_writes_a_file_that_reads_back_equal(
    window, tmp_path, macro_dir, macro_title_prompt, dialogs
):
    _open(window, tmp_path, "src")
    window._apply_operation("brightness_contrast", {"brightness": 40})
    window._apply_operation("invert", {})
    dialog = _dialog(window, dialogs)
    macro_title_prompt.answer = "Picked"

    path = dialog.save_as_macro()

    [macro], failures = macro_store.load_all(macro_dir)
    assert failures == []
    assert path.stem == macro.name and macro.title == "Picked"
    assert macro.steps == dialog.checked_steps()
    assert dialog.summary.text() == 'Saved macro "Picked" (2 steps)'


def test_save_as_macro_asks_before_reusing_another_macros_title(
    window, tmp_path, macro_dir, macro_title_prompt, macro_replace_prompt, dialogs
):
    macro_store.save(Macro("picked", "Picked", (MacroStep("sepia"),)), macro_dir)
    _open(window, tmp_path, "src")
    window._apply_operation("invert", {})
    dialog = _dialog(window, dialogs)
    macro_title_prompt.answer = "picked"
    macro_replace_prompt.answer = "replace"

    path = dialog.save_as_macro()

    assert macro_replace_prompt.asked == [("Picked",)]
    [macro], _failures = macro_store.load_all(macro_dir)
    assert path.stem == macro.name == "picked" and macro.steps == dialog.checked_steps()


def test_a_cancelled_title_saves_nothing(window, tmp_path, macro_dir, dialogs):
    _open(window, tmp_path, "src")
    window._apply_operation("invert", {})
    dialog = _dialog(window, dialogs)
    assert dialog.save_as_macro() is None
    assert macro_store.load_all(macro_dir) == ([], [])
