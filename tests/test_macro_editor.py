"""Edit Macro: the draft list, what Save writes, the step dialog it opens,
and the manager's way in."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialog

from daubed import macro_store, recipe_store
from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.recolour_regions import KIND_COLOUR, KIND_WHOLE, Quick, Recipe, Region
from daubed.io import png_doc
from daubed.ops import OPERATIONS, menu_layout
from daubed.ops.base import MENU_ADJUSTMENTS, MENU_EFFECTS
from daubed.ops.macro import (
    Macro,
    MacroCommandStep,
    MacroRecipeStep,
    MacroStep,
    prepare,
    replay,
    short_description,
)
from daubed.ops.macro_commands import MACRO_COMMANDS
from daubed.ui import command_registry
from daubed.ui.dialog_help import plain_title
from daubed.ui.macro_dialog import MacroDialog
from daubed.ui.macro_editor_dialog import (
    ADDED_WITHOUT_DIALOG,
    COMMAND_HAS_NO_VALUES,
    DIFFERS,
    EMPTY,
    MATCHES_SAVED,
    MISSING,
    NEVER_SAVED,
    NO_IMAGE,
    NO_RECIPES,
    NOT_A_RECIPE,
    PREVIEW_ALONE,
    RECIPE_EDIT_IN_WIZARD,
    TITLE,
    MacroEditorDialog,
)
from daubed.ui.operation_dialog import OperationDialog
from tests.ops_fixtures import indexed_doc

STEPS = (
    MacroStep("brightness_contrast", {"brightness": 20}),
    MacroStep("invert", {}),
    MacroCommandStep("edit-select-all"),
)


def _rgba(seed: int = 0) -> Document:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=(6, 8, 4), dtype=np.uint8)
    pixels[:, :, 3] = 255
    return Document(size=Size(8, 6), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


def _open(window, tmp_path, document, stem="a"):
    path = tmp_path / f"{stem}.png"
    png_doc.save(document, path)
    assert window.load_path(path)
    return window._docset.active


def _file(macro_dir, name="m"):
    return (macro_dir / f"{name}.json").read_bytes()


@pytest.fixture
def saved(window, macro_dir):
    macro_store.save(Macro("m", "My Macro", STEPS), macro_dir)
    window.reload_macros()
    return window._macro("m")


@pytest.fixture
def editors(window, qapp):
    built = []

    def build(macro):
        editor = MacroEditorDialog(window, macro)
        built.append(editor)
        return editor

    yield build
    for editor in built:
        editor.close()
        editor.deleteLater()
    qapp.processEvents()


class _Accepting:
    """What `accept_step` hands a test: the values every step dialog accepts,
    and each operation a dialog was opened over."""

    def __init__(self):
        self.values: dict = {}
        self.handed: list = []


@pytest.fixture
def accept_step(monkeypatch):
    accepting = _Accepting()
    original_init = OperationDialog.__init__

    def init(self, operation, *args, **kwargs):
        accepting.handed.append(operation)
        original_init(self, operation, *args, **kwargs)

    monkeypatch.setattr(OperationDialog, "__init__", init)
    monkeypatch.setattr(OperationDialog, "exec_", lambda self: QDialog.Accepted)
    monkeypatch.setattr(OperationDialog, "values", lambda self: dict(accepting.values))
    return accepting


def test_reorder_remove_and_duplicate_save_untouched_steps_byte_for_byte(
    window, saved, editors, macro_dir
):
    # A file that omits a key: brightness_contrast's contrast is not written.
    raw_before = json.loads(_file(macro_dir))["steps"]
    assert raw_before[0]["values"] == {"brightness": 20}
    editor = editors(saved)
    editor.step_list.setCurrentRow(0)
    editor.move_selected(1)
    editor.step_list.setCurrentRow(0)
    editor.duplicate_selected()
    editor.step_list.setCurrentRow(3)
    editor.remove_selected()
    assert editor.save()
    raw_after = json.loads(_file(macro_dir))["steps"]
    assert raw_after == [raw_before[1], raw_before[1], raw_before[0]]
    assert window._macro("m").steps == (STEPS[1], STEPS[1], STEPS[0])
    assert window.status_message == 'Saved macro "My Macro"'


def test_edit_values_stores_full_options_and_leaves_the_menu_rows_values(
    window, tmp_path, saved, editors, accept_step, macro_dir
):
    _open(window, tmp_path, _rgba())
    remembered = window._operation("brightness_contrast").options
    accept_step.values.update(contrast=-15)
    handed = accept_step.handed
    editor = editors(saved)
    editor.step_list.setCurrentRow(0)
    assert editor.edit_selected()
    assert handed[-1].options["brightness"] == 20
    edited = {"method": "per_channel", "brightness": 20, "contrast": -15}
    assert editor.steps()[0] == MacroStep("brightness_contrast", edited)
    assert window._operation("brightness_contrast").options == remembered
    assert editor.save()
    assert json.loads(_file(macro_dir))["steps"][0]["values"] == edited


def test_the_step_dialog_starts_from_the_steps_values_not_the_remembered_ones(
    window, tmp_path, saved, editors, accept_step
):
    _open(window, tmp_path, _rgba())
    window._operation("brightness_contrast").set_option("brightness", -50)
    handed = accept_step.handed
    editor = editors(saved)
    editor.step_list.setCurrentRow(0)
    editor.edit_selected()
    assert handed[-1].options["brightness"] == 20
    assert handed[-1] is not window._operation("brightness_contrast")


def test_editing_a_legacy_skew_on_indexed_keeps_its_smooth_request(
    window, tmp_path, editors, macro_dir, monkeypatch
):
    _open(window, tmp_path, indexed_doc())
    macro_store.save(Macro("m", "Skew", (MacroStep("skew", {"supersample": True}),)), macro_dir)
    window.reload_macros()

    def accept(dialog):
        sampling = dialog._resettable["sampling"][1]
        assert not sampling.isEnabled() and sampling.currentData() == "nearest"
        dialog._resettable["angle_x"][1].spin.setValue(25)
        return QDialog.Accepted

    monkeypatch.setattr(OperationDialog, "exec_", accept)
    editor = editors(window._macro("m"))
    assert editor.edit_row(0)
    assert editor.save()
    values = json.loads(_file(macro_dir))["steps"][0]["values"]
    assert values["sampling"] == "supersample" and values["angle_x"] == 25
    assert "supersample" not in values


# Control: reverted by dropping the `finally` around the dialog in
# `edit_row`; the raising case goes red.
@pytest.mark.parametrize("outcome", ["accept", "reject", "raise"])
def test_the_canvas_preview_is_cleared_however_the_step_dialog_ends(
    window, tmp_path, saved, editors, monkeypatch, outcome
):
    _open(window, tmp_path, _rgba())
    shown = []
    monkeypatch.setattr(window, "_set_operation_preview", lambda spec: shown.append(spec))

    def exec_(self):
        window._set_operation_preview("live")
        if outcome == "raise":
            raise RuntimeError("boom")
        return QDialog.Accepted if outcome == "accept" else QDialog.Rejected

    monkeypatch.setattr(OperationDialog, "exec_", exec_)
    monkeypatch.setattr(OperationDialog, "values", lambda self: {})
    editor = editors(saved)
    editor.step_list.setCurrentRow(0)
    if outcome == "raise":
        with pytest.raises(RuntimeError):
            editor.edit_selected()
    else:
        editor.edit_selected()
    assert shown and shown[-1] is None


def test_edit_values_is_greyed_with_its_reason(window, tmp_path, editors, macro_dir, monkeypatch):
    steps = (
        MacroStep("brightness_contrast", {}),
        MacroStep("invert", {}),
        MacroCommandStep("edit-deselect"),
        MacroStep("from_an_addon", {"x": 1}),
        MacroStep("posterize", {"mode": "no-such-mode"}),
        MacroStep("blur", {}),
    )
    macro_store.save(Macro("g", "Greys", steps), macro_dir)
    window.reload_macros()
    editor = editors(window._macro("g"))

    def reason(row):
        editor.step_list.setCurrentRow(row)
        assert not editor.edit_button.isEnabled()
        assert editor.status.text() == editor.edit_button.toolTip()
        return editor.edit_button.toolTip()

    assert reason(0) == NO_IMAGE
    invert = plain_title(OPERATIONS["invert"].title, "invert")
    assert reason(1) == f"{invert} has no values to set."
    assert reason(2) == COMMAND_HAS_NO_VALUES
    assert reason(3) == "from_an_addon is not an operation this program has."
    posterize = plain_title(OPERATIONS["posterize"].title, "posterize")
    assert reason(4).startswith(f"Step 5 ({posterize}): ")
    assert "'no-such-mode'" in reason(4)
    _open(window, tmp_path, indexed_doc())
    editor._fill_list(select=5)
    blur_reason = OPERATIONS["blur"]().can_open(window.document).reason
    assert blur_reason
    assert reason(5) == blur_reason
    editor.step_list.setCurrentRow(0)
    assert editor.edit_button.isEnabled()


def test_an_unknown_operation_step_survives_a_move_and_a_save(window, editors, macro_dir):
    raw = {"format": "daubED macro", "version": 1, "title": "Addon",
           "steps": [{"operation": "invert", "values": {}},
                     {"operation": "from_an_addon", "values": {"odd": [1, 2]}}]}
    macro_dir.mkdir(parents=True, exist_ok=True)
    (macro_dir / "a.json").write_text(json.dumps(raw))
    window.reload_macros()
    editor = editors(window._macro("a"))
    editor.step_list.setCurrentRow(1)
    editor.move_selected(-1)
    assert editor.step_list.item(0).text().startswith("1. from_an_addon: not an operation")
    assert editor.save()
    steps = json.loads(_file(macro_dir, "a"))["steps"]
    assert steps == [raw["steps"][1], raw["steps"][0]]


def test_add_opens_an_operations_dialog_and_a_cancel_drops_the_row(
    window, tmp_path, saved, editors, monkeypatch
):
    _open(window, tmp_path, _rgba())
    answers = [QDialog.Rejected, QDialog.Accepted]
    monkeypatch.setattr(OperationDialog, "exec_", lambda self: answers.pop(0))
    monkeypatch.setattr(OperationDialog, "values", lambda self: {"radius": 2})
    editor = editors(saved)
    assert not editor.add_operation("blur")
    assert editor.steps() == STEPS
    assert editor.add_operation("blur")
    assert editor.steps()[-1].operation == "blur"
    assert editor.steps()[-1].values["radius"] == 2
    assert editor.step_list.currentRow() == len(STEPS)


def test_add_without_an_image_keeps_the_last_used_values_and_says_so(window, saved, editors):
    editor = editors(saved)
    assert editor.add_operation("blur")
    assert editor.steps()[-1] == MacroStep("blur", window._operation("blur").options)
    assert NO_IMAGE in editor.status.text()


def test_add_a_command_and_an_option_less_operation_need_no_dialog(
    window, tmp_path, saved, editors, monkeypatch
):
    _open(window, tmp_path, _rgba())

    def refuse(self):
        raise AssertionError("no dialog expected")

    monkeypatch.setattr(OperationDialog, "exec_", refuse)
    editor = editors(saved)
    editor.add_command("layer-select-top")
    assert editor.add_operation("invert")
    assert editor.steps()[-2:] == (MacroCommandStep("layer-select-top"), MacroStep("invert", {}))


def test_the_add_menu_lists_exactly_what_record_macro_can_record(saved, editors, recipe_dir):
    recipe_store.save(Recipe("flip", "Flip", (Region(KIND_WHOLE),)), recipe_dir)
    editor = editors(saved)

    def leaves(menu):
        found = []
        for action in menu.actions():
            if action.menu() is not None:
                found += leaves(action.menu())
            elif action.data() is not None:
                found.append(action.data())
        return found

    expected = []
    for key in (MENU_ADJUSTMENTS, MENU_EFFECTS):
        groups, top = menu_layout(key)
        expected += [name for _label, names in groups for name in names] + list(top)
    assert leaves(editor.add_menu) == expected + list(MACRO_COMMANDS) + ["flip"]


def test_cancel_leaves_the_file_unchanged(saved, editors, macro_dir):
    before = _file(macro_dir)
    editor = editors(saved)
    editor.step_list.setCurrentRow(0)
    editor.remove_selected()
    editor.reject()
    assert _file(macro_dir) == before


# Control: reverted by dropping the unchanged comparison from
# `save_refusal`; the unchanged case goes red.
def test_save_is_greyed_when_empty_or_unchanged_and_live_after_an_edit(saved, editors, macro_dir):
    before = _file(macro_dir)
    editor = editors(saved)
    assert not editor.save_button.isEnabled()
    assert not editor.save()
    editor.step_list.setCurrentRow(0)
    editor.duplicate_selected()
    assert editor.save_button.isEnabled()
    editor.remove_selected()
    assert not editor.save_button.isEnabled()
    for _ in STEPS:
        editor.step_list.setCurrentRow(0)
        editor.remove_selected()
    assert not editor.save_button.isEnabled()
    assert editor.status.text() == EMPTY
    assert _file(macro_dir) == before


def test_save_keeps_the_macros_keybind(window, saved, editors):
    command = command_registry.macro_command_id("m")
    window.set_keybind(command, 0, "F9")
    editor = editors(saved)
    editor.step_list.setCurrentRow(0)
    editor.remove_selected()
    assert editor.save()
    window.reload_macros()
    from PyQt5.QtGui import QKeySequence

    assert window._macro_row_actions["m"].shortcut() == QKeySequence("F9")


def test_a_failed_write_keeps_the_editor_open_with_the_draft(
    window, saved, editors, macro_dir, monkeypatch
):
    before = _file(macro_dir)

    def fail(macro, root):
        raise OSError("disk full")

    monkeypatch.setattr(macro_store, "save", fail)
    editor = editors(saved)
    editor.step_list.setCurrentRow(0)
    editor.remove_selected()
    draft = editor.steps()
    assert not editor.save()
    assert editor.result() != QDialog.Accepted
    assert editor.steps() == draft
    assert "disk full" in editor.status.text()
    assert _file(macro_dir) == before


def test_the_manager_opens_the_editor_and_relists_after_a_save(window, saved, monkeypatch, qapp):
    manager = MacroDialog(window)
    try:
        assert manager.edit_button.isEnabled()

        def exec_(editor):
            editor.step_list.setCurrentRow(0)
            editor.move_selected(1)
            return QDialog.Accepted if editor.save() else QDialog.Rejected

        monkeypatch.setattr(MacroEditorDialog, "exec_", exec_)
        assert manager.edit_selected()
        assert manager.selected_name() == "m"
        texts = [manager.step_list.item(i).text() for i in range(manager.step_list.count())]
        first = plain_title(OPERATIONS["invert"].title, "invert")
        second = plain_title(OPERATIONS["brightness_contrast"].title, "brightness_contrast")
        assert texts[0].startswith(f"Step 1 ({first})")
        assert texts[1].startswith(f"Step 2 ({second})")
    finally:
        manager.close()
        qapp.processEvents()


def test_the_manager_greys_edit_steps_with_no_macro(window, macro_dir, qapp):
    window.reload_macros()
    manager = MacroDialog(window)
    try:
        assert not manager.edit_button.isEnabled()
    finally:
        manager.close()
        qapp.processEvents()


def test_the_editors_book_link_lands_on_its_bold_introduction(qapp):
    from PyQt5.QtGui import QFont

    from daubed.ui.help_browser import HelpBrowserDialog

    book = HelpBrowserDialog(None)
    try:
        assert book.select_slug("08-macros", find=TITLE)
        cursor = book._browser.textCursor()
        block = cursor.block()
        assert cursor.selectedText() == TITLE
        assert cursor.charFormat().fontWeight() >= QFont.Bold
        assert cursor.selectionStart() == block.position()
        assert block.blockFormat().headingLevel() == 0
    finally:
        book.deleteLater()


def test_an_edited_order_runs_like_a_macro_saved_in_that_order(window, saved, editors):
    editor = editors(saved)
    editor.step_list.setCurrentRow(1)
    editor.move_selected(-1)
    assert editor.save()
    direct = Macro("d", "Direct", (STEPS[1], STEPS[0], STEPS[2]))
    one, two = _rgba(3), _rgba(3)
    assert replay(window._macro("m"), one).completed
    assert replay(direct, two).completed
    np.testing.assert_array_equal(one.active_layer.pixels, two.active_layer.pixels)
    assert one.selection == two.selection


def test_the_step_dialog_gets_resolved_values_where_an_omitted_key_follows_a_given_one(
    window, tmp_path, editors, macro_dir, accept_step
):
    """A Metallize step naming only its Material runs that material's
    gradient, not the default one; the dialog must open on the same."""
    step = MacroStep("metallize", {"material": "gold"})
    macro_store.save(Macro("g", "Gold", (step,)), macro_dir)
    window.reload_macros()
    _open(window, tmp_path, _rgba())
    editor = editors(window._macro("g"))
    editor.step_list.setCurrentRow(0)
    assert editor.edit_selected()
    resolved = prepare(Macro("x", "x", (step,)), OPERATIONS)[0][0][1]["gradient"]
    assert resolved != OPERATIONS["metallize"]().options["gradient"]
    assert accept_step.handed[-1].options["gradient"] == resolved


def test_add_on_an_image_the_operation_refuses_keeps_the_row_without_a_dialog(
    window, tmp_path, saved, editors, monkeypatch
):
    _open(window, tmp_path, indexed_doc())

    def refuse(self):
        raise AssertionError("no dialog expected")

    monkeypatch.setattr(OperationDialog, "exec_", refuse)
    editor = editors(saved)
    assert editor.add_operation("blur")
    assert editor.steps()[-1].operation == "blur"
    reason = OPERATIONS["blur"]().can_open(window.document).reason
    assert editor.status.text() == f"{ADDED_WITHOUT_DIALOG} {reason}"


def test_editing_while_recording_records_nothing(window, tmp_path, saved, editors, accept_step):
    _open(window, tmp_path, _rgba())
    window._macro_recorder.start()
    editor = editors(saved)
    editor.step_list.setCurrentRow(0)
    assert editor.edit_selected()
    assert window._macro_recorder.steps == ()


def test_the_status_line_says_the_preview_is_this_step_alone_while_its_dialog_is_open(
    window, tmp_path, saved, editors, monkeypatch
):
    _open(window, tmp_path, _rgba())
    seen = []
    editor = editors(saved)
    monkeypatch.setattr(
        OperationDialog, "exec_", lambda self: seen.append(editor.status.text()) or QDialog.Rejected
    )
    editor.step_list.setCurrentRow(0)
    editor.edit_selected()
    assert seen == [PREVIEW_ALONE]
    assert editor.status.text() != PREVIEW_ALONE


def test_double_clicking_a_macro_row_opens_the_editor(window, saved, monkeypatch, qapp):
    opened = []
    monkeypatch.setattr(
        MacroEditorDialog, "exec_", lambda editor: opened.append(editor) or QDialog.Rejected
    )
    manager = MacroDialog(window)
    try:
        manager.macro_list.itemDoubleClicked.emit(manager.macro_list.item(0))
        assert len(opened) == 1
    finally:
        manager.close()
        qapp.processEvents()


def test_double_clicking_a_step_opens_its_dialog(window, tmp_path, saved, editors, accept_step):
    _open(window, tmp_path, _rgba())
    editor = editors(saved)
    editor.step_list.itemDoubleClicked.emit(editor.step_list.item(0))
    assert len(accept_step.handed) == 1


def test_short_description_of_commands_and_of_a_refusing_value():
    assert (
        short_description(MacroCommandStep("edit-select-all"))
        == MACRO_COMMANDS["edit-select-all"].title
    )
    assert short_description(MacroCommandStep("nope")) == "nope: not a command this program has"
    bad = MacroStep("posterize", {"mode": "no-such-mode"})
    title = plain_title(OPERATIONS["posterize"].title, "posterize")
    assert "'no-such-mode'" in short_description(bad)
    # The wizard shows the reason beside the row, so its text keeps the values.
    assert short_description(bad, refusal=False) == f"{title}: Mode no-such-mode"
    non_string = MacroStep("posterize", {"mode": True})
    assert short_description(non_string, refusal=False) == f"{title}: Mode on"


def test_a_region_command_opens_its_dialog_on_add_and_on_edit(
    window, tmp_path, saved, editors, monkeypatch
):
    from daubed.ui.selection_command_dialog import SelectionCommandDialog

    _open(window, tmp_path, _rgba())
    answers = iter([("tolerance", 40), None, ("tolerance", 7)])

    def answer(dialog):
        edit = next(answers)
        if edit is None:
            dialog.done(QDialog.Rejected)
            return QDialog.Rejected
        dialog._edited(*edit)
        dialog.done(QDialog.Accepted)
        return QDialog.Accepted

    monkeypatch.setattr(SelectionCommandDialog, "exec_", answer)
    editor = editors(saved)
    count = len(editor.steps())
    editor.add_command("edit-select-colour")
    added = editor.steps()[-1]
    assert added.command == "edit-select-colour" and added.values["tolerance"] == 40
    # A cancelled add drops the row.
    editor.add_command("edit-select-colour")
    assert len(editor.steps()) == count + 1
    assert editor.edit_row(count)
    assert editor.steps()[count].values["tolerance"] == 7


def test_a_command_without_values_still_has_none_to_edit(saved, editors):
    editor = editors(saved)
    editor.add_command("edit-invert-selection")
    assert editor.edit_refusal(len(editor.steps()) - 1) == COMMAND_HAS_NO_VALUES


def test_adding_a_region_command_opens_with_the_menu_s_values(
    window, tmp_path, saved, editors, monkeypatch
):
    from daubed.ui.selection_command_dialog import SelectionCommandDialog

    _open(window, tmp_path, _rgba())
    window.colours_panel.set_primary((200, 10, 10, 255))
    opened = []

    def answer(dialog):
        opened.append(dialog.values())
        dialog.done(QDialog.Rejected)
        return QDialog.Rejected

    monkeypatch.setattr(SelectionCommandDialog, "exec_", answer)
    editors(saved).add_command("edit-select-colour")
    assert tuple(opened[0]["colour"]) == (200, 10, 10, 255)


def test_feather_selection_can_be_added_with_everything_selected(
    window, tmp_path, saved, editors, monkeypatch
):
    """A radius is for other images too, so the open image having no edge
    to soften says so but does not grey OK."""
    from daubed.ops.macro_commands import FEATHER_SELECTION_NO_EDGE
    from daubed.ui.selection_command_dialog import SelectionCommandDialog

    _open(window, tmp_path, _rgba())
    window.select_all()
    seen = []

    def answer(dialog):
        dialog.fields["radius"].setValue(9)
        dialog.recompute()
        seen.append((dialog.readout.text(), dialog.ok_button.isEnabled()))
        dialog.done(QDialog.Accepted)
        return QDialog.Accepted

    monkeypatch.setattr(SelectionCommandDialog, "exec_", answer)
    editor = editors(saved)
    editor.add_command("edit-feather-selection")
    assert seen == [(FEATHER_SELECTION_NO_EDGE, True)]
    assert editor.steps()[-1].values == {"radius": 9}


def test_a_region_command_added_with_no_dialog_keeps_the_menu_s_values_and_says_so(
    window, tmp_path, saved, editors
):
    _open(window, tmp_path, _rgba())
    window._region_values["edit-select-palette-range"] = {
        "first": 112, "last": 127, "combine": "replace"
    }
    editor = editors(saved)
    editor.add_command("edit-select-palette-range")
    added = editor.steps()[-1]
    assert added.values == {"first": 112, "last": 127, "combine": "replace"}
    assert editor.status.text().startswith(ADDED_WITHOUT_DIALOG)


# Recolour recipe steps.


def _warm(hue: int = 30) -> Recipe:
    return Recipe(
        "warm",
        "Warm",
        (
            Region(KIND_COLOUR, name="Reds", quick=Quick(hue=hue)),
            Region(KIND_WHOLE, steps=(MacroStep("invert"),)),
        ),
    )


def _with_recipe(window, macro_dir, *recipe_steps):
    macro_store.save(Macro("r", "Recipes", (MacroStep("invert"), *recipe_steps)), macro_dir)
    window.reload_macros()
    return window._macro("r")


def _row_text(editor, row):
    return editor.step_list.item(row).text()


def test_a_recipe_row_opens_with_edit_values_greyed_and_its_reason(
    window, macro_dir, editors, tmp_path
):
    _open(window, tmp_path, _rgba())
    editor = editors(_with_recipe(window, macro_dir, MacroRecipeStep(_warm())))
    editor.step_list.setCurrentRow(1)
    assert not editor.edit_button.isEnabled()
    assert editor.edit_button.toolTip() == RECIPE_EDIT_IN_WIZARD
    assert not editor.edit_selected()
    assert _row_text(editor, 1) == '2. Recolour Recipe "Warm": 2 regions'


def test_add_recolour_recipe_adds_a_copy_naming_its_source(
    window, macro_dir, recipe_dir, editors, saved
):
    editor = editors(saved)
    empty = editor.recipe_menu.actions()
    assert [(a.text(), a.isEnabled()) for a in empty] == [(NO_RECIPES, False)]
    recipe_store.save(_warm(), recipe_dir)
    editor = editors(saved)
    action, = editor.recipe_menu.actions()
    assert action.text() == "Warm"
    action.trigger()
    assert editor.steps()[-1] == MacroRecipeStep(_warm(), "warm")
    assert editor.save()
    assert json.loads(_file(macro_dir))["version"] == 4


def test_update_from_saved_recipe_greys_until_the_copy_differs(
    window, macro_dir, recipe_dir, editors
):
    recipe_store.save(_warm(), recipe_dir)
    gone = replace(_warm(), name="gone", title="Gone")
    macro = _with_recipe(
        window, macro_dir,
        MacroRecipeStep(_warm(), "warm"),
        MacroRecipeStep(_warm()),
        MacroRecipeStep(gone, "gone"),
    )
    recipe_store.save(_warm(hue=45), recipe_dir)
    editor = editors(macro)
    reasons = {}
    for row in range(4):
        editor.step_list.setCurrentRow(row)
        reasons[row] = (editor.update_button.isEnabled(), editor.update_button.toolTip())
    assert reasons[0] == (False, NOT_A_RECIPE)
    assert reasons[1][0] is True
    assert reasons[2] == (False, NEVER_SAVED)
    assert reasons[3][0] is False and "gone" in reasons[3][1]
    assert _row_text(editor, 1).endswith(DIFFERS)
    assert _row_text(editor, 2) == '3. Recolour Recipe "Warm": 2 regions'
    assert _row_text(editor, 3).endswith(MISSING)
    editor.step_list.setCurrentRow(1)
    assert editor.update_selected()
    assert editor.steps()[1] == MacroRecipeStep(_warm(hue=45), "warm")
    assert not _row_text(editor, 1).endswith(DIFFERS)
    assert (editor.update_button.isEnabled(), editor.update_button.toolTip()) == (
        False, MATCHES_SAVED
    )


def test_the_saved_recipes_are_read_on_open_add_and_update_only(
    window, macro_dir, recipe_dir, editors, monkeypatch
):
    recipe_store.save(_warm(), recipe_dir)
    macro = _with_recipe(window, macro_dir, MacroRecipeStep(_warm(hue=10), "warm"))
    calls = []
    real = recipe_store.load_all
    monkeypatch.setattr(recipe_store, "load_all", lambda root: calls.append(root) or real(root))
    editor = editors(macro)
    assert len(calls) == 1
    for row in (0, 1, 0, 1):
        editor.step_list.setCurrentRow(row)
    editor.duplicate_selected()
    assert len(calls) == 1
    editor.recipe_menu.actions()[0].trigger()
    assert len(calls) == 2
    editor.step_list.setCurrentRow(1)
    assert editor.update_selected()
    assert len(calls) == 3
