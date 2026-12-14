"""Recolour recipes through the window: saved actions, strip targets and editor state."""

from dataclasses import replace

import numpy as np
import pytest
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QDialog, QInputDialog

from daubed import macro_store, recipe_store
from daubed.core.recolour_regions import KIND_COLOUR, KIND_INDICES, KIND_WHOLE, Recipe, Region
from daubed.ops.macro import Macro, MacroRecipeStep, MacroStep, replay
from daubed.ops.recolour_chain import TITLE
from daubed.ui import command_registry
from daubed.ui.recolour_wizard_dialog import RecolourWizardDialog
from tests.test_macro_keybinds import ini, open_window  # noqa: F401 (fixtures)
from tests.test_strip_selection import _activate, _open, _pixels, _select


def _recipe(kind=KIND_COLOUR):
    return Recipe("flip", "Salt & pepper", (Region(kind, steps=(MacroStep("invert", {}),)),))


def _accept(monkeypatch, recipe):
    def edit(dialog):
        dialog.load_recipe(recipe)
        return QDialog.Accepted

    monkeypatch.setattr(RecolourWizardDialog, "exec_", edit)


def test_apply_rows_follow_files_and_keep_their_key_in_open_preferences(window, recipe_dir):
    menu = window._recipes_menu
    empty, = menu.actions()
    assert (empty.text(), empty.isEnabled(), empty.statusTip()) == (
        "No recipes saved", False, "Save a recipe in the Recolour Wizard first."
    )
    window.show_preferences()
    editor = window._settings_dialog
    cid = "recipe-run-flip"
    recipe = _recipe()
    recipe_store.save(recipe, recipe_dir)
    menu.aboutToShow.emit()
    action, = menu.actions()
    assert window._actions[cid] is action and action.text() == "Salt && pepper"
    assert not action.isEnabled()
    assert action.statusTip() == "Open an image to apply a recolour recipe."
    assert command_registry.section_of(cid) == "Adjustments"
    assert command_registry.by_id()[cid].default == ""
    assert editor._keybind_labels[cid].text() == recipe.title
    editor._keybind_edits[cid][0].setKeySequence(QKeySequence("F9"))
    recipe_store.save(replace(recipe, title="Renamed"), recipe_dir)
    window.reload_recipes()
    assert menu.actions() == [action] and action.shortcut() == QKeySequence("F9")
    assert action.text() == editor._keybind_labels[cid].text() == "Renamed"
    recipe_store.delete(recipe.name, recipe_dir)
    window.reload_recipes()
    assert cid not in command_registry.by_id() and cid not in window._actions
    assert cid not in editor._keybind_edits and cid not in window._keybinds


def test_stored_recipe_key_works_before_opening_menu_and_is_forgotten_on_delete(
    open_window, tmp_path, recipe_dir, monkeypatch  # noqa: F811 (fixture imported above)
):
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    recipe = _recipe()
    recipe_store.save(recipe, recipe_dir)
    cid = "recipe-run-flip"
    first, settings = open_window()
    first.set_keybind(cid, 1, "F9")
    settings.flush()
    second, stored = open_window()
    a, = _open(second, tmp_path, "a").values()
    second.show()
    QApplication.setActiveWindow(second)
    QTest.qWaitForWindowExposed(second)
    second.canvas.setFocus()
    QTest.keyClick(second.canvas, Qt.Key_F9)
    assert a.document.history.undo_description == "Recolour Wizard"
    second.undo()
    from PyQt5.QtWidgets import QMessageBox

    dialog = RecolourWizardDialog(second, a.document, recipe)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)
    dialog.recipe_row.delete_action.trigger()
    dialog.reject()
    assert cid not in stored.secondary_keybinds
    recipe_store.save(recipe, recipe_dir)
    second.reload_recipes()
    assert not second._actions[cid].shortcuts()


def test_invalid_file_has_a_reason_and_no_command(window, recipe_dir):
    recipe_dir.mkdir()
    (recipe_dir / "bad.json").write_text("{}")
    window.reload_recipes()
    row, = window._recipes_menu.actions()
    assert row.text() == "bad.json (not loaded)" and not row.isEnabled()
    assert "format" in row.statusTip() and "recipe-run-bad" not in command_registry.by_id()


def test_unreadable_recipe_folder_at_startup_and_menu_open(
    open_window, recipe_dir, monkeypatch  # noqa: F811 (fixture imported above)
):
    from pathlib import Path

    recipe_store.save(_recipe(), recipe_dir)
    iterdir = Path.iterdir
    denied = True

    def list_folder(path):
        if denied and path == recipe_dir:
            raise PermissionError("permission denied for recipe listing")
        return iterdir(path)

    monkeypatch.setattr(Path, "iterdir", list_folder)
    window, _ = open_window()
    menu = window._recipes_menu

    def assert_unreadable():
        row, = menu.actions()
        assert not row.isEnabled() and row.text() == "Cannot read recipes folder"
        assert "permission denied for recipe listing" in row.statusTip()
        assert "recipe-run-flip" not in command_registry.by_id()

    assert_unreadable()
    denied = False
    menu.aboutToShow.emit()
    assert menu.actions() == [window._actions["recipe-run-flip"]]
    denied = True
    menu.aboutToShow.emit()
    assert_unreadable()


@pytest.mark.parametrize("change", ["deleted", "invalid", "replaced"])
def test_recipe_shortcut_refuses_a_stale_file(window, recipe_dir, tmp_path, change):
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    target, = _open(window, tmp_path, "a").values()
    recipe = _recipe()
    path = recipe_store.save(recipe, recipe_dir)
    window.reload_recipes()
    cid = "recipe-run-flip"
    action = window._actions[cid]
    window.set_keybind(cid, 0, "F9")
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus()
    if change == "deleted":
        path.unlink()
    elif change == "invalid":
        path.write_text("{}")
    else:
        # Same stem and title, different runnable steps.
        region = replace(recipe.regions[0], steps=(MacroStep("black_and_white", {}),))
        recipe_store.save(replace(recipe, regions=(region,)), recipe_dir)
    before = _pixels(target)
    QTest.keyClick(window.canvas, Qt.Key_F9)
    assert _pixels(target) == before and not target.document.history.undo_items()
    assert "flip.json" in window.status_message
    if change == "replaced":
        assert "changed" in window.status_message
        assert window._actions[cid] is action
        QTest.keyClick(window.canvas, Qt.Key_F9)
        assert target.document.history.undo_description == "Recolour Wizard"
    else:
        assert cid not in window._actions and cid not in command_registry.by_id()


def test_recipe_replaced_during_target_question_is_not_applied(
    window, recipe_dir, tmp_path, monkeypatch
):
    a, b = _open(window, tmp_path, "a", "b").values()
    _select(window, a, b)
    recipe = _recipe()
    recipe_store.save(recipe, recipe_dir)
    window.reload_recipes()

    def replace_before_answer(*_args):
        recipe_store.save(replace(recipe, title="Replacement"), recipe_dir)
        return "all"

    monkeypatch.setattr(window, "_ask_selection_run", replace_before_answer)
    window._actions["recipe-run-flip"].trigger()
    assert not a.document.history.undo_items() and not b.document.history.undo_items()
    assert "changed" in window.status_message


@pytest.mark.parametrize("source", ["wizard", "saved"])
def test_each_selected_image_gets_its_own_reversible_result(
    window, tmp_path, recipe_dir, selection_run_prompt, monkeypatch, source
):
    entries = _open(window, tmp_path, "a", "b", "outside")
    a, b, outside = entries.values()
    _select(window, a, b)
    selection_run_prompt.answer = "all"
    before = {e.uid: e.document.active_layer.pixels.copy() for e in entries.values()}
    recipe = _recipe()
    if source == "wizard":
        _accept(monkeypatch, recipe)
        assert window.open_recolour_wizard()
    else:
        recipe_store.save(recipe, recipe_dir)
        window.reload_recipes()
        action = window._actions["recipe-run-flip"]
        assert action.statusTip() == "Apply this recolour recipe to the 2 selected images."
        action.trigger()
    title = "Recolour Wizard" if source == "wizard" else recipe.title
    assert selection_run_prompt.asked == [(title, 2)]
    assert window._docset.active is a and window._docset.selection() == [a, b]
    assert not outside.document.history.undo_items()
    assert _pixels(outside) == before[outside.uid].tobytes()
    for entry in (a, b):
        _activate(window, entry)
        assert [i.description for i in entry.document.history.undo_items()] == ["Recolour Wizard"]
        np.testing.assert_array_equal(
            entry.document.active_layer.pixels[..., :3], 255 - before[entry.uid][..., :3]
        )
        window.undo()
        assert _pixels(entry) == before[entry.uid].tobytes()


def test_palette_indices_refusal_names_the_target_without_rolling_back_the_other(
    window, tmp_path, recipe_dir, selection_run_prompt
):
    targets = _open(window, tmp_path, "indexed", "rgba", indexed=("indexed",))
    indexed, rgba = targets.values()
    _select(window, rgba, indexed)
    selection_run_prompt.answer = "all"
    recipe_store.save(_recipe(KIND_INDICES), recipe_dir)
    window.reload_recipes()
    before = _pixels(rgba)
    window._actions["recipe-run-flip"].trigger()
    assert window.status_message.endswith("1 changed, 1 refused")
    assert any(
        line.startswith("rgba.png:") and "Palette indices regions need an indexed image" in line
        for line in window.last_macro_summary
    )
    assert indexed.document.history.undo_description == "Recolour Wizard"
    assert not rgba.document.history.undo_items() and _pixels(rgba) == before


@pytest.mark.parametrize("answer", [None, "one"])
def test_saved_recipe_honours_cancel_and_active_only(
    window, tmp_path, recipe_dir, selection_run_prompt, answer
):
    a, b = _open(window, tmp_path, "a", "b").values()
    _select(window, a, b)
    selection_run_prompt.answer = answer
    recipe_store.save(_recipe(), recipe_dir)
    window.reload_recipes()
    window._actions["recipe-run-flip"].trigger()
    assert bool(a.document.history.undo_items()) == (answer == "one")
    assert not b.document.history.undo_items()
    assert window._docset.selection() == ([a] if answer == "one" else [a, b])


@pytest.mark.parametrize("kind", [KIND_WHOLE, KIND_COLOUR])
def test_a_saved_recipe_row_records_one_recipe_step_that_replays_as_the_row(
    window, tmp_path, recipe_dir, kind
):
    a, b = _open(window, tmp_path, "a", "b").values()
    recipe_store.save(_recipe(kind), recipe_dir)
    window.reload_recipes()
    row = window._actions["recipe-run-flip"]
    _activate(window, a)
    window.start_macro_recording()
    assert row.isEnabled()
    before = _pixels(a)
    assert window._run_recipe_row("flip")
    assert _pixels(a) != before
    steps = window.macro_recorder.stop()
    assert steps == (MacroRecipeStep(_recipe(kind), "flip"),)
    saved = macro_store.save(Macro("m", "M", steps), tmp_path / "macros")
    macro, = macro_store.load_all(saved.parent)[0]
    original = _pixels(b)
    assert replay(macro, b.document).completed
    replayed = _pixels(b)
    b.document.history.undo(b.document)
    assert _pixels(b) == original
    _activate(window, b)
    assert window._run_recipe_row("flip")
    assert _pixels(b) == replayed != original


def test_a_plain_chain_row_leaves_one_recolour_wizard_undo_entry(window, tmp_path, recipe_dir):
    a, = _open(window, tmp_path, "a").values()
    recipe = Recipe(
        "two", "Two", (Region(KIND_WHOLE, steps=(MacroStep("invert"), MacroStep("posterize"))),)
    )
    recipe_store.save(recipe, recipe_dir)
    window.reload_recipes()
    assert window._run_recipe_row("two")
    assert [item.description for item in a.document.history.undo_items()] == [TITLE]


def test_a_wizard_region_recipe_records_one_unsaved_recipe_step(window, tmp_path, monkeypatch):
    a, = _open(window, tmp_path, "a").values()
    before = _pixels(a)
    window.start_macro_recording()
    _accept(monkeypatch, _recipe())
    assert window.open_recolour_wizard()
    assert _pixels(a) != before
    step, = window.macro_recorder.stop()
    assert isinstance(step, MacroRecipeStep) and step.source is None
    assert step.recipe.regions == _recipe().regions


def _recorded_source(window, monkeypatch, edit):
    def run(dialog):
        edit(dialog)
        return QDialog.Accepted

    monkeypatch.setattr(RecolourWizardDialog, "exec_", run)
    window.start_macro_recording()
    assert window.open_recolour_wizard()
    step, = window.macro_recorder.stop()
    return step


def _choose(dialog, name):
    combo = dialog.recipe_row.combo
    dialog.recipe_row._activate(combo.findData(name))


def test_a_wizard_recipe_step_names_the_saved_recipe_only_while_unchanged(
    window, tmp_path, recipe_dir, monkeypatch
):
    _open(window, tmp_path, "a")
    recipe_store.save(_recipe(), recipe_dir)
    # Its stem is the slug an unsaved wizard recipe is named by.
    lookalike = Recipe("recolour-wizard", "Recolour Wizard", (Region(KIND_INDICES),))
    recipe_store.save(lookalike, recipe_dir)
    assert _recorded_source(window, monkeypatch, lambda d: _choose(d, "flip")).source == "flip"
    # The draft it leaves reopens on the saved recipe.
    assert _recorded_source(window, monkeypatch, lambda d: None).source == "flip"
    unsaved = Recipe(
        "recolour-wizard",
        "Recolour Wizard",
        (Region(KIND_COLOUR, steps=(MacroStep("posterize"),)),),
    )
    assert _recorded_source(window, monkeypatch, lambda d: d.load_recipe(unsaved)).source is None

    def edited(dialog):
        _choose(dialog, "flip")
        dialog.add_step("posterize", edit=False)

    assert _recorded_source(window, monkeypatch, edited).source is None

    def saved_as(dialog):
        dialog.load_recipe(replace(_recipe(), title="Other"))
        dialog.recipe_row._save()

    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *_a, **_k: ("Fresh", True)))
    step = _recorded_source(window, monkeypatch, saved_as)
    assert step.source == "fresh" and step.recipe.title == "Fresh"
    assert step.recipe.to_json_ready() == recipe_store.load_all(recipe_dir)[0][1].to_json_ready()


def test_only_accepted_draft_is_remembered_but_only_ticked_steps_are_recorded(
    window, tmp_path, monkeypatch
):
    _open(window, tmp_path, "a")
    window.start_macro_recording()
    recipe = _recipe(KIND_WHOLE)

    def edit(dialog):
        dialog.load_recipe(recipe)
        dialog.add_step("posterize", edit=False)
        dialog.set_enabled(1, False)
        return QDialog.Accepted

    monkeypatch.setattr(RecolourWizardDialog, "exec_", edit)
    assert window.open_recolour_wizard()
    assert [s.operation for s in window.macro_recorder.stop()] == ["invert"]

    def cancel(dialog):
        assert dialog.recipe() == recipe
        rows = [(s.operation, enabled) for s, enabled in dialog.rows()]
        assert rows == [("invert", True), ("posterize", False)]
        dialog.load_recipe(_recipe())
        return QDialog.Rejected

    monkeypatch.setattr(RecolourWizardDialog, "exec_", cancel)
    assert not window.open_recolour_wizard()
    assert not window.open_recolour_wizard()


def test_a_wizard_plain_chain_beside_a_disabled_region_still_records_its_steps(
    window, tmp_path, monkeypatch
):
    _open(window, tmp_path, "a")
    recipe = Recipe(
        "x",
        "X",
        (
            Region(KIND_WHOLE, steps=(MacroStep("invert"),)),
            Region(KIND_COLOUR, enabled=False, steps=(MacroStep("posterize"),)),
        ),
    )
    window.start_macro_recording()
    _accept(monkeypatch, recipe)
    assert window.open_recolour_wizard()
    assert window.macro_recorder.stop() == (MacroStep("invert"),)
