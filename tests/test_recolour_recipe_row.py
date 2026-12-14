"""The recipe row loads only on choice, and keeps recipe files separate from the draft."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
from PyQt5.QtCore import QDir, Qt
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import QInputDialog, QMessageBox, QToolButton

from daubed import recipe_store
from daubed.core.recolour_regions import KIND_COLOUR, KIND_WHOLE, Quick, Region
from daubed.ops.macro import MacroStep
from daubed.ops.recolour_chain import as_recipe
from daubed.ui.recolour_recipe_row import RecipeRow
from tests.qt_teardown import dispose


@pytest.fixture
def prompts(monkeypatch):
    # No modal dialog or desktop file manager may actually open under offscreen.
    boxes = Mock()
    boxes.getText.return_value = ("", False)
    boxes.question.return_value = QMessageBox.Cancel
    boxes.openUrl.return_value = True
    monkeypatch.setattr(QInputDialog, "getText", boxes.getText)
    monkeypatch.setattr(QMessageBox, "question", boxes.question)
    monkeypatch.setattr(QMessageBox, "warning", boxes.warning)
    monkeypatch.setattr(QDesktopServices, "openUrl", boxes.openUrl)
    return boxes


@pytest.fixture
def make_row(qapp, prompts):
    rows = []

    def make(draft=None):
        owner = Mock()
        owner.draft = draft or as_recipe(())

        def load(recipe):
            owner.draft = recipe

        owner.load.side_effect = load
        row = RecipeRow(owner, lambda: owner.draft, owner.load, owner.save_macro)
        rows.append(row)
        return row, owner

    yield make
    for row in rows:
        dispose(qapp, row)


def test_row_labels_popup_and_unsaved_state(make_row):
    row, _ = make_row()
    assert row.label.text() == "Reci&pe" and row.label.buddy() is row.combo
    assert row.combo.currentText() == "(Not saved)"
    assert row.combo.toolTip() == "Choose a saved recipe to load its regions."
    assert row.button.text() == "Recipes" and row.button.popupMode() == QToolButton.InstantPopup
    assert [a.text() for a in row.button.menu().actions()] == [
        "Save Current As...", "Delete Recipe...", "",
        "Save as Macro... (add a step or change Quick adjust first)", "", "Open Recipe Folder",
    ]
    assert not row.delete_action.isEnabled()
    assert not row.macro_action.isEnabled()


WHOLE = Region(KIND_WHOLE, steps=(MacroStep("invert", {}),))


@pytest.mark.parametrize(("regions", "reason"), [
    ((WHOLE,), ""),
    ((Region(KIND_WHOLE, quick=Quick(hue=10)),), ""),
    ((Region(KIND_WHOLE),), "add a step or change Quick adjust first"),
    ((replace(WHOLE, enabled=False),), "one Whole image region only"),
    ((replace(WHOLE, kind=KIND_COLOUR),), "one Whole image region only"),
    ((WHOLE, Region(KIND_COLOUR)), "one Whole image region only"),
    ((WHOLE, Region(KIND_COLOUR, enabled=False)), "one Whole image region only"),
])
def test_macro_export_requires_one_nonempty_whole_image(make_row, regions, reason):
    row, owner = make_row()
    row.sync(replace(owner.draft, regions=regions))
    assert row.macro_action.isEnabled() == (not reason)
    if reason:
        assert row.macro_action.text() == f"Save as Macro... ({reason})"
        assert row.macro_action.toolTip() == reason
    else:
        assert row.macro_action.text() == "Save as Macro..."
        assert row.macro_action.toolTip() == "Save the steps of this recipe as a macro."
        row.macro_action.trigger()
        owner.save_macro.assert_called_once_with()


def test_choosing_loads_but_matching_content_after_an_edit_or_undo_does_not(make_row, recipe_dir):
    saved = replace(as_recipe(()), name="a", title="Warm", regions=(WHOLE,))
    recipe_store.save(saved, recipe_dir)
    other = replace(saved, name="b", title="Copy")
    recipe_store.save(other, recipe_dir)
    row, owner = make_row()
    row.combo.setCurrentIndex(2)
    row.combo.activated.emit(2)
    owner.load.assert_called_once_with(other)
    assert row.combo.currentText() == "Copy" and row.delete_action.isEnabled()

    row.sync(replace(other, regions=(replace(WHOLE, name="renamed"),)))
    assert row.combo.currentText() == "(Not saved)" and not row.delete_action.isEnabled()
    row.sync(replace(other, title="Draft", name="temporary"))
    assert row.combo.currentText() == "Copy" and row.delete_action.isEnabled()
    owner.load.assert_called_once()


def test_save_as_selects_the_new_copy_without_loading_it(make_row, prompts, recipe_dir):
    first = replace(as_recipe(()), name="old", title="Recipe 1", regions=(WHOLE,))
    recipe_store.save(first, recipe_dir)
    row, owner = make_row(first)
    row.save_action.trigger()
    assert prompts.getText.call_args.kwargs["text"] == "Recipe 2"
    owner.reload_recipes.assert_not_called()
    prompts.getText.return_value = (" New copy ", True)
    row.save_action.trigger()
    copies, failures = recipe_store.load_all(recipe_dir)
    assert not failures and len(copies) == 2
    new = next(r for r in copies if r != first)
    assert new.title == row.combo.currentText() == "New copy"
    assert new.regions == first.regions
    owner.load.assert_not_called()
    owner.reload_recipes.assert_called_once_with()


def test_overwrite_and_delete_confirm_the_title_and_keep_the_stem(make_row, prompts, recipe_dir):
    row, owner = make_row()
    # A file added outside the dialog since opening, under a hand-chosen filename.
    old = replace(owner.draft, name="original", title="Sunset", regions=(WHOLE,))
    path = recipe_store.save(old, recipe_dir)
    prompts.getText.return_value = (" SUNSET ", True)
    row.save_action.trigger()
    assert '"Sunset"' in prompts.question.call_args.args[2]
    assert prompts.question.call_args.args[-1] == QMessageBox.Cancel
    assert recipe_store.load_all(recipe_dir) == ([old], [])
    owner.reload_recipes.assert_not_called()

    prompts.question.return_value = QMessageBox.Yes
    row.save_action.trigger()
    overwritten = replace(owner.draft, name="original", title="SUNSET")
    assert recipe_store.load_all(recipe_dir) == ([overwritten], [])
    assert row.combo.currentText() == "SUNSET" and row.delete_action.isEnabled()
    prompts.question.return_value = QMessageBox.Cancel
    row.delete_action.trigger()
    assert '"SUNSET"' in prompts.question.call_args.args[2]
    assert prompts.question.call_args.args[-1] == QMessageBox.Cancel
    assert path.exists() and owner.reload_recipes.call_count == 1
    prompts.question.return_value = QMessageBox.Yes
    row.delete_action.trigger()
    assert not path.exists() and owner.reload_recipes.call_count == 2
    owner.reload_recipes.assert_called_with(deleted_name="original")
    assert row.combo.currentText() == "(Not saved)" and not row.delete_action.isEnabled()
    owner.load.assert_not_called()


def test_broken_file_is_grey_with_reason_and_keeps_its_stem(make_row, prompts, recipe_dir):
    recipe_dir.mkdir()
    broken = recipe_dir / "broken.json"
    broken.write_text("{}", encoding="utf-8")
    row, _ = make_row()
    assert row.combo.itemText(1) == "(couldn't load) broken"
    assert not row.combo.model().item(1).isEnabled()
    assert "not a recolour recipe file" in row.combo.itemData(1, Qt.ToolTipRole)
    prompts.getText.return_value = ("Broken", True)
    row.save_action.trigger()
    assert row.combo.currentText() == "Broken" and broken.read_text() == "{}"


@pytest.mark.parametrize("name", ["   ", " (NOT Saved) "])
def test_reserved_or_empty_name_is_explained(make_row, prompts, recipe_dir, name):
    row, owner = make_row()
    prompts.getText.return_value = (name, True)
    row.save_action.trigger()
    assert "recipe name" in prompts.warning.call_args.args[2]
    assert not recipe_dir.exists()
    owner.reload_recipes.assert_not_called()


@pytest.mark.parametrize("operation", ["load_all", "save", "delete"])
def test_store_errors_are_visible_and_do_not_publish_a_change(
    make_row, prompts, recipe_dir, monkeypatch, operation,
):
    original = as_recipe(())
    path = recipe_store.save(original, recipe_dir)
    fail = Mock(side_effect=OSError("disk error"))
    if operation == "load_all":
        monkeypatch.setattr(recipe_store, operation, fail)
    row, owner = make_row(original)
    if operation != "load_all":
        monkeypatch.setattr(recipe_store, operation, fail)
        prompts.question.return_value = QMessageBox.Yes
        prompts.getText.return_value = (original.title, True)
        getattr(row, operation + "_action").trigger()
    assert "disk error" in prompts.warning.call_args.args[2]
    assert path.is_file()
    owner.reload_recipes.assert_not_called()


def test_open_folder_creates_on_request_and_explains_refusal(make_row, prompts, recipe_dir):
    row, owner = make_row()
    assert not recipe_dir.exists()
    row.folder_action.trigger()
    assert recipe_dir.is_dir()
    # A file URL's local path is `/`-separated on every platform.
    opened = prompts.openUrl.call_args.args[0].toLocalFile()
    assert opened == QDir.fromNativeSeparators(str(recipe_dir))
    prompts.warning.assert_not_called()
    prompts.openUrl.return_value = False
    row.folder_action.trigger()
    assert str(recipe_dir) in prompts.warning.call_args.args[2]
    owner.reload_recipes.assert_not_called()
