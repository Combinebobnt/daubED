"""The Recolour Wizard's saved recipes. Only a combo activation loads a recipe:
matching one after an edit or a save must not replace the wizard's draft.
"""

from dataclasses import replace

from PyQt5.QtCore import QUrl
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMenu,
    QMessageBox,
    QToolButton,
    QWidget,
)

from daubed import recipe_store
from daubed.core.recolour_regions import Recipe
from daubed.ops.recolour_chain import plain_chain
from daubed.ui.option_fields import OptionComboBox

NOT_SAVED = "(Not saved)"


def _confirm(parent, title, text):
    answer = QMessageBox.question(
        parent, title, text, QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel,
    )
    return answer == QMessageBox.Yes


class RecipeRow(QWidget):
    """Load through the wizard's callback; save and delete through the recipe store."""

    def __init__(self, window, current_recipe, load_recipe, save_macro, parent=None):
        super().__init__(parent)
        self._window = window
        self._current_recipe = current_recipe
        self._load_recipe = load_recipe
        self._root = recipe_store.recipe_root()
        self._chosen = None

        self.combo = OptionComboBox(self)
        self.combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setMinimumContentsLength(16)
        self.combo.setToolTip("Choose a saved recipe to load its regions.")
        self.combo.activated.connect(self._activate)

        self.menu = QMenu(self)
        self.save_action = self.menu.addAction("Save Current As...", self._save)
        self.delete_action = self.menu.addAction("Delete Recipe...", self._delete)
        self.menu.addSeparator()
        self.macro_action = self.menu.addAction("Save as Macro...", lambda: save_macro())
        self.menu.addSeparator()
        self.folder_action = self.menu.addAction("Open Recipe Folder", self._open_folder)

        self.button = QToolButton(self)
        self.button.setText("Recipes")
        self.button.setPopupMode(QToolButton.InstantPopup)
        self.button.setMenu(self.menu)
        self.label = QLabel("Reci&pe", self)
        self.label.setBuddy(self.combo)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.label)
        layout.addWidget(self.combo, 1)
        layout.addWidget(self.button)
        self._reload()
        # A remembered draft reopens on the saved recipe it was loaded from.
        current = self._current_recipe()
        saved = self._recipes.get(current.name)
        if saved is not None and saved.regions == current.regions:
            self._chosen = saved.name

    def _reload(self):
        try:
            recipes, failures = recipe_store.load_all(self._root)
        except OSError as error:
            recipes, failures = [], []
            QMessageBox.warning(self, "Recipes", f"Could not read the recipe folder: {error}")
        self._recipes = {r.name: r for r in recipes}
        self.combo.clear()
        self.combo.addItem(NOT_SAVED, "")
        for recipe in recipes:
            self.combo.addItem(recipe.title, recipe.name)
        for failure in failures:
            self.combo.addItem(f"(couldn't load) {failure.name}", failure.name)
            self.combo.disable_choice(failure.name, failure.reason)
        self.sync(self._current_recipe())

    def sync(self, recipe: Recipe) -> None:
        """Show the saved recipe with these regions, irrespective of its file name or title."""
        match = self._recipes.get(self._chosen or recipe.name)
        if match is None or match.regions != recipe.regions:
            match = next((r for r in self._recipes.values() if r.regions == recipe.regions), None)
        self.combo.show_value(match.name if match else "")
        self.delete_action.setEnabled(match is not None)

        chain = plain_chain(recipe)
        if len(recipe.regions) != 1 or chain is None:
            reason = "one Whole image region only"
        elif not chain:
            reason = "add a step or change Quick adjust first"
        else:
            reason = ""
        self.macro_action.setText("Save as Macro..." + (f" ({reason})" if reason else ""))
        self.macro_action.setToolTip(reason or "Save the steps of this recipe as a macro.")
        self.macro_action.setEnabled(not reason)

    def saved_recipe(self, recipe: Recipe) -> Recipe | None:
        """The saved recipe the user loaded or saved last, read afresh, while
        `recipe` still has that file's regions, else None. Never matched by
        title: an unsaved recipe's name is a slug a saved one can share."""
        if self._chosen is None:
            return None
        try:
            recipes, _failures = recipe_store.load_all(self._root)
        except OSError:
            return None
        saved = next((r for r in recipes if r.name == self._chosen), None)
        if saved is None or saved.regions != recipe.regions:
            return None
        return saved

    def _activate(self, index):
        recipe = self._recipes.get(self.combo.itemData(index))
        if recipe is not None:
            self._chosen = recipe.name
            self._load_recipe(recipe)
        self.sync(self._current_recipe())

    def _save(self):
        title, accepted = QInputDialog.getText(
            self, "Save recipe", "Name this recipe:",
            text=recipe_store.default_title(r.title for r in self._recipes.values()),
        )
        if not accepted:
            return
        title = title.strip()
        if not title or recipe_store.title_key(title) == recipe_store.title_key(NOT_SAVED):
            QMessageBox.warning(self, "Save recipe", f'Use a recipe name other than "{NOT_SAVED}".')
            return
        try:
            # The user can add or remove files in the open recipe folder during the dialog.
            recipes, _ = recipe_store.load_all(self._root)
            old = recipe_store.find_by_title(title, recipes)
            if old is not None and not _confirm(
                self, "Replace recipe", f'The recipe "{old.title}" already exists. Replace it?',
            ):
                return
            name = old.name if old else recipe_store.new_name(title, self._root)
            recipe_store.save(replace(self._current_recipe(), name=name, title=title), self._root)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Save recipe", f'Could not save "{title}": {error}')
            return
        self._chosen = name
        self._changed()

    def _delete(self):
        recipe = self._recipes.get(self.combo.currentData())
        if recipe is None or not _confirm(
            self, "Delete recipe", f'Delete the recipe "{recipe.title}"? Its file is removed.',
        ):
            return
        try:
            removed = recipe_store.delete(recipe.name, self._root)
        except OSError as error:
            text = f'Could not delete "{recipe.title}": {error}'
            QMessageBox.warning(self, "Delete recipe", text)
            return
        if not removed:
            QMessageBox.warning(self, "Delete recipe", f'The file for "{recipe.title}" is gone.')
        self._changed(deleted_name=recipe.name)

    def _changed(self, **reload_options):
        self._reload()
        self._window.reload_recipes(**reload_options)

    def _open_folder(self):
        try:
            self._root.mkdir(parents=True, exist_ok=True)
            if QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._root.absolute()))):
                return
            reason = "The file manager did not open it."
        except OSError as error:
            reason = str(error)
        QMessageBox.warning(self, "Recipes", f"Could not open {self._root}: {reason}")
