"""Edit Macro: reorder, remove, duplicate, add and re-value a saved macro's
steps, then save them over the same file.

**A draft, not live edits.** The manager's buttons act at once; this dialog
holds its own list, and only Save writes it, through the window's
`save_macro_steps`, so the file stem and with it any bound key stay. Cancel
leaves the file as it was.

**An untouched step is saved exactly as loaded.** Its raw values are kept,
so a key the file omits keeps following the option's default, and a later
build's default still reaches it. Only an edited or added step is stored
with its full options (`step_from`'s reason: a greyed field is absent from a
dialog's values). A step this build cannot use (an addon not loaded, a value
that refuses) is kept too, and can still be moved, removed or duplicated:
the editor is not a validator, the file already held it.

**Edit Values opens the step's own dialog over the active image as it is
now**, with the ordinary canvas preview. That preview shows this step alone,
not the state the earlier steps would leave: a general macro holds steps
(Smart Fill, Outline, layer moves, selection commands) that cannot be run on
a stand-in per drag. The dialog starts from the step's resolved values on a
fresh instance, so the window's remembered menu values never move.

**Last write wins** against a hand edit of the same file made while this is
open, as with Rename. The manager is modal and the Macros menu rereads on
open, so only an outside editor can race it, and it is not guarded.

Nothing here goes through the window's operation path, so it is allowed
while recording: no step's dialog is ever noted as a recorded step.
"""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QVBoxLayout,
)

from daubed import recipe_store
from daubed.ops import OPERATIONS, menu_layout
from daubed.ops.base import MENU_ADJUSTMENTS, MENU_EFFECTS
from daubed.ops.macro import (
    Macro,
    MacroCommandStep,
    MacroRecipeStep,
    MacroStep,
    _step_label,
    describe_step,
    prepare,
    short_description,
    step_from,
)
from daubed.ops.macro_commands import MACRO_COMMANDS
from daubed.ui.dialog_help import install_help_button, plain_title

TITLE = "Edit Macro"

#: The status line while a step's dialog is open.
PREVIEW_ALONE = "Preview shows this step alone on the active image."
NO_IMAGE = "Open an image to edit a step's values."
COMMAND_HAS_NO_VALUES = "A command has no values to set."
EMPTY = "A macro needs at least one step. Delete it from the Macros dialog instead."
UNCHANGED = "Nothing has changed yet."
ADDED_WITHOUT_DIALOG = "Added with the values last used this session, or the defaults."
RECIPE_EDIT_IN_WIZARD = (
    "Change the saved recipe in the Recolour Wizard, then use Update from Saved Recipe."
)
NOT_A_RECIPE = "Only a recolour recipe step can be updated from a saved recipe."
NEVER_SAVED = "This step's recipe was never saved."
MATCHES_SAVED = "Matches the saved recipe."
NO_RECIPES = "No recipes saved"
DIFFERS = " (differs from saved)"
MISSING = " (saved recipe missing)"

HELP = (
    ("Steps", "The macro's steps, run top first. Each row shows the values that "
     "differ from the defaults; hover a row for every value."),
    ("Add", "Add an adjustment, effect or command to the end of the list. An "
     "operation with values opens its dialog at once; cancelling it adds nothing. "
     "With no image open, or one the operation cannot open on, it is added with "
     "the values last used this session, or the defaults."),
    ("Edit Values", "Open the selected step's own dialog over the active image, "
     "with the canvas preview showing this step alone. Double-clicking a step does "
     "the same. Needs an open image the step can run on; when greyed, its tooltip "
     "says why."),
    ("Recolour Recipe", "Add > Recolour Recipe adds a copy of a saved recolour "
     "recipe as one step. The macro runs its copy, so a later change to the saved "
     "recipe does not reach it: the row says \"differs from saved\" until you "
     "update it."),
    ("Update from Saved Recipe", "Replace the selected recipe step's copy with the "
     "saved recipe it came from. Greyed when the step is not a recipe, was never "
     "saved, its saved recipe is gone, or it already matches."),
    ("Duplicate", "Add a copy of the selected step right below it."),
    ("Remove", "Take the selected step out of the list."),
    ("Move Up / Move Down", "Change where the selected step runs."),
    ("Save", "Write the steps over this macro, keeping its name and any key bound "
     "to it. Steps you did not touch are saved exactly as they were."),
)

#: The Add menu's operation submenus, in menu bar order.
ADD_MENUS = (("Adjustments", MENU_ADJUSTMENTS), ("Effects", MENU_EFFECTS))


class MacroEditorDialog(QDialog):
    """Edits a draft of `macro`'s steps; Save writes them through `window`."""

    def __init__(self, window, macro: Macro, *, operations=OPERATIONS) -> None:
        super().__init__(window)
        self._window = window
        self._macro = macro
        self._operations = operations
        self._steps: list[MacroStep | MacroCommandStep | MacroRecipeStep] = list(macro.steps)
        self._saved: dict = {}
        self._load_saved()
        self.setWindowTitle(f"{TITLE}: {macro.title}")
        self.setModal(True)

        self.step_list = QListWidget()
        self.step_list.setWordWrap(True)
        self.step_list.currentRowChanged.connect(self._update_buttons)
        self.step_list.itemDoubleClicked.connect(lambda _item: self.edit_selected())

        self.add_button = QPushButton("&Add")
        self.add_menu = QMenu(self.add_button)
        self._fill_add_menu()
        self.add_button.setMenu(self.add_menu)
        self.edit_button = QPushButton("&Edit Values...")
        self.edit_button.clicked.connect(self.edit_selected)
        self.update_button = QPushButton("Update from Saved Re&cipe")
        self.update_button.clicked.connect(self.update_selected)
        self.duplicate_button = QPushButton("Du&plicate")
        self.duplicate_button.clicked.connect(self.duplicate_selected)
        self.remove_button = QPushButton("&Remove")
        self.remove_button.clicked.connect(self.remove_selected)
        self.up_button = QPushButton("Move &Up")
        self.up_button.clicked.connect(lambda: self.move_selected(-1))
        self.down_button = QPushButton("Move &Down")
        self.down_button.clicked.connect(lambda: self.move_selected(1))
        side = QVBoxLayout()
        for button in (
            self.add_button, self.edit_button, self.update_button, self.duplicate_button,
            self.remove_button, self.up_button, self.down_button,
        ):
            side.addWidget(button)
        side.addStretch(1)

        columns = QHBoxLayout()
        columns.addWidget(self.step_list, 1)
        columns.addLayout(side)

        self.status = QLabel()
        # Reasons quote macro and addon titles, so no markup guessing.
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        self.save_button = self.buttons.button(QDialogButtonBox.Save)
        self.save_button.clicked.connect(self.save)
        self.buttons.rejected.connect(self.reject)
        self.help_button = install_help_button(
            self, self.buttons, HELP, title=TITLE,
            summary="Change a saved macro's steps without recording it again.",
            page="08-macros", find=TITLE,
        )

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Steps, run top first:"))
        layout.addLayout(columns, 1)
        layout.addWidget(self.status)
        layout.addWidget(self.buttons)
        self.resize(560, 380)
        self._fill_list(select=0)

    # Results

    def steps(self) -> tuple[MacroStep | MacroCommandStep | MacroRecipeStep, ...]:
        """The draft, in order: what Save writes."""
        return tuple(self._steps)

    def is_changed(self) -> bool:
        return self.steps() != self._macro.steps

    # Editing the list

    def _fill_add_menu(self) -> None:
        for label, menu_key in ADD_MENUS:
            submenu = self.add_menu.addMenu(label)
            groups, top_level = menu_layout(menu_key)
            for group, names in groups:
                inner = submenu.addMenu(group.replace("&", "&&"))
                for name in names:
                    self._add_operation_action(inner, name)
            if groups and top_level:
                submenu.addSeparator()
            for name in top_level:
                self._add_operation_action(submenu, name)
        commands = self.add_menu.addMenu("Commands")
        for command_id, command in MACRO_COMMANDS.items():
            action = commands.addAction(command.title)
            action.setData(command_id)
            action.triggered.connect(lambda _checked=False, c=command_id: self.add_command(c))
        self.recipe_menu = self.add_menu.addMenu("Recolour Recipe")
        self._fill_recipe_menu()

    def _load_saved(self) -> None:
        """Read the saved recipes: on open, Add and Update only, never per
        selection change. A file that does not load counts as missing."""
        try:
            recipes, _failures = recipe_store.load_all(recipe_store.recipe_root())
        except OSError:
            recipes = []
        self._saved = {recipe.name: recipe for recipe in recipes}

    def _fill_recipe_menu(self) -> None:
        self.recipe_menu.clear()
        if not self._saved:
            self.recipe_menu.addAction(NO_RECIPES).setEnabled(False)
            return
        for name, recipe in self._saved.items():
            action = self.recipe_menu.addAction(recipe.title.replace("&", "&&"))
            action.setData(name)
            action.triggered.connect(lambda _checked=False, n=name: self.add_recipe(n))

    def _add_operation_action(self, menu, name: str) -> None:
        cls = self._operations[name]
        action = menu.addAction(plain_title(cls.title, name).replace("&", "&&"))
        action.setData(name)
        action.triggered.connect(lambda _checked=False, n=name: self.add_operation(n))

    def add_operation(self, name: str) -> bool:
        """Append `name` with the values its menu row would open with, then
        open its dialog when it has values to set and the active image allows
        it. A cancelled dialog drops the new row again. True if a row was added.

        With no dialog possible (no image, or the image refuses it), the row
        is added with those values (this session's, else the defaults) and
        the status line says why: the manager opens with no image as often
        as with one, and refusing the add would leave Add useless there."""
        remembered = self._window._operation(name).options
        self._steps.append(step_from(name, remembered, {}, self._operations))
        row = len(self._steps) - 1
        reason = self.edit_refusal(row)
        if reason and self._has_values(name):
            self._fill_list(select=row)
            self.status.setText(f"{ADDED_WITHOUT_DIALOG} {reason}")
            return True
        if not reason and not self.edit_row(row):
            del self._steps[row]
            self._fill_list(select=row - 1)
            return False
        self._fill_list(select=row)
        return True

    def add_command(self, command_id: str) -> None:
        """Append `command_id`; a region command's dialog then opens as an
        operation's does, with the values the menu would open it with, and a
        Cancel drops the new row again. With no dialog possible the row keeps
        those values and the status line says why, as `add_operation` does."""
        has_values = bool(MACRO_COMMANDS[command_id].options)
        values = self._window.region_command_values(command_id) if has_values else {}
        self._steps.append(MacroCommandStep(command_id, values))
        row = len(self._steps) - 1
        if has_values:
            reason = self.edit_refusal(row)
            if reason:
                self._fill_list(select=row)
                self.status.setText(f"{ADDED_WITHOUT_DIALOG} {reason}")
                return
            if not self.edit_row(row):
                del self._steps[row]
                self._fill_list(select=row - 1)
                return
        self._fill_list(select=row)

    def add_recipe(self, name: str) -> bool:
        """Append a copy of the saved recipe `name`, read afresh. No dialog
        opens. True if a row was added."""
        self._load_saved()
        self._fill_recipe_menu()
        recipe = self._saved.get(name)
        if recipe is None:
            self._fill_list()
            self.status.setText(f'The saved recipe "{name}" is no longer available.')
            return False
        self._steps.append(MacroRecipeStep(recipe, name))
        self._fill_list(select=len(self._steps) - 1)
        return True

    def _drift(self, step) -> str:
        """`DIFFERS`, `MISSING` or "" for a recipe step against its saved recipe."""
        if not isinstance(step, MacroRecipeStep) or step.source is None:
            return ""
        saved = self._saved.get(step.source)
        if saved is None:
            return MISSING
        return "" if saved.to_json_ready() == step.recipe.to_json_ready() else DIFFERS

    def update_refusal(self, row: int) -> str:
        """Why row `row` cannot be updated from its saved recipe, or ""."""
        step = self._steps[row]
        if not isinstance(step, MacroRecipeStep):
            return NOT_A_RECIPE
        if step.source is None:
            return NEVER_SAVED
        drift = self._drift(step)
        if drift == MISSING:
            return f'The saved recipe "{step.source}" is missing or does not load.'
        return MATCHES_SAVED if not drift else ""

    def update_selected(self) -> bool:
        """Replace the selected recipe step's copy with its saved recipe."""
        row = self.step_list.currentRow()
        if not 0 <= row < len(self._steps):
            return False
        self._load_saved()
        self._fill_recipe_menu()
        if self.update_refusal(row):
            self._fill_list(select=row)
            return False
        step = self._steps[row]
        self._steps[row] = MacroRecipeStep(self._saved[step.source], step.source)
        self._fill_list(select=row)
        return True

    def duplicate_selected(self) -> None:
        row = self.step_list.currentRow()
        if 0 <= row < len(self._steps):
            self._steps.insert(row + 1, self._steps[row])
            self._fill_list(select=row + 1)

    def remove_selected(self) -> None:
        row = self.step_list.currentRow()
        if 0 <= row < len(self._steps):
            del self._steps[row]
            self._fill_list(select=min(row, len(self._steps) - 1))

    def move_selected(self, delta: int) -> None:
        row = self.step_list.currentRow()
        target = row + delta
        if 0 <= row < len(self._steps) and 0 <= target < len(self._steps):
            self._steps[row], self._steps[target] = self._steps[target], self._steps[row]
            self._fill_list(select=target)

    # Editing a step

    def _has_values(self, name: str) -> bool:
        cls = self._operations[name]
        return bool(cls.dialog) or bool(cls().options_schema())

    def _prepared(self, row: int):
        """`(operation, "")` holding row `row`'s resolved values, or
        `(None, reason)` numbered as that row rather than as a one-step macro."""
        step = self._steps[row]
        prepared, _index, reason = prepare(
            Macro(name="edit", title=self._macro.title, steps=(step,)), self._operations
        )
        if prepared is None:
            label = _step_label(0, step, self._operations)
            if reason.startswith(label):
                reason = _step_label(row, step, self._operations) + reason[len(label):]
            return None, reason
        return prepared[0][0], ""

    def edit_refusal(self, row: int) -> str:
        """Why row `row`'s values cannot be edited now, or ""."""
        step = self._steps[row]
        if isinstance(step, MacroRecipeStep):
            return RECIPE_EDIT_IN_WIZARD
        if isinstance(step, MacroCommandStep):
            return self._command_refusal(step)
        cls = self._operations.get(step.operation)
        if cls is None:
            return f"{step.operation} is not an operation this program has."
        if not self._has_values(step.operation):
            return f"{plain_title(cls.title, step.operation)} has no values to set."
        operation, reason = self._prepared(row)
        if operation is None:
            return reason
        document = self._window.document
        if document is None:
            return NO_IMAGE
        availability = operation.can_open(document)
        return "" if availability.enabled else availability.reason

    def edit_selected(self) -> bool:
        row = self.step_list.currentRow()
        return 0 <= row < len(self._steps) and self.edit_row(row)

    def _command_values(self, step: MacroCommandStep):
        prepared, _index, reason = prepare(
            Macro(name="edit", title=self._macro.title, steps=(step,)), self._operations
        )
        return (None, reason) if prepared is None else (prepared[0][1], "")

    def _command_refusal(self, step: MacroCommandStep) -> str:
        """Why a command row's values cannot be edited now, or "". Feather's
        radius needs no image; a region's preview does."""
        command = MACRO_COMMANDS.get(step.command)
        if command is None:
            return f"{step.command} is not a command this program has."
        if not command.options:
            return COMMAND_HAS_NO_VALUES
        values, reason = self._command_values(step)
        if values is None:
            return reason
        if step.command == "edit-feather-selection":
            return ""
        document = self._window.document
        if document is None:
            return NO_IMAGE
        return command.refusal(document, values)

    def _edit_command_row(self, row: int) -> bool:
        from daubed.ui.selection_command_dialog import SelectionCommandDialog

        step = self._steps[row]
        values, _reason = self._command_values(step)
        # As the menu does: a live tool lands first, and a playing
        # animation would preview a frame not on screen. Feather Selection
        # opens with no image too, previewing nothing.
        self._window.stop_playback()
        self._window.canvas.commit_tool()
        dialog = SelectionCommandDialog(
            step.command, self._window.document, values,
            self._window._on_selection_preview, self,
            defaults=self._window.region_command_defaults(step.command),
            judge_result=step.command != "edit-feather-selection",
        )
        accepted = dialog.exec_() == QDialog.Accepted
        edited = dialog.values() if accepted else None
        if accepted:
            self._steps[row] = MacroCommandStep(step.command, edited)
        self._fill_list(select=row)
        return accepted

    def edit_row(self, row: int) -> bool:
        """Open row `row`'s own dialog over the active image and store what
        it accepts, with full options. True if accepted."""
        if self.edit_refusal(row):
            return False
        step = self._steps[row]
        if isinstance(step, MacroCommandStep):
            return self._edit_command_row(row)
        operation, _reason = self._prepared(row)
        # A playing animation would preview a frame not on screen.
        self._window.stop_playback()
        self.status.setText(PREVIEW_ALONE)
        try:
            dialog = self._window.operation_dialog(
                operation, self._window.document, self,
                preview=self._window._set_operation_preview,
            )
            accepted = dialog.exec_() == QDialog.Accepted
            values = dialog.values() if accepted else None
        finally:
            self._window._set_operation_preview(None)
        if accepted:
            self._steps[row] = step_from(
                step.operation, operation.options, values, self._operations
            )
        self._fill_list(select=row)
        return accepted

    # Saving

    def save_refusal(self) -> str:
        if not self._steps:
            return EMPTY
        if not self.is_changed():
            return UNCHANGED
        return ""

    def save(self) -> bool:
        """Write the draft over the macro and close. On a failed write the
        dialog stays open with the draft and the reason. True if saved."""
        if self.save_refusal():
            return False
        if not self._window.save_macro_steps(self._macro.name, self.steps()):
            self.status.setText(self._window.status_message)
            return False
        self.accept()
        return True

    # Showing it

    def _fill_list(self, select: int | None = None) -> None:
        current = self.step_list.currentRow() if select is None else select
        self.step_list.blockSignals(True)
        self.step_list.clear()
        for index, step in enumerate(self._steps):
            text = short_description(step, self._operations) + self._drift(step)
            item = QListWidgetItem(f"{index + 1}. {text}")
            item.setToolTip(describe_step(step, self._operations))
            self.step_list.addItem(item)
        self.step_list.blockSignals(False)
        if self._steps:
            self.step_list.setCurrentRow(max(0, min(current, len(self._steps) - 1)))
        self._update_buttons()

    def _update_buttons(self, _row: int = -1) -> None:
        row = self.step_list.currentRow()
        has = 0 <= row < len(self._steps)
        edit_reason = self.edit_refusal(row) if has else ""
        self.edit_button.setEnabled(has and not edit_reason)
        self.edit_button.setToolTip(edit_reason or "Open the selected step's own dialog.")
        update_reason = self.update_refusal(row) if has else NOT_A_RECIPE
        self.update_button.setEnabled(not update_reason)
        self.update_button.setToolTip(
            update_reason or "Replace this step's copy with the saved recipe."
        )
        self.duplicate_button.setEnabled(has)
        self.remove_button.setEnabled(has)
        self.up_button.setEnabled(has and row > 0)
        self.down_button.setEnabled(has and row < len(self._steps) - 1)
        save_reason = self.save_refusal()
        self.save_button.setEnabled(not save_reason)
        self.save_button.setToolTip(save_reason or "Save these steps over the macro.")
        shown = EMPTY if save_reason == EMPTY else edit_reason
        self.status.setText(shown)


__all__ = ["MacroEditorDialog"]
