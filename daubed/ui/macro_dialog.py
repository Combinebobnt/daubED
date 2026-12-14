"""The macro manager: every saved macro, its steps, and where to run it.

**The window does the work; this dialog only asks it.** Running, renaming,
deleting and saving edited steps all go through `MainWindow` (`run_macro`,
`rename_macro`, `delete_macro`, `save_macro_steps`), the same methods the
Macros menu reaches, so a macro run from here and one run from the menu
cannot behave differently. The dialog rereads the window's list after each
change rather than keeping its own.

**Modal**, so nothing it shows goes stale while it is open: no document can be
opened or closed, and no recording started, behind it.

**The steps show the values a run would use**, each resolved against this
build's own option schema, not the raw file. A key a hand-edited file
misspelt therefore reads as the default, marked so, rather than being
invisible.

**Run on a group means its open members only.** A group is a list of files,
and running on a closed one would mean loading and saving it, which a macro
never does: every change it makes stays in an open document, undoable. The
summary says how many members were skipped for that reason.
"""

from __future__ import annotations

from PyQt5.QtCore import QSize, Qt
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
)

from daubed.ui import prompts


class _StepDelegate(QStyledItemDelegate):
    """Keeps wrapped steps apart with a gap inside each item, not list spacing.

    QListView takes an item's rect height from a size hint asked at the full
    contents width, spacing included, but paints the item one spacing
    narrower. A step that needs one more line at the narrower width then gets
    a rect a line short and paints its last line elided. With no spacing the
    width the hint is asked at is never wider than the painted one.
    """

    GAP = 3

    def sizeHint(self, option, index):
        size = super().sizeHint(option, index)
        return QSize(size.width(), size.height() + self.GAP)

    def paint(self, painter, option, index):
        inner = QStyleOptionViewItem(option)
        inner.rect = option.rect.adjusted(0, 0, 0, -self.GAP)
        super().paint(painter, inner, index)


class MacroDialog(QDialog):
    """Lists the window's macros; runs, edits, renames and deletes them through it."""

    def __init__(self, window) -> None:
        super().__init__(window)
        self._window = window
        self.setWindowTitle("Macros")
        self.setModal(True)

        self.macro_list = QListWidget()
        self.macro_list.currentRowChanged.connect(self._on_macro_changed)
        self.rename_button = QPushButton("&Rename...")
        self.rename_button.clicked.connect(self._rename)
        self.delete_button = QPushButton("&Delete")
        self.delete_button.clicked.connect(self._delete)
        self.edit_button = QPushButton("&Edit Steps...")
        self.edit_button.clicked.connect(self.edit_selected)
        self.macro_list.itemDoubleClicked.connect(lambda _item: self.edit_selected())
        left_buttons = QHBoxLayout()
        left_buttons.addWidget(self.edit_button)
        left_buttons.addWidget(self.rename_button)
        left_buttons.addWidget(self.delete_button)
        left_buttons.addStretch(1)
        left = QVBoxLayout()
        left.addWidget(QLabel("Saved macros:"))
        left.addWidget(self.macro_list, 1)
        left.addLayout(left_buttons)

        self.step_list = QListWidget()
        self.step_list.setSelectionMode(QListWidget.NoSelection)
        self.step_list.setWordWrap(True)
        # Wrapped steps would otherwise run into each other.
        self.step_list.setItemDelegate(_StepDelegate(self.step_list))
        # Per item, a wrapped step taller than the pane had its tail skipped.
        self.step_list.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.step_list.setFocusPolicy(Qt.NoFocus)
        self.target_combo = QComboBox()
        self.target_combo.currentIndexChanged.connect(self._update_buttons)
        self.run_button = QPushButton("R&un")
        self.run_button.clicked.connect(self.run_selected)
        run_row = QHBoxLayout()
        run_row.addWidget(QLabel("Run on:"))
        run_row.addWidget(self.target_combo, 1)
        run_row.addWidget(self.run_button)
        self.summary = QLabel()
        # The summary quotes the user-typed macro title, so no markup guessing.
        self.summary.setTextFormat(Qt.PlainText)
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        right = QVBoxLayout()
        right.addWidget(QLabel("Steps:"))
        right.addWidget(self.step_list, 1)
        right.addLayout(run_row)
        right.addWidget(self.summary)

        columns = QHBoxLayout()
        columns.addLayout(left, 2)
        columns.addLayout(right, 3)

        self.failures = QLabel()
        self.failures.setWordWrap(True)
        self.failures.setTextInteractionFlags(Qt.TextSelectableByMouse)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(columns, 1)
        layout.addWidget(self.failures)
        layout.addWidget(buttons)

        self._fill_targets()
        self.refresh()
        self.resize(640, 400)

    # Contents

    def _fill_targets(self) -> None:
        from daubed.ui.main_window import (
            MACRO_SCOPE_ACTIVE,
            MACRO_SCOPE_ALL,
            MACRO_SCOPE_GROUP,
            MACRO_SCOPE_SELECTED,
        )

        count = len(self._window._docset.selection())
        if count > 1:
            self.target_combo.addItem(f"Selected images ({count})", (MACRO_SCOPE_SELECTED, None))
        self.target_combo.addItem("Active image", (MACRO_SCOPE_ACTIVE, None))
        self.target_combo.addItem("All open images", (MACRO_SCOPE_ALL, None))
        for name in self._window.document_groups.names():
            self.target_combo.addItem(f'Group "{name}"', (MACRO_SCOPE_GROUP, name))

    def refresh(self, select: str | None = None) -> None:
        """Relist the window's macros, keeping `select` (a macro name), or
        else the current one, selected where it still exists."""
        current = select or self.selected_name()
        macros = self._window.macros
        self.macro_list.blockSignals(True)
        self.macro_list.clear()
        row = 0
        for index, macro in enumerate(macros):
            item = QListWidgetItem(macro.title)
            item.setData(Qt.UserRole, macro.name)
            item.setToolTip(f"Saved as {macro.name}.json")
            self.macro_list.addItem(item)
            if macro.name == current:
                row = index
        self.macro_list.blockSignals(False)
        if macros:
            self.macro_list.setCurrentRow(row)
        self._on_macro_changed()
        failures = self._window.macro_load_failures
        self.failures.setVisible(bool(failures))
        self.failures.setText(
            "Could not load:\n"
            + "\n".join(f"{failure.name}.json: {failure.reason}" for failure in failures)
        )

    def selected_name(self) -> str | None:
        item = self.macro_list.currentItem()
        return None if item is None else item.data(Qt.UserRole)

    def _selected_macro(self):
        name = self.selected_name()
        for macro in self._window.macros:
            if macro.name == name:
                return macro
        return None

    def _on_macro_changed(self, _row: int = -1) -> None:
        from daubed.ops.macro import describe_steps

        self.step_list.clear()
        macro = self._selected_macro()
        if macro is not None:
            self.step_list.addItems(describe_steps(macro))
        self._update_buttons()

    def _update_buttons(self, _index: int = -1) -> None:
        from daubed.ui.main_window import MACRO_SCOPE_ACTIVE, STOP_RECORDING_FIRST

        has_macro = self._selected_macro() is not None
        self.edit_button.setEnabled(has_macro)
        self.rename_button.setEnabled(has_macro)
        self.delete_button.setEnabled(has_macro)
        scope, _group = self.target_combo.currentData() or (MACRO_SCOPE_ACTIVE, None)
        if not has_macro:
            reason = "Select a macro to run."
        elif self._window.macro_recorder.is_recording:
            reason = STOP_RECORDING_FIRST
        elif scope == MACRO_SCOPE_ACTIVE and self._window.document is None:
            reason = "Open an image to run a macro."
        else:
            reason = ""
        self.run_button.setEnabled(not reason)
        self.run_button.setToolTip(reason or "Run the selected macro.")

    # Actions

    def run_selected(self) -> list | None:
        """Run the selected macro on the chosen target and show the result."""
        macro = self._selected_macro()
        if macro is None:
            return None
        scope, group = self.target_combo.currentData()
        results = self._window.run_macro(macro.name, scope, group)
        from daubed.ui.main_window import MACRO_SCOPE_ACTIVE

        if results is None or scope == MACRO_SCOPE_ACTIVE:
            # One image: its own line would only repeat the headline.
            self.summary.setText(self._window.status_message)
        else:
            lines = [self._window.status_message, *self._window.last_macro_summary]
            self.summary.setText("\n".join(lines))
        return results

    def edit_selected(self) -> bool:
        """Open Edit Macro on the selected macro. True if it saved."""
        from daubed.ui.macro_editor_dialog import MacroEditorDialog

        macro = self._selected_macro()
        if macro is None:
            return False
        editor = MacroEditorDialog(self._window, macro)
        try:
            saved = editor.exec_() == QDialog.Accepted
        finally:
            editor.deleteLater()
        if saved:
            self.refresh(select=macro.name)
        return saved

    def _rename(self) -> None:
        macro = self._selected_macro()
        if macro is None:
            return
        title = prompts.ask_macro_rename(self, macro.title)
        if title is None:
            return
        self._window.rename_macro(macro.name, title, self)
        self.refresh(select=macro.name)

    def _delete(self) -> None:
        macro = self._selected_macro()
        if macro is None or not prompts.confirm_delete_macro(self, macro.title):
            return
        self._window.delete_macro(macro.name)
        self.refresh()


__all__ = ["MacroDialog"]
