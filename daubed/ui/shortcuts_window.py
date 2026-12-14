"""Help > Keyboard Shortcuts: a filterable, live view of every command's
resolved key, including rebinds, generated from `ui/command_registry.py` so
it cannot go stale the way a hand-written list would.

Mirrors `diagnostics.py`'s split: `shortcuts_text` is a pure builder needing
no `QApplication`, and `ShortcutsDialog` owns the Qt state. Unlike
Diagnostics this state includes a live filter and a refresh contract, so it
is a class rather than a `build_*` function, the same shape `SettingsDialog`
takes.

**Reads `command_registry.shortcut_rows(bindings)`, never `window._actions`.**
A tool sharing a cycle key does not carry its shortcut on its own action,
only on a separately-built carrier action, so a builder reading actions
instead of the resolved bindings would render four selection tools as
unbound. `shortcut_rows` already avoids that trap; this module only renders
its output.
"""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QBrush, QPalette
from PyQt5.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QLineEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from daubed.ui import command_registry


def _label_with_cycle_suffix(row: "command_registry.ShortcutRow") -> str:
    """A row's display label, with its cycle partners named if it has any.

    Matches the wording `main_window._show_tool_keys_in_panel` already uses
    on its tooltip text, so a user who has seen one place names the key
    concept sees the same phrase in the other.
    """
    if not row.cycles_with:
        return row.label
    return f"{row.label}  ({command_registry.cycle_hint(row)})"


def shortcuts_text(sections: tuple["command_registry.ShortcutSection", ...]) -> str:
    """Plain text: a section header, then one `label: key` line per command.

    Takes `sections` (`command_registry.shortcut_rows`'s return) rather than
    a raw bindings dict, so it is pure over the same data the tree renders
    and needs no `QApplication`. **Always copies every row, never the
    filtered view**: the clipboard payload is "my shortcuts", and a filter is
    a way to look, not a selection.
    """
    lines: list[str] = []
    for section in sections:
        lines.append(section.title)
        for row in section.rows:
            key = command_registry.describe_keys(row.sequences) or "Unbound"
            lines.append(f"{_label_with_cycle_suffix(row)}: {key}")
    return "\n".join(lines)


class ShortcutsDialog(QDialog):
    """The Keyboard Shortcuts window: a filter box over a two-column tree.

    Takes a bindings dict rather than a window, so tests build
    `ShortcutsDialog(None, command_registry.defaults())` with no `MainWindow`
    needed, the same way `diagnostics.build_diagnostics_dialog` takes `None`.
    """

    def __init__(self, parent, bindings: command_registry.Bindings) -> None:
        super().__init__(parent)
        self.setWindowTitle("Keyboard Shortcuts")

        self._sections: tuple[command_registry.ShortcutSection, ...] = ()

        self._filter_edit = QLineEdit()
        self._filter_edit.setPlaceholderText(command_registry.FILTER_PLACEHOLDER)
        self._filter_edit.setClearButtonEnabled(True)
        self._filter_edit.textChanged.connect(self._apply_filter)

        self._tree = QTreeWidget()
        self._tree.setColumnCount(2)
        self._tree.setHeaderLabels(["Command", "Shortcut"])
        # `stretchLastSection` is `QHeaderView`'s own default and, being the
        # *last* section, overrides column 1's resize mode below regardless
        # of what it is set to: left on, a real shortcut like "Ctrl+Shift+X"
        # would still be stretched out to fill roughly half the tree, and
        # that width comes straight out of column 0's own share, crowding
        # the "(cycles with ...)" suffix badly.
        self._tree.header().setStretchLastSection(False)
        self._tree.header().setSectionResizeMode(0, QHeaderView.Stretch)
        # Every shortcut this program has is short text, so sizing column 1
        # to content gives column 0 the room back instead.
        self._tree.header().setSectionResizeMode(1, QHeaderView.ResizeToContents)

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        copy_button = buttons.addButton(
            "Copy to Clipboard", QDialogButtonBox.ActionRole
        )
        copy_button.clicked.connect(
            lambda: QApplication.clipboard().setText(shortcuts_text(self._sections))
        )
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.Close).clicked.connect(self.accept)

        layout = QVBoxLayout(self)
        layout.addWidget(self._filter_edit)
        layout.addWidget(self._tree)
        layout.addWidget(buttons)

        # Mandatory, not cosmetic: a QTreeWidget is a QAbstractScrollArea
        # with a small size hint, so skipping this opens a cramped window.
        self.resize(520, 620)

        self.refresh(bindings)

    def refresh(self, bindings: command_registry.Bindings) -> None:
        """Rebuild from a fresh bindings dict, keeping the filter intact.

        Saves the filter text before rebuilding and reapplies it after
        repopulating, because `SettingsDialog.reset_all_keybinds` drives
        `set_keybind` once per command, so one button press fires dozens of
        refreshes in a row. Without this the filter box would clear itself
        under the user's hands on every one of them.
        """
        filter_text = self._filter_edit.text()
        self._sections = command_registry.shortcut_rows(bindings)
        self._populate()
        self._apply_filter(filter_text)

    def _populate(self) -> None:
        self._tree.clear()
        disabled_brush = QBrush(
            self.palette().color(QPalette.Disabled, QPalette.Text)
        )
        for section in self._sections:
            section_item = QTreeWidgetItem([section.title, ""])
            self._tree.addTopLevelItem(section_item)
            section_item.setFlags(section_item.flags() & ~Qt.ItemIsSelectable)
            section_item.setExpanded(True)
            for row in section.rows:
                child = QTreeWidgetItem(
                    [_label_with_cycle_suffix(row),
                     command_registry.describe_keys(row.sequences) or "Unbound"]
                )
                if not command_registry.bound_keys(row.sequences):
                    child.setForeground(1, disabled_brush)
                section_item.addChild(child)
        self._tree.resizeColumnToContents(1)

    def _apply_filter(self, text: str) -> None:
        """Narrow the tree by `command_registry.row_matches`, the rule the
        Preferences Keybinds tab's filter uses too.

        Reads the rows the tree was built from rather than the items' text,
        so the two filters cannot drift apart. A row hides when it does not
        match; a section hides when every one of its rows does.
        """
        for i, section in enumerate(self._sections):
            section_item = self._tree.topLevelItem(i)
            section_visible = False
            for j, row in enumerate(section.rows):
                matches = command_registry.row_matches(text, section.title, row)
                section_item.child(j).setHidden(not matches)
                section_visible = section_visible or matches
            section_item.setHidden(not section_visible)
