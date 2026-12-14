"""Image > Sprite Check: a dock listing likely mistakes in the active layer.

**A view of a `Report`, never of a document.** The window runs
`core/sprite_check.py`'s `check`, hands the result to `set_report`, draws the
marks on the canvas and commits every Fix through its normal edit path; this
dock only shows rows and says what the user asked for, through
`rule_toggled`, `finding_selected`, `finding_activated`, `fix_requested` and
`check_requested`. As a member of the window's `panels` it receives
`set_document` and declares `document_changed`, both inert, the arrangement
`PalettePreviewDock` keeps.

**One row per rule, always**, in `RULES` order, each with the checkbox that
switches it on or off, so the switches stay reachable with nothing open. A
rule's row reads its count, "clean", "skipped" or "off", and lists its
findings under it, the first `LIST_CAP` of them, then "...and N more". A rule
whose stray pieces read as deliberate spatter gets one note row instead, with
nothing to select or fix.

**A re-check keeps the user's place**: the selected finding (matched by rule
and rectangle, since every check makes new `Finding` objects), the scroll
position and which rules are collapsed.

**Fix and Fix all grey out while the list may be stale.** The window calls
`note_edit` after every change it hears of, and only a new report lights them
again; the window checks `Report.is_current` again on the click, so a missed
notice can grey a button late but never write stale rows. Over the size the
window checks by itself, `show_out_of_date` says so and enables Check Now.
"""

from __future__ import annotations

from PyQt5.QtCore import QEvent, Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QDockWidget,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from daubed.core import sprite_check

SPRITE_CHECK_OBJECT_NAME = "sprite-check"

HINT_TEXT = "Double-click a finding to go to it."
STALE_TEXT = "Out of date. Press Check Now to check this layer again."
STALE_TIP = "Out of date: check again."
NO_FINDING_TIP = "Select a finding to fix it."
NO_FIXABLE_TIP = "None of these has a Fix."
CHECK_NOW_TIP = "Check the layer as it is now."
CHECK_NOW_IDLE_TIP = "The list is up to date: it checks again by itself after each edit."
RULE_TIP = "Untick to stop checking for these."

#: Which column holds what.
_TEXT, _BUTTON = 0, 1
#: `Qt.UserRole` holds the row's `Finding`; this one a rule row's id.
_RULE_ROLE = Qt.UserRole + 1


class SpriteCheckDock(QDockWidget):
    """The Sprite Check list, its Fix buttons and Check Now."""

    #: Declared so the window wires every panel the same way. Never emitted.
    document_changed = pyqtSignal()
    #: A rule's checkbox: `(rule id, on)`.
    rule_toggled = pyqtSignal(str, bool)
    #: The selected finding, or None when no finding row is selected.
    finding_selected = pyqtSignal(object)
    #: A finding row double-clicked or given Enter.
    finding_activated = pyqtSignal(object)
    #: `(rule id, finding)`; the finding is None for the rule's Fix all.
    fix_requested = pyqtSignal(str, object)
    check_requested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__("Sprite Check", parent)
        self.setObjectName(SPRITE_CHECK_OBJECT_NAME)
        self._report: sprite_check.Report | None = None
        self._switches: dict[str, bool] = {}
        self._fresh = False
        self._out_of_date = False
        self._collapsed: set[str] = set()
        self._rebuilding = False
        self._rule_items: dict[str, QTreeWidgetItem] = {}
        self.fix_all_buttons: dict[str, QPushButton] = {}

        contents = QWidget()
        body = QVBoxLayout(contents)
        self.headline = QLabel()
        self.headline.setObjectName("spriteCheckHeadline")
        self.headline.setWordWrap(True)
        body.addWidget(self.headline)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(2)
        self.tree.setHeaderHidden(True)
        self.tree.setUniformRowHeights(True)
        header = self.tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(_TEXT, QHeaderView.Stretch)
        header.setSectionResizeMode(_BUTTON, QHeaderView.ResizeToContents)
        self.tree.itemChanged.connect(self._on_item_changed)
        self.tree.itemSelectionChanged.connect(self._on_selection_changed)
        self.tree.itemDoubleClicked.connect(self._on_double_clicked)
        self.tree.itemCollapsed.connect(lambda item: self._note_expanded(item, False))
        self.tree.itemExpanded.connect(lambda item: self._note_expanded(item, True))
        self.tree.installEventFilter(self)
        body.addWidget(self.tree, 1)

        self.stale_label = QLabel(STALE_TEXT)
        self.stale_label.setObjectName("spriteCheckStale")
        self.stale_label.setWordWrap(True)
        self.stale_label.hide()
        body.addWidget(self.stale_label)

        self.hint = QLabel(HINT_TEXT)
        self.hint.setWordWrap(True)
        body.addWidget(self.hint)

        buttons = QHBoxLayout()
        # No mnemonics: these share the window's Alt keys, and File owns Alt+F.
        self.fix_button = QPushButton("Fix")
        self.fix_button.clicked.connect(self._fix_clicked)
        self.check_button = QPushButton("Check Now")
        self.check_button.clicked.connect(self.check_requested)
        for button in (self.fix_button, self.check_button):
            # A click leaves focus where it was, so tool keys keep reaching the canvas.
            button.setFocusPolicy(Qt.NoFocus)
            buttons.addWidget(button)
        buttons.addStretch(1)
        body.addLayout(buttons)
        self.setWidget(contents)
        self._rebuild()

    # ------------------------------------------------------------------
    # What the window hands in
    # ------------------------------------------------------------------

    def set_document(self, _document) -> None:
        """Inert: the window hands over a `Report` instead."""

    @property
    def report(self) -> sprite_check.Report | None:
        return self._report

    @property
    def switches(self) -> dict[str, bool]:
        return dict(self._switches)

    def set_switches(self, switches) -> None:
        self._switches = dict(switches)
        self._rebuild()

    def set_report(self, report: sprite_check.Report) -> None:
        """Show `report`, which describes the layer as it is now."""
        self._report = report
        self._fresh = True
        self._out_of_date = False
        self._rebuild()

    def clear_report(self) -> None:
        """Show no rows' findings and no headline until the next report."""
        self._report = None
        self._fresh = False
        self._rebuild()

    def note_edit(self) -> None:
        """Something the report read may have changed: grey the Fixes until
        the next report arrives."""
        if self._fresh:
            self._fresh = False
            self._sync_buttons()

    def show_out_of_date(self) -> None:
        """The layer is too big to check after every edit: keep the rows,
        say they may be stale, and offer Check Now."""
        self._fresh = False
        self._out_of_date = True
        self._sync_buttons()

    @property
    def is_out_of_date(self) -> bool:
        return self._out_of_date

    @property
    def current_finding(self) -> sprite_check.Finding | None:
        item = self.tree.currentItem()
        if item is None or not item.isSelected():
            return None
        return item.data(_TEXT, Qt.UserRole)

    def rule_item(self, rule_id: str) -> QTreeWidgetItem:
        return self._rule_items[rule_id]

    def select_finding(self, finding) -> bool:
        """Make the row showing `finding` (by rule and rectangle) current."""
        item = self._find_item(finding.rule, finding.rect)
        if item is None:
            return False
        self.tree.setCurrentItem(item)
        return True

    # ------------------------------------------------------------------
    # Rows
    # ------------------------------------------------------------------

    def _rebuild(self) -> None:
        """Every row from the report and the switches, keeping the selected
        finding, the scroll position and the collapsed rules."""
        kept = self.current_finding
        scroll = self.tree.verticalScrollBar().value()
        self._rebuilding = True
        try:
            self.tree.clear()
            self._rule_items.clear()
            self.fix_all_buttons.clear()
            report = self._report
            for rule in sprite_check.RULES:
                result = None if report is None else report.result(rule.id)
                self._add_rule(rule, result)
            self.headline.setText("" if report is None else report.headline)
            self.headline.setVisible(report is not None)
            restored = None
            if kept is not None:
                restored = self._find_item(kept.rule, kept.rect)
            if restored is not None:
                self.tree.setCurrentItem(restored)
            else:
                self.tree.setCurrentItem(None)
                self.tree.clearSelection()
            self.tree.verticalScrollBar().setValue(scroll)
        finally:
            self._rebuilding = False
        self._sync_buttons()
        self.finding_selected.emit(self.current_finding)

    def _add_rule(self, rule, result) -> None:
        on = sprite_check.rule_enabled(rule, self._switches)
        item = QTreeWidgetItem(self.tree)
        item.setData(_TEXT, _RULE_ROLE, rule.id)
        item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
        item.setCheckState(_TEXT, Qt.Checked if on else Qt.Unchecked)
        item.setText(_TEXT, self._rule_text(rule, result, on))
        item.setToolTip(_TEXT, f"{item.text(_TEXT)}. {RULE_TIP}")
        self._rule_items[rule.id] = item
        if result is not None and on and result.enabled:
            if result.is_summary:
                self._add_note(item, result.note)
            for finding in result.listed:
                child = QTreeWidgetItem(item)
                child.setFirstColumnSpanned(True)
                child.setText(_TEXT, f"{finding.severity.value}: {finding.message}")
                child.setToolTip(_TEXT, finding.message if finding.fixable else
                                 f"{finding.message}. {finding.tip}")
                child.setData(_TEXT, Qt.UserRole, finding)
                child.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            if result.more_line:
                self._add_note(item, result.more_line)
            if rule.fix is not None and result.findings:
                button = QPushButton("Fix all")
                button.setFocusPolicy(Qt.NoFocus)
                button.clicked.connect(
                    lambda _c=False, rid=rule.id: self.fix_requested.emit(rid, None)
                )
                self.tree.setItemWidget(item, _BUTTON, button)
                self.fix_all_buttons[rule.id] = button
        item.setExpanded(rule.id not in self._collapsed)

    @staticmethod
    def _rule_text(rule, result, on: bool) -> str:
        if not on:
            return f"{rule.label} (off)"
        if result is None or not result.enabled:
            return rule.label
        if result.skipped:
            return f"{rule.label} ({result.note})"
        if result.total == 0:
            return f"{rule.label} (clean)"
        return f"{rule.label} ({result.total})"

    @staticmethod
    def _add_note(parent: QTreeWidgetItem, text: str) -> None:
        note = QTreeWidgetItem(parent)
        note.setFirstColumnSpanned(True)
        note.setText(_TEXT, text)
        note.setToolTip(_TEXT, text)
        note.setFlags(Qt.ItemIsEnabled)

    def _find_item(self, rule_id: str, rect) -> QTreeWidgetItem | None:
        parent = self._rule_items.get(rule_id)
        if parent is None:
            return None
        for row in range(parent.childCount()):
            child = parent.child(row)
            finding = child.data(_TEXT, Qt.UserRole)
            if finding is not None and finding.rect == rect:
                return child
        return None

    # ------------------------------------------------------------------
    # Buttons
    # ------------------------------------------------------------------

    def _sync_buttons(self) -> None:
        self.stale_label.setVisible(self._out_of_date)
        self.check_button.setEnabled(self._out_of_date)
        self.check_button.setToolTip(CHECK_NOW_TIP if self._out_of_date else CHECK_NOW_IDLE_TIP)
        finding = self.current_finding
        if not self._fresh:
            self._grey(self.fix_button, STALE_TIP)
        elif finding is None:
            self._grey(self.fix_button, NO_FINDING_TIP)
        elif not finding.fixable:
            self._grey(self.fix_button, finding.tip)
        else:
            rule = sprite_check.RULES_BY_ID[finding.rule]
            self.fix_button.setEnabled(True)
            self.fix_button.setToolTip(f"{rule.fix}. One step, undone with Undo.")
        report = self._report
        for rule_id, button in self.fix_all_buttons.items():
            result = None if report is None else report.result(rule_id)
            fixable = () if result is None else result.fixable
            if not self._fresh:
                self._grey(button, STALE_TIP)
            elif not fixable:
                self._grey(button, NO_FIXABLE_TIP)
            else:
                rule = sprite_check.RULES_BY_ID[rule_id]
                button.setEnabled(True)
                button.setToolTip(
                    f"{rule.fix}, all {len(fixable)} at once. One step, undone with Undo."
                )

    @staticmethod
    def _grey(button: QPushButton, tip: str) -> None:
        button.setEnabled(False)
        button.setToolTip(tip)

    def _fix_clicked(self) -> None:
        finding = self.current_finding
        if finding is not None:
            self.fix_requested.emit(finding.rule, finding)

    # ------------------------------------------------------------------
    # Tree signals
    # ------------------------------------------------------------------

    def _on_item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if self._rebuilding or column != _TEXT:
            return
        rule_id = item.data(_TEXT, _RULE_ROLE)
        if rule_id is None:
            return
        on = item.checkState(_TEXT) == Qt.Checked
        rule = sprite_check.RULES_BY_ID[rule_id]
        if on == sprite_check.rule_enabled(rule, self._switches):
            return
        self._switches[rule_id] = on
        # In place: clearing the tree here would delete the item mid-signal.
        self._rebuilding = True
        try:
            item.setText(_TEXT, self._rule_text(rule, None, on))
            item.setToolTip(_TEXT, f"{item.text(_TEXT)}. {RULE_TIP}")
            if not on:
                item.takeChildren()
                self.tree.removeItemWidget(item, _BUTTON)
                self.fix_all_buttons.pop(rule_id, None)
        finally:
            self._rebuilding = False
        self._sync_buttons()
        self.finding_selected.emit(self.current_finding)
        self.rule_toggled.emit(rule_id, on)

    def _on_selection_changed(self) -> None:
        if self._rebuilding:
            return
        self._sync_buttons()
        self.finding_selected.emit(self.current_finding)

    def _on_double_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        finding = item.data(_TEXT, Qt.UserRole)
        if finding is not None:
            self.finding_activated.emit(finding)

    def _note_expanded(self, item: QTreeWidgetItem, expanded: bool) -> None:
        rule_id = item.data(_TEXT, _RULE_ROLE)
        if rule_id is None or self._rebuilding:
            return
        if expanded:
            self._collapsed.discard(rule_id)
        else:
            self._collapsed.add(rule_id)

    def eventFilter(self, watched, event) -> bool:
        if (
            watched is self.tree
            and event.type() == QEvent.KeyPress
            and event.key() in (Qt.Key_Return, Qt.Key_Enter)
        ):
            finding = self.current_finding
            if finding is not None:
                self.finding_activated.emit(finding)
                return True
        return super().eventFilter(watched, event)


__all__ = [
    "HINT_TEXT",
    "SPRITE_CHECK_OBJECT_NAME",
    "STALE_TEXT",
    "STALE_TIP",
    "SpriteCheckDock",
]
