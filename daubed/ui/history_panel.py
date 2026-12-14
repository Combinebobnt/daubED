"""The History dock: the undo stack, as a list you can click back into.

**A view over `HistoryStack`, not a second model.** The panel reads
`undo_items()` and `redo_items()` and never mutates either: clicking a row asks
the window to undo or redo its way there, and the window's own `undo`/`redo`
already cancel a live stroke and refresh everything a history item can have
moved. A panel that reached past them would be a second implementation of
rewinding, and the two would disagree about the half of the program that is not
the pixels.

**The redo list is a stack, so it is displayed reversed.** `redo_items()[-1]`
is the step immediately after the current position; printed in stack order the
future would read backwards, which is worse than not showing it.

**Undone steps are dimmed rather than disabled.** A disabled row in Qt cannot
be selected, and clicking forward into the future is exactly what the list is
for - so the future is drawn in the disabled text colour while staying live.

**Eviction is said out loud.** The stack silently drops its oldest items at
512 MiB or 500 entries. A list that quietly lost its oldest rows would read as
a bug, so the base row says so whenever the stack reports `evicted`.
"""

from __future__ import annotations

from PyQt5.QtCore import QEvent, Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QAction,
    QDockWidget,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)

#: Restored layouts are matched by object name, so this is not cosmetic.
HISTORY_PANEL_OBJECT_NAME = "HistoryPanel"

#: Narrow: the rows are short operation names, and this dock shares a column
#: with Layers.
DEFAULT_WIDTH_IN_FONT_HEIGHTS = 7.5

#: History's share of the column's height, Layers taking the rest. The smaller
#: of the two: a list of past steps is glanced at, the layer stack is worked in.
DEFAULT_COLUMN_SHARE = 1 / 3

#: The bottom row of the list, meaning "before any recorded edit".
BASE_ROW_TEXT = "Open"

#: What the base row says once the stack has discarded something. Not an error:
#: the document is still editable, it just can no longer be undone all the way
#: back, which is the one thing a list of steps must not imply it can do.
BASE_ROW_EVICTED_TEXT = "Earlier edits discarded"

BASE_ROW_EVICTED_TIP = (
    "The undo history reached its size limit and the oldest steps were "
    "dropped, so this document cannot be rewound all the way back to the file "
    "it was opened from."
)


class _HistoryList(QListWidget):
    """The rows, ignoring a right-press.

    A right-press on a row would make it current before any context menu
    fires, and making a row current is a rewind: a right-click on an older or
    an undone row would undo or redo the document under the menu."""

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.RightButton:
            event.accept()
            return
        super().mousePressEvent(event)


class HistoryPanel(QDockWidget):
    """The undo stack. Receives a document; never loads or owns one."""

    #: Rewind or replay to this position: 0 is the base row, n is after n
    #: recorded edits. The window turns it into repeated undo/redo calls.
    rewind_requested = pyqtSignal(int)

    #: The context menu's Transfer Steps; the window opens the dialog.
    transfer_requested = pyqtSignal()

    #: Declared so the window can wire every panel the same way, and left
    #: unemitted: the panel asks for a rewind rather than performing one.
    document_changed = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__("History", parent)
        self.setObjectName(HISTORY_PANEL_OBJECT_NAME)

        self._document = None
        # Guards the model-to-view rebuild against the view's own signals.
        # Without it, repopulating the list looks exactly like a user clicking
        # each row in turn, and each of those clicks would be a rewind.
        self._rebuilding = False

        self.list = _HistoryList()
        self.list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list.currentRowChanged.connect(self._on_row_selected)
        self.transfer_action = QAction("&Transfer Steps...", self.list)
        self.transfer_action.setStatusTip(
            "Pick adjustments and effects from this history and run them on other images."
        )
        self.transfer_action.triggered.connect(self.transfer_requested)
        self.list.addAction(self.transfer_action)
        self.list.setContextMenuPolicy(Qt.ActionsContextMenu)

        self.note = QLabel()
        self.note.setWordWrap(True)

        body = QVBoxLayout()
        body.addWidget(self.list)
        body.addWidget(self.note)

        contents = QWidget()
        contents.setLayout(body)
        self.setWidget(contents)

        self.set_document(None)

    # ------------------------------------------------------------------
    # Document
    # ------------------------------------------------------------------

    @property
    def document(self):
        return self._document

    def set_document(self, document) -> None:
        self._document = document
        self.refresh()

    def changeEvent(self, event) -> None:
        """Rebuild the list on a palette change.

        `_dim` hands a `QBrush` to `item.setForeground`, and Qt **captures
        it onto the item at insert time** rather than re-resolving it later,
        so without this, every already-dimmed row keeps painting its
        old-theme grey after a live theme switch. `refresh()` is already a
        guarded wholesale rebuild, so this is the cheap fix rather than a
        second, narrower one.
        """
        super().changeEvent(event)
        if event.type() == QEvent.PaletteChange:
            self.refresh()

    @property
    def position(self) -> int:
        """How many recorded edits are currently applied."""
        if self._document is None:
            return 0
        return len(self._document.history.undo_items())

    def refresh(self) -> None:
        """Rebuild from the stack.

        Rebuilt wholesale rather than patched, for the reason the Layers panel
        is: there is then no second copy of the stack's order to fall out of
        step with it.
        """
        self._rebuilding = True
        try:
            self.list.clear()
            document = self._document
            self.transfer_action.setEnabled(document is not None)
            if document is None:
                self.note.setText("No image open.")
                return

            history = document.history
            self._add_base_row(history)
            for item in history.undo_items():
                self.list.addItem(QListWidgetItem(item.description))
            future_from = self.list.count()
            for item in reversed(history.redo_items()):
                self.list.addItem(QListWidgetItem(item.description))

            for row in range(future_from, self.list.count()):
                self._dim(self.list.item(row))

            self.list.setCurrentRow(self.position)
            self.note.setText(
                "" if history.can_undo or history.can_redo else "Nothing to undo yet."
            )
        finally:
            self._rebuilding = False

    def _add_base_row(self, history) -> None:
        # Not `permanently_dirty`: save, undo, draw sets that with every step
        # still undoable, and eviction short of the saved point leaves it unset.
        evicted = history.evicted
        item = QListWidgetItem(
            BASE_ROW_EVICTED_TEXT if evicted else BASE_ROW_TEXT
        )
        if evicted:
            item.setToolTip(BASE_ROW_EVICTED_TIP)
            item.setStatusTip(BASE_ROW_EVICTED_TIP)
            # Not selectable, because there is nothing to go back to: the
            # steps that would have taken the document there are gone.
            item.setFlags(item.flags() & ~Qt.ItemIsSelectable)
        self.list.addItem(item)

    def _dim(self, item: QListWidgetItem) -> None:
        """Draw an undone step in the disabled text colour, still clickable.

        The colour comes from the palette rather than being a constant, so it
        follows the desktop theme the way the rest of the chrome does.
        """
        from PyQt5.QtGui import QPalette

        item.setForeground(
            self.palette().brush(QPalette.Disabled, QPalette.Text)
        )

    # ------------------------------------------------------------------
    # Rewinding
    # ------------------------------------------------------------------

    def _on_row_selected(self, row: int) -> None:
        if self._rebuilding or self._document is None or row < 0:
            return
        if row != self.position:
            self.rewind_requested.emit(row)
