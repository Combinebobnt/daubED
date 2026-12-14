"""Help > Find Command: a popup that finds any command by name and runs it.

**A view of the menu bar's own actions, not a surface with controls of its
own.** Each row is a `command_search.Entry` the window built from a real
`QAction`, and running one calls that action's `trigger()`, the same path a
menu click takes, so the macro recorder, an operation's own `can_open`
re-check and the live-tool rules behave exactly as they do from the menu.

**Greyed rows stay listed, with their reason.** A command that vanishes when
it cannot run is the one the user is most likely hunting for. Enter on one
does not run it: the popup stays open and the footer shows why.

**The run is deferred one event-loop turn and re-checked.** Deferred so an
operation's dialog opens after the popup has gone rather than from inside its
key handler; re-checked because `QAction.trigger()` on a disabled action still
emits `triggered`, and hiding the popup moves focus, which can change what is
enabled before the timer fires. The window owns that step
(`MainWindow.run_palette_command`).
"""

from __future__ import annotations

from PyQt5.QtCore import QEvent, QObject, QRect, QSize, Qt, QTimer
from PyQt5.QtGui import QColor, QFont, QPalette
from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
)

from daubed.ui import command_search

#: Rows shown before the list scrolls.
MAX_VISIBLE_ROWS = 12
#: The popup's width when the window has room for it.
POPUP_WIDTH = 600
#: The footer's text for a row whose command no longer exists.
GONE_REASON = "That command is no longer available."
FOOTER_HINT = "Enter runs  ·  Up/Down moves  ·  Esc closes"
#: How long a refusal stays in the footer after Enter on a greyed row.
REASON_FLASH_MS = 2500
_ENTRY_ROLE = Qt.UserRole
_NOTE_ROLE = Qt.UserRole + 1
_PAD = 6


def _blend(top: QColor, under: QColor, amount: float) -> QColor:
    """`amount` of `top` over `under`."""
    return QColor(
        round(top.red() * amount + under.red() * (1 - amount)),
        round(top.green() * amount + under.green() * (1 - amount)),
        round(top.blue() * amount + under.blue() * (1 - amount)),
    )


class _RowDelegate(QStyledItemDelegate):
    """Two lines per row: the label (matched characters bold) with its path
    and key at the right, then the reason, the matched keyword, or nothing."""

    def __init__(self, palette_popup) -> None:
        super().__init__(palette_popup)
        self._popup = palette_popup

    def sizeHint(self, option, index) -> QSize:
        height = option.fontMetrics.height()
        return QSize(option.rect.width(), 2 * height + 2 * _PAD)

    def paint(self, painter, option, index) -> None:
        entry: command_search.Entry = index.data(_ENTRY_ROLE)
        note: str = index.data(_NOTE_ROLE) or ""
        palette = option.palette
        selected = bool(option.state & QStyle.State_Selected)
        painter.save()
        if selected:
            painter.fillRect(option.rect, palette.color(QPalette.Highlight))
        group = QPalette.Active if entry.enabled else QPalette.Disabled
        role = QPalette.HighlightedText if selected else QPalette.Text
        main = palette.color(group, role)
        quiet = palette.color(QPalette.Disabled, role)
        if selected and not entry.enabled:
            # Most themes' disabled highlighted text is plain white, which
            # makes the first row look runnable exactly when it starts selected.
            main = _blend(palette.color(QPalette.HighlightedText),
                          palette.color(QPalette.Highlight), 0.55)
            quiet = main
        painter.setFont(option.font)
        metrics = painter.fontMetrics()
        line = metrics.height()
        rect = option.rect.adjusted(_PAD, _PAD, -_PAD, -_PAD)
        tick_width = metrics.horizontalAdvance("✓ ")
        top = QRect(rect.left() + tick_width, rect.top(), rect.width() - tick_width, line)

        right = "    ".join(part for part in (entry.path, ", ".join(entry.keys)) if part)
        # A pixel of slack: an exact fit can still elide on rounding.
        right_width = min(metrics.horizontalAdvance(right) + 2, top.width() // 2)
        painter.setPen(quiet)
        painter.drawText(
            QRect(top.right() - right_width, top.top(), right_width, line),
            Qt.AlignRight | Qt.AlignVCenter,
            metrics.elidedText(right, Qt.ElideLeft, right_width),
        )
        painter.setPen(main)
        if entry.checked:
            painter.drawText(
                QRect(rect.left(), rect.top(), tick_width, line), Qt.AlignVCenter, "✓"
            )
        self._paint_label(painter, option.font, top, right_width, entry.label)
        if note:
            painter.setPen(quiet if entry.enabled else main)
            second = QRect(top.left(), top.top() + line, top.width(), line)
            painter.drawText(
                second, Qt.AlignVCenter, metrics.elidedText(note, Qt.ElideRight, second.width())
            )
        painter.restore()

    def _paint_label(self, painter, font, rect: QRect, right_width: int, label: str) -> None:
        bold = QFont(font)
        bold.setBold(True)
        spans = command_search.match_spans(self._popup.query(), label)
        pieces, cursor = [], 0
        for start, end in spans:
            pieces.append((label[cursor:start], False))
            pieces.append((label[start:end], True))
            cursor = end
        pieces.append((label[cursor:], False))
        x = rect.left()
        limit = rect.right() - right_width - _PAD
        for text, is_bold in pieces:
            if not text:
                continue
            painter.setFont(bold if is_bold else font)
            width = painter.fontMetrics().horizontalAdvance(text)
            if x + width > limit:
                text = painter.fontMetrics().elidedText(text, Qt.ElideRight, max(0, limit - x))
                width = limit - x
            painter.drawText(QRect(x, rect.top(), max(0, width), rect.height()),
                             Qt.AlignVCenter, text)
            x += width
            if x >= limit:
                break
        painter.setFont(font)


class _SwallowDoubleClick(QObject):
    """Eats the second press of a double-click on a row: the popup is gone by
    then, so it would land on whatever was under it (with the Brush active,
    a dab of paint). Removes itself after the double-click interval."""

    _live = None

    @classmethod
    def install(cls) -> None:
        app = QApplication.instance()
        if app is None or cls._live is not None:
            return
        cls._live = cls(app)
        app.installEventFilter(cls._live)
        QTimer.singleShot(app.doubleClickInterval(), cls._remove)

    @classmethod
    def _remove(cls) -> None:
        live, cls._live = cls._live, None
        if live is not None:
            QApplication.instance().removeEventFilter(live)
            live.deleteLater()

    def eventFilter(self, watched, event) -> bool:
        return event.type() in _MOUSE_PRESSES


_MOUSE_PRESSES = (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick, QEvent.MouseButtonRelease)


class CommandPalette(QFrame):
    """The popup. `window` supplies `palette_entries()`,
    `recent_palette_commands()` and `run_palette_command(id)`."""

    def __init__(self, window) -> None:
        super().__init__(window, Qt.Popup)
        self.setObjectName("commandPalette")
        self.setFrameShape(QFrame.StyledPanel)
        self._window = window
        self._entries: list[command_search.Entry] = []
        self.edit = QLineEdit(self)
        self.edit.setObjectName("commandPaletteQuery")
        self.edit.setPlaceholderText("Type a command name")
        self.edit.setClearButtonEnabled(True)
        self.list = QListWidget(self)
        self.list.setObjectName("commandPaletteList")
        self.list.setItemDelegate(_RowDelegate(self))
        self.list.setUniformItemSizes(True)
        self.list.setFocusPolicy(Qt.NoFocus)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        # Clicks only: on a single-click-activation desktop one release also
        # emits `itemActivated`, which would run the command twice.
        self.list.itemClicked.connect(lambda _item: self.run_selected(clicked=True))
        self.footer = QLabel(FOOTER_HINT, self)
        self.footer.setObjectName("commandPaletteFooter")
        self.footer.setEnabled(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(_PAD, _PAD, _PAD, _PAD)
        layout.setSpacing(_PAD)
        layout.addWidget(self.edit)
        layout.addWidget(self.list)
        layout.addWidget(self.footer)
        self.edit.textChanged.connect(self._refilter)
        self.edit.installEventFilter(self)
        self._flash = QTimer(self)
        self._flash.setSingleShot(True)
        self._flash.timeout.connect(self._restore_footer)

    def query(self) -> str:
        return self.edit.text()

    def visible_entries(self) -> list[command_search.Entry]:
        return [self.list.item(row).data(_ENTRY_ROLE) for row in range(self.list.count())]

    def selected_entry(self) -> command_search.Entry | None:
        item = self.list.currentItem()
        return None if item is None else item.data(_ENTRY_ROLE)

    def open(self) -> None:
        """Rebuild the rows from the window and show, query cleared."""
        self._entries = self._window.palette_entries()
        self._restore_footer()
        self.edit.blockSignals(True)
        self.edit.clear()
        self.edit.blockSignals(False)
        self._refilter()
        self._place()
        self.show()
        self.raise_()
        self.activateWindow()
        self.edit.setFocus(Qt.PopupFocusReason)

    def _fit_height(self) -> None:
        """As many rows tall as there are, up to `MAX_VISIBLE_ROWS`."""
        row = self.list.sizeHintForRow(0) if self.list.count() else 0
        if row <= 0:
            row = 2 * self.fontMetrics().height() + 2 * _PAD
        rows = max(1, min(MAX_VISIBLE_ROWS, self.list.count()))
        self.list.setFixedHeight(rows * row + 2 * self.list.frameWidth())
        self.adjustSize()

    def _place(self) -> None:
        window = self._window
        width = max(200, min(POPUP_WIDTH, window.width() - 4 * _PAD))
        self.setFixedWidth(width)
        self._fit_height()
        bar = window.menuBar()
        origin = window.mapToGlobal(window.rect().topLeft())
        top = bar.mapToGlobal(bar.rect().bottomLeft()).y() + 2
        self.move(origin.x() + (window.width() - width) // 2, top)

    def _refilter(self) -> None:
        query = self.query()
        ranked = command_search.rank(
            query, self._entries, self._window.recent_palette_commands()
        )
        self.list.clear()
        for entry in ranked:
            item = QListWidgetItem(entry.label)
            item.setData(_ENTRY_ROLE, entry)
            note = entry.reason if not entry.enabled else ""
            if not note:
                keyword = command_search.matched_keyword(query, entry)
                note = f"Also known as: {keyword}" if keyword else ""
            item.setData(_NOTE_ROLE, note)
            # A greyed row's reason can be longer than its line.
            item.setToolTip(entry.reason or entry.tip)
            self.list.addItem(item)
        if self.list.count():
            self.list.setCurrentRow(0)
        self._fit_height()

    def run_selected(self, *, clicked: bool = False) -> None:
        if not self.isVisible():
            return
        entry = self.selected_entry()
        if entry is None:
            return
        if not entry.enabled:
            self._flash_reason(entry.reason)
            return
        if not self._window.run_palette_command(entry.id):
            # Greyed since the rows were built, or gone.
            self._flash_reason(self._window.command_refusal(entry.id) or GONE_REASON)
            return
        self.hide()
        if clicked:
            _SwallowDoubleClick.install()

    def _flash_reason(self, reason: str) -> None:
        self.footer.setText(reason)
        self.footer.setEnabled(True)
        self._flash.start(REASON_FLASH_MS)

    def _restore_footer(self) -> None:
        self.footer.setText(FOOTER_HINT)
        self.footer.setEnabled(False)

    def _move(self, step: int) -> None:
        count = self.list.count()
        if not count:
            return
        row = max(0, min(count - 1, self.list.currentRow() + step))
        self.list.setCurrentRow(row)

    def eventFilter(self, watched, event) -> bool:
        if watched is self.edit and event.type() == QEvent.KeyPress:
            key = event.key()
            page = MAX_VISIBLE_ROWS - 1
            steps = {Qt.Key_Up: -1, Qt.Key_Down: 1, Qt.Key_PageUp: -page, Qt.Key_PageDown: page}
            if key in steps:
                self._move(steps[key])
                return True
            if key in (Qt.Key_Return, Qt.Key_Enter):
                self.run_selected()
                return True
            if key == Qt.Key_Escape:
                self.hide()
                return True
        return super().eventFilter(watched, event)
