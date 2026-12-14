"""The editor for a `PoolOption`: a short scrolling list of weighted entries,
with controls to add more.

**One list on screen, not two.** The value holds an index half and a colour
half, but the field shows only the one the open document uses (`set_kind`),
so the dialog stays within its height budget however the pool is filled.
The hidden half is kept and emitted unchanged.

**Swatches are painted, never styled.** A stylesheet background overrides the
disabled palette, so a styled swatch would look live in a greyed dialog. An
alpha-0 index draws over the transparency checkerboard, and an index past
the open palette's end draws as a crossed-out swatch, with a note under the
list saying those entries are skipped.
"""

from __future__ import annotations

from PyQt5.QtCore import QRectF, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QPainter, QPalette, QPen
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from daubed.core.options import MAX_POOL_ENTRIES, MIN_POOL_ENTRIES, POOL_HALVES, POOL_WEIGHT_RANGE
from daubed.ops.scatter import usable_indices
from daubed.ui.colour_dialog import ask_colour
from daubed.ui.option_fields import OptionSpinBox

#: How many rows the list shows before it scrolls.
VISIBLE_ROWS = 5

SWATCH_SIZE = 16

REMOVE_TIP = "Remove this entry"
LAST_ENTRY_REASON = "The pool needs at least one entry."
FULL_REASON = f"The pool holds at most {MAX_POOL_ENTRIES} entries."
WEIGHT_TIP = "How often this entry is picked, relative to the others."
ADD_RUN_TIP = (
    "Add every index from the first to the last, at weight 1."
    " Set both to the same index to add just that one."
)
ADD_COLOUR_TIP = "Pick a colour to add at weight 1."


def skipped_note(count: int) -> str:
    """The note for `count` index entries past the open palette's end."""
    if count == 1:
        return "1 entry is past this palette's end and is skipped."
    return f"{count} entries are past this palette's end and are skipped."


def truncated_note(added: int) -> str:
    return f"Only {added} of that run fitted: the pool holds at most {MAX_POOL_ENTRIES}."


class PoolSwatch(QWidget):
    """One entry's colour, painted. `rgba` None draws the out-of-range mark."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.rgba: tuple[int, int, int, int] | None = (0, 0, 0, 255)
        self.setFixedSize(SWATCH_SIZE, SWATCH_SIZE)

    def set_rgba(self, rgba) -> None:
        self.rgba = None if rgba is None else tuple(int(c) for c in rgba)
        self.update()

    def paintEvent(self, _event) -> None:
        # Imported here: the canvas module is heavy and only painting needs it.
        from daubed.ui.canvas_widget import checker_pixmap

        painter = QPainter(self)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        enabled = self.isEnabled()
        frame = self.palette().color(QPalette.Mid if enabled else QPalette.Midlight)
        if self.rgba is None:
            painter.fillRect(rect, self.palette().window())
            painter.setPen(QPen(QColor(200, 40, 40) if enabled else frame, 1.5))
            painter.drawLine(rect.topLeft(), rect.bottomRight())
            painter.drawLine(rect.topRight(), rect.bottomLeft())
        else:
            painter.fillRect(rect, QBrush(checker_pixmap()))
            red, green, blue, alpha = self.rgba
            if not enabled:
                alpha = alpha // 3
            painter.fillRect(rect, QColor(red, green, blue, alpha))
        painter.setPen(QPen(frame, 1))
        painter.drawRect(rect)
        painter.end()


class _PoolRow(QWidget):
    """Swatch, label, weight box and remove button for one entry."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 1, 2, 1)
        self.swatch = PoolSwatch()
        self.label = QLabel()
        self.weight = OptionSpinBox()
        low, high = POOL_WEIGHT_RANGE
        self.weight.setRange(low, high)
        self.weight.setKeyboardTracking(False)
        self.weight.setToolTip(WEIGHT_TIP)
        self.weight.setAccessibleName("Weight")
        self.remove = QToolButton()
        self.remove.setText("×")
        self.remove.setAccessibleName("Remove")
        layout.addWidget(self.swatch)
        layout.addWidget(self.label, 1)
        layout.addWidget(self.weight)
        layout.addWidget(self.remove)


class PoolField(QWidget):
    """A `PoolOption`'s whole editor. Emits `pool_changed` with the whole
    two-half dict on every edit; `show_value` emits nothing."""

    pool_changed = pyqtSignal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._value: dict = {half: () for half in POOL_HALVES}
        self._indexed = False
        self._palette = None
        self._rows: list[_PoolRow] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self._list = QWidget()
        self._list_layout = QVBoxLayout(self._list)
        self._list_layout.setContentsMargins(0, 0, 0, 0)
        self._list_layout.setSpacing(0)
        self._list_layout.addStretch(1)
        self.scroll = QScrollArea()
        self.scroll.setWidget(self._list)
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setFrameShape(QFrame.StyledPanel)
        row_height = _PoolRow().sizeHint().height()
        self.scroll.setFixedHeight(row_height * VISIBLE_ROWS + 2 * self.scroll.frameWidth())
        outer.addWidget(self.scroll)

        # Index half: a run of indices, where a single index is a run of one.
        self.index_controls = QWidget()
        index_row = QHBoxLayout(self.index_controls)
        index_row.setContentsMargins(0, 0, 0, 0)
        self.run_start = _index_box("First index to add")
        self.run_end = _index_box("Last index to add")
        self.add_run_button = QPushButton("Add")
        index_row.addWidget(self.run_start)
        index_row.addWidget(QLabel("to"))
        index_row.addWidget(self.run_end)
        index_row.addWidget(self.add_run_button)
        index_row.addStretch(1)
        self.add_run_button.clicked.connect(self._add_run)
        outer.addWidget(self.index_controls)

        # Colour half: the colour dialog.
        self.colour_controls = QWidget()
        colour_row = QHBoxLayout(self.colour_controls)
        colour_row.setContentsMargins(0, 0, 0, 0)
        self.add_colour_button = QPushButton("Add colour...")
        colour_row.addWidget(self.add_colour_button)
        colour_row.addStretch(1)
        self.add_colour_button.clicked.connect(self._add_colour)
        outer.addWidget(self.colour_controls)

        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        outer.addWidget(self.note)
        self._run_note = ""
        self._show_half()

    @property
    def half(self) -> str:
        """Which half the field shows: `"indices"` or `"colours"`."""
        return "indices" if self._indexed else "colours"

    def value(self) -> dict:
        return dict(self._value)

    def show_value(self, value) -> None:
        self._value = {half: tuple(value[half]) for half in POOL_HALVES}
        self._run_note = ""
        self._rebuild()

    def set_kind(self, indexed: bool, palette=None) -> None:
        """Show the index half (with `palette` for the swatches) or the colour
        half. With no document the caller passes `False`."""
        self._indexed = bool(indexed) and palette is not None
        self._palette = palette if self._indexed else None
        self._run_note = ""
        self._show_half()

    def _show_half(self) -> None:
        self.index_controls.setVisible(self._indexed)
        self.colour_controls.setVisible(not self._indexed)
        self._rebuild()

    def _entries(self) -> tuple:
        return self._value[self.half]

    def _set_entries(self, entries) -> None:
        self._value = {**self._value, self.half: tuple(entries)}
        self.pool_changed.emit(self.value())

    def _rebuild(self) -> None:
        entries = self._entries()
        while len(self._rows) < len(entries):
            row = _PoolRow()
            number = len(self._rows)
            row.weight.valueChanged.connect(lambda w, n=number: self._set_weight(n, w))
            row.remove.clicked.connect(lambda _checked=False, n=number: self._remove(n))
            self._list_layout.insertWidget(number, row)
            self._rows.append(row)
        while len(self._rows) > len(entries):
            row = self._rows.pop()
            self._list_layout.removeWidget(row)
            row.setParent(None)
            row.deleteLater()
        usable = set(usable_indices(self._value, self._palette)) if self._indexed else set()
        skipped = 0
        for row, (value, weight) in zip(self._rows, entries):
            row.weight.blockSignals(True)
            row.weight.setValue(int(weight))
            row.weight.blockSignals(False)
            if self._indexed:
                in_range = (value, weight) in usable
                skipped += not in_range
                row.label.setText(f"Index {value}")
                row.swatch.set_rgba(
                    tuple(int(c) for c in self._palette.entries[value]) if in_range else None
                )
                row.swatch.setToolTip("" if in_range else "Past this palette's end: skipped")
            else:
                red, green, blue = value
                row.label.setText(f"#{red:02X}{green:02X}{blue:02X}")
                row.swatch.set_rgba((red, green, blue, 255))
                row.swatch.setToolTip("")
            only = len(entries) <= MIN_POOL_ENTRIES
            row.remove.setEnabled(not only)
            row.remove.setToolTip(LAST_ENTRY_REASON if only else REMOVE_TIP)
        full = len(entries) >= MAX_POOL_ENTRIES
        for button, tip in (
            (self.add_run_button, ADD_RUN_TIP),
            (self.add_colour_button, ADD_COLOUR_TIP),
        ):
            button.setEnabled(not full)
            button.setToolTip(f"{tip} {FULL_REASON}" if full else tip)
        notes = [n for n in (skipped_note(skipped) if skipped else "", self._run_note) if n]
        self.note.setText(" ".join(notes))
        self.note.setVisible(bool(notes))

    def _set_weight(self, number: int, weight: int) -> None:
        entries = list(self._entries())
        if number >= len(entries):
            return
        value, _old = entries[number]
        entries[number] = (value, int(weight))
        self._set_entries(entries)

    def _remove(self, number: int) -> None:
        # Commit a weight typed but not yet entered, so the shift keeps it.
        for row in self._rows:
            if row.weight.hasFocus():
                row.weight.interpretText()
        entries = list(self._entries())
        if len(entries) <= MIN_POOL_ENTRIES or number >= len(entries):
            return
        del entries[number]
        self._run_note = ""
        self._set_entries(entries)
        self._rebuild()

    def _append(self, new) -> None:
        self._set_entries(tuple(self._entries()) + tuple(new))
        self._rebuild()

    def _add_run(self) -> None:
        room = MAX_POOL_ENTRIES - len(self._entries())
        if room <= 0:
            return
        first, last = self.run_start.value(), self.run_end.value()
        step = 1 if last >= first else -1
        run = list(range(first, last + step, step))
        added = run[:room]
        self._run_note = truncated_note(len(added)) if len(added) < len(run) else ""
        self._append([(index, 1) for index in added])

    def _add_colour(self) -> None:
        if len(self._entries()) >= MAX_POOL_ENTRIES:
            return
        entries = self._entries()
        start = (*entries[-1][0], 255) if entries else (0, 0, 0, 255)
        chosen = ask_colour(self.window(), start, "Scatter colour")
        if chosen is None:
            return
        self._run_note = ""
        self._append([((int(chosen[0]), int(chosen[1]), int(chosen[2])), 1)])

    def sizeHint(self) -> QSize:
        hint = super().sizeHint()
        return QSize(min(hint.width(), 360), hint.height())


def _index_box(name: str) -> OptionSpinBox:
    box = OptionSpinBox()
    box.setRange(0, 255)
    box.setAccessibleName(name)
    box.setToolTip(name)
    return box


__all__ = ["PoolField", "PoolSwatch", "skipped_note", "truncated_note"]
