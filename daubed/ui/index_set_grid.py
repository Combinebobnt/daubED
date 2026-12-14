"""A painted palette grid for editing a set, without a mandatory anchor.

The grid shows only real palette entries, but keeps absolute indices so a
stroke on a short palette cannot erase the undrawn part of a remembered set.
Swatches are painted rather than styled so a disabled grid can mute them.
"""

from __future__ import annotations

from collections.abc import Iterable

from PyQt5.QtCore import QEvent, QPoint, QRect, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPalette
from PyQt5.QtWidgets import QToolTip, QWidget

from daubed.core.geometry import line_points
from daubed.core.palette import Palette

_SIDE = 16
_CELL = 14


class IndexSetGrid(QWidget):
    """Click toggles a swatch; drag applies the first swatch's new state."""

    indices_changed = pyqtSignal(tuple)

    def __init__(self, palette: Palette | None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._swatches = [] if palette is None else [
            QColor(*(int(channel) for channel in entry)) for entry in palette.entries
        ]
        self._indices: set[int] = set()
        self._paint_on: bool | None = None
        self._last_cell: tuple[int, int] | None = None
        self.setFixedSize(_SIDE * _CELL, _SIDE * _CELL)
        self.setAccessibleName("Palette index set")
        self.setToolTip("Click to toggle a swatch; drag to add or remove a run.")

    def indices(self) -> tuple[int, ...]:
        return tuple(sorted(self._indices))

    def set_indices(self, indices: Iterable[int]) -> None:
        """Show the set without emitting an edit, even if some cells are absent."""
        self._indices = set(indices)
        self.update()

    def _cell_at(self, point: QPoint) -> tuple[int, int] | None:
        if not self.rect().contains(point):
            return None
        return point.x() // _CELL, point.y() // _CELL

    def _apply_stroke(self, cell: tuple[int, int] | None) -> None:
        previous, self._last_cell = self._last_cell, cell
        if cell is None:
            return
        hits = {
            y * _SIDE + x for x, y in line_points(*(previous or cell), *cell)
            if y * _SIDE + x < len(self._swatches)
        }
        if self._paint_on:
            changed = not hits.issubset(self._indices)
            self._indices.update(hits)
        else:
            changed = not hits.isdisjoint(self._indices)
            self._indices.difference_update(hits)
        if changed:
            self.update()
            self.indices_changed.emit(self.indices())

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and (cell := self._cell_at(event.pos())):
            index = cell[1] * _SIDE + cell[0]
            if index < len(self._swatches):
                self._paint_on = index not in self._indices
                self._last_cell = None
                self._apply_stroke(cell)
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._paint_on is not None and event.buttons() & Qt.LeftButton:
            self._apply_stroke(self._cell_at(event.pos()))
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._paint_on is not None and event.button() == Qt.LeftButton:
            self._apply_stroke(self._cell_at(event.pos()))
            self._paint_on = None
            self._last_cell = None
        else:
            super().mouseReleaseEvent(event)

    def event(self, event) -> bool:
        if event.type() == QEvent.ToolTip and (cell := self._cell_at(event.pos())):
            index = cell[1] * _SIDE + cell[0]
            if index < len(self._swatches):
                state = "chosen" if index in self._indices else "not chosen"
                QToolTip.showText(event.globalPos(), f"Index {index} ({state})", self)
                return True
        return super().event(event)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        palette = self.palette()
        enabled = self.isEnabled()
        painter.fillRect(self.rect(), palette.window())
        for index, swatch in enumerate(self._swatches):
            x, y = index % _SIDE * _CELL, index // _SIDE * _CELL
            rect = QRect(x, y, _CELL - 1, _CELL - 1)
            colour = QColor(swatch)
            if not enabled:
                colour.setAlpha(colour.alpha() // 3)
            if colour.alpha() < 255:
                half = _CELL // 2
                painter.fillRect(rect, palette.color(QPalette.Base))
                painter.fillRect(x + half, y, rect.width() - half, half, palette.midlight())
                painter.fillRect(x, y + half, half, rect.height() - half, palette.midlight())
            painter.fillRect(rect, colour)
            if index in self._indices:
                painter.setPen(Qt.black if enabled else palette.color(QPalette.Mid))
                painter.drawRect(rect.adjusted(0, 0, -1, -1))
                painter.setPen(Qt.white if enabled else palette.color(QPalette.Midlight))
                painter.drawRect(rect.adjusted(1, 1, -2, -2))
        painter.end()
