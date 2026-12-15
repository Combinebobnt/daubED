"""The theme picker: one row per colour family, a swatch cell per theme.

**Cells are checkable `QToolButton`s in one exclusive `QButtonGroup`**, so Qt
moves focus between them with the arrow keys by geometry and, from a checked
cell, clicks the one it lands on: arrowing applies each theme live, as
arrowing a closed combo did. **Every cell takes `Qt.StrongFocus`**: with a
tool button's default policy a click does not focus it, so click-then-arrow
did nothing and Tab skipped to the first cell rather than the checked one.

Every cell is one width, from the widest built-in cell text, so the columns
line up and no built-in label is elided; a custom theme's name is elided to
that width instead. The full label is every cell's tooltip and accessible
name.
"""

from __future__ import annotations

from typing import Sequence

from PyQt5.QtCore import QPoint, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QIcon, QPainter, QPalette, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QButtonGroup,
    QGridLayout,
    QLabel,
    QScrollArea,
    QToolButton,
    QWidget,
)

from daubed.ui import themes

#: A custom row wraps after this many cells, the Neutral row's width.
CUSTOM_ROW_CELLS = 7

Row = tuple[str, Sequence[tuple[themes.Theme, str]]]


def _literal(text: str) -> str:
    """`text` shown as written: a custom theme's name may hold `&`, which a
    button would otherwise take as a mnemonic and drop."""
    return text.replace("&", "&&")


def swatch_size(font_height: int) -> QSize:
    """A cell's swatch, scaled with the font so it holds up at larger sizes."""
    height = round(font_height * 1.2)
    return QSize(round(height * 1.6), height)


def swatch(palette: QPalette, size: QSize) -> QIcon:
    """Window fill, a base panel with a text line, and a selection stripe."""
    pixmap = QPixmap(size)
    pixmap.fill(palette.color(QPalette.Window))
    painter = QPainter(pixmap)
    w, h = size.width(), size.height()
    stripe = max(3, h // 7)
    painter.fillRect(3, 3, w - 6, h - 6, palette.color(QPalette.Base))
    painter.fillRect(5, 5, w * 2 // 3 - 5, max(2, h // 14), palette.color(QPalette.Text))
    painter.fillRect(3, h - 3 - stripe, w - 6, stripe, palette.color(QPalette.Highlight))
    painter.setPen(QColor(0, 0, 0, 90))
    painter.drawRect(0, 0, w - 1, h - 1)
    painter.end()
    return QIcon(pixmap)


class ThemeGrid(QWidget):
    """Rows of theme cells. `chosen` carries a theme name, on a click or an
    arrow move, never on `set_current`. A context-menu request on a cell
    applies it first, as a click would, then emits `menu_requested` with its
    name and the global position; what the menu holds is the owner's."""

    chosen = pyqtSignal(str)
    menu_requested = pyqtSignal(str, QPoint)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._layout = QGridLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setHorizontalSpacing(4)
        self._layout.setVerticalSpacing(2)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._group.buttonClicked.connect(self._on_clicked)
        self._cells: dict[str, QToolButton] = {}
        self._labels: list[QLabel] = []
        # Holds the grid's place in the window's Tab order. New cells join that
        # order at its end, wherever the grid sits, so each rebuild chains them
        # in after this never-shown widget, which Tab itself skips.
        self._tab_anchor = QWidget(self)
        self._tab_anchor.setFocusPolicy(Qt.TabFocus)
        self._tab_anchor.hide()

    def set_rows(self, rows: Sequence[Row]) -> None:
        """Replace every row. Each row is `(label, [(theme, cell_text)])`;
        a row longer than `CUSTOM_ROW_CELLS` wraps, labelled on its first
        line only."""
        current = self.current_name()
        self._clear()
        icon_size = swatch_size(self.fontMetrics().height())
        built = [
            (label, [(self._make_cell(theme, text, icon_size), theme) for theme, text in members])
            for label, members in rows
        ]
        width = self._cell_width([pair for _, cells in built for pair in cells])
        grid_row = 0
        for label, cells in built:
            wrap = CUSTOM_ROW_CELLS if len(cells) > CUSTOM_ROW_CELLS else max(len(cells), 1)
            for start in range(0, max(len(cells), 1), wrap):
                if start == 0:
                    row_label = QLabel(f"{label}:", self)
                    self._labels.append(row_label)
                    self._layout.addWidget(row_label, grid_row, 0)
                for column, (cell, _) in enumerate(cells[start : start + wrap]):
                    cell.setFixedWidth(width)
                    self._layout.addWidget(cell, grid_row, column + 1)
                grid_row += 1
        self._layout.setColumnStretch(CUSTOM_ROW_CELLS + 1, 1)
        previous = self._tab_anchor
        for cell in self._cells.values():
            QWidget.setTabOrder(previous, cell)
            previous = cell
        # Re-added widgets on a visible container get no layout pass of their
        # own, so a rebuilt row would paint at zero size until something else
        # relaid the page.
        self._layout.invalidate()
        self._layout.activate()
        self.set_current(current or "")

    def _clear(self) -> None:
        for cell in self._cells.values():
            self._group.removeButton(cell)
            self._layout.removeWidget(cell)
            # Out of the Tab order now: deletion waits for the event loop.
            cell.setFocusPolicy(Qt.NoFocus)
            cell.hide()
            cell.deleteLater()
        for label in self._labels:
            self._layout.removeWidget(label)
            label.deleteLater()
        self._cells.clear()
        self._labels.clear()

    @staticmethod
    def _cell_width(cells) -> int:
        """The widest built-in cell, so no built-in text is elided; a custom
        cell's text is elided to fit it rather than widen every column."""
        builtin = [cell for cell, theme in cells if theme.name in themes.BY_NAME]
        sized = builtin or [cell for cell, _ in cells]
        width = max((cell.sizeHint().width() for cell in sized), default=0)
        for cell, theme in cells:
            if theme.name in themes.BY_NAME or cell.sizeHint().width() <= width:
                continue
            # Too wide, so the text sets the hint and the rest of it is chrome.
            # A short name under a wider swatch would overcount it and elide.
            text = cell.property("cellText")
            metrics = cell.fontMetrics()
            chrome = cell.sizeHint().width() - metrics.horizontalAdvance(text)
            cell.setText(_literal(metrics.elidedText(text, Qt.ElideRight, width - chrome)))
        return width

    def _make_cell(self, theme: themes.Theme, text: str, icon_size: QSize) -> QToolButton:
        cell = QToolButton(self)
        cell.setCheckable(True)
        cell.setAutoRaise(True)
        cell.setFocusPolicy(Qt.StrongFocus)
        cell.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        cell.setIconSize(icon_size)
        cell.setIcon(swatch(self._palette_of(theme), icon_size))
        cell.setText(_literal(text))
        cell.setProperty("cellText", text)
        cell.setToolTip(theme.label)
        cell.setAccessibleName(theme.label)
        cell.setProperty("themeName", theme.name)
        cell.setContextMenuPolicy(Qt.CustomContextMenu)
        cell.customContextMenuRequested.connect(
            lambda pos, cell=cell: self._on_menu_requested(cell, pos)
        )
        self._group.addButton(cell)
        self._cells[theme.name] = cell
        return cell

    @staticmethod
    def _palette_of(theme: themes.Theme) -> QPalette:
        if theme.palette is not None:
            return theme.palette()
        from daubed.ui import theme as theme_module

        return theme_module.desktop_palette(QApplication.instance())

    def set_current(self, name: str) -> None:
        """Check `name`'s cell without emitting; an unknown name checks none."""
        cell = self._cells.get(name)
        if cell is None:
            self._group.setExclusive(False)
            for other in self._cells.values():
                other.setChecked(False)
            self._group.setExclusive(True)
            return
        cell.setChecked(True)
        # Qt moves a group's one tab stop only when a cell gains focus, so a
        # check made in code would leave Tab landing on whichever cell last
        # had focus, or the first.
        for other in self._cells.values():
            policy = other.focusPolicy()
            other.setFocusPolicy(policy | Qt.TabFocus if other is cell else policy & ~Qt.TabFocus)

    def current_name(self) -> str | None:
        cell = self._group.checkedButton()
        return None if cell is None else cell.property("themeName")

    def cell(self, name: str) -> QToolButton | None:
        """`name`'s cell, for tests and the dialog's own `select_theme`."""
        return self._cells.get(name)

    def row_labels(self) -> list[str]:
        """Each row's label, wrapped rows counted once."""
        return [label.text().rstrip(":") for label in self._labels]

    def cells(self) -> list[QToolButton]:
        """Every cell, in row order."""
        return list(self._cells.values())

    def _on_clicked(self, cell) -> None:
        # An arrow key moves focus with `setFocus`, which a scroll area does
        # not follow the way it follows Tab, so the chosen cell could sit
        # off screen while its theme applies.
        scroll = self.parentWidget()
        while scroll is not None and not isinstance(scroll, QScrollArea):
            scroll = scroll.parentWidget()
        if scroll is not None:
            scroll.ensureWidgetVisible(cell)
        self.chosen.emit(cell.property("themeName"))

    def _on_menu_requested(self, cell, pos) -> None:
        # Mapped before the click, which may scroll the cell away from the pointer.
        at = cell.mapToGlobal(pos)
        # Applied first, so the menu's actions mean "the active theme", which
        # is what every theme action is defined on.
        if not cell.isChecked():
            cell.click()
        self.menu_requested.emit(cell.property("themeName"), at)
