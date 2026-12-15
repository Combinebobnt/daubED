"""The theme picker grid: cells, keyboard, wrapping, eliding, rebuilds."""

from __future__ import annotations

import pytest
from PyQt5.QtCore import QPoint, Qt
from PyQt5.QtGui import QColor, QFont, QPalette
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QLineEdit, QScrollArea, QVBoxLayout, QWidget

from daubed.ui import theme as theme_module
from daubed.ui import themes
from daubed.ui.theme_grid import CUSTOM_ROW_CELLS, ThemeGrid

ROWS = [(family.label, family.members) for family in themes.FAMILIES]


@pytest.fixture
def page(qapp):
    """A grid behind a line edit, shown, so focus and Tab behave as in the
    dialog."""
    host = QWidget()
    layout = QVBoxLayout(host)
    before = QLineEdit()
    layout.addWidget(before)
    grid = ThemeGrid()
    layout.addWidget(grid)
    grid.set_rows(ROWS)
    emitted: list[str] = []
    grid.chosen.connect(emitted.append)
    host.show()
    QTest.qWaitForWindowExposed(host)
    yield host, before, grid, emitted
    host.close()
    host.deleteLater()


def _custom(stem: str, label: str) -> themes.Theme:
    return themes.Theme(
        f"{themes.USER_PREFIX}{stem}", label, themes.DARK_CANVAS, themes.DARK.palette
    )


def test_one_cell_per_theme_in_row_order(page):
    _, _, grid, _ = page
    assert [cell.property("themeName") for cell in grid.cells()] == [
        theme.name for _, members in ROWS for theme, _ in members
    ]
    assert grid.row_labels() == [family.label for family in themes.FAMILIES]


def test_set_current_checks_one_cell_and_emits_nothing(page):
    _, _, grid, emitted = page
    grid.set_current("slate")
    assert grid.current_name() == "slate"
    assert [cell.isChecked() for cell in grid.cells()].count(True) == 1
    grid.set_current("nonsense")
    assert grid.current_name() is None
    assert emitted == []


def test_a_click_emits_once(page):
    _, _, grid, emitted = page
    QTest.mouseClick(grid.cell("dim_green"), Qt.LeftButton)
    assert emitted == ["dim_green"]
    assert grid.current_name() == "dim_green"


def test_a_menu_request_applies_the_cell_and_keeps_the_pointer_position(qapp):
    """The cell sits half out of view, so applying it scrolls the page; the
    menu must still open where the pointer was, not where the cell moved."""
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    grid = ThemeGrid()
    grid.set_rows(ROWS)
    scroll.setWidget(grid)
    scroll.resize(600, 120)
    scroll.show()
    QTest.qWaitForWindowExposed(scroll)
    try:
        chosen, requested = [], []
        grid.chosen.connect(chosen.append)
        grid.menu_requested.connect(lambda name, at: requested.append((name, QPoint(at))))
        cell = grid.cell("dim_teal")
        bar = scroll.verticalScrollBar()
        bar.setValue(0)
        pointer = QPoint(5, 5)
        expected = cell.mapToGlobal(pointer)

        cell.customContextMenuRequested.emit(pointer)

        assert bar.value() > 0
        assert chosen == ["dim_teal"]
        assert requested == [("dim_teal", expected)]
    finally:
        scroll.close()
        scroll.deleteLater()


def test_click_then_right_arrow_chooses_the_next_cell(page):
    """No `setFocus` here: that would hide a cell a click does not focus."""
    _, _, grid, emitted = page
    QTest.mouseClick(grid.cell("dim_green"), Qt.LeftButton)
    QTest.keyClick(QApplication.focusWidget(), Qt.Key_Right)
    assert emitted == ["dim_green", "dark_green"]


def test_tab_into_the_grid_lands_on_the_checked_cell(page):
    _, before, grid, _ = page
    grid.set_current("mid_rose")
    before.setFocus()
    QTest.keyClick(before, Qt.Key_Tab)
    assert QApplication.focusWidget() is grid.cell("mid_rose")


def test_special_cells_are_two_lines_and_no_built_in_text_is_elided(page):
    _, _, grid, _ = page
    one_line = grid.cell("light").sizeHint().height()
    assert grid.cell("high_contrast_dark").sizeHint().height() > one_line
    for cell in grid.cells():
        assert "…" not in cell.text(), cell.property("themeName")
        assert cell.width() >= cell.sizeHint().width(), cell.property("themeName")


def test_a_long_custom_name_elides_and_keeps_the_full_name_on_the_tooltip(page):
    _, _, grid, _ = page
    long_name = "x" * 64
    grid.set_rows(ROWS + [("Custom", [(_custom("a", long_name), long_name)])])
    cell = grid.cell("user:a")
    assert cell.text() != long_name and cell.text().endswith("…")
    assert cell.toolTip() == long_name and cell.accessibleName() == long_name
    assert cell.width() == grid.cell("light").width()


def test_custom_themes_wrap_onto_a_second_row_labelled_once(page):
    _, _, grid, _ = page
    customs = [(_custom(str(n), f"Theme {n}"), f"Theme {n}") for n in range(9)]
    grid.set_rows(ROWS + [("Custom", customs)])
    layout = grid.layout()
    rows = [layout.getItemPosition(layout.indexOf(grid.cell(t.name)))[0] for t, _ in customs]
    assert rows == [rows[0]] * CUSTOM_ROW_CELLS + [rows[0] + 1] * (9 - CUSTOM_ROW_CELLS)
    assert grid.row_labels().count("Custom") == 1


def test_the_system_swatch_is_drawn_from_the_desktop_palette(qapp, monkeypatch):
    desktop = QPalette(qapp.palette())
    desktop.setColor(QPalette.Window, QColor("#123456"))
    monkeypatch.setattr(theme_module, "desktop_palette", lambda app: desktop)
    grid = ThemeGrid()
    try:
        grid.set_rows([("Special", [(themes.SYSTEM, "System"), (themes.DARK, "Dark")])])
        cell = grid.cell(themes.SYSTEM.name)
        # Inside the outline, outside the base panel: the window fill.
        pixel = cell.icon().pixmap(cell.iconSize()).toImage().pixelColor(1, 1)
        assert pixel.rgb() == desktop.color(QPalette.Window).rgb()
    finally:
        grid.deleteLater()


def test_an_ampersand_in_a_custom_name_shows_as_written(qapp):
    grid = ThemeGrid()
    try:
        grid.set_rows([("Custom", [(_custom("rd", "R&D"), "R&D")])])
        cell = grid.cell(f"{themes.USER_PREFIX}rd")
        assert cell.text() == "R&&D"
        assert cell.toolTip() == cell.accessibleName() == "R&D"
    finally:
        grid.deleteLater()


@pytest.mark.parametrize("point_size", range(7, 17))
def test_a_name_narrower_than_its_swatch_is_never_elided(qapp, point_size):
    """The swatch, not the text, sets a short name's hint, so taking the text
    room from that hint elided it at some sizes only: 7, 10, 13 and 16 pt at
    96 DPI, and the bare 12 pt at the 100 DPI the offscreen platform reports."""
    grid = ThemeGrid()
    try:
        font = QFont(grid.font())
        font.setPointSize(point_size)
        grid.setFont(font)
        grid.set_rows([("Custom", [(_custom("rd", "R&D"), "R&D")])])
        assert grid.cell(f"{themes.USER_PREFIX}rd").text() == "R&&D"
    finally:
        grid.deleteLater()


def test_the_desktop_palette_is_the_one_a_theme_replaced(qapp):
    before = qapp.palette().color(QPalette.Window).rgb()
    theme_module.apply_palette(qapp, "dark")
    try:
        assert theme_module.desktop_palette(qapp).color(QPalette.Window).rgb() == before
    finally:
        theme_module.reset_theme(qapp)
