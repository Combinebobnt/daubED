"""Offscreen interactions and painted cells for the absolute-index grid."""

import pytest
from PyQt5.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt5.QtGui import QColor, QMouseEvent
from PyQt5.QtTest import QTest

from daubed.core.palette import Palette
from daubed.ui.index_set_grid import IndexSetGrid
from tests.qt_teardown import dispose


@pytest.fixture
def grid(qapp):
    widget = IndexSetGrid(Palette.from_rgb_bytes(bytes((220, 40, 25)) * 6))
    yield widget
    dispose(qapp, widget)


def _point(grid, index):
    cell = grid.width() // 16
    return QPoint((index % 16) * cell + cell // 2, (index // 16) * cell + cell // 2)


def test_click_toggles_without_collapsing_or_requiring_an_anchor(grid):
    """Control: force a click to add rather than toggle."""
    edits = []
    grid.indices_changed.connect(edits.append)
    for index in (0, 4, 0, 4):
        QTest.mouseClick(grid, Qt.LeftButton, pos=_point(grid, index))
    assert edits == [(0,), (0, 4), (4,), ()]
    assert grid.indices() == ()


@pytest.mark.parametrize("initial, expected", [((2, 200), (0, 1, 2, 3, 4, 200)), ((0, 2, 5), (5,))])
def test_drag_paints_the_first_cells_new_state_and_fills_gaps(qapp, grid, initial, expected):
    """Control: paint each mouse event's cell alone, without the path from the last cell."""
    edits = []
    grid.indices_changed.connect(edits.append)
    grid.set_indices(initial)
    assert edits == []
    QTest.mousePress(grid, Qt.LeftButton, pos=_point(grid, 0))
    try:
        # Deliver a move with the button held, independent of offscreen cursor routing.
        move = QMouseEvent(
            QEvent.MouseMove, QPointF(_point(grid, 3)), Qt.NoButton, Qt.LeftButton, Qt.NoModifier,
        )
        qapp.sendEvent(grid, move)
        assert (2 in grid.indices()) is (0 not in initial)
    finally:
        QTest.mouseRelease(grid, Qt.LeftButton, pos=_point(grid, 4))
    assert edits[-1] == expected
    assert grid.indices() == expected


def test_swatch_paint_omits_absent_cells_and_dims_when_disabled(grid):
    """Control: draw padded swatches to 256 instead of ending with the palette."""
    grid.set_indices((5, 6, 255))
    QTest.mouseClick(grid, Qt.LeftButton, pos=_point(grid, 6))
    assert grid.indices() == (5, 6, 255)
    image = grid.grab().toImage()
    assert image.pixelColor(_point(grid, 5)).rgb() == QColor(220, 40, 25).rgb()
    for index in (6, 255):
        assert image.pixelColor(_point(grid, index)).rgb() == grid.palette().window().color().rgb()
    grid.setEnabled(False)
    assert grid.grab().toImage().pixelColor(_point(grid, 5)).rgb() != QColor(220, 40, 25).rgb()
