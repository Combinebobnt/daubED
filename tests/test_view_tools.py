"""The optional Pan and Zoom tools: the canvas gestures they declare, and the
setting that shows or hides them."""

import numpy as np
import pytest
from PyQt5.QtCore import QEvent, QPoint, QPointF, QSettings, Qt
from PyQt5.QtGui import QFocusEvent, QKeyEvent, QMouseEvent
from PyQt5.QtWidgets import QApplication, QWidget

from daubed.core.document import Document
from daubed.core.geometry import Size, Symmetry
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import png_doc
from daubed.render.viewport import ACTUAL_SIZE_INDEX, ZOOM_STEPS, largest_fitting
from daubed.tools import TOOL_CLASSES
from daubed.tools.base import ToolContext
from daubed.tools.view import VIEW_TOOL_NAMES, PanTool, ZoomTool
from daubed.ui import settings_transfer
from daubed.ui.canvas_widget import CanvasWidget
from daubed.ui.main_window import MainWindow
from daubed.ui.settings import WindowSettings
from daubed.ui.tools_panel import SquareToolButton, ToolsPanel, _ToolFlowLayout
from tests.qt_teardown import dispose


def make_doc(w=512, h=512) -> Document:
    entries = np.array([[0, 0, 0, 0], [255, 0, 0, 255]], dtype=np.uint8)
    return Document(
        size=Size(w, h),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.ones((h, w), dtype=np.uint8))],
        palette=Palette(entries=entries, trns_length=2),
    )


@pytest.fixture
def canvas(qapp):
    widget = CanvasWidget()
    widget.resize(400, 300)
    widget.show()
    qapp.processEvents()
    yield widget
    widget._tool = None
    widget.hide()
    widget.deleteLater()


def _install(canvas, tool, document=None, symmetry=None):
    document = document or make_doc()
    canvas.set_document(document)
    canvas.zoom_actual()
    canvas.set_context_factory(
        lambda: ToolContext(document=document, symmetry=canvas.symmetry)
    )
    if symmetry is not None:
        canvas.set_symmetry(symmetry)
    canvas.set_tool(tool)
    return document


def send(canvas, kind, pos, button=Qt.NoButton, buttons=Qt.NoButton):
    event = QMouseEvent(kind, QPointF(pos), button, buttons, Qt.NoModifier)
    {
        QEvent.MouseButtonPress: canvas.mousePressEvent,
        QEvent.MouseMove: canvas.mouseMoveEvent,
        QEvent.MouseButtonRelease: canvas.mouseReleaseEvent,
    }[kind](event)
    return event


def _scroll(canvas):
    return canvas.horizontalScrollBar().value(), canvas.verticalScrollBar().value()


# ----------------------------------------------------------------------
# Pan
# ----------------------------------------------------------------------


# Control: drop the `_view_gesture_press` call from `mousePressEvent`: red,
# the left drag reaches the tool's empty handlers and scrolls nothing.
def test_a_left_drag_with_the_pan_tool_scrolls_by_minus_the_delta(canvas):
    document = _install(canvas, PanTool())
    before = _scroll(canvas)
    revision = document.layers[0].revision
    send(canvas, QEvent.MouseMove, QPoint(200, 150))
    assert canvas.viewport().cursor().shape() == Qt.OpenHandCursor
    send(canvas, QEvent.MouseButtonPress, QPoint(200, 150), Qt.LeftButton, Qt.LeftButton)
    assert canvas.viewport().cursor().shape() == Qt.ClosedHandCursor
    send(canvas, QEvent.MouseMove, QPoint(170, 130), Qt.NoButton, Qt.LeftButton)
    assert _scroll(canvas) == (before[0] + 30, before[1] + 20)
    send(canvas, QEvent.MouseButtonRelease, QPoint(170, 130), Qt.LeftButton)
    assert not canvas._panning
    assert canvas.viewport().cursor().shape() == Qt.OpenHandCursor
    assert document.layers[0].revision == revision
    assert not document.history.can_undo


def test_focus_loss_ends_a_pan_tool_drag(canvas):
    _install(canvas, PanTool())
    send(canvas, QEvent.MouseButtonPress, QPoint(200, 150), Qt.LeftButton, Qt.LeftButton)
    assert canvas._panning
    canvas.focusOutEvent(QFocusEvent(QEvent.FocusOut))
    assert not canvas._panning
    before = _scroll(canvas)
    send(canvas, QEvent.MouseMove, QPoint(150, 100))
    assert _scroll(canvas) == before


def test_the_right_button_does_nothing_under_the_pan_tool(canvas):
    _install(canvas, PanTool())
    before = _scroll(canvas)
    send(canvas, QEvent.MouseButtonPress, QPoint(200, 150), Qt.RightButton, Qt.RightButton)
    assert not canvas._panning
    send(canvas, QEvent.MouseButtonRelease, QPoint(200, 150), Qt.RightButton)
    assert _scroll(canvas) == before


# ----------------------------------------------------------------------
# Zoom
# ----------------------------------------------------------------------


def _anchor_error(canvas, before, pos):
    after = canvas.mapToScene(pos)
    scale = ZOOM_STEPS[canvas.zoom_index]
    return max(abs(after.x() - before.x()), abs(after.y() - before.y())) * scale


def test_a_zoom_click_steps_in_at_the_pointer(canvas):
    _install(canvas, ZoomTool())
    pos = QPoint(137, 91)
    before = canvas.mapToScene(pos)
    send(canvas, QEvent.MouseButtonPress, pos, Qt.LeftButton, Qt.LeftButton)
    send(canvas, QEvent.MouseButtonRelease, pos, Qt.LeftButton)
    assert canvas.zoom_index == ACTUAL_SIZE_INDEX + 1
    assert _anchor_error(canvas, before, pos) <= 1.0


@pytest.mark.parametrize("button, step", [(Qt.LeftButton, 2), (Qt.RightButton, -2)])
def test_a_quick_double_click_with_zoom_takes_two_steps(canvas, button, step):
    _install(canvas, ZoomTool())
    pos = QPoint(137, 91)
    send(canvas, QEvent.MouseButtonPress, pos, button, button)
    send(canvas, QEvent.MouseButtonRelease, pos, button)
    canvas.mouseDoubleClickEvent(
        QMouseEvent(QEvent.MouseButtonDblClick, QPointF(pos), button, button, Qt.NoModifier)
    )
    send(canvas, QEvent.MouseButtonRelease, pos, button)
    assert canvas.zoom_index == ACTUAL_SIZE_INDEX + step


def test_a_zoom_box_whose_release_went_elsewhere_is_dropped(canvas):
    _install(canvas, ZoomTool())
    index = canvas.zoom_index
    send(canvas, QEvent.MouseButtonPress, QPoint(100, 100), Qt.LeftButton, Qt.LeftButton)
    send(canvas, QEvent.MouseMove, QPoint(180, 160), Qt.NoButton, Qt.LeftButton)
    send(canvas, QEvent.MouseMove, QPoint(190, 170))
    assert canvas._zoom_band is None and canvas._zoom_origin is None
    send(canvas, QEvent.MouseButtonPress, QPoint(50, 50), Qt.MiddleButton, Qt.MiddleButton)
    send(canvas, QEvent.MouseButtonRelease, QPoint(50, 50), Qt.MiddleButton)
    assert canvas.zoom_index == index


def test_a_zoom_right_click_steps_out_at_the_pointer(canvas):
    _install(canvas, ZoomTool())
    pos = QPoint(137, 91)
    before = canvas.mapToScene(pos)
    send(canvas, QEvent.MouseButtonPress, pos, Qt.RightButton, Qt.RightButton)
    send(canvas, QEvent.MouseButtonRelease, pos, Qt.RightButton)
    assert canvas.zoom_index == ACTUAL_SIZE_INDEX - 1
    assert _anchor_error(canvas, before, pos) <= 1.0


def test_a_zoom_box_lands_on_the_largest_fitting_step_and_centres_it(canvas):
    _install(canvas, ZoomTool())
    start, end = QPoint(100, 100), QPoint(160, 140)
    rect_centre = (canvas.mapToScene(start) + canvas.mapToScene(end)) / 2.0
    width = canvas.mapToScene(end).x() - canvas.mapToScene(start).x()
    height = canvas.mapToScene(end).y() - canvas.mapToScene(start).y()
    send(canvas, QEvent.MouseButtonPress, start, Qt.LeftButton, Qt.LeftButton)
    send(canvas, QEvent.MouseMove, end, Qt.NoButton, Qt.LeftButton)
    band = canvas._zoom_band
    assert band is not None and band.scene() is canvas.scene()
    send(canvas, QEvent.MouseButtonRelease, end, Qt.LeftButton)
    expected = largest_fitting(
        Size(int(np.ceil(width)), int(np.ceil(height))), canvas._viewport_size()
    )
    assert canvas.zoom_index == expected > ACTUAL_SIZE_INDEX
    centre = canvas.mapToScene(canvas._viewport_centre())
    tolerance = 1.0 / ZOOM_STEPS[expected] + 0.5
    assert abs(centre.x() - rect_centre.x()) <= tolerance
    assert abs(centre.y() - rect_centre.y()) <= tolerance
    assert canvas._zoom_band is None and band.scene() is None


def test_a_zoom_drag_under_one_image_pixel_counts_as_a_click(canvas):
    _install(canvas, ZoomTool())
    canvas.set_zoom_index(ZOOM_STEPS.index(8.0))
    start = QPoint(100, 100)
    end = start + QPoint(QApplication.startDragDistance() + 1, 0)
    send(canvas, QEvent.MouseButtonPress, start, Qt.LeftButton, Qt.LeftButton)
    send(canvas, QEvent.MouseMove, end, Qt.NoButton, Qt.LeftButton)
    send(canvas, QEvent.MouseButtonRelease, end, Qt.LeftButton)
    assert canvas.zoom_index == ZOOM_STEPS.index(8.0) + 1


def test_escape_mid_zoom_box_leaves_zoom_and_scroll_and_removes_the_band(canvas):
    _install(canvas, ZoomTool())
    index, scroll = canvas.zoom_index, _scroll(canvas)
    send(canvas, QEvent.MouseButtonPress, QPoint(100, 100), Qt.LeftButton, Qt.LeftButton)
    send(canvas, QEvent.MouseMove, QPoint(180, 160), Qt.NoButton, Qt.LeftButton)
    band = canvas._zoom_band
    assert band is not None
    canvas.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))
    assert band.scene() is None and canvas._zoom_origin is None
    send(canvas, QEvent.MouseButtonRelease, QPoint(180, 160), Qt.LeftButton)
    assert (canvas.zoom_index, _scroll(canvas)) == (index, scroll)


def test_a_mirror_knob_still_wins_under_the_zoom_tool(canvas):
    _install(
        canvas, ZoomTool(), document=make_doc(64, 48),
        symmetry=Symmetry(horizontal=True, vertical=True),
    )
    canvas.set_zoom_index(ZOOM_STEPS.index(4.0))
    canvas.center_on_image()
    knob = next(
        canvas.mapFromScene(rect.center())
        for _axis, _end, rect in canvas._item._mirror_knobs(canvas.scale)
    )
    index = canvas.zoom_index
    send(canvas, QEvent.MouseButtonPress, knob, Qt.LeftButton, Qt.LeftButton)
    assert canvas._mirror_drag is not None
    assert canvas._zoom_origin is None
    send(canvas, QEvent.MouseButtonRelease, knob, Qt.LeftButton)
    assert canvas.zoom_index == index


# ----------------------------------------------------------------------
# Panel flow layout
# ----------------------------------------------------------------------


# Control: drop the `isEmpty()` skip in `_ToolFlowLayout._do_layout`: red,
# the two hidden squares still take their places.
def test_hidden_view_buttons_take_no_place_in_the_flow(qapp):
    panel = ToolsPanel()
    try:
        panel.set_view_tools_visible(False)
        flow = panel.buttons["pencil"].parentWidget().layout().itemAt(0).layout()
        assert isinstance(flow, _ToolFlowLayout)
        # Parented, as the panel's own are: an unshown top-level reports
        # hidden, and the flow would skip every twin.
        holder = QWidget()
        reference = _ToolFlowLayout()
        holder.setLayout(reference)
        for index in range(flow.count()):
            widget = flow.itemAt(index).widget()
            if widget is panel.buttons["pan"] or widget is panel.buttons["zoom"]:
                continue
            twin = SquareToolButton(holder)
            twin.setIconSize(widget.iconSize())
            reference.addWidget(twin)
        reference.setContentsMargins(*flow.getContentsMargins())
        for width in (40, 90, 150, 260):
            assert flow.heightForWidth(width) == reference.heightForWidth(width), width
        assert flow.minimumSize() == reference.minimumSize()
    finally:
        holder.deleteLater()
        panel.deleteLater()


# ----------------------------------------------------------------------
# The setting
# ----------------------------------------------------------------------


@pytest.fixture
def settings(tmp_path):
    return WindowSettings(QSettings(str(tmp_path / "daubED.ini"), QSettings.IniFormat))


@pytest.fixture
def window(qapp, settings):
    win = MainWindow(settings=settings)
    yield win
    win.close()
    dispose(qapp, win)


def _open(window, tmp_path, name="a.png"):
    path = tmp_path / name
    png_doc.save(make_doc(16, 16), path)
    window.load_path(path)


def test_view_tools_are_hidden_and_keyless_by_default(window, tmp_path):
    _open(window, tmp_path)
    assert window.show_view_tools is False
    for name in VIEW_TOOL_NAMES:
        assert window.tools_panel.buttons[name].isHidden()
        assert not window._tool_actions[name].isEnabled()
    assert window._tool_actions["pencil"].isEnabled()


def test_showing_view_tools_enables_them_and_persists(window, settings, tmp_path):
    _open(window, tmp_path)
    window.set_show_view_tools(True)
    for name in VIEW_TOOL_NAMES:
        assert not window.tools_panel.buttons[name].isHidden()
        assert window._tool_actions[name].isEnabled()
    assert settings.show_view_tools is True
    window._tool_actions["zoom"].trigger()
    assert window.canvas.tool.name == "zoom"


def test_a_document_switch_does_not_rearm_a_hidden_view_tool(window, tmp_path):
    _open(window, tmp_path, "a.png")
    _open(window, tmp_path, "b.png")
    window._update_document_actions()
    for name in VIEW_TOOL_NAMES:
        assert not window._tool_actions[name].isEnabled()


def test_hiding_the_active_view_tool_returns_to_the_previous_one(window, tmp_path):
    _open(window, tmp_path)
    window.set_show_view_tools(True)
    window.select_tool("brush")
    window.select_tool("pan")
    window.set_show_view_tools(False)
    assert window.canvas.tool.name == "brush"
    assert window.tools_panel.selected_tool == "brush"


def test_a_stored_view_startup_tool_opens_on_the_pencil_while_hidden(qapp, settings):
    settings.startup_tool = "pan"
    win = MainWindow(settings=settings)
    try:
        assert win.canvas.tool.name == "pencil"
        assert settings.startup_tool == "pan"
    finally:
        win.close()
        dispose(qapp, win)
    settings.show_view_tools = True
    win = MainWindow(settings=settings)
    try:
        assert win.canvas.tool.name == "pan"
    finally:
        win.close()
        dispose(qapp, win)


def test_the_startup_combo_offers_view_tools_only_while_shown(window):
    from daubed.ui.settings_dialog import SettingsDialog

    dialog = SettingsDialog(window)
    try:
        def offered():
            return {
                dialog.startup_tool_combo.itemData(i)
                for i in range(dialog.startup_tool_combo.count())
            }

        assert not offered() & set(VIEW_TOOL_NAMES)
        dialog.view_tools_box.setChecked(True)
        assert window.show_view_tools is True
        assert set(VIEW_TOOL_NAMES) <= offered()
        assert offered() == set(TOOL_CLASSES)
    finally:
        dialog.close()
        dialog.deleteLater()


def test_the_view_tools_setting_has_a_transfer_row():
    rows = {row.name: row for row in settings_transfer.TOOLS_TABLE}
    row = rows["show_view_tools"]
    assert row.json_type == "bool"
    assert row.keys == ("tools/show_view_tools",)
