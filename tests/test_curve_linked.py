"""The curve editor's R+G+B view: one edit to Red, Green and Blue at once.

It is a widget view, never a stored fourth curve, so what these pin is the
view's behaviour (where RGB opens, what an edit and a Reset write, what the
ghosts and the note show) and that the value it produces is exactly the three
plain curves any other route would store.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import QEvent, QPointF, Qt
from PyQt5.QtGui import QMouseEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from daubed.core.options import CurveOption
from daubed.core.tone_curve import IDENTITY, build_lut, default_curves
from daubed.ui.option_fields import RGB_TINTS, field_for_option

BUMP = ((0, 0), (128, 128), (255, 255))
LOW = ((0, 0), (128, 40), (255, 255))
HIGH = ((0, 0), (128, 220), (255, 255))


def _curve_option() -> CurveOption:
    return CurveOption(
        "curve",
        "Curve",
        {"mode": "rgb", "style": "line", "channels": default_curves()},
    )


def _new_field(value=None):
    option = _curve_option()
    widget = field_for_option(option, value or option.default, lambda new: None)
    widget.show()
    QTest.qWaitForWindowExposed(widget)
    return widget


@pytest.fixture
def field(qapp):
    widget = _new_field()
    yield widget
    widget.close()
    widget.deleteLater()


def _seed(field, **channels) -> None:
    value = field.value()
    value["channels"].update(channels)
    field.show_value(value)


def _rgb(field):
    channels = field.value()["channels"]
    return channels["red"], channels["green"], channels["blue"]


def _send_mouse(graph, kind, x, y, button=Qt.NoButton, buttons=Qt.NoButton) -> None:
    point = QPointF(graph._to_pane(x, y).toPoint())
    QApplication.sendEvent(graph, QMouseEvent(kind, point, button, buttons, Qt.NoModifier))


def _drag(graph, start, end) -> None:
    """Press, one move and a release, delivered to the graph directly."""
    _send_mouse(graph, QEvent.MouseButtonPress, *start, Qt.LeftButton, Qt.LeftButton)
    _send_mouse(graph, QEvent.MouseMove, *end, Qt.NoButton, Qt.LeftButton)
    _send_mouse(graph, QEvent.MouseButtonRelease, *end, Qt.LeftButton, Qt.NoButton)


# ----------------------------------------------------------------------
# Where RGB opens
# ----------------------------------------------------------------------


def test_a_fresh_field_opens_on_r_g_b_in_rgb_mode(field):
    assert field._channel.currentData() == "linked"
    assert field._channel.currentText() == "R+G+B"


def test_the_linked_view_is_never_a_key_in_the_value(field):
    field._graph.points_changed.emit(LOW)
    assert "linked" not in field.value()["channels"]


# ----------------------------------------------------------------------
# What an edit writes
# ----------------------------------------------------------------------


def test_a_linked_drag_sets_all_three_and_one_undo_restores_each(field):
    """The positive control for the linked edit branch."""
    _seed(field, red=BUMP, green=LOW, blue=HIGH)
    _drag(field._graph, (128, 128), (128, 190))
    red, green, blue = _rgb(field)
    assert red != BUMP
    assert red == green == blue

    field.undo()

    assert _rgb(field) == (BUMP, LOW, HIGH)
    assert field._channel.currentData() == "linked"
    assert not field._undo_button.isEnabled()


def test_a_single_channel_edit_leaves_the_other_two_alone(field):
    field._channel.setCurrentIndex(field._channel.findData("green"))
    field._graph.points_changed.emit(LOW)
    assert _rgb(field) == (IDENTITY, LOW, IDENTITY)


def test_a_linked_reset_resets_all_three_in_one_step(field):
    _seed(field, red=BUMP, green=LOW, blue=HIGH)
    field._reset.click()
    assert _rgb(field) == (IDENTITY, IDENTITY, IDENTITY)
    assert len(field._undo) == 1

    field.undo()

    assert _rgb(field) == (BUMP, LOW, HIGH)


# ----------------------------------------------------------------------
# Ghosts and the note
# ----------------------------------------------------------------------


def _tint_at(graph, points, colour_index: int, x: int = 96) -> int:
    """How far the channel `colour_index` stands above the other two, at
    best, within a pixel of where `points` passes through input `x`."""
    image = graph.grab().toImage()
    y = int(build_lut(points, "line")[x])
    centre = graph._to_pane(x, y).toPoint()
    best = -255
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            pixel = image.pixelColor(centre.x() + dx, centre.y() + dy)
            channels = (pixel.red(), pixel.green(), pixel.blue())
            others = [c for i, c in enumerate(channels) if i != colour_index]
            best = max(best, channels[colour_index] - max(others))
    return best


def test_equal_curves_draw_no_ghosts(field):
    _seed(field, red=BUMP, green=BUMP, blue=BUMP)
    assert field._graph._ghosts == ()
    assert _tint_at(field._graph, LOW, 1) <= 2


def test_a_differing_green_draws_one_ghost_in_green_s_tint(field):
    _seed(field, green=LOW)
    ghosts = field._graph._ghosts
    assert len(ghosts) == 1
    assert ghosts[0][0] == LOW
    assert ghosts[0][1].rgb() == RGB_TINTS["green"].rgb()
    assert _tint_at(field._graph, LOW, 1) > 15
    assert _tint_at(field._graph, LOW, 2) <= 2


def test_ghosts_go_once_a_linked_edit_makes_the_three_equal(field):
    _seed(field, green=LOW)
    field._graph.points_changed.emit(HIGH)
    assert field._graph._ghosts == ()


def test_a_single_channel_view_draws_no_ghosts(field):
    _seed(field, green=LOW, blue=HIGH)
    field._channel.setCurrentIndex(field._channel.findData("red"))
    assert field._graph._ghosts == ()


def test_the_note_shows_only_off_the_graph_in_a_differing_linked_view(field):
    graph = field._graph
    readout = field._readout
    _seed(field, green=LOW)
    assert readout.text() == "Green differs from Red; an edit here sets all three"

    _send_mouse(graph, QEvent.MouseMove, 40, 60)
    assert readout.text().startswith("In: ")
    QApplication.sendEvent(graph, QEvent(QEvent.Leave))
    assert readout.text() == "Green differs from Red; an edit here sets all three"

    _seed(field, blue=HIGH)
    assert readout.text() == "Green and Blue differ from Red; an edit here sets all three"

    field._channel.setCurrentIndex(field._channel.findData("red"))
    assert readout.text() == ""
    field._channel.setCurrentIndex(field._channel.findData("linked"))
    _seed(field, green=IDENTITY, blue=IDENTITY)
    assert readout.text() == ""


def test_the_readout_is_sized_for_its_longest_note_up_front(field):
    """A label that grew with its text would resize the dialog each time the
    pointer left the graph, or clip the note where the dialog cannot grow."""
    before = field.sizeHint().width()
    _seed(field, green=LOW, blue=HIGH)
    readout = field._readout
    assert "Green and Blue" in readout.text()
    assert readout.minimumWidth() >= readout.sizeHint().width()
    field.layout().invalidate()
    field.layout().activate()
    assert field.sizeHint().width() == before
    assert readout.width() >= readout.sizeHint().width()


# ----------------------------------------------------------------------
# The remembered channel
# ----------------------------------------------------------------------


def test_the_channel_last_shown_is_where_the_next_editor_opens(qapp):
    """The positive control for the autouse reset, run before the fresh-field
    test with randomisation off. Ends with a non-linked channel remembered."""
    from ops_fixtures import rgba_doc

    from daubed.ops.curves import CurvesOperation
    from daubed.ui.operation_dialog import OperationDialog

    first = _new_field()
    first._channel.setCurrentIndex(first._channel.findData("green"))
    first.close()
    second = _new_field()
    assert second._channel.currentData() == "green"
    second.close()

    hsv = {"mode": "hsv", "style": "line", "channels": default_curves()}
    third = _new_field(hsv)
    assert third._channel.currentData() == "hue"
    third._channel.setCurrentIndex(third._channel.findData("saturation"))
    third.close()
    fourth = _new_field(hsv)
    assert fourth._channel.currentData() == "saturation"
    fourth.close()

    dialog = OperationDialog(CurvesOperation(), rgba_doc())
    curve = dialog._resettable["curve"][1]
    curve._mode.setCurrentIndex(curve._mode.findData("rgb"))
    curve._channel.setCurrentIndex(curve._channel.findData("blue"))
    dialog.reject()
    again = OperationDialog(CurvesOperation(), rgba_doc())
    assert again._resettable["curve"][1]._channel.currentData() == "blue"
    for widget in (first, second, third, fourth, dialog, again):
        widget.deleteLater()


def test_an_undo_that_moves_the_view_is_remembered(field):
    field._channel.setCurrentIndex(field._channel.findData("green"))
    field._graph.points_changed.emit(LOW)
    field._record()
    field._graph.points_changed.emit(HIGH)
    field._settle()
    field._channel.setCurrentIndex(field._channel.findData("red"))
    field.undo()
    assert field._channel.currentData() == "green"
    later = _new_field()
    assert later._channel.currentData() == "green"
    later.close()
    later.deleteLater()


# ----------------------------------------------------------------------
# The value is three plain curves
# ----------------------------------------------------------------------


def test_a_linked_edit_applies_exactly_as_the_same_three_curves_stored_by_hand(qapp):
    from ops_fixtures import rgba_doc

    from daubed.ops.curves import CurvesOperation
    from daubed.ui.operation_dialog import OperationDialog

    dialog = OperationDialog(CurvesOperation(), rgba_doc())
    curve = dialog._resettable["curve"][1]
    assert curve._channel.currentData() == "linked"

    curve._graph.points_changed.emit(IDENTITY)
    untouched = rgba_doc()
    before = untouched.layers[0].pixels.copy()
    assert CurvesOperation().apply(untouched, dialog.values()) is False
    np.testing.assert_array_equal(untouched.layers[0].pixels, before)

    curve._graph.points_changed.emit(LOW)
    linked = rgba_doc()
    by_hand = rgba_doc()
    stored = {
        "mode": "rgb",
        "style": dialog.values()["curve"]["style"],
        "channels": {**default_curves(), "red": LOW, "green": LOW, "blue": LOW},
    }
    assert CurvesOperation().apply(linked, dialog.values()) is True
    assert CurvesOperation().apply(by_hand, {"curve": stored}) is True
    np.testing.assert_array_equal(linked.layers[0].pixels, by_hand.layers[0].pixels)
    dialog.deleteLater()
