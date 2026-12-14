"""The curve editor's own Undo and Redo, inside the Curves dialog.

Nothing a curve edit does reaches the document until the dialog is accepted,
so the document's history cannot take a mis-dragged point back. These pin
what one step is (one gesture, one mode, style or reset, one Restore
Defaults), that undo restores the channel on show along with the value, that
it reports itself to the dialog like any edit, and which keys reach it.
"""

from __future__ import annotations

import pytest
from PyQt5.QtCore import QEvent, QPointF, Qt
from PyQt5.QtGui import QMouseEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from daubed.core.options import CurveOption
from daubed.core.tone_curve import IDENTITY, default_curves
from daubed.ui.option_fields import field_for_option

BUMP = ((0, 0), (128, 128), (255, 255))


def _curve_option() -> CurveOption:
    return CurveOption(
        "curve",
        "Curve",
        {"mode": "rgb", "style": "line", "channels": default_curves()},
    )


@pytest.fixture
def field(qapp):
    """A shown curve field, so the graph has real geometry to press on."""
    option = _curve_option()
    seen: list = []
    widget = field_for_option(option, option.default, seen.append)
    widget.seen = seen
    widget.show()
    QTest.qWaitForWindowExposed(widget)
    yield widget
    widget.close()
    widget.deleteLater()


def _seed(field, **channels) -> None:
    value = field.value()
    value["channels"].update(channels)
    field.show_value(value)


def _pane(graph, x, y):
    return graph._to_pane(x, y).toPoint()


def _press(graph, x, y, button=Qt.LeftButton) -> None:
    QTest.mousePress(graph, button, Qt.NoModifier, _pane(graph, x, y))


def _move(graph, x, y) -> None:
    # Sent directly: `QTest.mouseMove` moves the real cursor, which does not
    # reliably reach the widget under the offscreen platform.
    move = QMouseEvent(
        QEvent.MouseMove,
        QPointF(_pane(graph, x, y)),
        Qt.NoButton,
        Qt.LeftButton,
        Qt.NoModifier,
    )
    QApplication.sendEvent(graph, move)


def _release(graph, x, y, button=Qt.LeftButton) -> None:
    QTest.mouseRelease(graph, button, Qt.NoModifier, _pane(graph, x, y))


def _undo_count(field) -> int:
    return len(field._undo)


def _red(field):
    return field.value()["channels"]["red"]


def _show_channel(field, name: str) -> None:
    field._channel.setCurrentIndex(field._channel.findData(name))


# ----------------------------------------------------------------------
# What one step is
# ----------------------------------------------------------------------


def test_a_press_three_moves_and_a_release_are_one_step(field):
    """The positive control for drag granularity: one gesture, one Undo."""
    _seed(field, red=BUMP)
    graph = field._graph
    _press(graph, 128, 128)
    for y in (150, 170, 190):
        _move(graph, 128, y)
    _release(graph, 128, 190)
    assert _red(field) != BUMP

    field.undo()

    assert _red(field) == BUMP
    assert not field._undo_button.isEnabled()


def test_a_press_that_adds_a_point_is_one_step_with_no_move(field):
    graph = field._graph
    _press(graph, 64, 200)
    _release(graph, 64, 200)
    assert len(_red(field)) == 3

    field.undo()

    assert _red(field) == IDENTITY
    assert _undo_count(field) == 0


def test_a_click_on_a_handle_without_moving_records_nothing(field):
    """The positive control for `_settle`'s equality pop."""
    _seed(field, red=BUMP)
    graph = field._graph
    _press(graph, 128, 128)
    _release(graph, 128, 128)
    assert _red(field) == BUMP
    assert not field._undo_button.isEnabled()
    assert _undo_count(field) == 0


def test_a_right_click_remove_is_one_step(field):
    _seed(field, red=BUMP)
    graph = field._graph
    _press(graph, 128, 128, Qt.RightButton)
    _release(graph, 128, 128, Qt.RightButton)
    assert _red(field) == IDENTITY

    field.undo()

    assert _red(field) == BUMP
    assert _undo_count(field) == 0


def test_mode_style_and_reset_are_each_one_step(field):
    _seed(field, red=BUMP)
    field._mode.setCurrentIndex(field._mode.findData("hsv"))
    assert _undo_count(field) == 1
    field._style.setCurrentIndex(field._style.findData("spline"))
    assert _undo_count(field) == 2
    field._mode.setCurrentIndex(field._mode.findData("rgb"))
    _show_channel(field, "red")
    field._reset.click()
    assert _undo_count(field) == 4
    assert _red(field) == IDENTITY

    field.undo()
    assert _red(field) == BUMP
    field.undo()
    assert field.value()["mode"] == "hsv"
    field.undo()
    assert field.value()["style"] == "line"
    field.undo()
    assert field.value()["mode"] == "rgb"
    assert _undo_count(field) == 0


def test_reset_on_a_channel_already_at_the_identity_records_nothing(field):
    _show_channel(field, "green")
    field._reset.click()
    assert _undo_count(field) == 0
    assert not field._undo_button.isEnabled()


def test_undo_shows_the_channel_the_edit_was_made_on(field):
    """Without the channel in the step, undoing a Green edit while Red is on
    show would change nothing the user can see."""
    _show_channel(field, "green")
    graph = field._graph
    _press(graph, 64, 200)
    _release(graph, 64, 200)
    assert field.value()["channels"]["green"] != IDENTITY
    _show_channel(field, "red")

    field.undo()

    assert field._channel.currentData() == "green"
    assert field.value()["channels"]["green"] == IDENTITY
    assert graph.points == IDENTITY


# ----------------------------------------------------------------------
# Redo
# ----------------------------------------------------------------------


def test_redo_replays_an_undone_step(field):
    graph = field._graph
    _press(graph, 64, 200)
    _release(graph, 64, 200)
    edited = _red(field)
    field.undo()
    assert field._redo_button.isEnabled()

    field.redo()

    assert _red(field) == edited
    assert not field._redo_button.isEnabled()
    assert field._undo_button.isEnabled()


def test_a_new_edit_clears_redo_but_a_no_op_click_does_not(field):
    """The positive control for clearing Redo only when a step is kept."""
    _seed(field, red=BUMP)
    graph = field._graph
    _press(graph, 64, 200)
    _release(graph, 64, 200)
    field.undo()
    assert field._redo_button.isEnabled()

    _press(graph, 128, 128)
    _release(graph, 128, 128)
    assert field._redo_button.isEnabled()

    _press(graph, 200, 40)
    _release(graph, 200, 40)
    assert not field._redo_button.isEnabled()


def test_both_buttons_open_disabled(field):
    assert not field._undo_button.isEnabled()
    assert not field._redo_button.isEnabled()


def test_show_value_touches_neither_list(field):
    """The dialog restates fields through `show_value` after ordinary edits,
    so recording there would leave phantom steps."""
    _seed(field, red=BUMP)
    field.show_value(field.value())
    assert _undo_count(field) == 0
    assert field._redo == []


def test_the_buttons_keep_their_own_tips_through_the_field_s_forwarding(field):
    field.set_undo_keys(("Ctrl+Z",), ("Ctrl+Shift+Z",))
    field.setToolTip("Not available on this image.")
    assert "Ctrl+Z" in field._undo_button.toolTip()
    assert "Ctrl+Shift+Z" in field._redo_button.toolTip()
    assert field._mode.toolTip() == "Not available on this image."


# ----------------------------------------------------------------------
# Through the dialog
# ----------------------------------------------------------------------


def _curves_dialog(parent=None):
    from ops_fixtures import rgba_doc

    from daubed.ops.curves import CurvesOperation
    from daubed.ui.operation_dialog import OperationDialog

    seen: list = []
    dialog = OperationDialog(CurvesOperation(), rgba_doc(), parent, preview=seen.append)
    return dialog, dialog._resettable["curve"][1], seen


def test_undo_and_redo_reach_the_dialog_s_values_and_preview(qapp):
    """The positive control for undo emitting `curve_changed`."""
    dialog, field, seen = _curves_dialog()
    field._mode.setCurrentIndex(field._mode.findData("hsv"))
    assert dialog._values["curve"]["mode"] == "hsv"
    pushes = len(seen)

    field.undo()

    assert dialog._values["curve"]["mode"] == "rgb"
    assert len(seen) == pushes + 1

    field.redo()

    assert dialog._values["curve"]["mode"] == "hsv"
    assert len(seen) == pushes + 2
    dialog.deleteLater()


def test_restore_defaults_is_one_step_and_undo_brings_every_channel_back(qapp):
    """The positive control for the dialog's `show_value_undoably` seam."""
    dialog, field, _seen = _curves_dialog()
    value = field.value()
    value["channels"].update(red=BUMP, green=((0, 30), (255, 255)), cyan=BUMP)
    value["mode"] = "cmyk"
    field.show_value(value)
    dialog._set_value("curve", field.value())
    assert len(field._undo) == 0, "a restate must record nothing"

    dialog._restore_defaults()
    assert field.value()["channels"]["red"] == IDENTITY
    assert len(field._undo) == 1

    field.undo()

    assert field.value() == value
    assert dialog._values["curve"] == value
    dialog.deleteLater()


# ----------------------------------------------------------------------
# Keys
# ----------------------------------------------------------------------


def _activate(dialog) -> None:
    dialog.show()
    QApplication.setActiveWindow(dialog)
    QTest.qWaitForWindowExposed(dialog)


def _dirty(field) -> None:
    field._mode.setCurrentIndex(field._mode.findData("hsv"))


def test_ctrl_z_undoes_inside_a_parentless_dialog(qapp):
    dialog, field, _seen = _curves_dialog()
    _activate(dialog)
    _dirty(field)

    QTest.keyClick(dialog, Qt.Key_Z, Qt.ControlModifier)

    assert field.value()["mode"] == "rgb"
    QTest.keyClick(dialog, Qt.Key_Z, Qt.ControlModifier | Qt.ShiftModifier)
    assert field.value()["mode"] == "hsv"
    dialog.close()
    dialog.deleteLater()


def test_a_rebound_undo_key_is_the_one_the_dialog_answers(window):
    window.set_keybind("edit-undo", 0, "Ctrl+Alt+U")
    dialog, field, _seen = _curves_dialog(window)
    _activate(dialog)
    _dirty(field)

    QTest.keyClick(dialog, Qt.Key_Z, Qt.ControlModifier)
    assert field.value()["mode"] == "hsv"

    QTest.keyClick(dialog, Qt.Key_U, Qt.ControlModifier | Qt.AltModifier)
    assert field.value()["mode"] == "rgb"
    assert "Ctrl+Alt+U" in field._undo_button.toolTip()
    dialog.close()
    dialog.deleteLater()


def test_an_unbound_undo_has_no_key_but_the_button_still_works(window):
    window.set_keybind("edit-undo", 0, "")
    dialog, field, _seen = _curves_dialog(window)
    _activate(dialog)
    _dirty(field)
    assert field._undo_action.shortcut().isEmpty()
    assert field._undo_button.toolTip() == "Undo the last curve edit"

    QTest.keyClick(dialog, Qt.Key_Z, Qt.ControlModifier)
    assert field.value()["mode"] == "hsv"

    field._undo_button.click()
    assert field.value()["mode"] == "rgb"
    dialog.close()
    dialog.deleteLater()


def test_the_window_s_own_undo_does_not_fire_under_the_dialog(window, tmp_path):
    """Ctrl+Z in the dialog undoes the curve, never the document behind it.

    The window's half is checked too, after the dialog closes, so this cannot
    pass merely because no key reaches any action in this harness.
    """
    from ops_fixtures import rgba_doc

    from daubed.io import png_doc

    path = tmp_path / "truecolour.png"
    png_doc.save(rgba_doc(w=12, h=8), path)
    window.load_path(path)
    window._apply_operation("invert", {})
    history = window.document.history
    assert len(history.undo_items()) == 1
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)

    dialog, field, _seen = _curves_dialog(window)
    _activate(dialog)
    _dirty(field)
    QTest.keyClick(dialog, Qt.Key_Z, Qt.ControlModifier)

    assert field.value()["mode"] == "rgb"
    assert len(history.undo_items()) == 1
    dialog.close()
    dialog.deleteLater()

    QApplication.setActiveWindow(window)
    QTest.keyClick(window, Qt.Key_Z, Qt.ControlModifier)
    assert len(history.undo_items()) == 0
