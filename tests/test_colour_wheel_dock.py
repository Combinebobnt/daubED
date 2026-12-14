"""The Colour Wheel dock: a live view of the Colours panel's active slot."""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt5.QtGui import QMouseEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QSlider

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.ui.colour_wheel_dock import NO_IMAGE_REASON, SETTLE_DELAY_MS
from daubed.ui.colours_panel import INDEXED_REASON, ColourWheel, hs_at, wheel_point


def _rgba_document() -> Document:
    return Document(
        size=Size(8, 6),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((6, 8, 4), dtype=np.uint8), name="L0")],
    )


def _indexed_document() -> Document:
    entries = np.array([[0, 0, 0, 0], [255, 0, 0, 255]], dtype=np.uint8)
    return Document(
        size=Size(8, 6),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((6, 8), dtype=np.uint8), name="L0")],
        palette=Palette(entries=entries, trns_length=2),
    )


@pytest.fixture
def opened(window):
    window._adopt_document(_rgba_document(), None)
    panel = window.colours_panel
    panel.set_primary((255, 0, 0, 255))
    panel.set_secondary((0, 0, 255, 255))
    return window, panel, window.colour_wheel_dock


def _shown_wheel(window):
    """Mouse events reach only a shown widget."""
    window.show()
    QTest.qWaitForWindowExposed(window)
    dock = window.colour_wheel_dock
    dock.show()
    dock.raise_()
    QApplication.processEvents()
    assert dock.wheel.width() >= 150
    return dock.wheel


def _press_move_release(wheel, points):
    first, *rest = points
    QTest.mousePress(wheel, Qt.LeftButton, Qt.NoModifier, QPoint(*first))
    for point in rest:
        # `QTest.mouseMove` carries no buttons, which a drag needs.
        QApplication.sendEvent(wheel, QMouseEvent(
            QEvent.MouseMove, QPointF(*point), Qt.NoButton, Qt.LeftButton, Qt.NoModifier
        ))
    QTest.mouseRelease(wheel, Qt.LeftButton, Qt.NoModifier, QPoint(*points[-1]))


def _point(wheel, hue, saturation):
    x, y = wheel_point(wheel._edge(), hue, saturation)
    left, top = wheel._offset()
    return round(x) + left, round(y) + top


# ----------------------------------------------------------------------
# Editing the active slot
# ----------------------------------------------------------------------


@pytest.mark.parametrize("slot", [0, 1])
def test_a_wheel_pick_edits_the_active_slot_alone_and_announces_once(opened, slot):
    window, panel, dock = opened
    panel.set_active_slot(slot)
    before = (panel.primary_color, panel.secondary_color)
    heard = {"primary": [], "secondary": []}
    panel.primary_changed.connect(heard["primary"].append)
    panel.secondary_changed.connect(heard["secondary"].append)

    dock.wheel.picked_hs.emit(120, 255)

    colours = [panel.primary_color, panel.secondary_color]
    assert colours[slot] == (0, 255, 0, 255)
    assert colours[1 - slot] == before[1 - slot]
    assert panel.active_hsv[:2] == (120, 255)
    assert len(heard[("primary", "secondary")[slot]]) == 1
    assert heard[("primary", "secondary")[1 - slot]] == []


def test_the_slot_swatches_share_one_active_slot_with_the_colours_page(opened):
    window, panel, dock = opened
    QTest.mouseClick(dock.slot_swatches[1], Qt.LeftButton)
    assert panel.active_slot == 1
    assert panel.secondary._active

    QTest.mouseClick(panel.primary, Qt.LeftButton)
    assert dock.slot_swatches[0]._active and not dock.slot_swatches[1]._active
    assert dock.hex_edit.text() == "FF0000FF"


def test_swap_reset_and_an_outside_pick_resync_the_dock(opened):
    window, panel, dock = opened
    panel.swap()
    assert dock.slot_swatches[0].color == (0, 0, 255, 255)
    assert dock.hex_edit.text() == "0000FFFF"

    panel.set_primary((10, 20, 30, 255))  # what the eyedropper calls
    assert dock.hex_edit.text() == "0A141EFF"

    panel.reset_to_defaults()
    assert dock.slot_swatches[0].color == panel.primary_color
    # Reset builds fresh tracked colours; the dock must edit the new one.
    assert dock.controls.colour is panel.active_tracked
    dock.wheel.picked_hs.emit(30, 255)
    assert panel.active_hsv[:2] == (30, 255)


def test_a_grey_keeps_its_hue_through_the_dock(opened):
    """Shared, not copied: the Colours page drags S to 0 and the dock's wheel
    still marks the hue it was given."""
    window, panel, dock = opened
    dock.wheel.picked_hs.emit(200, 128)
    panel.sliders["s"].setValue(0)
    assert dock.wheel.marker == (200, 0)
    dock.wheel.picked_hs.emit(200, 255)
    assert panel.active_hsv[0] == 200


# ----------------------------------------------------------------------
# Settling into Recent
# ----------------------------------------------------------------------


def test_a_wheel_drag_is_one_recent_entry(opened):
    """Control: settle on every edit regardless of drag, and three land."""
    window, panel, dock = opened
    wheel = _shown_wheel(window)
    _press_move_release(
        wheel, [_point(wheel, 60, 250), _point(wheel, 90, 250), _point(wheel, 120, 250)]
    )
    assert panel.active_hsv[0] == 120
    assert window.recent_colours.colours == (panel.primary_color,)


def test_a_drag_back_to_the_settled_colour_remembers_nothing(opened):
    """Control: drop the last-settled comparison, and the unchanged colour
    is remembered."""
    window, panel, dock = opened
    wheel = _shown_wheel(window)
    start = _point(wheel, 120, 250)
    _press_move_release(wheel, [start])
    settled = panel.primary_color
    assert window.recent_colours.colours == (settled,)
    # Counted at the signal: Recent deduplicates, so a repeat would not show there.
    heard = []
    dock.colour_settled.connect(heard.append)
    _press_move_release(wheel, [_point(wheel, 200, 250), start])
    assert panel.primary_color == settled
    assert heard == []


def test_an_unchanged_hex_entry_after_an_outside_edit_settles_nothing(opened):
    window, panel, dock = opened
    panel.sliders["g"].setValue(128)
    heard = []
    panel.primary_changed.connect(heard.append)
    dock.hex_edit.setText(dock.hex_edit.text())
    dock.hex_edit.editingFinished.emit()
    assert heard == []
    assert window.recent_colours.colours == ()


def _pause() -> None:
    QTest.qWait(SETTLE_DELAY_MS + 100)


def test_a_run_of_slider_page_steps_settles_once_after_the_pause(opened):
    window, panel, dock = opened
    for _ in range(3):
        dock.fields["v"].slider.triggerAction(QSlider.SliderPageStepSub)
    assert window.recent_colours.colours == ()
    _pause()
    assert window.recent_colours.colours == (panel.primary_color,)


def test_ten_spin_arrow_steps_are_one_recent_entry(opened):
    """Recent holds ten, so a settle per step would flush it whole.

    Control: settle at once in `_on_edited` instead of starting the timer,
    and ten entries land.
    """
    window, panel, dock = opened
    for _ in range(10):
        dock.fields["v"].spin.stepBy(-1)
    _pause()
    assert window.recent_colours.colours == (panel.primary_color,)


def test_a_slot_switch_lands_a_pending_step_as_the_colour_it_was(opened):
    """Control: drop the flush in `_on_panel_changed`, and nothing is remembered,
    since the reseed takes the new slot's colour as already settled."""
    window, panel, dock = opened
    dock.fields["v"].spin.stepBy(-1)
    stepped = panel.primary_color
    panel.set_active_slot(1)
    assert window.recent_colours.colours == (stepped,)
    _pause()
    assert window.recent_colours.colours == (stepped,)


def test_enter_in_a_field_lands_the_pending_step_at_once(opened):
    window, panel, dock = opened
    dock.fields["v"].spin.stepBy(-1)
    dock.fields["v"].spin.editingFinished.emit()
    assert window.recent_colours.colours == (panel.primary_color,)


@pytest.mark.parametrize("how", ["hide", "disable"])
def test_a_wheel_drag_cut_short_still_ends_the_gesture(opened, how):
    """A hidden or disabled wheel never gets its release; a drag left open
    would hold every later settle back as "dragging".

    Control: drop `_end_drag` from `hideEvent` (or `changeEvent`), and the
    wheel keeps tracking and nothing is remembered.
    """
    window, panel, dock = opened
    wheel = _shown_wheel(window)
    point = QPoint(*_point(wheel, 120, 250))
    QTest.mousePress(wheel, Qt.LeftButton, Qt.NoModifier, point)
    try:
        assert wheel.is_tracking
        if how == "hide":
            dock.hide()
        else:
            wheel.setEnabled(False)
        assert not wheel.is_tracking
        assert window.recent_colours.colours == (panel.primary_color,)
    finally:
        dock.show()
        wheel.setEnabled(True)
        QApplication.processEvents()
        QTest.mouseRelease(wheel, Qt.LeftButton, Qt.NoModifier, point)


def test_the_recent_row_follows_the_window_and_a_click_sets_the_slot(opened):
    window, panel, dock = opened
    window.remember_colour((1, 2, 3, 255))
    assert dock.recent.favourites.colours == ((1, 2, 3, 255),)
    dock.wheel.picked_hs.emit(120, 255)
    dock.flush_settle()
    assert dock.recent.favourites.colours[0] == (0, 255, 0, 255)

    panel.set_active_slot(1)
    dock._on_recent_chosen((1, 2, 3, 255))
    assert panel.secondary_color == (1, 2, 3, 255)
    assert window.recent_colours.colours[0] == (1, 2, 3, 255)


# ----------------------------------------------------------------------
# Focus
# ----------------------------------------------------------------------


def _shown_with_canvas_focus(window):
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.colour_wheel_dock.show()
    window.colour_wheel_dock.raise_()
    QApplication.processEvents()
    window.canvas.setFocus(Qt.OtherFocusReason)
    QApplication.processEvents()
    assert QApplication.focusWidget() is window.canvas


def test_mouse_controls_leave_the_canvas_focused(opened):
    """Controls: give the scroll area its default focus policy (the wheel and
    swatch clicks then focus it), or the sliders click focus."""
    window, panel, dock = opened
    _shown_with_canvas_focus(window)
    window.remember_colour((1, 2, 3, 255))
    QApplication.processEvents()
    for widget, point in (
        (dock.wheel, dock.wheel.rect().center()),
        (dock.slot_swatches[1], dock.slot_swatches[1].rect().center()),
        (dock.recent, QPoint(4, 4)),
        (dock.fields["v"].slider, dock.fields["v"].slider.rect().center()),
    ):
        QTest.mouseClick(widget, Qt.LeftButton, Qt.NoModifier, point)
        QApplication.processEvents()
        assert QApplication.focusWidget() is window.canvas, widget


def test_a_typed_spin_box_hands_focus_back_to_the_canvas(opened):
    """Control: drop the `field_settled` connection, and focus stays in the box."""
    window, panel, dock = opened
    _shown_with_canvas_focus(window)
    spin = dock.fields["a"].spin
    QTest.mouseClick(spin, Qt.LeftButton)
    spin.setFocus(Qt.MouseFocusReason)
    spin.selectAll()
    QTest.keyClicks(spin, "100")
    QTest.keyClick(spin, Qt.Key_Return)
    QApplication.processEvents()
    assert panel.primary_color[3] == 100
    assert QApplication.focusWidget() is window.canvas


def test_leaving_a_spin_box_for_the_hex_field_keeps_focus_there(opened):
    window, panel, dock = opened
    _shown_with_canvas_focus(window)
    spin = dock.fields["a"].spin
    spin.setFocus(Qt.MouseFocusReason)
    QApplication.processEvents()
    dock.hex_edit.setFocus(Qt.MouseFocusReason)
    QApplication.processEvents()
    assert QApplication.focusWidget() is dock.hex_edit


# ----------------------------------------------------------------------
# Document gating and layout
# ----------------------------------------------------------------------


def test_disabled_with_the_reason_unless_truecolour(window):
    dock = window.colour_wheel_dock
    assert not dock.wheel.isEnabled()
    assert dock.reason.text() == NO_IMAGE_REASON

    window._adopt_document(_indexed_document(), None)
    controls = (dock.wheel, dock.hex_edit, dock.recent, *dock.slot_swatches,
                *dock.fields.values())
    assert not any(widget.isEnabled() for widget in controls)
    assert dock.reason.text() == INDEXED_REASON
    assert not dock.reason.isHidden()

    window._adopt_document(_rgba_document(), None)
    assert all(widget.isEnabled() for widget in controls)
    assert dock.reason.isHidden()


def test_hidden_in_the_default_layout_and_the_view_toggle_raises_it(window):
    """Controls: skip the `hide()` at build, or drop the toggle's raise."""
    window.show()
    QTest.qWaitForWindowExposed(window)
    dock = window.colour_wheel_dock
    assert dock.isHidden()
    assert dock in window.tabifiedDockWidgets(window.layers_panel)

    dock.toggleViewAction().trigger()
    QApplication.processEvents()
    assert not dock.visibleRegion().isEmpty()

    window.reset_panel_layout()
    QApplication.processEvents()
    assert dock.isHidden()


def test_the_disc_is_centred_in_a_non_square_wheel(qapp):
    """A 300x200 wheel paints and picks as a 200x200 one shifted 50px right;
    a press in the margin picks nothing."""
    wheel = ColourWheel()
    wheel.resize(300, 200)
    wheel.set_marker(45, 200)
    x, y = wheel.marker_position()
    square_x, square_y = wheel_point(200, 45, 200)
    assert (x, y) == pytest.approx((square_x + 50, square_y))

    picked = []
    wheel.picked_hs.connect(lambda h, s: picked.append((h, s)))
    QTest.mouseClick(wheel, Qt.LeftButton, Qt.NoModifier, QPoint(20, 100))
    assert picked == []
    QTest.mouseClick(wheel, Qt.LeftButton, Qt.NoModifier, QPoint(round(x), round(y)))
    assert picked == [hs_at(200, round(x) - 50, round(y))]
    wheel.deleteLater()
