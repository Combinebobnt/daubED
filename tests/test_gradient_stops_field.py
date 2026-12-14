"""The `GradientOption` stops editor: adding, moving and removing stops, the
stop floor, its own undo, and its look while greyed. Offscreen, and every
press is released (a held button turns later moves into drags)."""

from __future__ import annotations

import pytest
from PyQt5.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt5.QtGui import QColor, QMouseEvent, QPalette, QWindow
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QLabel, QWidget

from daubed.core.gradient_map import BLACK_TO_WHITE, MAX_STOPS, RampDrawing, build_ramp_rgba
from daubed.core.options import GradientOption
from daubed.ui import modal_pick
from daubed.ui.gradient_stops_field import (
    CEILING_REASON,
    FLOOR_REASON,
    MIDPOINT_HARD_STEP_REASON,
    MIDPOINT_LAST_REASON,
    MIDPOINT_TIP,
    GradientStopsBar,
    OptionGradientField,
)
from daubed.ui.option_fields import field_for_option

THREE = ((0, (0, 0, 0)), (128, (255, 0, 0)), (255, (255, 255, 255)))
RGB_W = (255, 255, 255)


@pytest.fixture
def field(qapp):
    option = GradientOption("gradient", "Gradient", THREE)
    seen: list = []
    widget = field_for_option(option, option.default, seen.append)
    widget.seen = seen
    widget.resize(400, widget.sizeHint().height())
    widget.show()
    QTest.qWaitForWindowExposed(widget)
    yield widget
    widget.close()
    widget.deleteLater()


def _handle(bar, position) -> QPoint:
    return QPoint(round(bar.x_for(position)), round(bar._bar_rect().bottom() + 4))


def _on_bar(bar, position) -> QPoint:
    return QPoint(round(bar.x_for(position)), round(bar._bar_rect().center().y()))


def _move(bar, point) -> None:
    QApplication.sendEvent(
        bar,
        QMouseEvent(QEvent.MouseMove, QPointF(point), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier),
    )


def _drag(bar, start: QPoint, end: QPoint) -> None:
    QTest.mousePress(bar, Qt.LeftButton, Qt.NoModifier, start)
    _move(bar, QPoint((start.x() + end.x()) // 2, end.y()))
    _move(bar, end)
    QTest.mouseRelease(bar, Qt.LeftButton, Qt.NoModifier, end)


def test_the_field_dispatches_and_shows_its_value(field):
    assert isinstance(field, OptionGradientField)
    assert field.value() == THREE


def test_clicking_empty_bar_adds_a_stop_coloured_as_the_ramp_was(field):
    bar = field._bar
    point = _on_bar(bar, 64)
    QTest.mousePress(bar, Qt.LeftButton, Qt.NoModifier, point)
    QTest.mouseRelease(bar, Qt.LeftButton, Qt.NoModifier, point)
    stops = field.value()
    assert len(stops) == 4
    position, rgb = stops[1]
    assert abs(position - 64) <= 1
    # The black-to-red segment at `position` is (2 * position, 0, 0) rounded.
    assert abs(rgb[0] - position * 255 / 128) <= 1
    assert rgb[1:] == (0, 0)
    assert field.seen[-1] == stops
    assert bar.selected == 1


def test_dragging_a_handle_moves_it_and_holds_it_at_a_neighbour(field):
    bar = field._bar
    _drag(bar, _handle(bar, 128), _handle(bar, 200))
    assert abs(field.value()[1][0] - 200) <= 1
    # Past the last stop it stops on that stop's position, not beyond.
    _drag(bar, _handle(bar, field.value()[1][0]), QPoint(bar.width() + 50, _handle(bar, 0).y()))
    assert field.value()[1][0] == 255
    assert [p for p, _rgb in field.value()] == [0, 255, 255]


def test_right_click_removes_a_stop(field):
    bar = field._bar
    point = _handle(bar, 128)
    QTest.mousePress(bar, Qt.RightButton, Qt.NoModifier, point)
    QTest.mouseRelease(bar, Qt.RightButton, Qt.NoModifier, point)
    assert field.value() == (THREE[0], THREE[2])


def test_delete_removes_the_selected_stop_then_the_floor_refuses(field):
    bar = field._bar
    bar.select(1)
    QTest.keyClick(bar, Qt.Key_Delete)
    assert field.value() == (THREE[0], THREE[2])
    QTest.keyClick(bar, Qt.Key_Delete)
    assert field.value() == (THREE[0], THREE[2])
    assert field._readout.text() == FLOOR_REASON
    assert len(field._undo) == 1


def test_the_editor_takes_stops_up_to_the_core_cap(field):
    """The editor's ceiling is the option's, which defaults to the core's:
    a 17th stop is taken, a 257th refused with the cap named."""
    bar = field._bar
    sixteen = tuple((i * 17, (i, i, i)) for i in range(16))
    field.show_value(sixteen)
    assert bar.add_stop(250) is not None
    assert len(field.value()) == 17
    full = tuple((i, (i, i, i)) for i in range(MAX_STOPS))
    field.show_value(full)
    assert bar.add_stop(100) is None
    assert field.value() == full
    assert field._readout.text() == CEILING_REASON.format(count=256)


def test_delete_during_a_drag_ends_the_drag(field):
    """Holding the last stop, Delete, then a move: the move must not reach
    an index the removal emptied."""
    bar = field._bar
    start = _handle(bar, 255)
    QTest.mousePress(bar, Qt.LeftButton, Qt.NoModifier, start)
    QTest.keyClick(bar, Qt.Key_Delete)
    _move(bar, _handle(bar, 30))
    QTest.mouseRelease(bar, Qt.LeftButton, Qt.NoModifier, _handle(bar, 30))
    assert field.value() == THREE[:2]


def test_two_stops_stacked_at_the_end_can_be_pulled_apart(field):
    bar = field._bar
    _drag(bar, _handle(bar, 128), QPoint(bar.width() + 50, _handle(bar, 0).y()))
    bar.select(0)
    _drag(bar, _handle(bar, 255), _handle(bar, 200))
    positions = [p for p, _rgb in field.value()]
    assert positions[0] == 0 and positions[2] == 255
    assert abs(positions[1] - 200) <= 1


def test_removing_another_stop_keeps_the_selected_one_selected(field):
    bar = field._bar
    bar.select(2)
    point = _handle(bar, 128)
    QTest.mousePress(bar, Qt.RightButton, Qt.NoModifier, point)
    QTest.mouseRelease(bar, Qt.RightButton, Qt.NoModifier, point)
    assert bar.stops[bar.selected] == THREE[2]


def test_a_picked_alpha_does_not_stay_on_the_button(field):
    field._bar.select(1)
    field._colour.colour_changed.emit((255, 0, 0, 80))
    assert field._colour._value == (255, 0, 0, 255)


def test_show_value_emits_nothing_and_records_nothing(field):
    field.show_value(((0, (1, 2, 3)), (255, (4, 5, 6))))
    assert field.seen == []
    assert field._undo == []
    assert field.value() == ((0, (1, 2, 3)), (255, (4, 5, 6)))


def test_undo_restores_the_stops_before_a_drag(field):
    bar = field._bar
    _drag(bar, _handle(bar, 128), _handle(bar, 40))
    assert field.value() != THREE
    field.undo()
    assert field.value() == THREE
    assert field.seen[-1] == THREE
    field.redo()
    assert field.value()[1][0] != 128


def test_show_value_undoably_is_one_step(field):
    other = ((0, (9, 9, 9)), (255, (8, 8, 8)))
    field.show_value_undoably(other)
    assert len(field._undo) == 1
    assert field.value() == other
    field.undo()
    assert field.value() == THREE
    assert not field._undo_button.isEnabled()


def test_a_colour_pick_recolours_the_selected_stop_and_drops_alpha(field):
    field._bar.select(1)
    field._colour.colour_changed.emit((1, 2, 3, 40))
    assert field.value()[1] == (128, (1, 2, 3))
    field.undo()
    assert field.value() == THREE


@pytest.fixture
def alpha_field(qapp):
    option = GradientOption("gradient", "Gradient", THREE, alpha=True)
    seen: list = []
    widget = field_for_option(option, option.default, seen.append)
    widget.seen = seen
    widget.resize(400, widget.sizeHint().height())
    widget.show()
    QTest.qWaitForWindowExposed(widget)
    yield widget
    widget.close()
    widget.deleteLater()


def test_an_alpha_stop_round_trips_through_the_colour_button(alpha_field):
    alpha_field._bar.select(1)
    alpha_field._colour.colour_changed.emit((1, 2, 3, 40))
    assert alpha_field.value() == (
        (0, (0, 0, 0, 255)),
        (128, (1, 2, 3, 40)),
        (255, (255, 255, 255, 255)),
    )
    assert alpha_field._colour._value == (1, 2, 3, 40)
    assert alpha_field.seen[-1] == alpha_field.value()
    alpha_field._colour.colour_changed.emit((1, 2, 3, 255))
    assert alpha_field.value()[1] == (128, (1, 2, 3))


def test_a_fractional_four_channel_value_is_shown_unchanged(alpha_field):
    value = ((0, (9, 8, 7, 0)), (41.35, (200, 30, 0, 128)), (255, (1, 2, 3, 255)))
    alpha_field.show_value(value)
    assert alpha_field.value() == value
    alpha_field._bar.select(1)
    alpha_field._stops_edited(alpha_field.value())
    assert alpha_field._position_box.value() == 41.35
    assert alpha_field.value() == value


def test_a_stop_added_between_alpha_stops_takes_the_ramps_alpha(alpha_field):
    alpha_field.show_value(((0, (255, 0, 0, 0)), (255, (255, 0, 0, 255))))
    bar = alpha_field._bar
    point = _on_bar(bar, 100)
    QTest.mousePress(bar, Qt.LeftButton, Qt.NoModifier, point)
    QTest.mouseRelease(bar, Qt.LeftButton, Qt.NoModifier, point)
    position, colour = alpha_field.value()[1]
    assert colour == (255, 0, 0, round(255 * position / 255))


def _bar_pixel(bar, position):
    image = bar.grab().toImage()
    return image.pixelColor(round(bar.x_for(position)), round(bar._bar_rect().center().y()))


def test_the_checker_shows_only_when_the_image_takes_translucent_alpha(alpha_field):
    bar = alpha_field._bar
    red = QColor(255, 0, 0).rgb()
    alpha_field.show_value(((0, (255, 0, 0, 0)), (255, (255, 0, 0, 0))))
    assert _bar_pixel(bar, 128).rgb() == red
    alpha_field.set_drawing(RampDrawing(show_alpha=True))
    checker = _bar_pixel(bar, 128)
    assert checker.rgb() != red
    assert checker.red() == checker.green() == checker.blue()
    alpha_field.show_value(((0, (255, 0, 0)), (255, (255, 0, 0))))
    assert _bar_pixel(bar, 128).rgb() == red


def test_spread_evenly_and_reset_are_one_undo_step_each(alpha_field):
    alpha_field.show_value(((0, (0, 0, 0)), (10, (255, 0, 0)), (255, (255, 255, 255))))
    alpha_field.spread_evenly()
    assert [p for p, _c in alpha_field.value()] == [0, 127.5, 255]
    assert alpha_field.seen[-1] == alpha_field.value()
    alpha_field.reset_to_black_and_white()
    assert alpha_field.value() == BLACK_TO_WHITE
    alpha_field.undo()
    assert [p for p, _c in alpha_field.value()] == [0, 127.5, 255]
    alpha_field.undo()
    assert [p for p, _c in alpha_field.value()] == [0, 10, 255]
    assert not alpha_field._undo


def test_undo_and_redo_restate_the_selected_stops_position(alpha_field):
    alpha_field.show_value(((0, (0, 0, 0)), (10, (255, 0, 0)), (255, (255, 255, 255))))
    alpha_field._bar.select(1)
    alpha_field.spread_evenly()
    alpha_field.undo()
    assert alpha_field._position_box.value() == 10
    alpha_field.redo()
    assert alpha_field._position_box.value() == 127.5


def test_the_stops_menu_offers_the_two_verbs(alpha_field):
    actions = [a.text() for a in alpha_field._stops_button.menu().actions()]
    assert actions == ["Spread Evenly", "Reset to Black and White"]


def test_arrow_keys_nudge_the_selected_stop_and_stop_at_a_neighbour(alpha_field):
    bar = alpha_field._bar
    alpha_field.show_value(((0, (0, 0, 0)), (41.35, (255, 0, 0)), (50, (9, 9, 9)), (255, RGB_W)))
    bar.select(1)
    QTest.keyClick(bar, Qt.Key_Right)
    assert alpha_field.value()[1][0] == 42
    QTest.keyClick(bar, Qt.Key_Right, Qt.ControlModifier)
    assert alpha_field.value()[1][0] == 50
    QTest.keyClick(bar, Qt.Key_Left, Qt.ControlModifier)
    assert alpha_field.value()[1][0] == 40
    assert len(alpha_field._undo) == 3
    bar.select(0)
    QTest.keyClick(bar, Qt.Key_Left)
    assert alpha_field.value()[0][0] == 0
    assert len(alpha_field._undo) == 3


def test_a_nudge_rounds_to_nearest_then_steps(alpha_field):
    alpha_field.show_value(((0, (0, 0, 0)), (41.6, (255, 0, 0)), (255, RGB_W)))
    alpha_field._bar.select(1)
    QTest.keyClick(alpha_field._bar, Qt.Key_Right)
    assert alpha_field.value()[1][0] == 43


def test_a_nudge_never_moves_a_stop_backwards_at_a_fractional_neighbour(alpha_field):
    """Spread five stops (63.75 apart), then hold stop 2 on stop 1, as a drag does."""
    bar = alpha_field._bar
    spread = tuple((k * 63.75, (k, k, k)) for k in range(5))
    held = spread[:2] + ((63.75, (2, 2, 2)),) + spread[3:]
    for selected, key, expected in (
        (2, Qt.Key_Left, 63.75),  # already on its left neighbour: stays
        (1, Qt.Key_Right, 63.75),  # already on its right neighbour: stays
    ):
        alpha_field.show_value(held)
        bar.select(selected)
        QTest.keyClick(bar, key)
        assert alpha_field.value()[selected][0] == expected, (selected, key)
    alpha_field.show_value(((0, (0, 0, 0)), (41.4, (1, 1, 1)), (41.8, (2, 2, 2)), (255, RGB_W)))
    bar.select(1)
    QTest.keyClick(bar, Qt.Key_Right)
    assert alpha_field.value()[1][0] == 41.8


def test_metallize_keeps_dropping_alpha(qapp):
    from daubed.ops.metallize import MetallizeOperation

    option = next(
        o for o in MetallizeOperation().options_schema() if isinstance(o, GradientOption)
    )
    widget = field_for_option(option, option.default, lambda _v: None)
    widget._bar.select(0)
    widget._colour.colour_changed.emit((1, 2, 3, 40))
    assert all(len(colour) == 3 for _p, colour in widget.value())
    assert widget.value()[0][1] == (1, 2, 3)
    widget.deleteLater()


def test_metallize_drops_a_midpoint(qapp):
    from daubed.ops.metallize import MetallizeOperation

    option = next(
        o for o in MetallizeOperation().options_schema() if isinstance(o, GradientOption)
    )
    widget = field_for_option(option, option.default, lambda _v: None)
    widget.show_value(((0, (0, 0, 0), 0.3), (255, (255, 255, 255))))
    assert widget.value() == ((0, (0, 0, 0)), (255, (255, 255, 255)))
    widget.deleteLater()


#: Canonical: four channels since one stop is translucent, and every stop a
#: triple since one midpoint is moved.
MIDPOINTED = (
    (0, (9, 8, 7, 0), 0.3),
    (41.35, (200, 30, 0, 128), 0.7),
    (120, (5, 5, 5, 255), 0.5),
    (255, (1, 2, 3, 255), 0.5),
)


@pytest.fixture
def midpoint_field(qapp):
    option = GradientOption("gradient", "Gradient", MIDPOINTED, alpha=True, midpoints=True)
    widget = field_for_option(option, option.default, lambda _v: None)
    widget.resize(400, widget.sizeHint().height())
    widget.show()
    QTest.qWaitForWindowExposed(widget)
    yield widget
    widget.close()
    widget.deleteLater()


def test_a_midpointed_value_survives_every_edit_site(midpoint_field):
    field, bar = midpoint_field, midpoint_field._bar
    assert field.value() == MIDPOINTED
    field.show_value(MIDPOINTED)
    assert field.value() == MIDPOINTED

    bar.select(1)
    assert field.value() == MIDPOINTED
    assert field._colour._value == (200, 30, 0, 128)

    colour = tuple(int(c) for c in bar.ramp()[200])
    bar.add_stop(200)
    assert field.value() == (*MIDPOINTED[:3], (200, colour, 0.5), MIDPOINTED[3])

    field.show_value(MIDPOINTED)
    bar.remove_stop(2)
    assert field.value() == (*MIDPOINTED[:2], MIDPOINTED[3])

    field.show_value(MIDPOINTED)
    bar.set_stop_colour(1, (1, 2, 3, 40))
    assert field.value()[1] == (41.35, (1, 2, 3, 40), 0.7)

    field.show_value(MIDPOINTED)
    bar.move_stop(1, 60)
    assert field.value()[1] == (60, (200, 30, 0, 128), 0.7)

    field.show_value(MIDPOINTED)
    bar.select(1)
    QTest.keyClick(bar, Qt.Key_Right)
    assert field.value()[1] == (42, (200, 30, 0, 128), 0.7)

    field.show_value(MIDPOINTED)
    field.spread_evenly()
    assert field.value() == tuple((k * 255 / 3, *stop[1:]) for k, stop in enumerate(MIDPOINTED))


def test_removing_the_last_stop_leaves_a_canonical_value_and_one_undo_step(midpoint_field):
    """The new last stop's midpoint has no gap left, so it resets to 0.5 and
    the list drops back to pairs. Revert: `remove_stop` on a bare tuple."""
    field, bar = midpoint_field, midpoint_field._bar
    moved = ((0, (0, 0, 0), 0.5), (100, (255, 0, 0), 0.3), (255, (255, 255, 255), 0.5))
    field.show_value(moved)
    bar.select(2)
    QTest.keyClick(bar, Qt.Key_Delete)
    assert field.value() == ((0, (0, 0, 0)), (100, (255, 0, 0)))
    assert len(field._undo) == 1
    field.undo()
    assert field.value() == moved


def test_flat_steps_draw_bands_and_a_click_takes_the_continuous_colour(field):
    bar = field._bar
    field.show_value(BLACK_TO_WHITE)
    field.set_drawing(RampDrawing(steps=4))
    # Four bands centred on 0, 85, 170 and 255: 60 and 110 lie in the second.
    band = _bar_pixel(bar, 60)
    assert _bar_pixel(bar, 110).rgb() == band.rgb()
    assert band.rgb() == QColor(*(int(c) for c in bar.ramp()[85, :3])).rgb()
    continuous = tuple(int(c) for c in build_ramp_rgba(BLACK_TO_WHITE)[60, :3])
    assert band.rgb() != QColor(*continuous).rgb()
    index = bar.add_stop(60)
    assert field.value()[index] == (60, continuous)


def _diamond(bar, segment: int) -> QPoint:
    x = dict(bar.diamonds())[segment]
    return QPoint(round(x), _handle(bar, 0).y())


def _click(bar, point, button=Qt.LeftButton) -> None:
    QTest.mousePress(bar, button, Qt.NoModifier, point)
    QTest.mouseRelease(bar, button, Qt.NoModifier, point)


def test_a_diamond_drag_moves_the_midpoint_and_the_bar_and_one_undo_restores_both(
    midpoint_field,
):
    """Positive control: reddens if the drag measures the diamond's fraction
    from the right stop, which lands this drag on 0.75."""
    field, bar = midpoint_field, midpoint_field._bar
    field.show_value(BLACK_TO_WHITE)
    before = _bar_pixel(bar, 128).rgb()
    _drag(bar, _diamond(bar, 0), _handle(bar, 63.75))
    assert field.value() == ((0, (0, 0, 0), 0.25), (255, (255, 255, 255), 0.5))
    assert _bar_pixel(bar, 128).rgb() != before
    assert bar.selected == 0
    assert field._midpoint_box.value() == 25
    assert len(field._undo) == 1
    bar.select(1)
    assert field._position_box.value() == 255
    assert not field._midpoint_box.isEnabled()
    field.undo()
    assert field.value() == BLACK_TO_WHITE
    assert _bar_pixel(bar, 128).rgb() == before


def test_a_diamond_drag_is_held_inside_the_midpoint_range(midpoint_field):
    field, bar = midpoint_field, midpoint_field._bar
    field.show_value(BLACK_TO_WHITE)
    _drag(bar, _diamond(bar, 0), _handle(bar, 250))
    assert field.value()[0][2] == 0.95
    _drag(bar, _diamond(bar, 0), QPoint(-40, _handle(bar, 0).y()))
    assert field.value()[0][2] == 0.05


def test_right_clicking_a_diamond_resets_it_as_one_step(midpoint_field):
    field, bar = midpoint_field, midpoint_field._bar
    moved = ((0, (0, 0, 0), 0.3), (255, (255, 255, 255), 0.5))
    field.show_value(moved)
    bar.select(1)
    _click(bar, _diamond(bar, 0), Qt.RightButton)
    assert field.value() == BLACK_TO_WHITE
    assert bar.selected == 0
    assert field._midpoint_box.value() == 50
    assert len(field._undo) == 1
    field.undo()
    assert field.value() == moved


def test_a_stop_handle_wins_a_press_over_a_diamond_beside_it(midpoint_field):
    """The diamond at 5% of a 20-position gap sits under stop 0's handle."""
    field, bar = midpoint_field, midpoint_field._bar
    value = ((0, (0, 0, 0), 0.05), (20, (255, 0, 0), 0.5), (255, (255, 255, 255), 0.5))
    field.show_value(value)
    bar.select(2)
    _click(bar, _diamond(bar, 0))
    assert bar.selected == 0
    assert field.value() == value
    assert field._undo == []


def test_adding_a_stop_resets_the_segment_it_splits(midpoint_field):
    field, bar = midpoint_field, midpoint_field._bar
    field.show_value(((0, (0, 0, 0), 0.3), (128, (255, 0, 0), 0.7), (255, (255, 255, 255), 0.5)))
    ramp = bar.ramp().copy()
    _click(bar, _on_bar(bar, 64))
    stops = field.value()
    position, colour, midpoint = stops[1]
    assert colour == tuple(int(c) for c in ramp[position, :3])
    assert [stop[2] for stop in stops] == [0.5, 0.5, 0.7, 0.5]


def test_reset_midpoints_is_one_step_and_offered_only_when_one_is_moved(midpoint_field):
    field = midpoint_field
    menu = field._stops_button.menu()
    assert [a.text() for a in menu.actions()] == [
        "Spread Evenly",
        "Reset to Black and White",
        "Reset Midpoints",
    ]
    action = field._reset_midpoints_action
    field.show_value(THREE)
    menu.aboutToShow.emit()
    assert not action.isEnabled()
    field.show_value(MIDPOINTED)
    menu.aboutToShow.emit()
    assert action.isEnabled()
    action.trigger()
    assert field.value() == tuple(stop[:2] for stop in MIDPOINTED)
    assert len(field._undo) == 1
    field.undo()
    assert field.value() == MIDPOINTED


def test_a_hidden_diamonds_midpoint_still_applies(midpoint_field):
    """The first gap is chosen narrower on screen than three handles."""
    field, bar = midpoint_field, midpoint_field._bar
    gap = max(p for p in range(2, 128) if bar.x_for(p) - bar.x_for(0) < 3 * bar.HANDLE)
    field.show_value(((0, (0, 0, 0), 0.2), (gap, (255, 255, 255)), (255, (0, 0, 0))))
    assert [segment for segment, _x in bar.diamonds()] == [1]
    plain = build_ramp_rgba(((0, (0, 0, 0)), (gap, (255, 255, 255)), (255, (0, 0, 0))))
    assert (bar.ramp()[gap // 2] != plain[gap // 2]).any()


def test_adding_a_stop_on_top_of_one_keeps_its_segments_midpoint(midpoint_field):
    """Nothing is split, so the gradient stays as it was. Reddens if the
    midpoint is stripped as for a split segment."""
    field, bar = midpoint_field, midpoint_field._bar
    field.show_value(((0, (0, 0, 0)), (100, (255, 0, 0), 0.3), (255, (255, 255, 255))))
    ramp = bar.ramp().copy()
    _click(bar, _on_bar(bar, 100))
    assert len(field.value()) == 4
    assert (bar.ramp() == ramp).all()


def test_metallizes_field_draws_no_diamond(midpoint_field, qapp):
    """Pixel read where the diamond would be against an empty spot of the
    same row: they differ on Gradient Map's field and match on Metallize's."""
    from daubed.ops.metallize import MetallizeOperation

    option = next(
        o for o in MetallizeOperation().options_schema() if isinstance(o, GradientOption)
    )
    metallize = field_for_option(option, BLACK_TO_WHITE, lambda _v: None)
    metallize.resize(400, metallize.sizeHint().height())
    metallize.show()
    QTest.qWaitForWindowExposed(metallize)
    midpoint_field.show_value(BLACK_TO_WHITE)

    def row_pixels(bar):
        image = bar.grab().toImage()
        y = round(bar._bar_rect().bottom() + 1 + bar.HANDLE / 2)
        return (
            image.pixelColor(round(bar.x_for(127.5)), y).rgb(),
            image.pixelColor(round(bar.x_for(64)), y).rgb(),
        )

    assert metallize._bar.diamonds() == []
    diamond, empty = row_pixels(metallize._bar)
    assert diamond == empty
    diamond, empty = row_pixels(midpoint_field._bar)
    assert diamond != empty
    metallize.close()
    metallize.deleteLater()


def test_the_greyed_colour_button_looks_disabled(qapp):
    """A stylesheet fill would otherwise survive `setEnabled(False)`."""
    option = GradientOption("gradient", "Gradient", THREE)
    holder = QWidget()
    widget = field_for_option(option, ((0, (255, 0, 0)), (255, (255, 0, 0))), lambda _v: None)
    widget.setParent(holder)
    holder.show()
    QTest.qWaitForWindowExposed(holder)
    button = widget._colour

    def face():
        """A pixel inside the bevel, left of the text. The style shades the
        fill, so it is near the fill colour rather than equal to it."""
        image = button.grab().toImage()
        return image.pixelColor(3, 3)

    def is_grey(colour) -> bool:
        return max(colour.red(), colour.green(), colour.blue()) - min(
            colour.red(), colour.green(), colour.blue()
        ) <= 3

    live = face()
    assert live.red() > 200 and live.red() - live.green() > 80
    holder.setEnabled(False)
    greyed = face()
    window = button.palette().color(QPalette.Window)
    assert is_grey(greyed), f"{greyed.name()} on a {window.name()} window"
    assert abs(greyed.lightness() - window.lightness()) <= 24
    holder.setEnabled(True)
    assert face().rgb() == live.rgb()
    holder.close()
    holder.deleteLater()


# ----------------------------------------------------------------------
# The selected stop's boxes
# ----------------------------------------------------------------------


def _type(box, text: str) -> None:
    """Replace the box's text and press Return, as a user commits a value."""
    box.selectAll()
    QTest.keyClicks(box, text)
    QTest.keyClick(box, Qt.Key_Return)


def _shown(field) -> tuple:
    return (
        field._position_box.value(),
        field._opacity_box.value(),
        field._midpoint_box.value(),
    )


def test_each_box_shows_the_selected_stop_and_follows_edits_undo_and_redo(midpoint_field):
    field, bar = midpoint_field, midpoint_field._bar
    bar.select(1)
    assert _shown(field) == (41.35, 128, 70)
    bar.select(0)
    assert _shown(field) == (0, 0, 30)
    bar.select(1)
    QTest.keyClick(bar, Qt.Key_Right)
    assert _shown(field) == (42, 128, 70)
    field.undo()
    assert _shown(field) == (41.35, 128, 70)
    field.redo()
    assert _shown(field) == (42, 128, 70)
    field._colour.colour_changed.emit((1, 2, 3, 99))
    assert _shown(field) == (42, 99, 70)


def test_a_typed_position_moves_the_stop_as_one_undo_step(alpha_field):
    field, bar = alpha_field, alpha_field._bar
    bar.select(1)
    _type(field._position_box, "37.5")
    assert field.value()[1] == (37.5, (255, 0, 0))
    assert field.seen[-1] == field.value()
    assert len(field._undo) == 1
    field.undo()
    assert field.value() == THREE
    assert field._position_box.value() == 128


def test_a_position_edit_is_held_between_its_neighbours(alpha_field):
    field, bar = alpha_field, alpha_field._bar
    field.show_value(((0, (0, 0, 0)), (100, (255, 0, 0)), (150, (9, 9, 9)), (255, RGB_W)))
    bar.select(1)
    assert (field._position_box.minimum(), field._position_box.maximum()) == (0, 150)
    _type(field._position_box, "150")
    assert [stop[0] for stop in field.value()] == [0, 150, 150, 255]
    assert field.value()[1][1] == (255, 0, 0)
    assert len(field._undo) == 1


def test_a_spread_stop_survives_focusing_the_position_box_and_leaving_it(alpha_field):
    """255/7 shows as 36.43; neither showing it nor leaving the box may write
    that back. Positive control: reddens if showing the Position box stops
    blocking its signals."""
    field, bar = alpha_field, alpha_field._bar
    field.show_value(tuple((k * 17, (k, k, k)) for k in range(8)))
    field.spread_evenly()
    spread = field.value()
    assert spread[1][0] == 255 / 7
    bar.select(1)
    undo_depth = len(field._undo)
    box = field._position_box
    assert box.value() == 36.43
    finished: list = []
    box.editingFinished.connect(lambda: finished.append(box.value()))
    field.activateWindow()
    QTest.qWaitForWindowActive(field)
    box.setFocus()
    QApplication.processEvents()
    # Return lands the text through the field's filter, which emits no editingFinished.
    QTest.keyClick(box, Qt.Key_Return)
    bar.setFocus()
    QApplication.processEvents()
    assert finished, "the box never took focus and left it"
    assert field.value() == spread
    assert len(field._undo) == undo_depth


def test_typing_the_shown_maximum_lands_on_a_fractional_neighbour_not_past_it(alpha_field):
    """The box's maximum rounds 36.426 up to 36.43; the stop must not cross."""
    field, bar = alpha_field, alpha_field._bar
    field.show_value(((0, (0, 0, 0)), (30, (255, 0, 0)), (36.426, (9, 9, 9)), (255, RGB_W)))
    bar.select(1)
    box = field._position_box
    _type(box, f"{box.maximum():.2f}")
    assert [stop[0] for stop in field.value()] == [0, 36.426, 36.426, 255]
    assert field.value()[1][1] == (255, 0, 0)


def test_opacity_sets_the_stops_alpha_and_opaque_everywhere_drops_to_three_channels(
    alpha_field,
):
    field, bar = alpha_field, alpha_field._bar
    bar.select(1)
    _type(field._opacity_box, "40")
    assert field.value() == ((0, (0, 0, 0, 255)), (128, (255, 0, 0, 40)), (255, (*RGB_W, 255)))
    assert len(field._undo) == 1
    assert field._colour._value == (255, 0, 0, 40)
    _type(field._opacity_box, "255")
    assert field.value() == THREE
    assert len(field._undo) == 2


def test_the_midpoint_box_sets_the_segment_and_greys_where_there_is_no_gap(midpoint_field):
    field, bar = midpoint_field, midpoint_field._bar
    field.show_value(((0, (0, 0, 0)), (100, (255, 0, 0)), (100, (0, 0, 255)), (255, RGB_W)))
    box, label = field._midpoint_box, field._midpoint_label
    bar.select(0)
    assert box.isEnabled() and label.isEnabled()
    assert box.toolTip() == MIDPOINT_TIP
    _type(box, "30")
    assert field.value()[0][2] == 0.3
    assert len(field._undo) == 1
    bar.select(1)
    assert not box.isEnabled() and not label.isEnabled()
    assert box.toolTip() == MIDPOINT_HARD_STEP_REASON
    assert box.value() == 50
    bar.select(3)
    assert not box.isEnabled()
    assert box.toolTip() == MIDPOINT_LAST_REASON
    bar.select(2)
    assert box.isEnabled()
    assert box.toolTip() == MIDPOINT_TIP


def test_grabbing_a_diamond_selects_its_left_stop(midpoint_field):
    field, bar = midpoint_field, midpoint_field._bar
    field.show_value(THREE)
    bar.select(2)
    _click(bar, _diamond(bar, 1))
    assert bar.selected == 1
    assert field._midpoint_box.value() == 50
    assert field.value() == THREE
    assert field._undo == []


def test_metallizes_field_has_no_opacity_or_midpoint_box(qapp):
    from PyQt5.QtWidgets import QAbstractSpinBox

    from daubed.ops.metallize import MetallizeOperation

    option = next(
        o for o in MetallizeOperation().options_schema() if isinstance(o, GradientOption)
    )
    widget = field_for_option(option, option.default, lambda _v: None)
    assert widget._opacity_box is None and widget._midpoint_box is None
    assert widget.findChildren(QAbstractSpinBox) == [widget._position_box]
    labels = {label.text() for label in widget.findChildren(QLabel)}
    assert "Position" in labels
    assert not labels & {"Opacity", "Midpoint"}
    widget.deleteLater()


def test_the_unlabelled_colour_button_is_named_for_the_selected_stop(alpha_field):
    button = alpha_field._colour
    assert button.accessibleName() == "Stop colour"
    assert "selected stop" in button.toolTip()
    alpha_field._bar.select(1)
    alpha_field._colour.colour_changed.emit((1, 2, 3, 40))
    assert button.accessibleName() == "Stop colour"


# ----------------------------------------------------------------------
# Keyboard
# ----------------------------------------------------------------------

#: Twelve stops, two more than the digits reach.
TWELVE = tuple((k * 20, (k, k, k)) for k in range(12))


def test_digits_select_the_first_to_tenth_stop_clamped_to_the_last(alpha_field):
    field, bar = alpha_field, alpha_field._bar
    field.show_value(TWELVE)
    for key, index in ((Qt.Key_3, 2), (Qt.Key_1, 0), (Qt.Key_9, 8), (Qt.Key_0, 9)):
        QTest.keyClick(bar, key)
        assert bar.selected == index
    field.show_value(THREE)
    QTest.keyClick(bar, Qt.Key_7)
    assert bar.selected == 2
    QTest.keyClick(bar, Qt.Key_0)
    assert bar.selected == 2
    assert field._undo == []


def test_ctrl_and_alt_digits_select_nothing(alpha_field):
    bar = alpha_field._bar
    alpha_field.show_value(TWELVE)
    for modifier in (Qt.ControlModifier, Qt.AltModifier):
        QTest.keyClick(bar, Qt.Key_4, modifier)
        assert bar.selected == 0


def test_plus_equals_and_minus_step_the_selection_and_stop_at_the_ends(alpha_field):
    field, bar = alpha_field, alpha_field._bar
    QTest.keyClick(bar, Qt.Key_Minus)
    assert bar.selected == 0
    QTest.keyClick(bar, Qt.Key_Plus, Qt.ShiftModifier)
    assert bar.selected == 1
    QTest.keyClick(bar, Qt.Key_Equal)
    assert bar.selected == 2
    QTest.keyClick(bar, Qt.Key_Equal)
    assert bar.selected == 2
    QTest.keyClick(bar, Qt.Key_Minus)
    assert bar.selected == 1
    assert field._position_box.value() == 128
    assert field._undo == []


def test_up_and_down_change_opacity_one_undo_step_per_press(alpha_field):
    field, bar = alpha_field, alpha_field._bar
    bar.select(1)
    QTest.keyClick(bar, Qt.Key_Down)
    assert field.value()[1] == (128, (255, 0, 0, 251))
    QTest.keyClick(bar, Qt.Key_Down, Qt.ControlModifier)
    assert field.value()[1] == (128, (255, 0, 0, 235))
    QTest.keyClick(bar, Qt.Key_Up)
    assert field.value()[1] == (128, (255, 0, 0, 239))
    assert field._opacity_box.value() == 239
    assert field.seen[-1] == field.value()
    assert len(field._undo) == 3
    field.undo()
    assert field.value()[1] == (128, (255, 0, 0, 235))
    field.undo()
    field.undo()
    assert field.value() == THREE


@pytest.mark.parametrize("modifier", [Qt.AltModifier, Qt.MetaModifier], ids=["alt", "meta"])
def test_up_with_alt_or_meta_leaves_opacity_alone(alpha_field, modifier):
    bar = alpha_field._bar
    bar.select(1)
    QTest.keyClick(bar, Qt.Key_Down, modifier)
    assert alpha_field.value() == THREE
    assert alpha_field._undo == []


def test_opacity_keys_hold_to_the_range_and_a_press_that_changes_nothing_records_nothing(
    alpha_field,
):
    field, bar = alpha_field, alpha_field._bar
    QTest.keyClick(bar, Qt.Key_Up)
    assert field.value() == THREE
    assert field._undo == []
    field.show_value(((0, (0, 0, 0, 10)), (255, RGB_W)))
    QTest.keyClick(bar, Qt.Key_Down, Qt.ControlModifier)
    assert field.value()[0] == (0, (0, 0, 0, 0))
    QTest.keyClick(bar, Qt.Key_Down)
    assert len(field._undo) == 1


def test_up_on_metallizes_bar_does_nothing(qapp):
    from daubed.ops.metallize import MetallizeOperation

    option = next(
        o for o in MetallizeOperation().options_schema() if isinstance(o, GradientOption)
    )
    seen: list = []
    widget = field_for_option(option, option.default, seen.append)
    before = widget.value()
    for modifier in (Qt.NoModifier, Qt.ControlModifier):
        QTest.keyClick(widget._bar, Qt.Key_Up, modifier)
        QTest.keyClick(widget._bar, Qt.Key_Down, modifier)
    assert widget.value() == before
    assert seen == [] and widget._undo == []
    widget.deleteLater()


@pytest.mark.parametrize(
    ("key", "modifier"),
    [(Qt.Key_Return, Qt.NoModifier), (Qt.Key_Enter, Qt.KeypadModifier)],
    ids=["return", "enter"],
)
def test_enter_opens_the_colour_dialog_on_the_selected_stop(
    alpha_field, monkeypatch, key, modifier
):
    asked: list = []

    def fake_get_colour(initial, _parent, _title, _options):
        asked.append(initial.getRgb())
        return QColor(1, 2, 3, 40)

    monkeypatch.setattr(
        "daubed.ui.option_fields.QColorDialog.getColor", staticmethod(fake_get_colour)
    )
    field, bar = alpha_field, alpha_field._bar
    bar.select(1)
    QTest.keyClick(bar, key, modifier)
    assert asked == [(255, 0, 0, 255)]
    assert field.value()[1] == (128, (1, 2, 3, 40))
    assert len(field._undo) == 1


def test_the_menu_key_opens_the_stops_menu_under_the_selected_stop(midpoint_field):
    field, bar = midpoint_field, midpoint_field._bar
    menu = field._stops_button.menu()
    bar.select(1)
    QTest.keyClick(bar, Qt.Key_Menu)
    try:
        assert menu.isVisible()
        # The menu's own sync ran, as from the Stops button.
        assert field._reset_midpoints_action.isEnabled()
        handle = bar.mapToGlobal(_handle(bar, bar.stops[1][0]))
        assert abs(menu.geometry().left() - handle.x()) <= 1
    finally:
        menu.hide()


# ----------------------------------------------------------------------
# Stop sources and the landing strip
# ----------------------------------------------------------------------

FOUR = ((0, (9, 0, 0)), (60, (0, 9, 0)), (200, (0, 0, 9)), (255, (9, 9, 9)))


def test_sources_come_first_in_the_stops_menu_and_a_greyed_one_says_why(alpha_field):
    from daubed.core.gradient_map import StopsSource

    menu = alpha_field._stops_button.menu()
    alpha_field.set_sources((StopsSource("Take four", FOUR), StopsSource("Nope", None, "Why not")))
    texts = [action.text() for action in menu.actions()]
    assert texts == ["Take four", "Nope", "", "Spread Evenly", "Reset to Black and White"]
    taken, refused = alpha_field._source_actions
    assert taken.isEnabled() and not refused.isEnabled()
    assert refused.toolTip() == "Why not" and menu.toolTipsVisible()
    alpha_field.set_sources(())
    assert [a.text() for a in menu.actions()] == ["Spread Evenly", "Reset to Black and White"]


def test_choosing_a_source_replaces_the_stops_as_one_undo_step(alpha_field):
    from daubed.core.gradient_map import StopsSource

    alpha_field.set_sources((StopsSource("Take four", FOUR),))
    alpha_field._source_actions[0].trigger()
    assert alpha_field.value() == FOUR and alpha_field.seen[-1] == FOUR
    alpha_field.undo()
    assert alpha_field.value() == THREE
    alpha_field.redo()
    assert alpha_field.value() == FOUR


def test_a_source_over_the_ceiling_is_refused_with_the_reason(alpha_field):
    from daubed.core.gradient_map import StopsSource

    alpha_field.set_stop_limits(2, 3)
    alpha_field.set_sources((StopsSource("Take four", FOUR),))
    alpha_field._source_actions[0].trigger()
    assert alpha_field.value() == THREE
    assert alpha_field._readout.text() == CEILING_REASON.format(count=3)


def _strip_ink_rows(strip, position) -> int:
    """How many rows of the strip's column over `position` hold ink."""
    image = strip.grab().toImage()
    bar = strip.parent().findChild(GradientStopsBar)
    x = round(bar.x_for(position))
    blank = image.pixelColor(0, strip.height() - 2).rgb()
    return sum(image.pixelColor(x, y).rgb() != blank for y in range(strip.height()))


def test_the_landing_strip_draws_over_the_positions_counted(alpha_field):
    import numpy as np

    counts = np.zeros(256, dtype=np.int64)
    counts[100:200] = 10
    counts[30] = 5
    alpha_field.set_histogram(counts)
    QApplication.processEvents()
    strip = alpha_field._strip
    assert not strip.isHidden()
    full, half, empty = (_strip_ink_rows(strip, p) for p in (150, 30, 220))
    assert empty == 0 and 0 < half < full


def test_the_strip_shows_only_while_a_histogram_is_set(alpha_field):
    import numpy as np

    from daubed.ui.gradient_stops_field import LandingStrip

    plain = alpha_field.sizeHint().height()
    assert alpha_field._strip.isHidden()
    alpha_field.set_histogram(np.ones(256, dtype=np.int64))
    QApplication.processEvents()
    assert alpha_field.sizeHint().height() == plain + LandingStrip.HEIGHT
    alpha_field.set_histogram(None)
    QApplication.processEvents()
    assert alpha_field._strip.isHidden() and alpha_field.sizeHint().height() == plain


# ----------------------------------------------------------------------
# Pick Colour from Image
# ----------------------------------------------------------------------


def _menu_texts(field) -> list[str]:
    return [action.text() for action in field._stops_button.menu().actions()]


@pytest.fixture
def pick_offered(monkeypatch):
    """Only the native grab is simulated; Qt still dispatches the events."""
    monkeypatch.setattr(modal_pick, "picking_supported", lambda: True)
    held = set()

    def grab(kind):
        def set_grab(window, enabled):
            assert enabled != ((kind, window) in held)
            (held.add if enabled else held.remove)((kind, window))
            return True
        return set_grab

    monkeypatch.setattr(QWindow, "setMouseGrabEnabled", grab("mouse"))
    monkeypatch.setattr(QWindow, "setKeyboardGrabEnabled", grab("keyboard"))
    yield held
    assert not held


def _pick_pointer(field, button=Qt.LeftButton):
    local = QPointF(-20, -20)
    global_pos = QPointF(field.mapToGlobal(local.toPoint()))
    return QMouseEvent(QEvent.MouseButtonPress, local, global_pos, button, button, Qt.NoModifier)


def _start_pick(field, answer) -> list:
    """Start a pick through the menu item, `pick` answering `answer`; the
    points it was asked about are returned."""
    from daubed.ui.gradient_stops_field import PICK_LABEL

    asked: list = []

    def pick(point):
        asked.append(point)
        return answer

    field.set_pick(pick)
    action = next(a for a in field._stops_button.menu().actions() if a.text() == PICK_LABEL)
    action.trigger()
    assert field.picking
    return asked


def _assert_released(field) -> None:
    assert not field.picking
    assert QApplication.overrideCursor() is None


def test_pick_is_not_offered_offscreen_without_forcing_the_platform_check(alpha_field):
    assert not modal_pick.picking_supported()
    alpha_field.set_pick(lambda point: (1, 2, 3))
    assert _menu_texts(alpha_field) == ["Spread Evenly", "Reset to Black and White"]


def test_pick_is_offered_last_only_with_a_pick_callable(alpha_field, pick_offered):
    from daubed.ui.gradient_stops_field import PICK_LABEL

    verbs = ["Spread Evenly", "Reset to Black and White"]
    alpha_field.set_pick(None)
    assert _menu_texts(alpha_field) == verbs
    alpha_field.set_pick(lambda point: (1, 2, 3))
    assert _menu_texts(alpha_field) == [*verbs, "", PICK_LABEL]
    alpha_field.set_pick(None)
    assert _menu_texts(alpha_field) == verbs


def test_a_pick_sets_the_selected_stops_colour_as_one_undo_step(alpha_field, pick_offered):
    alpha_field._bar.select(1)
    asked = _start_pick(alpha_field, (10, 20, 30, 40))
    assert QApplication.overrideCursor().shape() == Qt.CrossCursor
    assert len(pick_offered) == 2
    QApplication.sendEvent(alpha_field.windowHandle(), _pick_pointer(alpha_field))
    assert QApplication.overrideCursor() is None
    assert asked == [alpha_field.mapToGlobal(QPoint(-20, -20))]
    assert alpha_field.value()[1] == (128, (10, 20, 30, 40))
    assert alpha_field.seen[-1] == alpha_field.value()
    assert len(alpha_field._undo) == 1
    _assert_released(alpha_field)
    alpha_field.undo()
    assert alpha_field.value() == THREE


def test_a_picked_alpha_is_dropped_where_the_bar_has_none(field, pick_offered):
    field._bar.select(1)
    _start_pick(field, (10, 20, 30, 0))
    QApplication.sendEvent(field.windowHandle(), _pick_pointer(field))
    assert field.value()[1] == (128, (10, 20, 30))
    _assert_released(field)


@pytest.mark.parametrize(
    ("button", "answer"),
    [(Qt.RightButton, (10, 20, 30)), (Qt.MiddleButton, (10, 20, 30)), (Qt.LeftButton, None)],
    ids=["right", "middle", "nothing-to-pick"],
)
def test_a_press_that_picks_nothing_cancels(alpha_field, pick_offered, button, answer):
    asked = _start_pick(alpha_field, answer)
    QApplication.sendEvent(alpha_field.windowHandle(), _pick_pointer(alpha_field, button))
    assert alpha_field.value() == THREE
    assert alpha_field._undo == []
    assert len(asked) == (button == Qt.LeftButton)
    _assert_released(alpha_field)


def test_a_pick_that_raises_still_releases_the_grabs(alpha_field, pick_offered):
    """Called directly, so the exception reaches the test rather than Qt."""

    def pick(point):
        raise RuntimeError("sampler failed")

    alpha_field.set_pick(pick)
    alpha_field.start_pick()
    assert alpha_field.picking
    with pytest.raises(RuntimeError):
        alpha_field._pick_grab.eventFilter(alpha_field.windowHandle(), _pick_pointer(alpha_field))
    assert not pick_offered
    assert alpha_field.value() == THREE
    _assert_released(alpha_field)


def test_escape_cancels_a_pick_and_is_accepted(alpha_field, pick_offered):
    from PyQt5.QtGui import QKeyEvent

    _start_pick(alpha_field, (10, 20, 30))
    event = QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
    QApplication.sendEvent(alpha_field, event)
    assert event.isAccepted()
    assert alpha_field.value() == THREE
    _assert_released(alpha_field)


def test_deactivating_the_window_releases_a_pick_and_activating_keeps_it(
    alpha_field, pick_offered, monkeypatch
):
    active = [True]
    monkeypatch.setattr(alpha_field, "isActiveWindow", lambda: active[0])
    _start_pick(alpha_field, (10, 20, 30))
    QApplication.sendEvent(alpha_field, QEvent(QEvent.ActivationChange))
    assert alpha_field.picking
    active[0] = False
    QApplication.sendEvent(alpha_field, QEvent(QEvent.ActivationChange))
    _assert_released(alpha_field)


def test_hiding_the_field_releases_a_pick(alpha_field, pick_offered, monkeypatch):
    # Held active, so the hide alone has to end the pick.
    monkeypatch.setattr(alpha_field, "isActiveWindow", lambda: True)
    _start_pick(alpha_field, (10, 20, 30))
    alpha_field.hide()
    _assert_released(alpha_field)


def test_the_midpoint_unit_sits_beside_its_box_and_greys_with_it(midpoint_field):
    field, bar = midpoint_field, midpoint_field._bar
    field.show_value(BLACK_TO_WHITE)
    assert field._midpoint_box.suffix() == ""
    assert field._midpoint_unit.text() == "%"
    bar.select(1)
    assert not field._midpoint_box.isEnabled() and not field._midpoint_unit.isEnabled()
