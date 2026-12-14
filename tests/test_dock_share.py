"""The Tools dock keeps its height across a window squeeze.

Without the keeper, making the window small and large again leaves Tools at
171px and Colours at 437px where they started at 238px and 370px (offscreen,
an RGBA document open),
because Qt splits the regained height by each dock's current size. Every
window here is built after `apply_theme`, as `daubed/app.py` builds it: the
heights are multiples of the font, and an unthemed window measures whatever an
earlier test module left on the session's QApplication.
"""

from __future__ import annotations

import hashlib
import json

import pytest
from PyQt5.QtCore import QByteArray, QSettings, QSize, Qt

from daubed.ui.main_window import DEFAULT_WINDOW_SIZE, MainWindow
from daubed.ui.settings import KEY_DOCK_HEIGHTS, KEY_STATE, WindowSettings
from daubed.ui.theme import apply_theme
from tests.qt_teardown import dispose

STEP = 20


@pytest.fixture
def window(qapp):
    apply_theme(qapp)
    widget = MainWindow()
    widget.show()
    _settle(qapp)
    yield widget
    widget.close()
    dispose(qapp, widget)


def _settle(qapp) -> None:
    # The keeper acts from a zero timer, and its `resizeDocks` posts nothing
    # further, so a few rounds cover the resize, the timer and any relayout.
    for _ in range(4):
        qapp.processEvents()


def _split(window) -> tuple[int, int]:
    return window.tools_panel.height(), window.colour_dock.height()


def _scroll_maximum(window) -> int:
    return window.tools_panel.widget().verticalScrollBar().maximum()


def _minimum(window) -> QSize:
    return window.minimumSize().expandedTo(window.minimumSizeHint())


def _walk(qapp, window, size: QSize, step: int = STEP) -> list[tuple[int, int, int]]:
    """Resize toward `size` `step` pixels at a time on each axis, settling
    after every step, and return (window height, tools, colours) per step."""
    seen = []
    while window.size() != size:
        current = window.size()
        width = _toward(current.width(), size.width(), step)
        height = _toward(current.height(), size.height(), step)
        window.resize(width, height)
        _settle(qapp)
        assert window.size() == QSize(width, height)
        seen.append((window.height(), *_split(window)))
    return seen


def _toward(value: int, goal: int, step: int) -> int:
    if value < goal:
        return min(goal, value + step)
    return max(goal, value - step)


def test_the_window_opens_at_the_size_these_tests_start_from(window):
    assert (window.width(), window.height()) == DEFAULT_WINDOW_SIZE
    assert window.tools_panel.height() < window.colour_dock.height()


def test_a_squeeze_and_return_in_one_jump_gives_tools_back_its_height(qapp, window):
    """Revert: drop the keeper's construction in `MainWindow`, and Tools comes
    back at 166 rather than 242 offscreen."""
    before = _split(window)
    scroll = _scroll_maximum(window)
    window.resize(_minimum(window))
    _settle(qapp)
    assert window.tools_panel.height() < before[0], "the squeeze took nothing from Tools"
    window.resize(*DEFAULT_WINDOW_SIZE)
    _settle(qapp)
    assert _split(window) == before
    assert _scroll_maximum(window) == scroll


# Control: drop the `_column_before < target + neighbour target` clause in
# `_settle`; with no document the squeeze takes from Colours too, and Qt's
# split of the regrowth leaves Tools 90px taller and Colours as much short.
def test_a_squeeze_and_a_stepwise_return_gives_tools_back_its_height(qapp, window):
    before = _split(window)
    scroll = _scroll_maximum(window)
    window.resize(_minimum(window))
    _settle(qapp)
    _walk(qapp, window, QSize(*DEFAULT_WINDOW_SIZE))
    assert _split(window) == before
    assert _scroll_maximum(window) == scroll


def _right_split(window) -> tuple[int, int]:
    return window.layers_panel.height(), window.history_panel.height()


@pytest.mark.parametrize("stepwise", [False, True], ids=["jump", "stepwise"])
def test_a_squeeze_and_return_gives_layers_back_its_height(qapp, window, stepwise):
    """The right column has the same leak: a deep squeeze stops History at its
    floor and takes the rest from Layers, and Qt's split of the regrowth then
    leaves History taller for good, which the next launch restores as saved.

    Revert: drop the Layers keeper's construction in `MainWindow`, and Layers
    comes back short with History taller by as much.
    """
    before = _right_split(window)
    assert before[0] > before[1]
    window.resize(_minimum(window))
    _settle(qapp)
    assert window.layers_panel.height() < before[0], "the squeeze took nothing from Layers"
    if stepwise:
        _walk(qapp, window, QSize(*DEFAULT_WINDOW_SIZE))
    else:
        window.resize(*DEFAULT_WINDOW_SIZE)
        _settle(qapp)
    assert _right_split(window) == before


def test_a_squeeze_with_the_preview_tab_showing_gives_layers_back_its_height(qapp, window):
    """Palette Preview is tabbed with History, and Qt parks the tab that is not
    current offscreen while leaving it visible, so a keeper measuring History
    there sees no shared column and stands aside. Under `xcb` this left History
    at 280px and Layers at 336px once the preview closed, saved as the split.

    Revert: have `_current_neighbour` return the named neighbour alone, and
    Layers comes back short; have `_tab_bar_height` return 0, and Qt scales the
    request over the tab bar too, so Layers comes back 21px short.
    """
    preview = window.palette_preview_dock
    preview.show()
    preview.raise_()
    _settle(qapp)
    assert window.history_panel.visibleRegion().isEmpty(), "History is still the shown tab"
    before = window.layers_panel.height(), preview.height()
    window.resize(_minimum(window))
    _settle(qapp)
    assert window.layers_panel.height() < before[0], "the squeeze took nothing from Layers"
    window.resize(*DEFAULT_WINDOW_SIZE)
    _settle(qapp)
    assert (window.layers_panel.height(), preview.height()) == before


def test_a_squeeze_with_the_colour_wheel_tab_showing_gives_it_back_its_height(qapp, window):
    """The Colour Wheel is tabbed with Layers, the keeper's own dock. With its
    tab current Qt parks Layers offscreen, so a keeper measuring Layers alone
    sees no shared column and stands aside.

    Revert: have `_current_dock` return the named dock alone, and the wheel
    comes back short with History taller by as much.
    """
    wheel = window.colour_wheel_dock
    wheel.show()
    wheel.raise_()
    _settle(qapp)
    assert window.layers_panel.visibleRegion().isEmpty(), "Layers is still the shown tab"
    before = wheel.height(), window.history_panel.height()
    window.resize(_minimum(window))
    _settle(qapp)
    assert wheel.height() < before[0], "the squeeze took nothing from the wheel"
    window.resize(*DEFAULT_WINDOW_SIZE)
    _settle(qapp)
    assert (wheel.height(), window.history_panel.height()) == before


def test_a_squeeze_with_layers_current_over_the_colour_wheel_tab_lands_exactly(
    qapp, window
):
    """Layers current, with the Colour Wheel tab behind it: the tab bar now sits
    on Layers' edge, and the request must count it as Layers' own.

    Revert: drop `_tab_bar_height(dock)` from the dock's share in `_apply`, and
    Qt scales the request over the tab bar, so Layers comes back short.
    """
    wheel = window.colour_wheel_dock
    wheel.show()
    window.layers_panel.raise_()
    _settle(qapp)
    assert wheel.visibleRegion().isEmpty(), "the wheel is the shown tab"
    before = _right_split(window)
    window.resize(_minimum(window))
    _settle(qapp)
    assert window.layers_panel.height() < before[0], "the squeeze took nothing from Layers"
    window.resize(*DEFAULT_WINDOW_SIZE)
    _settle(qapp)
    assert _right_split(window) == before


def test_a_tab_switch_while_squeezed_is_not_a_separator_drag(qapp, window):
    """The tab made current is fitted from its stale parked size, a resize
    that looks like the user's drag unless the keeper knows the tab changed.

    Revert: drop `switched` from the retarget condition in `eventFilter`, and
    the squeezed height becomes the target, so the wheel stays short.
    """
    wheel = window.colour_wheel_dock
    wheel.show()
    window.layers_panel.raise_()
    _settle(qapp)
    before = _right_split(window)
    window.resize(_minimum(window))
    _settle(qapp)
    assert window.layers_panel.height() < before[0], "the squeeze took nothing from Layers"
    wheel.raise_()
    _settle(qapp)
    assert window.layers_panel.visibleRegion().isEmpty(), "Layers is still the shown tab"
    window.resize(*DEFAULT_WINDOW_SIZE)
    _settle(qapp)
    assert (wheel.height(), window.history_panel.height()) == (before[0], before[1])


def test_hiding_the_current_wheel_tab_retargets_to_the_taller_layers(qapp, window):
    """Hiding the wheel changes the tab and the slot at once (the tab bar
    goes), so the switch guard must not keep the old, shorter target."""
    wheel = window.colour_wheel_dock
    wheel.show()
    wheel.raise_()
    _settle(qapp)
    wheel.hide()
    _settle(qapp)
    before = _right_split(window)
    window.resize(_minimum(window))
    _settle(qapp)
    window.resize(*DEFAULT_WINDOW_SIZE)
    _settle(qapp)
    assert _right_split(window) == before


def test_reset_panel_layout_with_the_wheel_current_keeps_no_dragged_target(qapp, window):
    default = _right_split(window)
    wheel = window.colour_wheel_dock
    wheel.show()
    wheel.raise_()
    _settle(qapp)
    _drag(qapp, window, wheel, window.history_panel, wheel.height() - 60)
    window.reset_panel_layout()
    _settle(qapp)
    assert _right_split(window) == default
    window.resize(_minimum(window))
    _settle(qapp)
    window.resize(*DEFAULT_WINDOW_SIZE)
    _settle(qapp)
    assert _right_split(window) == default


def _rgba_document():
    import numpy as np

    from daubed.core.document import Document
    from daubed.core.geometry import Size
    from daubed.core.layer import Layer, PixelKind

    return Document(
        size=Size(8, 6),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((6, 8, 4), dtype=np.uint8), name="L0")],
    )


def _leave_colours_room(qapp, window, by: int = 50) -> None:
    """Drag Tools `by` pixels shorter: the opening split gives Colours less
    than its RGBA floor, and these tests need an RGBA switch at the default
    size to push nothing."""
    tools, colours = _split(window)
    window.resizeDocks(
        [window.tools_panel, window.colour_dock],
        [tools - by, colours + by],
        Qt.Vertical,
    )
    _settle(qapp)


# Control: drop the `floor_moved` check in `eventFilter`; the push is recorded
# as the target and Tools stays short.
def test_a_document_switch_that_pushes_tools_is_not_a_separator_drag(qapp, window):
    """The Colours dock's floor follows the document kind, so an RGBA document
    opened in a squeezed window moves the split with no window resize."""
    _leave_colours_room(qapp, window)
    before = window.tools_panel.height()
    window.resize(DEFAULT_WINDOW_SIZE[0], 700)
    _settle(qapp)
    squeezed = window.tools_panel.height()
    window._adopt_document(_rgba_document(), None, append=True)
    _settle(qapp)
    assert window.tools_panel.height() < squeezed, "the switch pushed nothing"
    assert window._tools_height_keeper.target == before
    window.resize(*DEFAULT_WINDOW_SIZE)
    _settle(qapp)
    assert window.tools_panel.height() == before


def test_a_favourite_rows_raise_that_pushes_tools_is_not_a_separator_drag(qapp, window):
    """The strip's row preference is the Colours floor too: raising it in a
    squeezed window pushes Tools with no window resize, as a switch does."""
    _leave_colours_room(qapp, window)
    window._adopt_document(_rgba_document(), None, append=True)
    _settle(qapp)
    before = window.tools_panel.height()
    window.resize(DEFAULT_WINDOW_SIZE[0], 700)
    _settle(qapp)
    squeezed = window.tools_panel.height()
    window.set_favourite_rows(6)
    _settle(qapp)
    assert window.tools_panel.height() < squeezed, "the raise pushed nothing"
    assert window._tools_height_keeper.target == before


# Control: drop the `height() <= floor` clause; the floor moved with no
# settle to record it, so the drag reads as a push and is not kept.
def test_a_drag_after_a_switch_that_pushed_nothing_is_still_the_users(qapp, window):
    """At the default size an RGBA document raises the Colours floor without
    moving the split, so no settle runs and the recorded floor goes stale."""
    _leave_colours_room(qapp, window)
    window._adopt_document(_rgba_document(), None, append=True)
    _settle(qapp)
    tools, colours = _split(window)
    assert colours > window.colour_dock.minimumSizeHint().height()
    chosen = tools - 50
    window.resizeDocks(
        [window.tools_panel, window.colour_dock],
        [chosen, tools + colours - chosen],
        Qt.Vertical,
    )
    _settle(qapp)
    assert window._tools_height_keeper.target == chosen


def test_a_split_the_user_chose_survives_a_squeeze_at_their_height(qapp, window):
    """A two-dock `resizeDocks` at a fixed window size stands in for a
    separator drag: any change to the Tools height the window did not cause is
    the new height to keep.

    Revert: ignore the dock's own resizes, so the keeper holds the height from
    first show, and Tools returns at the default split instead.
    """
    tools, colours = _split(window)
    chosen = tools - 50
    window.resizeDocks(
        [window.tools_panel, window.colour_dock],
        [chosen, tools + colours - chosen],
        Qt.Vertical,
    )
    _settle(qapp)
    assert window.tools_panel.height() == chosen
    assert window._tools_height_keeper.target == chosen
    user_split = _split(window)
    window.resize(_minimum(window))
    _settle(qapp)
    window.resize(*DEFAULT_WINDOW_SIZE)
    _settle(qapp)
    assert _split(window) == user_split


def test_growing_past_the_default_and_back_never_shortens_colours(qapp, window):
    start = _split(window)
    up = _walk(qapp, window, QSize(DEFAULT_WINDOW_SIZE[0], 1000))
    previous = start[1]
    for _height, _tools, colours in up:
        assert colours >= previous
        previous = colours
    _walk(qapp, window, QSize(*DEFAULT_WINDOW_SIZE))
    assert _split(window) == start


def test_a_target_set_at_a_bigger_window_does_not_starve_colours(qapp, window):
    """A height chosen while the window was large is more than the column has
    room for once it is small again, so on the way back up Tools takes only
    what each growth step adds, never height Colours already had.

    Small steps after a small squeeze, so Colours has height above its
    minimum to lose and each step adds less than Tools is short by.

    Revert: give Tools its whole target on every growth step, ignoring how
    much the column grew, and the first step shortens Colours.
    """
    large = QSize(DEFAULT_WINDOW_SIZE[0], 1000)
    window.resize(large)
    _settle(qapp)
    tools, colours = _split(window)
    floor = window.colour_dock.minimumSizeHint().height()
    chosen = tools + colours - floor - 40
    window.resizeDocks(
        [window.tools_panel, window.colour_dock],
        [chosen, tools + colours - chosen],
        Qt.Vertical,
    )
    _settle(qapp)
    assert window.tools_panel.height() == chosen
    window.resize(large.width(), large.height() - 20)
    _settle(qapp)
    squeezed_tools, previous = _split(window)
    assert squeezed_tools < chosen - 5, "the squeeze left Tools within one step of its target"
    assert previous > floor, "the squeeze left Colours nothing to lose"
    for _height, _tools, colours in _walk(qapp, window, large, step=5):
        assert colours >= previous
        previous = colours
    assert window.tools_panel.height() >= chosen


def test_a_squeeze_and_return_before_any_settle_keeps_the_target(qapp, window):
    """Both resizes land before the keeper's zero timer, so the window reads
    its old size again by the time the docks move back. Those dock resizes are
    still the window's doing, not a drag.

    Revert: drop the pending-resize check from the dock branch, and the
    squeezed split becomes the target.
    """
    before = _split(window)
    window.resize(_minimum(window))
    window.resize(*DEFAULT_WINDOW_SIZE)
    _settle(qapp)
    assert window._tools_height_keeper.target == before[0]
    window.resize(_minimum(window))
    _settle(qapp)
    window.resize(*DEFAULT_WINDOW_SIZE)
    _settle(qapp)
    assert _split(window) == before


def test_a_floating_colours_dock_means_no_shared_column(qapp, window):
    """Not a revert control for the floating check alone: offscreen, Tools
    fills the column once Colours floats, so the floating rect always overlaps
    it and the stacking check refuses the pair as well. There is no room on
    the offscreen screen to place it anywhere that looks stacked."""
    window.colour_dock.setFloating(True)
    _settle(qapp)
    assert window._tools_height_keeper._shares_column() is False


def test_a_third_dock_in_the_column_means_no_shared_column(qapp, window):
    """Revert: drop the third-dock check, and Tools and Colours still read as
    a pair with Layers stacked beside them."""
    assert window._tools_height_keeper._shares_column() is True
    window.addDockWidget(Qt.LeftDockWidgetArea, window.layers_panel)
    window.layers_panel.show()
    _settle(qapp)
    assert window._tools_height_keeper._shares_column() is False


def test_a_floating_colours_dock_leaves_the_keeper_inert(qapp, window):
    window.colour_dock.setFloating(True)
    _settle(qapp)
    calls = []
    # Only the Tools pair: the right column's keeper still acts on this squeeze.
    window.resizeDocks = lambda docks, *rest: (
        calls.append(docks) if window.tools_panel in docks else None
    )
    window.resize(_minimum(window))
    _settle(qapp)
    window.resize(*DEFAULT_WINDOW_SIZE)
    _settle(qapp)
    assert calls == []
    assert window.tools_panel.isVisible()


# ----------------------------------------------------------------------
# Across a relaunch
# ----------------------------------------------------------------------


@pytest.fixture
def settings(tmp_path):
    return WindowSettings(QSettings(str(tmp_path / "daubED.ini"), QSettings.IniFormat))


@pytest.fixture
def launch(qapp, settings):
    """Build and show a window over this test's own settings file, the way a
    launch of the program does. Closing one is what saves its layout."""
    built = []

    def make() -> MainWindow:
        apply_theme(qapp)
        window = MainWindow(settings=settings)
        window.show()
        _settle(qapp)
        built.append(window)
        return window

    yield make
    for window in built:
        dispose(qapp, window)


def _record(keeper) -> dict:
    record = keeper.record()
    assert record is not None, "the keeper has no shared column to describe"
    return record


def _seeded_growth(record: dict, column: int) -> int:
    growth = max(0, column - record["column"])
    return max(record["dock"], min(record["target"], record["dock"] + growth))


def _drag(qapp, window, dock, neighbour, height: int) -> None:
    column = dock.height() + neighbour.height()
    window.resizeDocks([dock, neighbour], [height, column - height], Qt.Vertical)
    _settle(qapp)


# Controls: skip the seeding in `MainWindow.__init__`, leave `_column_before`
# unseeded, or drop the seeded settle's layout flush, and the docks open at Qt's split.
def test_closing_squeezed_reopens_with_the_growth_given_back(qapp, launch):
    first = launch()
    left, right = _split(first), _right_split(first)
    first.resize(_minimum(first))
    _settle(qapp)
    squeezed = first.size()
    tools = _record(first._tools_height_keeper)
    layers = _record(first._layers_height_keeper)
    assert tools["dock"] < left[0] and layers["dock"] < right[0]
    first.close()

    second = launch()
    # Colours' minimum before show is taller than once shown.
    assert second.height() > squeezed.height(), "the relaunch opened at the squeezed size"
    assert second.tools_panel.height() == _seeded_growth(tools, sum(_split(second)))
    assert second.layers_panel.height() == _seeded_growth(layers, sum(_right_split(second)))
    assert second.tools_panel.height() > tools["dock"]
    second.resize(*DEFAULT_WINDOW_SIZE)
    _settle(qapp)
    assert _split(second) == left
    assert _right_split(second) == right


# Control: skip the seeding, and the regrow leaves Tools short.
def test_closing_part_squeezed_reopens_at_the_closed_split_then_regrows(qapp, launch):
    """Above the pre-show minimum the window reopens at the size it closed at,
    so the first settle has no growth to give and keeps the closed split."""
    first = launch()
    left = _split(first)
    first.resize(DEFAULT_WINDOW_SIZE[0], 760)
    _settle(qapp)
    closed = _split(first)
    assert closed[0] < left[0], "the squeeze took nothing from Tools"
    first.close()

    second = launch()
    assert second.height() == 760
    assert _split(second) == closed
    second.resize(*DEFAULT_WINDOW_SIZE)
    _settle(qapp)
    assert _split(second) == left


# Control: send the seeded settle through the live growth branch, whose gate
# is shut after a steady split, and Tools opens short.
def test_a_relaunch_with_no_squeeze_reopens_at_the_saved_split(qapp, launch):
    """Colours' minimum as read before show is still in force when a restored
    layout first lays out, and takes its excess from Tools."""
    first = launch()
    left, right = _split(first), _right_split(first)
    first.close()
    second = launch()
    assert _split(second) == left
    assert _right_split(second) == right


# A guard, not a control: Colours' own minimum is already current at the seeded
# settle, so the floor it records is the real one whether or not the flush runs first.
def test_after_a_squeezed_relaunch_a_drag_to_colours_floor_is_kept(qapp, launch):
    first = launch()
    first.resize(_minimum(first))
    _settle(qapp)
    first.close()

    second = launch()
    colours = second.colour_dock
    floor = colours.minimumSizeHint().height()
    assert colours.height() > floor, "Colours is at its floor already"
    _drag(qapp, second, second.tools_panel, colours, sum(_split(second)) - floor)
    assert colours.height() == floor
    assert second._tools_height_keeper.target == second.tools_panel.height()


# Control: drop `settle_now` from `closeEvent`; the record pairs the dragged
# target with the height before the drag, and the relaunch puts that back.
def test_a_drag_closed_before_it_settles_comes_back_as_dragged(qapp, launch):
    first = launch()
    tools, colours = _split(first)
    chosen = tools - 50
    first.resizeDocks(
        [first.tools_panel, first.colour_dock], [chosen, tools + colours - chosen], Qt.Vertical
    )
    # A separator drag lays out at once, before the keeper's zero timer runs.
    first.layout().activate()
    assert first.tools_panel.height() == chosen
    first.close()

    second = launch()
    assert second.tools_panel.height() == chosen


# A guard, not a control: `saveState` restores the right column, so this holds
# without the seeding too.
def test_a_layers_split_the_user_chose_survives_a_relaunch_and_a_squeeze(qapp, launch):
    first = launch()
    default = _right_split(first)
    _drag(qapp, first, first.layers_panel, first.history_panel, round(sum(default) * 0.8))
    chosen = _right_split(first)
    assert chosen != default
    first.close()

    second = launch()
    assert _right_split(second) == chosen
    second.resize(_minimum(second))
    _settle(qapp)
    assert second.layers_panel.height() < chosen[0], "the squeeze took nothing from Layers"
    second.resize(*DEFAULT_WINDOW_SIZE)
    _settle(qapp)
    assert _right_split(second) == chosen


def test_a_split_dragged_while_squeezed_is_the_one_a_relaunch_grows_to(qapp, launch):
    """The relaunch opens taller, and its first settle puts Tools at the
    dragged height rather than Qt's split or the default. Past that the
    keeper stands aside, as it does live, so a later regrow follows Qt's split
    and is not asserted here.

    Revert: skip the seeding, and Tools opens at Qt's split instead."""
    first = launch()
    first.resize(_minimum(first))
    _settle(qapp)
    tools, colours = _split(first)
    assert colours - first.colour_dock.minimumSizeHint().height() > 30
    _drag(qapp, first, first.tools_panel, first.colour_dock, tools + 30)
    chosen = first.tools_panel.height()
    assert chosen == tools + 30
    first.close()

    second = launch()
    assert second.height() > first.height()
    assert second.tools_panel.height() == chosen


def _state_digest(blob: QByteArray) -> str:
    return hashlib.sha1(bytes(blob)).hexdigest()


# Control: seed whether or not the layout restored, and Layers opens at the
# record's height with its target.
def test_a_record_beside_a_layout_that_failed_to_restore_is_not_seeded(
    qapp, settings, launch, tmp_path
):
    """Only Layers is told apart: the default layout's re-split resets Tools
    whatever its keeper was seeded with."""
    apply_theme(qapp)
    fresh = MainWindow(
        settings=WindowSettings(QSettings(str(tmp_path / "fresh.ini"), QSettings.IniFormat))
    )
    fresh.show()
    _settle(qapp)
    default = _right_split(fresh)
    dispose(qapp, fresh)

    blob = QByteArray(b"\x00\x01truncated")
    record = {"target": 250, "neighbour_target": 300, "dock": 250, "column": 550}
    settings.backend.setValue(KEY_STATE, blob)
    settings.backend.setValue(
        KEY_DOCK_HEIGHTS,
        json.dumps({"state": _state_digest(blob), "docks": {"LayersPanel": record}}),
    )
    assert settings.dock_heights() == {"LayersPanel": record}

    window = launch()
    assert window._restored_state is False
    assert _right_split(window) == default
    assert window._layers_height_keeper.target == default[0]


# Control: drop the `settle_now` calls from `reset_panel_layout`, and the
# record pairs the reset's targets with the dragged heights before it.
def test_reset_panel_layout_saves_a_record_of_the_split_it_reset_to(qapp, settings, launch):
    window = launch()
    tools, _colours = _split(window)
    _drag(qapp, window, window.tools_panel, window.colour_dock, tools - 50)
    layers, _history = _right_split(window)
    _drag(qapp, window, window.layers_panel, window.history_panel, layers - 60)
    dragged = _split(window), _right_split(window)

    window.reset_panel_layout()
    tools, colours = _split(window)
    layers, history = _right_split(window)
    assert dragged[0] != (tools, colours) and dragged[1] != (layers, history)
    assert settings.dock_heights() == {
        "ToolsPanel": {
            "target": tools, "neighbour_target": colours, "dock": tools, "column": tools + colours
        },
        "LayersPanel": {
            "target": layers,
            "neighbour_target": history,
            "dock": layers,
            "column": layers + history,
        },
    }
