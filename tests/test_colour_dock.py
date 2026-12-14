"""The Colour dock: the shared slot for the Palette and Colours panels.

A document is entirely indexed or entirely RGBA, so exactly one of the two
panels ever has anything to offer; this dock shows only that one. See
`ui/colour_dock.py`'s module docstring for the reasoning behind the shape.
"""

import numpy as np
import pytest
from PyQt5.QtCore import QCoreApplication, QEvent, Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QAction, QApplication, QMainWindow, QMenu, QToolButton, QWidget

from daubed.core.availability import Availability
from daubed.core.document import Document
from daubed.core.favourites import (
    CAPACITY,
    FULL_REASON,
    NOTHING_TO_SAVE_REASON,
    PRESENT_REASON,
    FavouriteColours,
)
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import png_doc
from daubed.ui.colour_dock import (
    EMPTY_REASON,
    FAVOURITE_GESTURES_TIP,
    FAVOURITE_MENU_COMMANDS,
    NOTHING_SELECTED_REASON,
    STOCK_TIP,
    ColourDock,
)
from daubed.ui.favourites_strip import NO_DOCUMENT_REASON, NOT_IN_PALETTE_REASON


def indexed_document() -> Document:
    entries = np.array(
        [[0, 0, 0, 0], [255, 0, 0, 255], [0, 255, 0, 255]], dtype=np.uint8
    )
    return Document(
        size=Size(8, 6),
        kind=PixelKind.INDEX8,
        layers=[
            Layer(pixels=np.arange(48, dtype=np.uint8).reshape(6, 8) % 3, name="L0")
        ],
        palette=Palette(entries=entries, trns_length=3),
    )


def rgba_document() -> Document:
    return Document(
        size=Size(8, 6),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((6, 8, 4), dtype=np.uint8), name="L0")],
    )


@pytest.fixture
def dock(qapp):
    widget = ColourDock()
    yield widget
    # Flushed here: a deleteLater'd dock left for a later `apply_theme` to
    # restyle segfaulted `QApplication.setStyle` in about one run in five.
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


@pytest.fixture
def indexed_png(tmp_path):
    path = tmp_path / "indexed.png"
    png_doc.save(indexed_document(), path)
    return path


@pytest.fixture
def truecolour_png(tmp_path):
    path = tmp_path / "truecolour.png"
    png_doc.save(rgba_document(), path)
    return path


# ----------------------------------------------------------------------
# Which page shows, for which document
# ----------------------------------------------------------------------


def test_an_indexed_document_shows_the_palette_page(dock):
    dock.set_document(indexed_document())
    assert dock.stack.currentWidget() is dock.palette_panel
    assert dock.windowTitle() == "Palette"


def test_a_truecolour_document_shows_the_colours_page(dock):
    dock.set_document(rgba_document())
    assert dock.stack.currentWidget() is dock.colours_panel
    assert dock.windowTitle() == "Colours"


def test_no_document_shows_the_empty_page(dock):
    dock.set_document(None)
    assert dock.stack.currentWidget() not in (dock.palette_panel, dock.colours_panel)
    assert dock.windowTitle() == "Colours"
    assert "No image open" in dock.stack.currentWidget().text()


# ----------------------------------------------------------------------
# Every trigger switches the page
# ----------------------------------------------------------------------


def test_opening_an_indexed_file_switches_to_palette(window, indexed_png):
    window.load_path(indexed_png)
    assert window.colour_dock.stack.currentWidget() is window.palette_panel


def test_opening_a_truecolour_file_over_an_indexed_one_switches_to_colours(
    window, indexed_png, truecolour_png
):
    window.load_path(indexed_png)
    window.load_path(truecolour_png)
    assert window.colour_dock.stack.currentWidget() is window.colours_panel


def test_closing_switches_to_the_empty_page(window, indexed_png):
    window.load_path(indexed_png)
    window.close_file()
    current = window.colour_dock.stack.currentWidget()
    assert current not in (window.palette_panel, window.colours_panel)


def test_convert_to_truecolour_switches_the_page(window, indexed_png):
    window.load_path(indexed_png)
    window.convert_to_truecolour()
    assert window.colour_dock.stack.currentWidget() is window.colours_panel


def test_convert_to_indexed_switches_the_page(window, indexed_png):
    window.load_path(indexed_png)
    window.convert_to_truecolour()
    window.convert_to_indexed()
    assert window.colour_dock.stack.currentWidget() is window.palette_panel


def test_undoing_a_conversion_switches_the_page_back(window, indexed_png):
    """`_after_history_change`'s own docstring is explicit that an undo item
    can change the document's kind, so undoing a truecolour conversion has
    to flip the dock back, not just leave it showing the wrong panel."""
    window.load_path(indexed_png)
    window.convert_to_truecolour()
    assert window.colour_dock.stack.currentWidget() is window.colours_panel

    window.undo()
    assert window.colour_dock.stack.currentWidget() is window.palette_panel


# ----------------------------------------------------------------------
# Both panels stay fed, whichever page is showing
# ----------------------------------------------------------------------


def test_the_hidden_page_still_receives_the_document(window, indexed_png):
    """`_install_tool`'s `ToolContext` factory reads `palette_panel
    .selected_index` and `colours_panel.primary_color` together regardless of
    which page is current, and the eyedropper, the settings dialog and
    undo/redo all set state on whichever panel is not the document's kind.
    Feeding only the visible page would leave the hidden one stale the moment
    the document's kind changed back."""
    window.load_path(indexed_png)
    assert window.colour_dock.stack.currentWidget() is window.palette_panel
    assert window.colours_panel.document is window.document

    window.convert_to_truecolour()
    assert window.colour_dock.stack.currentWidget() is window.colours_panel
    assert window.palette_panel.document is window.document


# ----------------------------------------------------------------------
# Wiring
# ----------------------------------------------------------------------


def test_both_panels_document_changed_reaches_the_dock(dock):
    """Both `PalettePanel.document_changed` and `ColoursPanel.document_changed`
    are declared and never emitted today: each panel's own edits go through
    `QAction`s the window already owns and refreshes on, so neither panel has
    an edit of its own to report yet. This pins the wiring anyway: it is meant
    to start firing the day either panel grows one, and a connection that
    silently rotted would not be discovered until then.

    Asserted by disconnect-then-reconnect: `disconnect` raises on a pair that
    was never connected, so this checks the wiring itself.
    """
    dock.palette_panel.document_changed.disconnect(dock.document_changed)
    dock.palette_panel.document_changed.connect(dock.document_changed)
    dock.colours_panel.document_changed.disconnect(dock.document_changed)
    dock.colours_panel.document_changed.connect(dock.document_changed)


# ----------------------------------------------------------------------
# Enabled actions match the visible page
# ----------------------------------------------------------------------


def test_enabled_palette_actions_match_the_visible_page(window, indexed_png):
    """`_update_palette_actions` gates `palette-recolour`/`palette-primary` on
    `document.palette is not None`, a different predicate from the page
    switch's `document.kind`: the two are equivalent only via
    `Document.validate()`. `palette-recolour` reads `palette_panel
    .selected_index` and `palette-primary` acts on `colours_panel`, so a
    command enabled while its page is hidden would be reachable with no
    visible surface to show what it did."""
    window.load_path(indexed_png)
    assert window.colour_dock.stack.currentWidget() is window.palette_panel
    assert window._actions["palette-recolour"].isEnabled() is True
    assert window._actions["palette-primary"].isEnabled() is False

    window.convert_to_truecolour()
    assert window.colour_dock.stack.currentWidget() is window.colours_panel
    assert window._actions["palette-recolour"].isEnabled() is False
    assert window._actions["palette-primary"].isEnabled() is True


def test_the_picker_button_follows_pick_colour(window, indexed_png, truecolour_png):
    """It holds `palette-primary` as its default action, so it greys with the
    action: no document, and an indexed one, where the pencil paints the
    selected palette entry instead (the button is on the hidden page there)."""
    button = window.colours_panel.picker_button
    action = window._actions["palette-primary"]
    assert button.defaultAction() is action
    assert button.isEnabled() is False

    window.load_path(truecolour_png)
    assert button.isEnabled() is True is action.isEnabled()

    window.load_path(indexed_png)
    assert button.isEnabled() is False is action.isEnabled()


def test_the_picker_buttons_label_and_tip_survive_opening_a_document(
    window, truecolour_png
):
    """A default-action button re-reads the action's `iconText` and `toolTip`
    whenever the action changes, and enabling it on the first open is one.

    Revert either: set the label with `setText`, or the tip with
    `setToolTip`, on the button instead of the action.
    """
    from daubed.ui.main_window import PICKER_TIP

    window.load_path(truecolour_png)
    button = window.colours_panel.picker_button
    assert button.text() == "Wheel"
    assert button.toolTip() == PICKER_TIP


def test_the_picker_button_shows_the_wheel_dock_on_the_active_slot(window, truecolour_png):
    """Clicked on slot 1, it brings the Colour Wheel dock's tab forward on the
    secondary, opening no dialog (the autouse guard fails any `exec_`), and a
    wheel edit then sets the secondary alone.

    Revert: drop the `raise_()` in `pick_primary_colour`, and the dock stays
    behind Layers with an empty visible region."""
    window.show()
    QTest.qWaitForWindowExposed(window)
    window.load_path(truecolour_png)
    panel = window.colours_panel
    panel.set_primary((255, 0, 0, 255))
    panel.set_secondary((0, 0, 255, 255))
    panel.set_active_slot(1)
    dock = window.colour_wheel_dock
    assert dock.isHidden()

    QTest.mouseClick(panel.picker_button, Qt.LeftButton)
    QApplication.processEvents()

    assert not dock.visibleRegion().isEmpty()
    assert dock.slot_swatches[1].color == (0, 0, 255, 255)
    dock.wheel.picked_hs.emit(120, 255)
    assert panel.secondary_color == (0, 255, 0, 255)
    assert panel.primary_color == (255, 0, 0, 255)


# ----------------------------------------------------------------------
# Size
# ----------------------------------------------------------------------


@pytest.mark.parametrize("document", [None, indexed_document, rgba_document])
def test_the_merged_dock_stays_a_reasonable_size(qapp, document):
    """A guard on a number that should only ever shrink from here.

    Measured after the merge, with an indexed document open and the dock
    actually shown and laid out: 279x323, against 12.5 font-heights times two
    stacked docks' worth of chrome before it (the old two-dock column's
    minimum contribution). Nothing about an over-large dock breaks on its
    own, which is exactly how the Layers dock once reached 379px unnoticed.
    This is the same guard for the merged dock.

    **Raised once, deliberately, for the favourites strip**: its one-row
    scroll area and button row added 55px, all of it below the stack and none
    of it on either page. Use the app's startup styling explicitly, not a
    theme left by an earlier test: native exact-entry fields make the dock
    372px tall styled and 393px unstyled on Qt 5.15.14 / PyQt5 5.15.11.
    The 390px bound still covers the layout the app actually ships.

    Shown and laid out rather than measured bare: `PaletteScrollArea
    .resizeEvent` only raises the scroll area's floor from its
    construction-time 32px to the real per-width figure once the page has
    actually been resized, and a page inside a `QStackedWidget` is resized by
    a real layout pass, not by construction alone. Reserve a central widget
    as the real canvas does: a dock alone fills the window's entire width,
    making four palette rows 272px tall instead of a narrow column's 72px.
    """
    from daubed.ui.theme import apply_theme

    apply_theme(qapp)
    host = QMainWindow()
    host.setCentralWidget(QWidget())
    dock = ColourDock()
    host.addDockWidget(Qt.LeftDockWidgetArea, dock)
    host.resize(1100, 800)
    host.show()
    qapp.processEvents()

    dock.set_document(document() if document else None)
    # Flush the palette's resize-driven row floor and dependent parent layouts.
    for _ in range(4):
        qapp.processEvents()

    try:
        hint = dock.minimumSizeHint()
        assert hint.width() <= 320
        assert hint.height() <= 390
    finally:
        host.close()
        host.deleteLater()


# ----------------------------------------------------------------------
# The View menu toggle follows the flipping title
# ----------------------------------------------------------------------


def test_the_view_menu_toggle_follows_the_flipping_title(window, indexed_png):
    """The toggle's status tip has no Qt-side equivalent to keep it in step
    with a dock's title on its own: unlike the text, which Qt is believed to
    re-derive itself, this one goes stale silently unless it is re-driven."""
    action = window.colour_dock.toggleViewAction()
    window.load_path(indexed_png)
    assert action.text() == "Palette"
    assert action.statusTip() == "Show or hide the Palette panel."

    window.convert_to_truecolour()
    assert action.text() == "Colours"
    assert action.statusTip() == "Show or hide the Colours panel."


# ----------------------------------------------------------------------
# Focus safety
# ----------------------------------------------------------------------


def test_a_page_switch_does_not_commit_a_live_tool(window, indexed_png):
    """AGENTS.md's rule is that focus loss commits a live tool and cancels an
    ordinary stroke. Hiding the Palette page while the canvas holds a live
    tool (a floating paste, say) must not be mistaken for that: the
    switch changes which dock page is visible, not which widget has focus.

    Driven through the dock directly: a mode conversion, the everyday cause
    of a page switch, deliberately lands a live tool first, so it cannot
    show that the switch alone leaves the tool alone."""
    from daubed.core.document import blank_document

    window.show()
    window.load_path(indexed_png)
    window.select_all()
    window.copy()
    window.deselect()
    window.canvas.setFocus()
    assert window.paste() is True
    assert window.canvas.tool_is_live is True
    assert window.colour_dock.stack.currentWidget() is window.palette_panel

    window.colour_dock.set_document(blank_document(Size(4, 4)))
    QCoreApplication.processEvents()

    assert window.colour_dock.stack.currentWidget() is window.colours_panel
    assert window.canvas.tool_is_live is True
    assert window.canvas.floating_block is not None
    window.colour_dock.set_document(window.document)


# ----------------------------------------------------------------------
# The favourites strip, below the stack
# ----------------------------------------------------------------------

RED = (255, 0, 0, 255)
BLUE = (0, 0, 255, 255)
NOT_IN_ANY_FIXTURE = (12, 34, 56, 255)


def favourites(*colours) -> FavouriteColours:
    return FavouriteColours(tuple(colours))


def full_favourites() -> FavouriteColours:
    return FavouriteColours(tuple((i, 40, 80, 255) for i in range(CAPACITY)))


def click_slot(strip, slot, button=Qt.LeftButton) -> None:
    QTest.mouseClick(strip, button, Qt.NoModifier, strip.slot_rect(slot).center())


@pytest.fixture
def shown_dock(qapp):
    """A dock inside a shown window, so the strip has a real width to wrap to
    and pointer moves go through Qt's own delivery rather than a direct call."""
    host = QMainWindow()
    widget = ColourDock()
    host.addDockWidget(Qt.LeftDockWidgetArea, widget)
    host.resize(1100, 800)
    host.show()
    qapp.processEvents()
    yield widget
    host.close()
    host.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


@pytest.mark.parametrize("document", [None, indexed_document, rgba_document])
def test_the_favourites_strip_shows_on_every_page(shown_dock, qapp, document):
    """App state, not per-kind state: outside the stack, so no page switch can
    hide it."""
    shown_dock.set_document(document() if document else None)
    qapp.processEvents()
    assert shown_dock.favourites_scroll.isVisible()
    assert all(button.isVisible() for button in shown_dock.favourite_buttons)
    assert not shown_dock.stack.isAncestorOf(shown_dock.favourites_scroll)


# ----------------------------------------------------------------------
# The splitter between the stack and the strip
# ----------------------------------------------------------------------

#: Three rows at the shown dock's width, so two preferred rows never hold all.
FORTY_FAVOURITES = FavouriteColours(tuple((i, 40, 80, 255) for i in range(40)))


def _settle(qapp) -> None:
    for _ in range(4):
        qapp.processEvents()


@pytest.fixture
def column(qapp):
    """A themed dock alone in a shown window's left column, an indexed
    document open and the strip asking for two rows. The window has no other
    chrome, so its height is the dock's: tests set the column height directly
    instead of measuring a real window, which lays out differently offscreen."""
    from daubed.ui.theme import apply_theme

    apply_theme(qapp)
    host = QMainWindow()
    host.setCentralWidget(QWidget())
    widget = ColourDock()
    host.addDockWidget(Qt.LeftDockWidgetArea, widget)
    host.resize(1100, 800)
    host.show()
    qapp.processEvents()
    widget.set_document(indexed_document())
    widget.set_favourites(FORTY_FAVOURITES)
    widget.apply_favourite_rows(2)
    _settle(qapp)
    yield host, widget
    host.close()
    host.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _resize_column(qapp, host, height: int) -> None:
    host.resize(1100, height)
    _settle(qapp)


def _drag_handle(qapp, dock, dy: int) -> None:
    """Press the handle, move it `dy` pixels and release: a real drag as the
    handle sees it. The move is sent straight to the handle with the button
    held, since offscreen `QTest.mouseMove` routes by the cursor rather than
    to the widget holding the press."""
    from PyQt5.QtCore import QPoint
    from PyQt5.QtGui import QMouseEvent
    from PyQt5.QtWidgets import QApplication

    handle = dock.favourites_splitter.handle(1)
    start = handle.rect().center()
    end = start + QPoint(0, dy)
    QTest.mousePress(handle, Qt.LeftButton, Qt.NoModifier, start)
    if dy:
        move = QMouseEvent(
            QEvent.MouseMove, end, handle.mapToGlobal(end),
            Qt.LeftButton, Qt.LeftButton, Qt.NoModifier,
        )
        QApplication.sendEvent(handle, move)
    QTest.mouseRelease(handle, Qt.LeftButton, Qt.NoModifier, end)
    _settle(qapp)


# Control (for the splitter, before the row floor): put the stack and the strip
# back in a box layout and the strip dropped to one row. The two-row floor
# now holds in a box layout too; the floor tests below cover the report.
def test_a_column_with_room_in_the_stack_gives_the_strip_its_preferred_rows(
    qapp, column
):
    """The user's report: two rows asked for, one shown at the default size.

    Measured on the old box layout offscreen, themed: at a 420px column the
    stack was 345px against a 297px minimum (then the hidden Colours page's;
    the Palette page's own is 181px) and the strip 18px, one row, because a
    box layout takes a short column's overdraft from every item that can still
    shrink. The palette had room to give and kept it.
    """
    host, dock = column
    _resize_column(qapp, host, 420)
    area = dock.favourites_scroll
    edge = dock.favourites_strip.swatch_edge()
    assert dock.stack.height() > dock.stack.minimumSizeHint().height()
    assert area.viewport().height() == 2 * edge


# Control: construct the dock's area without `rows_are_floor`; once the stack
# is at its floor the strip drops to one row.
def test_a_short_column_takes_only_the_stack_and_the_strip_keeps_its_rows(
    qapp, column
):
    """The user's second report: with a document open the Palette page is at
    its own floor at an ordinary window size, so a strip allowed below its
    preference showed fewer rows and a blank margin whatever was asked for."""
    host, dock = column
    area = dock.favourites_scroll
    strip = dock.favourites_strip
    edge = strip.swatch_edge()
    stack_floor = dock.stack.minimumSizeHint().height()
    floor = dock.minimumSizeHint().height()
    seen_floor = False
    for height in range(440, floor - 10, -2):
        _resize_column(qapp, host, height)
        seen_floor = seen_floor or dock.stack.height() == stack_floor
        assert area.height() == area.rows_height(2), height
        assert area.viewport().height() == 2 * edge, height
    assert seen_floor

    bar = area.verticalScrollBar()
    bar.setValue(bar.maximum())
    qapp.processEvents()
    last = strip.slot_rect(len(FORTY_FAVOURITES) - 1)
    assert -strip.y() <= last.top() and last.bottom() < -strip.y() + area.viewport().height()


def test_each_preferred_row_raises_the_docks_floor_by_one_row(qapp, column):
    _host, dock = column
    area = dock.favourites_scroll
    edge = dock.favourites_strip.swatch_edge()
    floors = {}
    for rows in (1, 2, 5, 8):
        dock.apply_favourite_rows(rows)
        _settle(qapp)
        floors[rows] = dock.minimumSizeHint().height()
        assert area.minimumHeight() == area.rows_height(rows)
    assert {rows: floors[rows] - floors[1] for rows in floors} == {
        rows: (rows - 1) * edge for rows in floors
    }


# Control: make `_fit_stack_to_page` a no-op; the indexed stack then reads the
# Colours page's floor.
@pytest.mark.parametrize("document", [None, indexed_document, rgba_document])
def test_the_stacks_height_floor_is_the_shown_pages(shown_dock, qapp, document):
    dock = shown_dock
    widths = set()
    for each in (None, indexed_document, rgba_document, document):
        dock.set_document(each() if each else None)
        _settle(qapp)
        widths.add(dock.stack.minimumSizeHint().width())
    page = dock.stack.currentWidget()
    floors = {
        each: each.minimumSizeHint().height()
        for each in (dock._empty_page, dock.palette_panel, dock.colours_panel)
    }
    assert len(set(floors.values())) == 3, floors
    assert dock.stack.minimumSizeHint().height() == floors[page]
    assert len(widths) == 1


# Control: as above. Measured offscreen, themed, 17px rows: at a 350px column
# the merged splitter held the stack at the Colours page's 297px floor and the
# strip at one row; following the Palette page's 181px floor gives two.
def test_an_indexed_document_keeps_two_rows_where_the_colours_floor_cut_one(
    qapp, column
):
    host, dock = column
    area = dock.favourites_scroll
    edge = dock.favourites_strip.swatch_edge()
    _resize_column(qapp, host, 350)
    assert dock.stack.height() < dock.colours_panel.minimumSizeHint().height()
    assert area.viewport().height() == 2 * edge


# Controls: drop the snap's `_set_pane_height` in `_favourites_handle_moved`,
# and the pane is left at a fractional row; construct the dock's area without
# `ceiling_rows`, and the pane cannot grow past two rows.
def test_dragging_the_handle_snaps_to_whole_rows_and_reports_them(qapp, column):
    host, dock = column
    area = dock.favourites_scroll
    edge = dock.favourites_strip.swatch_edge()
    dragged = []
    dock.favourite_rows_dragged.connect(dragged.append)
    start = area.height()
    assert start == area.rows_height(2)

    # Up, so the pane grows, to a height between four and five rows.
    target = area.rows_height(4) + 2 * edge // 5
    _drag_handle(qapp, dock, start - target)
    assert area.height() == area.rows_height(4)
    assert dragged == [4]
    assert area.preferred_rows == 4

    # Far past eight rows' worth: clamped to the ceiling.
    _drag_handle(qapp, dock, -20 * edge)
    assert area.height() == area.rows_height(8)
    assert dragged == [4, 8]


# Control: give the dock a resize handler that reads the pane as a drag
# (an event filter on the area calling `_favourites_handle_moved` on Resize);
# the squeeze below one and a half rows reports one row and this goes red.
# Few columns, so the swatches outgrow the floor's cap and a squeeze can
# take the strip below its preferred rows (and, since the fit, re-fit it).
@pytest.mark.parametrize(("columns", "rows"), [(4, 2), (8, 4)])
def test_a_squeeze_by_the_window_is_never_reported_as_a_drag(qapp, column, columns, rows):
    host, dock = column
    dock.apply_favourite_columns(columns)
    dock.apply_favourite_rows(rows)
    _settle(qapp)
    area = dock.favourites_scroll
    assert area.minimumHeight() < area.rows_height(rows)
    dragged = []
    dock.favourite_rows_dragged.connect(dragged.append)
    floor = dock.minimumSizeHint().height()
    for height in (600, 400, floor + 4, floor, 800):
        _resize_column(qapp, host, height)
    assert dragged == []
    assert dock.favourites_scroll.preferred_rows == rows


# Control: drop the release branch of `ColourDock.eventFilter`; the floor the
# press relaxed stays at one row. (The `_drag_from_height` guard no longer has
# a control: with the preference as the floor the pane is never below it.)
@pytest.mark.parametrize("opaque", [True, False])
@pytest.mark.parametrize("dy", [-30, 0])
def test_a_drag_the_stack_floor_blocks_changes_nothing(qapp, column, opaque, dy):
    """Pulled up against a stack already at its floor, or pressed and
    released in place: the pane does not move, so nothing is written, and
    the floor the drag relaxed is back afterwards."""
    host, dock = column
    area = dock.favourites_scroll
    dock.favourites_splitter.setOpaqueResize(opaque)
    _resize_column(qapp, host, dock.minimumSizeHint().height())
    assert dock.stack.height() == dock.stack.minimumSizeHint().height()
    dragged = []
    dock.favourite_rows_dragged.connect(dragged.append)

    _drag_handle(qapp, dock, dy)
    assert dragged == []
    assert area.preferred_rows == 2
    assert area.height() == area.rows_height(2)
    assert area.minimumHeight() == area.rows_height(2)


# Controls: drop `relax_floor(True)` from the handle's press, and the pane
# cannot shrink past its four-row floor; restore the floor in the filter
# itself rather than on a zero timer, and the non-opaque drag, applied in the
# handle's own release handler, is clamped the same way.
@pytest.mark.parametrize("opaque", [True, False])
def test_dragging_the_handle_down_lowers_the_rows(qapp, column, opaque):
    _host, dock = column
    area = dock.favourites_scroll
    edge = dock.favourites_strip.swatch_edge()
    dock.favourites_splitter.setOpaqueResize(opaque)
    dock.apply_favourite_rows(4)
    _settle(qapp)
    dragged = []
    dock.favourite_rows_dragged.connect(dragged.append)

    _drag_handle(qapp, dock, 2 * edge + edge // 5)
    assert dragged == [2]
    assert area.height() == area.rows_height(2)
    assert area.minimumHeight() == area.rows_height(2)


def test_the_row_preference_moves_the_handle(qapp, column):
    _host, dock = column
    area = dock.favourites_scroll
    dragged = []
    dock.favourite_rows_dragged.connect(dragged.append)
    for rows in (5, 1, 8):
        dock.apply_favourite_rows(rows)
        _settle(qapp)
        assert area.height() == area.rows_height(rows)
    assert dragged == []


# Control: drop the `row_height_changed` connection in `ColourDock.__init__`;
# the pane keeps its old pixel height, one row of the bigger swatches.
@pytest.mark.parametrize("change", ["font in Auto", "dock width in 16 columns"])
def test_a_row_height_change_moves_the_handle_to_the_same_rows(qapp, column, change):
    from PyQt5.QtGui import QFont

    host, dock = column
    strip = dock.favourites_strip
    area = dock.favourites_scroll
    if change == "font in Auto":
        dock.apply_favourite_columns(0)
        _settle(qapp)
        before = strip.swatch_edge()
        font = QFont(strip.font())
        font.setPointSizeF(font.pointSizeF() * 2)
        strip.setFont(font)
    else:
        dock.apply_favourite_columns(16)
        _settle(qapp)
        before = strip.swatch_edge()
        host.resizeDocks([dock], [2 * dock.width()], Qt.Horizontal)
    _settle(qapp)
    edge = strip.swatch_edge()
    assert edge > before
    assert area.height() == 2 * edge + 2 * area.frameWidth()


def _fewer_columns(qapp, dock, rows: int = 4) -> None:
    """Eight columns: swatches about twice the default's, so the capped floor
    sits below the preference and a short column cannot hold every row."""
    dock.apply_favourite_columns(8)
    dock.apply_favourite_rows(rows)
    _settle(qapp)


def _column_with_room(qapp, host, dock, room: int) -> int:
    """Resize the column so the pane has `room` pixels above the stack's
    floor, and return the room it actually got."""
    base = sum(dock.favourites_splitter.sizes()) - dock._pane_room()
    outside = host.height() - sum(dock.favourites_splitter.sizes())
    _resize_column(qapp, host, outside + base + room)
    return dock._pane_room()


def _shows_whole_rows(area, edge: int) -> bool:
    inner = area.height() - 2 * area.frameWidth()
    return inner % edge == 0 and area.viewportMargins().bottom() == 0


# Control: make `_reapply_favourite_rows` ask for `rows_height(preferred_rows)`
# again; the pane takes the room it is given and the part row becomes a margin.
def test_a_short_column_at_few_columns_shows_whole_rows_and_no_margin(qapp, column):
    """The 2026-12-07 report: at 8 columns and 4 rows the strip showed two
    rows and a blank band, the floor capped below what the column held."""
    host, dock = column
    _fewer_columns(qapp, dock)
    area = dock.favourites_scroll
    edge = dock.favourites_strip.swatch_edge()
    stack_floor = dock._stack_floor()
    assert area.floor_rows() < 4
    floor = dock.minimumSizeHint().height()
    short_seen = 0
    for height in range(floor + 6 * edge, floor - 1, -3):
        _resize_column(qapp, host, height)
        total = sum(dock.favourites_splitter.sizes())
        if total - stack_floor >= area.rows_height(4):
            continue
        short_seen += 1
        assert _shows_whole_rows(area, edge), height
        # The stack holds the rest: less than a row is left over.
        assert total - stack_floor - area.height() < edge, height
    assert short_seen > edge // 3
    assert area.preferred_rows == 4


# Control: drop the splitter's Resize branch in `ColourDock.eventFilter`; the
# splitter remembers the fitted height and the pane stays there.
def test_a_column_that_grows_again_returns_to_the_preferred_rows(qapp, column):
    host, dock = column
    _fewer_columns(qapp, dock)
    area = dock.favourites_scroll
    _resize_column(qapp, host, dock.minimumSizeHint().height() + 3)
    # Applied while short, so the splitter stores the fitted height.
    dock.apply_favourite_rows(4)
    _settle(qapp)
    assert area.height() < area.rows_height(4)
    _resize_column(qapp, host, 800)
    assert area.height() == area.rows_height(4)


# Control: drop the splitter's LayoutRequest branch in `ColourDock.eventFilter`;
# the open leaves a margin and the close stays at the fitted rows.
def test_a_document_open_or_close_refits_the_strip(qapp, column):
    """The dock's width is fixed, so no splitter Resize can stand in for the
    stack floor's own change."""
    host, dock = column
    dock.setFixedWidth(dock.width())
    _fewer_columns(qapp, dock)
    area = dock.favourites_scroll
    edge = dock.favourites_strip.swatch_edge()
    short_for_a_document = dock.minimumSizeHint().height() + edge // 2
    dock.set_document(None)
    _settle(qapp)
    _resize_column(qapp, host, short_for_a_document)
    assert area.height() == area.rows_height(4)

    dock.set_document(indexed_document())
    _settle(qapp)
    assert area.height() < area.rows_height(4)
    assert _shows_whole_rows(area, edge)

    dock.set_document(None)
    _settle(qapp)
    assert area.height() == area.rows_height(4)
    assert area.preferred_rows == 4


# Control: drop the snapped-back exit in `_favourites_handle_moved`; the pull
# writes the fitted rows as the preference.
@pytest.mark.parametrize("opaque", [True, False])
@pytest.mark.parametrize("pull", ["one pixel", "one row"])
def test_a_pull_up_that_cannot_reach_the_preference_changes_nothing(
    qapp, column, opaque, pull
):
    """A short column leaves the stack spare pixels for the pane to move
    into, but a pull up must never lower the preference."""
    host, dock = column
    _fewer_columns(qapp, dock)
    area = dock.favourites_scroll
    edge = dock.favourites_strip.swatch_edge()
    dock.favourites_splitter.setOpaqueResize(opaque)
    _column_with_room(qapp, host, dock, area.rows_height(2) + 2 * edge // 3)
    fitted = area.height()
    assert fitted == area.rows_height(2)
    dragged = []
    dock.favourite_rows_dragged.connect(dragged.append)

    _drag_handle(qapp, dock, -1 if pull == "one pixel" else -edge)
    assert dragged == []
    assert area.preferred_rows == 4
    assert area.height() == fitted


# Control: drop the `rows_that_fit` cap in `_favourites_handle_moved`; the
# pane's 3.75 rows round to 4, reported though only 3 show.
def test_a_drag_never_records_more_rows_than_show(qapp, column):
    host, dock = column
    _fewer_columns(qapp, dock, rows=2)
    area = dock.favourites_scroll
    edge = dock.favourites_strip.swatch_edge()
    room = _column_with_room(qapp, host, dock, area.rows_height(3) + 3 * edge // 4)
    assert (area.rows_that_fit(room), area.rows_for_height(room)) == (3, 4)
    dragged = []
    dock.favourite_rows_dragged.connect(dragged.append)

    _drag_handle(qapp, dock, -5 * edge)
    assert dragged == [3]
    assert area.preferred_rows == 3
    assert area.viewport().height() == 3 * edge


def test_a_drag_down_from_a_fitted_pane_lowers_the_rows_to_what_it_shows(qapp, column):
    host, dock = column
    _fewer_columns(qapp, dock)
    area = dock.favourites_scroll
    edge = dock.favourites_strip.swatch_edge()
    _column_with_room(qapp, host, dock, area.rows_height(2) + edge // 3)
    assert area.height() == area.rows_height(2)
    dragged = []
    dock.favourite_rows_dragged.connect(dragged.append)

    _drag_handle(qapp, dock, edge)
    assert dragged == [1]
    assert area.preferred_rows == 1
    assert area.height() == area.rows_height(1)


# Control: as above; the nudge
# snaps back to the fitted 2 rows and writes them as the preference.
@pytest.mark.parametrize("opaque", [True, False])
@pytest.mark.parametrize("dy", [1, 3])
def test_a_nudge_down_on_a_fitted_pane_writes_nothing(qapp, column, opaque, dy):
    """A release a pixel or two below the press snaps back to the rows that
    showed, which on a fitted pane are not the preference."""
    host, dock = column
    _fewer_columns(qapp, dock)
    area = dock.favourites_scroll
    edge = dock.favourites_strip.swatch_edge()
    dock.favourites_splitter.setOpaqueResize(opaque)
    _column_with_room(qapp, host, dock, area.rows_height(2) + edge // 3)
    assert area.height() == area.rows_height(2)
    dragged = []
    dock.favourite_rows_dragged.connect(dragged.append)

    _drag_handle(qapp, dock, dy)
    assert dragged == []
    assert area.preferred_rows == 4
    assert area.height() == area.rows_height(2)
    _resize_column(qapp, host, 800)
    assert area.height() == area.rows_height(4)


def test_the_button_row_is_add_set_remove_and_a_more_menu(dock):
    assert [button.text() for button in dock.favourite_buttons] == [
        "Add",
        "Set",
        "Remove",
        "More...",
    ]
    more = dock.more_favourites_button
    assert more.menu() is dock.favourites_menu
    assert more.popupMode() == QToolButton.InstantPopup
    assert more.isEnabled() is True
    assert "palette files" in more.toolTip() and "clear" in more.toolTip()


def test_the_more_menu_takes_the_actions_it_is_handed_in_its_own_order(dock):
    actions = {
        command_id: QAction(command_id, dock)
        for command_id in reversed(FAVOURITE_MENU_COMMANDS)
    }
    dock.set_favourite_actions(actions)
    shown = [
        "-" if action.isSeparator() else action.text()
        for action in dock.favourites_menu.actions()
    ]
    assert shown == [
        "favourites-load",
        "Load Stock Set",
        "favourites-save",
        "favourites-import",
        "-",
        "favourites-clear",
    ]
    # Handed over a second time, the menu is rebuilt rather than doubled.
    dock.set_favourite_actions(actions)
    assert len(dock.favourites_menu.actions()) == 6
    assert dock.favourites_menu.findChildren(QMenu) == [dock.stock_favourites_menu]
    assert dock.stock_favourites_menu.menuAction() in dock.favourites_menu.actions()


def test_the_stock_submenu_lists_every_set_in_order_and_emits_its_key(dock):
    from daubed.core.stock_favourites import STOCK_SETS

    dock.set_favourite_actions(
        {command_id: QAction(command_id, dock) for command_id in FAVOURITE_MENU_COMMANDS}
    )
    items = dock.stock_favourites_menu.actions()
    # Qt reads a lone & as a mnemonic marker, so a name's literal & is doubled.
    assert [a.text() for a in items] == [s.name.replace("&", "&&") for s in STOCK_SETS]
    assert any("&" in s.name for s in STOCK_SETS)
    assert [a.toolTip() for a in items] == [s.tip for s in STOCK_SETS]
    assert [a.statusTip() for a in items] == [s.tip for s in STOCK_SETS]
    assert all(a.menuRole() == QAction.NoRole for a in items)
    assert dock.stock_favourites_menu.toolTipsVisible()
    assert dock.stock_favourites_menu.menuAction().statusTip() == STOCK_TIP

    emitted = []
    dock.stock_set_requested.connect(emitted.append)
    for item in items:
        item.trigger()
    assert emitted == [s.key for s in STOCK_SETS]


def test_with_nothing_open_add_and_remove_grey_with_reasons_and_the_menu_does_not(dock):
    """Load, Save, Import and Clear stay live with nothing open: favourites
    are app state, and handling them needs no image."""
    actions = {command_id: QAction(command_id, dock) for command_id in FAVOURITE_MENU_COMMANDS}
    dock.set_favourite_actions(actions)
    dock.set_favourites(favourites(RED))
    dock.set_document(None)
    assert dock.add_favourite_button.isEnabled() is False
    assert dock.add_favourite_button.toolTip() == NO_DOCUMENT_REASON
    assert dock.remove_favourite_button.isEnabled() is False
    assert dock.remove_favourite_button.toolTip() == NOTHING_SELECTED_REASON
    assert all(action.isEnabled() for action in actions.values())


def test_an_empty_strip_greys_save_and_clear_with_their_reasons(dock):
    actions = {command_id: QAction(command_id, dock) for command_id in FAVOURITE_MENU_COMMANDS}
    dock.set_favourite_actions(actions)
    dock.set_favourites(favourites())
    states = dock.favourite_menu_availability()
    assert states["favourites-save"] == Availability(False, NOTHING_TO_SAVE_REASON)
    assert states["favourites-clear"] == Availability(False, EMPTY_REASON)
    assert states["favourites-load"].enabled and states["favourites-import"].enabled
    assert actions["favourites-save"].statusTip() == NOTHING_TO_SAVE_REASON
    assert actions["favourites-clear"].toolTip() == EMPTY_REASON
    assert actions["favourites-load"].isEnabled() is True


def test_add_greys_when_the_drawing_colour_is_already_a_favourite(dock):
    dock.set_document(rgba_document())
    dock.colours_panel.set_primary(RED)
    assert dock.add_favourite_button.isEnabled() is True

    dock.set_favourites(favourites(RED))
    assert dock.add_favourite_button.isEnabled() is False
    assert dock.add_favourite_button.toolTip() == PRESENT_REASON

    # A new drawing colour re-enables it without anything touching the strip.
    dock.colours_panel.set_primary(BLUE)
    assert dock.add_favourite_button.isEnabled() is True


def test_a_full_strip_greys_add_and_import_with_the_same_reason(dock):
    actions = {command_id: QAction(command_id, dock) for command_id in FAVOURITE_MENU_COMMANDS}
    dock.set_favourite_actions(actions)
    dock.set_document(rgba_document())
    dock.colours_panel.set_primary(NOT_IN_ANY_FIXTURE)
    dock.set_favourites(full_favourites())
    for control in (dock.add_favourite_button, actions["favourites-import"]):
        assert control.isEnabled() is False
        assert control.toolTip() == FULL_REASON
    assert actions["favourites-clear"].isEnabled() is True
    assert actions["favourites-load"].isEnabled() is True


def test_on_an_indexed_document_add_takes_the_selected_palette_entry(dock):
    """Not the Colours panel's primary, which that document never paints with."""
    dock.set_document(indexed_document())
    dock.colours_panel.set_primary(NOT_IN_ANY_FIXTURE)
    dock.palette_panel.strip.set_selected(1)
    assert dock.drawing_colour() == RED
    dock.set_favourites(favourites(RED))
    assert dock.add_favourite_button.isEnabled() is False

    dock.palette_panel.strip.set_selected(2)
    assert dock.drawing_colour() == (0, 255, 0, 255)
    assert dock.add_favourite_button.isEnabled() is True


def test_remove_follows_the_slot_selection(shown_dock):
    shown_dock.set_favourites(favourites(RED, BLUE))
    assert shown_dock.remove_favourite_button.isEnabled() is False
    click_slot(shown_dock.favourites_strip, 1)
    assert shown_dock.remove_favourite_button.isEnabled() is True
    assert shown_dock.remove_favourite_button.toolTip() != NOTHING_SELECTED_REASON

    shown_dock.set_favourites(favourites())
    assert shown_dock.favourites_strip.selected_slot == -1
    assert shown_dock.remove_favourite_button.isEnabled() is False


def test_a_swatch_describes_its_index_or_why_it_cannot_apply(dock):
    dock.set_document(indexed_document())
    dock.set_favourites(favourites(NOT_IN_ANY_FIXTURE, RED))
    assert dock.favourite_description(0) == f"#0c2238ff: {NOT_IN_PALETTE_REASON}"
    assert dock.favourite_description(1) == "#ff0000ff: index 1"
    assert dock.favourite_description(-1) == ""

    dock.set_document(rgba_document())
    assert dock.favourite_description(0) == "#0c2238ff"


def test_hovering_a_swatch_in_a_shown_dock_sets_its_tooltip(shown_dock, qapp):
    """Through Qt's own pointer delivery, which sends a buttonless move only to
    a widget tracking the mouse. A direct `mouseMoveEvent` call would pass with
    tracking switched off and the tooltip stale in the real program."""
    strip = shown_dock.favourites_strip
    shown_dock.set_document(rgba_document())
    shown_dock.set_favourites(favourites(RED, BLUE))
    qapp.processEvents()
    # Via slot 0 first: Qt drops a move to the position an earlier test's
    # cursor already sits at, so a single move can arrive as nothing.
    QTest.mouseMove(strip, strip.slot_rect(0).center())
    qapp.processEvents()
    QTest.mouseMove(strip, strip.slot_rect(1).center())
    qapp.processEvents()
    assert strip.toolTip() == f"#0000ffff\n{FAVOURITE_GESTURES_TIP}"


def test_the_favourites_strip_names_its_gestures_before_any_hover(dock):
    assert dock.favourites_strip.toolTip() == FAVOURITE_GESTURES_TIP


def test_a_palette_edit_refreshes_favourite_availability(
    window, indexed_png, monkeypatch
):
    """Recolouring an entry to match a greyed favourite exactly must make it
    available, and repaint it, without reopening the file.

    The strip holds the `Document`, whose palette the edit replaces, so the
    availability answer follows on its own. The repaint does not: the window's
    re-feed through `set_document` is the strip's only `update()` after an
    edit, and a render taken with `grab()` would hide its absence by painting
    afresh, so the repaint request itself is what is counted.
    """
    window.load_path(indexed_png)
    strip = window.colour_dock.favourites_strip
    window.colour_dock.set_favourites(favourites(NOT_IN_ANY_FIXTURE))
    assert strip.availability(0).reason == NOT_IN_PALETTE_REASON

    window.palette_panel.strip.set_selected(2)
    monkeypatch.setattr(
        window, "_ask_for_colour", lambda current, title: NOT_IN_ANY_FIXTURE
    )
    repaints = []
    real_update = strip.update
    monkeypatch.setattr(
        strip, "update", lambda *args: (repaints.append(args), real_update(*args))
    )
    window.recolour_palette_entry()

    assert strip.availability(0).enabled is True
    assert strip.palette_index(0) == 2
    assert repaints, "the strip was never asked to repaint after the edit"
