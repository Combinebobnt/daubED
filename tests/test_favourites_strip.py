"""The favourites strip widget, alone: no dock, no window.

The wrapping test runs the strip inside its real scroll area rather than as a
bare widget. A bare widget answers `heightForWidth` correctly while the scroll
area it lives in ignores it, because what the area consults is the size
*policy*'s height-for-width flag, so a bare-widget test passes over a strip
that shows one clipped row.
"""

import numpy as np
import pytest
from PyQt5.QtCore import QCoreApplication, QEvent, QPoint, Qt
from PyQt5.QtGui import QColor, QFont, QImage, QMouseEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from daubed.core.document import Document
from daubed.core.favourites import CAPACITY, FavouriteColours
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.ui.favourites_strip import (
    NO_DOCUMENT_REASON,
    NOT_IN_PALETTE_REASON,
    FavouritesScrollArea,
    FavouritesStrip,
)
from daubed.ui.palette_panel import MIN_SWATCH, SELECTION_OUTER
from daubed.ui.settings import DEFAULT_FAVOURITE_COLUMNS, MAX_FAVOURITE_ROWS
from daubed.ui.theme import apply_theme

RED = (255, 0, 0, 255)
NEAR_RED = (255, 0, 1, 255)
GREEN = (0, 255, 0, 255)
SHADOW = (10, 20, 30, 255)
SHADOW_HOLE = (10, 20, 30, 0)


def favourites(*colours) -> FavouriteColours:
    return FavouriteColours(tuple(colours))


def full_favourites() -> FavouriteColours:
    return FavouriteColours(tuple((i, 40, 80, 255) for i in range(CAPACITY)))


def palette_of(assignments: dict, size=16) -> Palette:
    """Opaque grey ramp, with `assignments` (index -> RGBA) written over it."""
    entries = np.zeros((size, 4), dtype=np.uint8)
    entries[:, :3] = (np.arange(size) * 7 + 100)[:, None].astype(np.uint8)
    entries[:, 3] = 255
    for index, rgba in assignments.items():
        entries[index] = rgba
    return Palette(entries=entries, trns_length=size)


def indexed_document(palette: Palette) -> Document:
    return Document(
        size=Size(4, 3),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((3, 4), dtype=np.uint8))],
        palette=palette,
    )


def rgba_document() -> Document:
    return Document(
        size=Size(4, 3),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((3, 4, 4), dtype=np.uint8))],
    )


@pytest.fixture
def strip(qapp):
    apply_theme(qapp)
    widget = FavouritesStrip()
    yield widget
    # Flushed so no deleteLater'd widget is left for a later `apply_theme` to
    # restyle: that segfaults `QApplication.setStyle`.
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def click(widget, slot, button=Qt.LeftButton):
    centre = widget.slot_rect(slot).center()
    QTest.mouseClick(widget, button, Qt.NoModifier, centre)


def rendered(widget) -> QImage:
    image = QImage(widget.size(), QImage.Format_ARGB32)
    image.fill(0)
    widget.render(image)
    return image


def recorder(signal):
    seen = []
    signal.connect(seen.append)
    return seen


# Geometry


def test_wrapping_tracks_width_inside_the_real_scroll_area(qapp):
    """Narrower means more rows, measured on the laid-out strip.

    The area is kept shorter than either answer, so the strip's height is
    what `heightForWidth` asked for rather than the viewport stretching it.
    """
    apply_theme(qapp)
    strip = FavouritesStrip()
    strip.set_favourites(full_favourites())
    area = FavouritesScrollArea(strip)
    edge = strip.swatch_edge()
    area.show()

    area.resize(16 * edge + 40, edge + 2 * area.frameWidth())
    qapp.processEvents()
    wide = strip.height()
    assert wide == strip.heightForWidth(strip.width())

    area.resize(4 * edge + 40, edge + 2 * area.frameWidth())
    qapp.processEvents()
    narrow = strip.height()
    assert narrow == strip.heightForWidth(strip.width())

    assert narrow > wide, f"rows did not follow width: {wide} -> {narrow}"
    # Taller than the viewport, so the rows past the first are scrolled to.
    assert area.verticalScrollBar().isVisible()
    area.close()
    area.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def test_the_scroll_area_needs_no_scrollbar_once_every_row_fits(qapp):
    """Eight rows of eight: the scrollbar comes with a ninth row's worth and
    goes again when it is removed."""
    apply_theme(qapp)
    strip = FavouritesStrip()
    strip.set_favourites(favourites(*[(i, 1, 2, 255) for i in range(64)]))
    area = FavouritesScrollArea(strip, rows=8)
    edge = strip.swatch_edge()
    area.show()
    area.resize(8 * edge + 40, 10 * edge)
    qapp.processEvents()
    assert not area.verticalScrollBar().isVisible()

    strip.set_favourites(full_favourites())
    qapp.processEvents()
    assert area.verticalScrollBar().isVisible()

    strip.set_favourites(favourites(RED))
    qapp.processEvents()
    assert not area.verticalScrollBar().isVisible()
    area.close()
    area.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _column(area, filler_minimum: int):
    """`area` below a stretching filler, the shape of the Colour dock: the
    page stack takes the spare height and the strip takes none of it."""
    from PyQt5.QtWidgets import QVBoxLayout, QWidget

    host = QWidget()
    layout = QVBoxLayout(host)
    layout.setContentsMargins(0, 0, 0, 0)
    filler = QWidget()
    filler.setMinimumHeight(filler_minimum)
    layout.addWidget(filler, 1)
    layout.addWidget(area)
    return host


def _dispose(widget):
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


@pytest.mark.parametrize("rows", [1, 2, 8])
@pytest.mark.parametrize("count", [0, 3, CAPACITY])
def test_the_preferred_rows_set_the_hint_and_ceiling_never_the_floor(qapp, rows, count):
    """Independent of how many colours there are, so the dock does not jump
    as colours are added, and of the area's own size, so it cannot ratchet."""
    apply_theme(qapp)
    strip = FavouritesStrip()
    strip.set_favourites(favourites(*[(i % 256, i // 256, 9, 255) for i in range(count)]))
    area = FavouritesScrollArea(strip, rows=rows)
    edge = strip.swatch_edge()
    frame = 2 * area.frameWidth()
    hints = set()
    for width, height in ((400, 300), (60, 20), (400, 300)):
        area.resize(width, height)
        hints.add((area.sizeHint().height(), area.minimumSizeHint().height()))
    assert hints == {(rows * edge + frame, edge + frame)}
    assert area.maximumHeight() == rows * edge + frame
    assert area.minimumHeight() == edge + frame
    _dispose(area)


@pytest.mark.parametrize("rows", [1, 2, 8])
@pytest.mark.parametrize("width_in_edges", [4, 16])
def test_with_room_to_spare_the_area_shows_exactly_the_preferred_rows(
    qapp, rows, width_in_edges
):
    apply_theme(qapp)
    strip = FavouritesStrip()
    strip.set_favourites(favourites(RED, GREEN))
    area = FavouritesScrollArea(strip, rows=rows)
    edge = strip.swatch_edge()
    host = _column(area, 50)
    host.resize(width_in_edges * edge + 40, 50 + 12 * edge)
    host.show()
    qapp.processEvents()
    assert area.height() == rows * edge + 2 * area.frameWidth()
    assert area.viewport().height() == rows * edge
    _dispose(host)


# Control: reverted by making `_apply_heights` set the preferred rows as the
# minimum height too; the squeezed area stays eight rows tall and this goes red.
def test_a_squeezed_column_shrinks_the_area_to_one_row_and_scrolls_to_the_rest(qapp):
    apply_theme(qapp)
    strip = FavouritesStrip()
    strip.set_favourites(full_favourites())
    area = FavouritesScrollArea(strip, rows=8)
    edge = strip.swatch_edge()
    frame = 2 * area.frameWidth()
    host = _column(area, 400)
    host.resize(8 * edge + 40, 400 + edge + frame)
    host.show()
    qapp.processEvents()

    assert area.height() == edge + frame
    bar = area.verticalScrollBar()
    assert bar.isVisible()
    bar.setValue(bar.maximum())
    qapp.processEvents()
    last = strip.slot_rect(CAPACITY - 1)
    top = -strip.y()
    assert top <= last.top() and last.bottom() < top + area.viewport().height()

    # Room again, and the preference comes back rather than ratcheting.
    host.resize(8 * edge + 40, 400 + 12 * edge)
    qapp.processEvents()
    assert area.height() == 8 * edge + frame
    _dispose(host)


def test_a_row_or_font_change_recomputes_both_heights_on_a_live_area(qapp):
    apply_theme(qapp)
    strip = FavouritesStrip()
    area = FavouritesScrollArea(strip, rows=2)
    before = area.maximumHeight()
    area.set_preferred_rows(5)
    edge = strip.swatch_edge()
    assert area.preferred_rows == 5
    assert area.maximumHeight() == 5 * edge + 2 * area.frameWidth()
    assert area.maximumHeight() > before

    # On the strip alone: whichever order a theme switch reaches the two in,
    # the strip's own font change has to be enough.
    font = QFont(strip.font())
    font.setPointSizeF(font.pointSizeF() * 3)
    strip.setFont(font)
    bigger = strip.swatch_edge()
    assert bigger > edge
    assert area.maximumHeight() == 5 * bigger + 2 * area.frameWidth()
    assert area.minimumHeight() == bigger + 2 * area.frameWidth()
    area.set_preferred_rows(0)
    assert area.preferred_rows == 1
    _dispose(area)


def test_the_scroll_area_is_one_row_tall_at_least_and_takes_no_focus(qapp):
    """A `QAbstractScrollArea` defaults to `StrongFocus`, a Tab stop leading
    nowhere, since the strip takes no keys."""
    apply_theme(qapp)
    strip = FavouritesStrip()
    area = FavouritesScrollArea(strip)
    assert area.minimumHeight() >= strip.swatch_edge()
    assert area.focusPolicy() == Qt.NoFocus
    assert area.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
    assert area.widgetResizable()
    area.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


# Control (16 columns): make `sizeHint` answer `edge_for(self.width())`; the
# hint follows the width and this goes red.
@pytest.mark.parametrize("columns", [0, 16])
def test_the_size_hint_does_not_ratchet_with_the_widgets_own_width(strip, columns):
    """A hint that reads `self.width()` feeds each layout pass into the next,
    and the widget grows every time anything re-lays it out. Fixed columns
    are the mode where the edge itself follows the width, so the one where
    such a hint would most easily creep in."""
    strip.set_columns(columns)
    strip.set_favourites(full_favourites())
    hints = []
    for width in (400, 220, 128, 60, 400):
        strip.resize(width, 300)
        hints.append((strip.sizeHint().width(), strip.sizeHint().height()))
        hints.append(
            (strip.minimumSizeHint().width(), strip.minimumSizeHint().height())
        )
    assert len(set(hints)) == 1, f"size hint moved with width: {hints}"


def test_an_empty_strip_still_has_one_row(strip):
    edge = strip.swatch_edge()
    assert strip.heightForWidth(200) == edge
    assert strip.sizeHint().height() == edge


def test_the_swatch_edge_follows_a_font_change_on_a_live_widget(strip):
    """Read at geometry time, not cached, because a theme switch changes the
    font of a widget that already exists."""
    before = strip.swatch_edge()
    font = QFont(strip.font())
    font.setPointSizeF(font.pointSizeF() * 3)
    strip.setFont(font)
    assert strip.swatch_edge() > before


def test_hit_testing_follows_the_wrapped_layout(strip):
    strip.set_favourites(favourites(RED, GREEN, SHADOW))
    edge = strip.swatch_edge()
    strip.resize(2 * edge, 2 * edge)
    assert strip.slot_at(edge + 1, 1) == 1
    assert strip.slot_at(1, edge + 1) == 2
    # Past the last colour, and past the last column, are both nothing.
    assert strip.slot_at(edge + 1, edge + 1) == -1
    assert strip.slot_at(2 * edge + 1, 1) == -1
    assert strip.slot_at(-1, 1) == -1


def _shown_area(qapp, count: int, *, columns: int, rows: int = 2):
    apply_theme(qapp)
    strip = FavouritesStrip()
    strip.set_columns(columns)
    strip.set_favourites(favourites(*[(i, 40, 80, 255) for i in range(count)]))
    area = FavouritesScrollArea(strip, rows=rows)
    area.show()
    return strip, area


def _place(qapp, area, width: int, height: int) -> None:
    """Twice: a new width moves a fixed-columns area's maximum height, and a
    bare top-level area's first resize was clamped by the old one."""
    for _ in range(2):
        area.resize(width, height)
        for _ in range(3):
            qapp.processEvents()


def _cell(strip, slot: int) -> tuple[int, int]:
    rect = strip.slot_rect(slot)
    return rect.top() // rect.height(), rect.left() // rect.width()


def test_fixed_columns_keep_each_slot_in_place_as_the_width_changes(qapp):
    """The edge follows the width, so a slot's row and column do not."""
    strip, area = _shown_area(qapp, 40, columns=16)
    cells, edges = [], []
    for width in (300, 520):
        _place(qapp, area, width, 400)
        cells.append(_cell(strip, 17))
        edges.append(strip.swatch_edge())
    assert cells == [(1, 1), (1, 1)]
    assert edges[0] < edges[1]
    _dispose(area)


def test_auto_columns_keep_the_edge_and_reflow_as_the_width_changes(qapp):
    strip, area = _shown_area(qapp, 40, columns=0)
    cells, edges = [], []
    for width in (300, 520):
        _place(qapp, area, width, 400)
        cells.append(_cell(strip, 17))
        edges.append(strip.swatch_edge())
    assert edges[0] == edges[1]
    assert cells[0] != cells[1]
    _dispose(area)


def test_too_narrow_for_the_columns_falls_back_to_as_many_as_fit(qapp):
    from daubed.ui.palette_panel import MIN_SWATCH

    strip, area = _shown_area(qapp, 40, columns=16, rows=8)
    _place(qapp, area, 100, 400)
    assert strip.swatch_edge() == MIN_SWATCH
    width = area.viewport().width()
    columns = strip.columns_for(area.drawing_width())
    assert columns < 16
    assert all(strip.slot_rect(slot).right() < width for slot in range(40))
    _dispose(area)


# Control: compute the edge from the strip's live width (`_laid_out_width`
# returning `self.width()`, `heightForWidth` using its argument); a bar then
# shows over a grid that fits once the bar has narrowed it.
@pytest.mark.parametrize("squeezed", [False, True])
@pytest.mark.parametrize("extra", [-1, 0, 1])
def test_the_scrollbar_shows_exactly_when_the_rows_overflow(qapp, squeezed, extra):
    """At the boundary count a scrollbar appearing narrows the viewport, and
    an edge that followed that width would change the very height the bar
    was decided on. Swept across widths, at full height and in a pane
    squeezed between one row and two."""
    strip, area = _shown_area(qapp, 2 * 16 + extra, columns=16)
    bar = area.verticalScrollBar()
    for width in range(150, 460, 11):
        _place(qapp, area, width, 600)
        if squeezed:
            _place(qapp, area, width, area.rows_height(1) + strip.swatch_edge() // 2)
            overflows = True
        else:
            # Full height is the two preferred rows, whatever the edge.
            assert area.viewport().height() == 2 * strip.swatch_edge(), width
            overflows = extra > 0
        assert (
            strip.slot_rect(len(strip.favourites) - 1).bottom()
            >= area.viewport().height()
        ) is overflows, width
        assert bar.isVisible() is overflows, width
        assert (bar.maximum() > 0) is overflows, width
        before = (area.size(), strip.geometry(), strip.swatch_edge(), bar.isVisible())
        qapp.processEvents()
        qapp.processEvents()
        after = (area.size(), strip.geometry(), strip.swatch_edge(), bar.isVisible())
        assert before == after, width
    _dispose(area)


def _sweep_whole_rows(qapp, area, edge: int, top_rows: int) -> list[str]:
    misses = []
    width = area.width()
    for height in range(area.rows_height(1), area.rows_height(top_rows) + 1):
        _place(qapp, area, width, height)
        inner = area.height() - 2 * area.frameWidth()
        expected = max(1, inner // edge) * edge
        geometry = (area.size(), area.viewport().geometry())
        qapp.processEvents()
        if area.viewport().height() != expected:
            misses.append(f"{height}: viewport {area.viewport().height()} != {expected}")
        if (area.size(), area.viewport().geometry()) != geometry:
            misses.append(f"{height}: moved on a second pass")
    return misses


# Control: drop the `setViewportMargins` call in `_fit_viewport_to_rows`; every
# height between two rows shows a part-row.
def test_a_squeezed_area_shows_only_whole_rows(qapp):
    from daubed.ui.colour_dialog import PickerSwatchGrid

    strip, area = _shown_area(qapp, 40, columns=16, rows=3)
    _place(qapp, area, 300, area.rows_height(3))
    assert _sweep_whole_rows(qapp, area, strip.swatch_edge(), 3) == []
    _dispose(area)

    # The picker's own area, which keeps the default ceiling.
    grid = PickerSwatchGrid([(i, 40, 80, 255) for i in range(40)], "Favourites", "tip")
    picker = FavouritesScrollArea(grid, rows=2)
    picker.show()
    _place(qapp, picker, 300, picker.rows_height(2))
    assert _sweep_whole_rows(qapp, picker, grid.swatch_edge(), 2) == []
    _dispose(picker)


def _wheel_at(area, dy: int, inverted: bool = False) -> bool:
    from PyQt5.QtCore import QPointF
    from PyQt5.QtGui import QWheelEvent

    viewport = area.viewport()
    pos = QPointF(viewport.rect().center())
    event = QWheelEvent(
        pos, QPointF(viewport.mapToGlobal(pos.toPoint())), QPoint(0, 0),
        QPoint(0, dy), Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, inverted,
    )
    QApplication.sendEvent(viewport, event)
    return event.isAccepted()


def _full_area(qapp, rows: int = 2):
    strip, area = _shown_area(qapp, CAPACITY, columns=16, rows=rows)
    # Twice: the first width settles the edge the row height is read from.
    for _ in range(2):
        _place(qapp, area, 300, area.rows_height(rows))
    return strip, area, strip.swatch_edge(), area.verticalScrollBar()


def _on_grid(bar, edge: int, value: int) -> None:
    # Below the maximum first, so a clamp onto the grid cannot pass it.
    assert value < bar.maximum(), (value, bar.maximum())
    assert value % edge == 0, (value, edge)


def _wheel_at_bar(bar, dy: int) -> None:
    from PyQt5.QtCore import QPointF
    from PyQt5.QtGui import QWheelEvent

    pos = QPointF(bar.rect().center())
    QApplication.sendEvent(
        bar,
        QWheelEvent(
            pos, QPointF(bar.mapToGlobal(pos.toPoint())), QPoint(0, 0),
            QPoint(0, dy), Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False,
        ),
    )


# Controls: disconnect `actionTriggered` (a wheel over the bar lands off the
# grid); drop the `wheelEvent` override, whose angle remainder is what lets
# eight small deltas travel as far as one notch.
def test_scrolling_moves_in_whole_rows(qapp):
    strip, area, edge, bar = _full_area(qapp, rows=3)
    assert bar.maximum() > 8 * edge
    assert area.viewport().height() == 3 * edge
    notch_rows = min(QApplication.wheelScrollLines(), 3)

    _wheel_at(area, -120)
    qapp.processEvents()
    _on_grid(bar, edge, bar.value())
    assert bar.value() == notch_rows * edge
    one_notch = bar.value()

    bar.setValue(0)
    for _ in range(8):
        _wheel_at(area, -15)
        qapp.processEvents()
        assert bar.value() % edge == 0
    assert bar.value() == one_notch

    # Natural scrolling moves the same way, as in Qt's own scroll areas.
    bar.setValue(0)
    _wheel_at(area, -120, inverted=True)
    assert bar.value() == one_notch

    # A sub-row delta with nowhere to go passes on to the parent.
    bar.setValue(0)
    assert _wheel_at(area, 15) is False
    assert bar.value() == 0

    # Over the bar itself the wheel takes Qt's own route, `SliderMove`.
    bar.setValue(0)
    for _ in range(8):
        _wheel_at_bar(bar, -15)
        qapp.processEvents()
        assert bar.value() % edge == 0, bar.value()
    assert bar.value() > 0

    bar.setValue(0)
    bar.triggerAction(bar.SliderSingleStepAdd)
    assert bar.value() == edge
    bar.triggerAction(bar.SliderPageStepAdd)
    assert bar.value() == 4 * edge

    bar.setSliderDown(True)
    bar.setSliderPosition(5 * edge + edge // 2 + 1)
    assert bar.value() == 5 * edge + edge // 2 + 1
    bar.setSliderDown(False)  # emits sliderReleased
    _on_grid(bar, edge, bar.value())
    assert bar.value() == 6 * edge

    _place(qapp, area, 320, area.rows_height(3))
    assert bar.singleStep() == strip.swatch_edge()
    _dispose(area)


# Controls: drop the `_align_to_rows` call in `_fit_viewport_to_rows` and the
# `rangeChanged` connection (the value keeps the old edge's multiple); drop
# the `_top_before` restore (a strip at its end slips back a row when the
# area grows by most of a row).
def test_the_scroll_position_is_realigned_after_a_layout_change(qapp):
    strip, area, edge, bar = _full_area(qapp)
    bar.setValue(2 * edge)
    _place(qapp, area, 460, area.rows_height(2))
    new_edge = strip.swatch_edge()
    assert new_edge != edge
    _place(qapp, area, 460, area.rows_height(2))
    _on_grid(bar, new_edge, bar.value())

    bar.setValue(bar.maximum())
    _place(qapp, area, 460, area.rows_height(2) - new_edge // 2)
    assert bar.value() % new_edge == 0
    _place(qapp, area, 460, area.rows_height(2))
    assert bar.value() % new_edge == 0
    _dispose(area)

    # At the end, growing by part of a row keeps the last row in view.
    strip, area, edge, bar = _full_area(qapp, rows=3)
    _place(qapp, area, 300, area.rows_height(2))
    bar.setValue(bar.maximum())
    for grow in (1, 2, edge - 1):
        _place(qapp, area, 300, area.rows_height(2))
        assert bar.value() == bar.maximum(), grow
        _place(qapp, area, 300, area.rows_height(2) + grow)
        assert bar.maximum() % edge == 0, grow
        assert bar.value() == bar.maximum(), grow
    _dispose(area)


# Availability


def test_with_no_document_every_swatch_is_greyed_and_says_why(strip):
    strip.set_favourites(favourites(RED, GREEN))
    for slot in (0, 1):
        availability = strip.availability(slot)
        assert not availability.enabled
        assert availability.reason == NO_DOCUMENT_REASON


def test_on_a_truecolour_document_every_swatch_is_available(strip):
    strip.set_favourites(favourites(RED, NEAR_RED, SHADOW_HOLE))
    strip.set_document(rgba_document())
    assert all(strip.availability(slot).enabled for slot in range(3))
    assert strip.palette_index(0) is None


def test_exact_match_only_on_an_indexed_document(strip):
    """A near miss is unavailable, not rounded to its neighbour."""
    strip.set_favourites(favourites(NEAR_RED, RED))
    strip.set_document(indexed_document(palette_of({6: RED})))
    strip.resize(4 * strip.swatch_edge(), strip.swatch_edge())

    near = strip.availability(0)
    assert not near.enabled
    assert near.reason == NOT_IN_PALETTE_REASON
    assert strip.palette_index(0) is None
    assert strip.availability(1).enabled
    assert strip.palette_index(1) == 6

    chosen = recorder(strip.chosen)
    click(strip, 0)
    assert chosen == []
    click(strip, 1)
    assert chosen == [RED]


def test_alpha_participates_in_the_match(strip):
    """The transparent entry duplicates the opaque one's RGB and sits *lower*,
    and off index 0, so an RGB-only lowest-index match would find it first."""
    strip.set_favourites(favourites(SHADOW, SHADOW_HOLE))
    strip.set_document(indexed_document(palette_of({5: SHADOW_HOLE, 9: SHADOW})))
    assert strip.palette_index(0) == 9
    assert strip.palette_index(1) == 5


def test_a_new_palette_handed_over_again_refreshes_availability(strip):
    """`Palette` is frozen and replaced, so the strip only learns of an edit
    by being handed the document again."""
    strip.set_favourites(favourites(GREEN))
    strip.set_document(indexed_document(palette_of({})))
    assert not strip.availability(0).enabled
    strip.set_document(indexed_document(palette_of({3: GREEN})))
    assert strip.availability(0).enabled


# Clicks and signals


def test_a_greyed_swatch_still_selects_but_applies_nothing(strip):
    strip.set_favourites(favourites(RED, NEAR_RED))
    strip.set_document(indexed_document(palette_of({6: RED})))
    strip.resize(4 * strip.swatch_edge(), strip.swatch_edge())
    selected = recorder(strip.slot_selected)
    chosen = recorder(strip.chosen)
    secondary = recorder(strip.chosen_secondary)

    click(strip, 1)
    click(strip, 1, Qt.RightButton)
    assert strip.selected_slot == 1
    assert selected == [1, 1], "a repeat click must report again"
    assert chosen == [] and secondary == []
    assert strip.availability(strip.selected_slot).reason == NOT_IN_PALETTE_REASON


def test_left_sets_primary_and_right_sets_secondary(strip):
    strip.set_favourites(favourites(RED, GREEN))
    strip.set_document(rgba_document())
    strip.resize(4 * strip.swatch_edge(), strip.swatch_edge())
    chosen = recorder(strip.chosen)
    secondary = recorder(strip.chosen_secondary)
    click(strip, 0)
    click(strip, 1, Qt.RightButton)
    assert chosen == [RED]
    assert secondary == [GREEN]
    assert strip.selected_slot == 1


def test_a_click_on_empty_space_selects_nothing(strip):
    strip.set_favourites(favourites(RED))
    strip.set_document(rgba_document())
    edge = strip.swatch_edge()
    strip.resize(4 * edge, edge)
    selected = recorder(strip.slot_selected)
    QTest.mouseClick(strip, Qt.LeftButton, Qt.NoModifier, QPoint(3 * edge, 1))
    assert selected == []
    assert strip.selected_slot == -1


def test_removing_the_selected_last_colour_clamps_the_selection(strip):
    strip.set_favourites(favourites(RED, GREEN, SHADOW))
    strip.set_selected_slot(2)
    strip.set_favourites(strip.favourites.remove(2))
    assert strip.selected_slot == 1
    strip.set_favourites(strip.favourites.clear())
    assert strip.selected_slot == -1


def test_a_programmatic_selection_emits_nothing_and_ignores_out_of_range(strip):
    strip.set_favourites(favourites(RED, GREEN))
    selected = recorder(strip.slot_selected)
    strip.set_selected_slot(1)
    strip.set_selected_slot(5)
    assert strip.selected_slot == 1
    assert selected == []


def test_hover_reports_slots_and_clears_off_the_grid(strip):
    strip.set_favourites(favourites(RED, GREEN))
    edge = strip.swatch_edge()
    strip.resize(4 * edge, edge)
    hovered = recorder(strip.hovered)
    for point in (strip.slot_rect(1).center(), QPoint(3 * edge + 1, 1)):
        strip.mouseMoveEvent(
            QMouseEvent(QEvent.MouseMove, point, Qt.NoButton, Qt.NoButton, Qt.NoModifier)
        )
    assert hovered == [1, -1]


# Dragging and double-clicking


def _held_move(widget, point) -> None:
    """A move with the left button held, straight to the widget: offscreen
    `QTest.mouseMove` routes by the cursor rather than to the pressed widget."""
    QApplication.sendEvent(
        widget,
        QMouseEvent(
            QEvent.MouseMove, point, widget.mapToGlobal(point),
            Qt.LeftButton, Qt.LeftButton, Qt.NoModifier,
        ),
    )


def drag(widget, start, end, *, release_at=None) -> bool:
    """Press at `start`, move to `end` and release (at `release_at` if
    given). Returns whether the strip was dragging before the release."""
    QTest.mousePress(widget, Qt.LeftButton, Qt.NoModifier, start)
    _held_move(widget, end)
    dragging = widget.is_dragging
    QTest.mouseRelease(widget, Qt.LeftButton, Qt.NoModifier, release_at or end)
    return dragging


def move_recorder(strip):
    seen = []
    strip.move_requested.connect(lambda source, target: seen.append((source, target)))
    return seen


def five_in_rows_of_four(strip):
    strip.set_favourites(favourites(RED, GREEN, SHADOW, NEAR_RED, SHADOW_HOLE))
    edge = strip.swatch_edge()
    strip.resize(4 * edge, 3 * edge)
    return edge


def test_the_drop_gap_is_the_nearest_gap_and_the_end_of_the_list_is_one(strip):
    edge = five_in_rows_of_four(strip)
    mid = edge // 2
    for (x, y), gap in (
        ((1, mid), 0),
        ((edge + 1, mid), 1),
        ((edge + edge // 2 + 1, mid), 2),
        ((4 * edge - 1, mid), 4),
        ((1, edge + mid), 4),
        ((edge + 1, edge + mid), 5),
        ((4 * edge - 1, edge + mid), 5),
        ((4 * edge - 1, 3 * edge - 1), 5),
        ((-20, -20), 0),
    ):
        assert strip.gap_at(x, y)[0] == gap, (x, y)


def test_a_drag_asks_to_move_the_colour_to_the_gap_it_is_dropped_in(strip):
    edge = five_in_rows_of_four(strip)
    mid = edge // 2
    moves = move_recorder(strip)
    # Slot 0 to the gap before slot 3: counted after removal, that is 2.
    assert drag(strip, strip.slot_rect(0).center(), QPoint(3 * edge + 1, mid))
    # The last colour to the front, and slot 1 past the end of the list.
    drag(strip, strip.slot_rect(4).center(), QPoint(1, mid))
    drag(strip, strip.slot_rect(1).center(), QPoint(edge + 1, edge + mid))
    assert moves == [(0, 2), (4, 0), (1, 4)]
    assert not strip.is_dragging


def test_a_drag_dropped_beside_its_own_slot_asks_for_nothing(strip):
    edge = five_in_rows_of_four(strip)
    moves = move_recorder(strip)
    for x in (edge + 1, 2 * edge - 1):
        drag(strip, strip.slot_rect(1).center(), QPoint(x, edge // 2 + 3))
    assert moves == []


def test_a_drag_released_off_the_strip_is_cancelled(strip):
    edge = five_in_rows_of_four(strip)
    moves = move_recorder(strip)
    outside = QPoint(-30, edge // 2)
    assert drag(strip, strip.slot_rect(0).center(), QPoint(3 * edge, 2), release_at=outside)
    assert moves == []
    assert not strip.is_dragging


def test_a_drag_over_a_row_scrolled_out_of_sight_shows_no_gap_and_cancels(qapp):
    """Three rows in a two-row area: below the viewport is still inside the
    strip, over a row the user cannot see, where the dock's buttons sit."""
    strip, area = _shown_area(qapp, 40, columns=16)
    _place(qapp, area, 300, 600)
    edge = strip.swatch_edge()
    viewport = area.viewport().height()
    assert strip.height() > viewport + edge // 2
    moves = move_recorder(strip)
    hidden = QPoint(3 * edge + 1, viewport + edge // 2)
    start = strip.slot_rect(0).center()
    QTest.mousePress(strip, Qt.LeftButton, Qt.NoModifier, start)
    _held_move(strip, hidden)
    assert strip.is_dragging
    assert strip.drop_gap == -1
    QTest.mouseRelease(strip, Qt.LeftButton, Qt.NoModifier, hidden)
    assert moves == []
    # Back over the visible rows, the same drag drops as usual.
    assert drag(strip, start, QPoint(3 * edge + 1, edge // 2))
    assert moves == [(0, 2)]
    _dispose(area)


def test_a_short_wobble_is_a_click_not_a_drag(strip):
    edge = five_in_rows_of_four(strip)
    moves = move_recorder(strip)
    start = strip.slot_rect(0).center()
    nudge = QPoint(min(QApplication.startDragDistance() - 1, edge // 2), 0)
    assert drag(strip, start, start + nudge) is False
    assert moves == []


def test_the_right_button_never_drags(strip):
    edge = five_in_rows_of_four(strip)
    moves = move_recorder(strip)
    start, end = strip.slot_rect(0).center(), QPoint(3 * edge + 1, 2)
    QTest.mousePress(strip, Qt.RightButton, Qt.NoModifier, start)
    QApplication.sendEvent(
        strip,
        QMouseEvent(
            QEvent.MouseMove, end, strip.mapToGlobal(end),
            Qt.RightButton, Qt.RightButton, Qt.NoModifier,
        ),
    )
    assert not strip.is_dragging
    QTest.mouseRelease(strip, Qt.RightButton, Qt.NoModifier, end)
    assert moves == []


def test_the_insertion_bar_paints_in_the_selection_colour_mid_drag(strip):
    edge = five_in_rows_of_four(strip)
    strip.set_document(rgba_document())
    start = strip.slot_rect(0).center()
    QTest.mousePress(strip, Qt.LeftButton, Qt.NoModifier, start)
    _held_move(strip, QPoint(2 * edge + 1, edge // 2))
    bar = strip.gap_at(2 * edge + 1, edge // 2)[1]
    image = rendered(strip)
    QTest.mouseRelease(strip, Qt.LeftButton, Qt.NoModifier, start)
    assert image.pixel(bar.center()) == SELECTION_OUTER.rgb()
    assert rendered(strip).pixel(bar.center()) != SELECTION_OUTER.rgb()


def test_a_double_click_asks_to_edit_and_leaves_no_drag_behind(strip):
    """Qt delivers press, release, double-click, release; the double-click
    must not arm a drag a later held move could act on."""
    edge = five_in_rows_of_four(strip)
    edits = recorder(strip.edit_requested)
    moves = move_recorder(strip)
    selected = recorder(strip.slot_selected)
    centre = strip.slot_rect(2).center()
    QTest.mouseClick(strip, Qt.LeftButton, Qt.NoModifier, centre)
    QTest.mouseDClick(strip, Qt.LeftButton, Qt.NoModifier, centre)
    assert edits == [2]
    assert strip.selected_slot == 2 and selected[0] == 2
    _held_move(strip, QPoint(1, edge // 2))
    assert not strip.is_dragging
    QTest.mouseRelease(strip, Qt.LeftButton, Qt.NoModifier, QPoint(1, edge // 2))
    assert moves == []


def test_a_double_click_on_empty_space_or_with_the_right_button_edits_nothing(strip):
    edge = five_in_rows_of_four(strip)
    edits = recorder(strip.edit_requested)
    empty = QPoint(3 * edge, edge + 2)
    QTest.mouseDClick(strip, Qt.LeftButton, Qt.NoModifier, empty)
    QTest.mouseRelease(strip, Qt.LeftButton, Qt.NoModifier, empty)
    centre = strip.slot_rect(0).center()
    QTest.mouseDClick(strip, Qt.RightButton, Qt.NoModifier, centre)
    QTest.mouseRelease(strip, Qt.RightButton, Qt.NoModifier, centre)
    assert edits == []


# Painting


def test_an_available_swatch_paints_its_colour_and_a_greyed_one_does_not(strip):
    strip.set_favourites(favourites(RED, NEAR_RED))
    strip.set_document(indexed_document(palette_of({6: RED})))
    strip.resize(4 * strip.swatch_edge(), strip.swatch_edge())
    image = rendered(strip)
    available = strip.slot_rect(0).center()
    greyed = strip.slot_rect(1).center()
    assert image.pixel(available) == QColor(*RED).rgb()
    assert image.pixel(greyed) != QColor(*NEAR_RED).rgb()


def test_a_transparent_favourite_does_not_look_opaque(strip):
    strip.set_document(rgba_document())
    strip.resize(4 * strip.swatch_edge(), strip.swatch_edge())
    strip.set_favourites(favourites(SHADOW))
    opaque = rendered(strip)
    strip.set_favourites(favourites(SHADOW_HOLE))
    transparent = rendered(strip)
    assert opaque != transparent


def test_the_selected_slot_carries_the_selection_ring(strip):
    strip.set_favourites(favourites(GREEN, GREEN[:3] + (254,)))
    strip.set_document(rgba_document())
    strip.resize(4 * strip.swatch_edge(), strip.swatch_edge())
    corner = strip.slot_rect(0).topLeft()
    assert rendered(strip).pixel(corner) != SELECTION_OUTER.rgb()
    strip.set_selected_slot(0)
    assert rendered(strip).pixel(corner) == SELECTION_OUTER.rgb()


def _area_at(qapp, *, columns: int, rows: int = 2, rows_are_floor: bool = False):
    apply_theme(qapp)
    strip = FavouritesStrip()
    strip.set_columns(columns)
    strip.set_favourites(favourites(*[(i, 40, 80, 255) for i in range(40)]))
    area = FavouritesScrollArea(
        strip, rows=rows, ceiling_rows=MAX_FAVOURITE_ROWS, rows_are_floor=rows_are_floor
    )
    area.show()
    _place(qapp, area, 260, 400)
    return strip, area


@pytest.mark.parametrize("rows_are_floor", [False, True])
def test_rows_that_fit_counts_whole_rows_between_the_floor_and_the_ceiling(
    qapp, rows_are_floor
):
    strip, area = _area_at(qapp, columns=16, rows_are_floor=rows_are_floor)
    edge = strip.swatch_edge()
    frame = 2 * area.frameWidth()
    assert area.rows_that_fit(3 * edge + frame) == 3
    assert area.rows_that_fit(3 * edge + frame - 1) == 2
    assert area.rows_that_fit(0) == area.floor_rows() == (2 if rows_are_floor else 1)
    assert area.rows_that_fit(100 * edge) == MAX_FAVOURITE_ROWS
    _dispose(area)


# Control: drop the `max_edge` clamp in `FavouritesStrip.edge_for`; one column
# is the whole drawing width, its one-row floor taller than eight default rows.
def test_the_docks_swatch_edge_is_capped_at_what_eight_default_rows_cost(qapp):
    strip, area = _area_at(qapp, columns=1, rows_are_floor=True)
    default_edge = max(MIN_SWATCH, area.drawing_width() // DEFAULT_FAVOURITE_COLUMNS)
    cap = MAX_FAVOURITE_ROWS * default_edge
    assert area.drawing_width() > cap
    assert strip.swatch_edge() == cap
    assert area.minimumHeight() <= MAX_FAVOURITE_ROWS * default_edge + 2 * area.frameWidth()
    # Past the one capped column there is no slot to click.
    assert strip.slot_at(cap + 2, 2) == -1
    selected = recorder(strip.slot_selected)
    QTest.mouseClick(strip, Qt.LeftButton, Qt.NoModifier, QPoint(cap + 4, cap // 2))
    assert selected == [] and strip.selected_slot == -1
    _dispose(area)


def test_the_pickers_swatch_edge_is_not_capped(qapp):
    strip, area = _area_at(qapp, columns=1)
    assert strip.swatch_edge() == area.drawing_width()
    _dispose(area)
