"""The favourites strip: a wrapping grid of the colours a user has collected.

**Not a `PaletteStrip`, and deliberately not a subclass of one.** That strip
lives in index space permanently; this one is position-only RGBA, and a
favourite has no index until a document's palette is asked for one. Sharing
the class would put both spaces in one widget, where confusing them is silent.
What is shared is the look: the transparency marks, the hover ring and the
two-ring selection mark are `palette_panel`'s own constants.

**Two ways to fill the width.** In Auto the swatch edge is fixed and the
column count follows the width, which is what makes the grid wrap rather
than stretch. The edge is a fraction of the font height, read at geometry
time rather than cached, because a live theme switch changes the font on a
widget that already exists. With a column count set, it is the other way
round, as on the palette grid: the edge follows the width, so resizing the
dock never moves a colour to another row or column, and an ordered run stays
in its rows. Only a width too narrow for that many `MIN_SWATCH` swatches
falls back to fewer columns, since the strip never scrolls sideways.

**With fixed columns the edge comes from the scroll area, never from the
strip's own width.** The area hands over the width it lays the grid out at
(`set_drawing_width`): its viewport's width with the scrollbar's extent
always taken off, whether or not the bar shows. A bar appearing therefore
cannot narrow the width the edge is computed from, so the edge, and with it
the height the scroll area compares against its viewport to decide on the
bar, has only one answer. Measured with the edge taken from the strip's own
width instead: exactly two full rows of 16 got a scrollbar with nothing to
scroll, the bar decided at one width and the grid drawn at another.

**A click always selects the slot, even when the colour cannot be applied.**
Slot selection is local state (it is what Remove acts on), so only the *apply*
half, `chosen` or `chosen_secondary`, is gated on availability. Availability
itself is exact-match only on an indexed document: `Palette.index_of` compares
all four channels, so an opaque favourite can never resolve to a transparent
entry that happens to share its RGB.

**A drag moves a colour; a double-click asks to edit one.** Both are only
requests (`move_requested`, `edit_requested`): the strip owns no model. The
drag is plain mouse tracking rather than `QDrag`, since the strip is its own
only drop target, and a release off the strip cancels it (the strip takes no
keys, so there is no Escape to offer). "Off the strip" means off the part
that can be seen: in a scroll area the strip is taller than the viewport, and
a release over a hidden row (from below, over the dock's buttons) would
otherwise move the colour somewhere the user never saw. A double-click's first press still
selects and applies, as any click does, and the double-click itself never
leaves a drag armed, so a modal opened for the edit cannot strand one.
`EDITABLE` turns both off for the colour picker's grids, which subclass this.
"""

from __future__ import annotations

from PyQt5.QtCore import QEvent, QPoint, QRect, QSize, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QPainter, QPen
from PyQt5.QtWidgets import QAbstractSlider, QApplication, QSizePolicy, QWidget

from daubed.core.availability import Availability
from daubed.core.favourites import FavouriteColours
from daubed.core.layer import PixelKind
from daubed.ui.canvas_widget import checker_pixmap
from daubed.ui.palette_panel import (
    HOVER_RING,
    MIN_SWATCH,
    SELECTION_INNER,
    SELECTION_OUTER,
    TRANSPARENT_MARK,
)
from daubed.ui.scroll_areas import ContentSizedScrollArea
from daubed.ui.settings import (
    DEFAULT_FAVOURITE_COLUMNS,
    DEFAULT_FAVOURITE_ROWS,
    FAVOURITE_COLUMNS_AUTO,
    MAX_FAVOURITE_ROWS,
)

#: Swatch edge as a fraction of the font height, floored at `MIN_SWATCH`.
FAVOURITE_SWATCH_IN_FONT_HEIGHTS = 0.9

#: Rows the strip's scroll area is never squeezed shorter than. One, because
#: the strip shares the Colour dock's height with a 256-entry palette grid.
FAVOURITES_MIN_VISIBLE_ROWS = 1

#: How strongly an unavailable swatch is washed toward the window colour.
#: Partial rather than flat, so the user can still see which colour it is.
UNAVAILABLE_WASH_ALPHA = 170

NO_DOCUMENT_REASON = "No image open."
NOT_IN_PALETTE_REASON = (
    "Not in this image's palette: a favourite applies only on an exact match."
)


class FavouritesStrip(QWidget):
    """The grid of favourite colours. Owns no model; given one to draw."""

    #: Left click on an available swatch: its RGBA, for the primary colour.
    chosen = pyqtSignal(tuple)
    #: Right click on an available swatch: its RGBA, for the secondary colour.
    chosen_secondary = pyqtSignal(tuple)
    #: Every click on a swatch, repeats included, so a greyed swatch clicked
    #: twice can report its reason twice. Never emitted for programmatic moves.
    slot_selected = pyqtSignal(int)
    #: Slot under the cursor, or -1 when the cursor is off every swatch.
    hovered = pyqtSignal(int)
    #: Left double-click on a swatch: edit that slot's colour.
    edit_requested = pyqtSignal(int)
    #: A swatch dragged to a new place: (source, target), the target counted
    #: after the colour is taken out, as `FavouriteColours.move` takes it.
    move_requested = pyqtSignal(int, int)

    #: Whether a double-click edits a slot and a drag moves one. The colour
    #: picker's grids turn it off: they show colours, they do not own them,
    #: and their double-click already means pick and accept.
    EDITABLE = True

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._favourites = FavouriteColours()
        self._document = None
        self._selected = -1
        self._hover = -1
        #: The left press a drag may start from: its slot (-1 for none) and point.
        self._press_slot = -1
        self._press_point = QPoint()
        self._dragging = False
        #: While dragging over the visible strip, the gap the colour would land
        #: in (0 to the length, counted before it is taken out), and the bar's
        #: rect; else -1.
        self._drop_gap = -1
        self._drop_bar = QRect()
        self._columns = FAVOURITE_COLUMNS_AUTO
        self._drawing_width: int | None = None
        self._max_edge: int | None = None
        self.setMouseTracking(True)
        # Qt's widget-resizable scroll area consults the size *policy*'s
        # height-for-width flag, not the `hasHeightForWidth` override alone.
        policy = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    @property
    def favourites(self) -> FavouriteColours:
        return self._favourites

    @property
    def selected_slot(self) -> int:
        """The selected slot, or -1 when nothing is selected."""
        return self._selected

    def set_favourites(self, favourites: FavouriteColours) -> None:
        """Show `favourites`. The selection is clamped rather than cleared, so
        removing a colour leaves its neighbour selected for the next Remove.
        A drag in progress is dropped: its source slot belonged to the old list."""
        self._clear_drag()
        self._favourites = favourites
        self._selected = min(self._selected, len(favourites) - 1)
        if self._hover >= len(favourites):
            self._hover = -1
            self.hovered.emit(-1)
        self.updateGeometry()
        self.update()

    def set_selected_slot(self, slot: int) -> None:
        """Select `slot`, or clear the selection with -1. Out of range is
        ignored. Emits nothing: `slot_selected` means a click."""
        if not -1 <= slot < len(self._favourites):
            return
        self._selected = slot
        self.update()

    def reset_interaction(self) -> None:
        """Forget the selected and hovered slots and the hover tooltip, for a
        collection replaced wholesale: a clamped slot would point at an
        unrelated colour. Emits nothing, like `set_selected_slot`."""
        self._selected = -1
        self._hover = -1
        self._clear_drag()
        self.setToolTip("")
        self.update()

    def set_document(self, document) -> None:
        """The document availability is judged against, or None.

        Must be called again after a palette edit, not only on a document
        switch: `Palette` is frozen and replaced, so the strip cannot observe it.
        """
        self._document = document
        self.update()

    def palette_index(self, slot: int) -> int | None:
        """The palette index `slot`'s colour applies as on an indexed document,
        or None (no match, no palette, or not an indexed document)."""
        document = self._document
        if document is None or document.kind is not PixelKind.INDEX8:
            return None
        if document.palette is None or not 0 <= slot < len(self._favourites):
            return None
        return document.palette.index_of(self._favourites[slot])

    def availability(self, slot: int) -> Availability:
        """Whether `slot`'s colour can be applied to the current document."""
        document = self._document
        if document is None:
            return Availability(False, NO_DOCUMENT_REASON)
        if document.kind is not PixelKind.INDEX8:
            return Availability(True)
        if self.palette_index(slot) is None:
            return Availability(False, NOT_IN_PALETTE_REASON)
        return Availability(True)

    @property
    def columns(self) -> int:
        """Swatches per row, or `FAVOURITE_COLUMNS_AUTO`."""
        return self._columns

    def set_columns(self, columns: int) -> None:
        """Fix the grid at `columns` swatches per row, the edge following the
        width, or go back to Auto (a font-relative edge, columns following
        the width) with `FAVOURITE_COLUMNS_AUTO`."""
        self._columns = max(FAVOURITE_COLUMNS_AUTO, int(columns))
        self.updateGeometry()
        self.update()

    @property
    def drawing_width(self) -> int | None:
        return self._drawing_width

    def set_drawing_width(self, width: int | None) -> None:
        """The width a fixed-columns grid is laid out at, handed over by the
        scroll area so a scrollbar coming and going cannot change the edge.
        None falls back to the widget's own width. Auto ignores it."""
        self._drawing_width = width
        self.updateGeometry()
        self.update()

    def set_max_edge(self, edge: int | None) -> None:
        """The largest edge a fixed-columns grid is drawn at, or None for no
        cap. A capped grid leaves blank space at its right, as Auto does."""
        if edge != self._max_edge:
            self._max_edge = edge
            self.updateGeometry()
            self.update()

    def _font_edge(self) -> int:
        height = self.fontMetrics().height()
        return max(MIN_SWATCH, round(height * FAVOURITE_SWATCH_IN_FONT_HEIGHTS))

    def _laid_out_width(self) -> int:
        if self._columns and self._drawing_width is not None:
            return self._drawing_width
        return self.width()

    def edge_for(self, width: int) -> int:
        """The swatch edge at `width`: the font's in Auto, else the width
        shared between the columns, never below `MIN_SWATCH` nor above
        `max_edge`."""
        if not self._columns:
            return self._font_edge()
        edge = max(MIN_SWATCH, width // self._columns)
        return edge if self._max_edge is None else min(edge, self._max_edge)

    def swatch_edge(self) -> int:
        """The edge the grid is drawn at now."""
        return self.edge_for(self._laid_out_width())

    def columns_for(self, width: int) -> int:
        """Columns at `width`. Fixed columns hold until they no longer fit at
        `MIN_SWATCH`, then as many as fit there: the strip never scrolls
        sideways."""
        if not self._columns:
            return max(1, width // self._font_edge())
        if self._columns * MIN_SWATCH <= width:
            return self._columns
        return max(1, width // MIN_SWATCH)

    def rows_for(self, width: int) -> int:
        """Rows at `width`, never fewer than one, so an empty strip still
        shows a row to collect colours into."""
        columns = self.columns_for(width)
        return max(1, -(-len(self._favourites) // columns))

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        if self._columns and self._drawing_width is not None:
            width = self._drawing_width
        return self.rows_for(width) * self.edge_for(width)

    def sizeHint(self) -> QSize:
        """One swatch. **Must never read `self.width()`**: a hint that follows
        the widget's own size grows on every re-layout. Height follows width
        through `heightForWidth` instead, and with fixed columns the hint is
        the smallest swatch, since the edge itself follows the width."""
        edge = self._font_edge() if not self._columns else MIN_SWATCH
        return QSize(edge, edge)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def slot_rect(self, slot: int) -> QRect:
        edge = self.swatch_edge()
        columns = self.columns_for(self._laid_out_width())
        return QRect((slot % columns) * edge, (slot // columns) * edge, edge, edge)

    def slot_at(self, x: int, y: int) -> int:
        """The slot at a widget position, or -1 if there is none."""
        edge = self.swatch_edge()
        columns = self.columns_for(self._laid_out_width())
        if x < 0 or y < 0:
            return -1
        column, row = x // edge, y // edge
        if column >= columns:
            return -1
        slot = row * columns + column
        return slot if slot < len(self._favourites) else -1

    @property
    def is_dragging(self) -> bool:
        return self._dragging

    @property
    def drop_gap(self) -> int:
        """While dragging, the gap the colour would land in, counted before it
        is taken out (0 to the length); -1 when not dragging or while the
        pointer is off the visible strip."""
        return self._drop_gap

    def visible_rect(self) -> QRect:
        """The part of the strip that can be seen, in its own coordinates:
        clipped to its parent, which in a scroll area is the viewport."""
        parent = self.parentWidget()
        if parent is None:
            return self.rect()
        return self.rect() & QRect(self.mapFromParent(QPoint(0, 0)), parent.size())

    def gap_at(self, x: int, y: int) -> tuple[int, QRect]:
        """The gap between swatches nearest a widget position, and where its
        insertion bar goes. The end of the list is a gap too, so a colour can
        be dragged past the last one; positions off the grid clamp to it."""
        count = len(self._favourites)
        if count == 0:
            return -1, QRect()
        edge = self.swatch_edge()
        columns = self.columns_for(self._laid_out_width())
        last_row = (count - 1) // columns
        row = max(0, min(last_row, y // edge))
        in_row = min(columns, count - row * columns)
        column = max(0, min(in_row, (x + edge // 2) // edge))
        bar = QRect(max(0, column * edge - 1), row * edge, 2, edge)
        return row * columns + column, bar

    def _clear_drag(self) -> None:
        self._press_slot = -1
        self._dragging = False
        if self._drop_gap >= 0:
            self._drop_gap = -1
            self._drop_bar = QRect()
            self.update()

    def mousePressEvent(self, event) -> None:
        slot = self.slot_at(event.pos().x(), event.pos().y())
        if slot >= 0 and event.button() in (Qt.LeftButton, Qt.RightButton):
            self._selected = slot
            self.update()
            self.slot_selected.emit(slot)
            if self.availability(slot).enabled:
                colour = self._favourites[slot]
                if event.button() == Qt.RightButton:
                    self.chosen_secondary.emit(colour)
                else:
                    self.chosen.emit(colour)
        if self.EDITABLE and event.button() == Qt.LeftButton:
            self._clear_drag()
            self._press_slot = slot
            self._press_point = event.pos()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        # A held button keeps the moves coming here even over a hidden row.
        seen = self.visible_rect().contains(event.pos())
        slot = self.slot_at(event.pos().x(), event.pos().y()) if seen else -1
        if slot != self._hover:
            self._hover = slot
            self.hovered.emit(slot)
            self.update()
        if self._press_slot >= 0 and event.buttons() & Qt.LeftButton:
            travelled = (event.pos() - self._press_point).manhattanLength()
            if self._dragging or travelled >= QApplication.startDragDistance():
                self._dragging = True
                gap, bar = (-1, QRect())
                if seen:
                    gap, bar = self.gap_at(event.pos().x(), event.pos().y())
                if (gap, bar) != (self._drop_gap, self._drop_bar):
                    self._drop_gap, self._drop_bar = gap, bar
                    self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            source, gap = self._press_slot, self._drop_gap
            self._clear_drag()
            # Released off the visible strip, the drag is cancelled.
            if gap >= 0 and self.visible_rect().contains(event.pos()):
                target = gap - 1 if gap > source else gap
                if target != source:
                    self.move_requested.emit(source, target)
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        # Qt's own handler re-runs the press, which selects and applies again
        # as a single click does; the drag it would arm is dropped at once,
        # so a modal opened for the edit never leaves one behind.
        super().mouseDoubleClickEvent(event)
        self._clear_drag()
        if self.EDITABLE and event.button() == Qt.LeftButton:
            slot = self.slot_at(event.pos().x(), event.pos().y())
            if slot >= 0:
                self.edit_requested.emit(slot)

    def leaveEvent(self, event) -> None:
        if self._hover != -1:
            self._hover = -1
            self.hovered.emit(-1)
            self.update()
        super().leaveEvent(event)

    def changeEvent(self, event) -> None:
        # A theme switch changes the font (so the edge) and the wash colour.
        if event.type() == QEvent.FontChange:
            self.updateGeometry()
        if event.type() in (QEvent.FontChange, QEvent.PaletteChange):
            self.update()
        super().changeEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        edge = self.swatch_edge()
        wash = QColor(self.palette().window().color())
        wash.setAlpha(UNAVAILABLE_WASH_ALPHA)
        checker = QBrush(checker_pixmap())
        for slot, (red, green, blue, alpha) in enumerate(self._favourites):
            rect = self.slot_rect(slot)
            painter.fillRect(rect, checker)
            painter.fillRect(rect, QColor(red, green, blue, alpha))
            if alpha == 0:
                painter.setPen(QPen(TRANSPARENT_MARK, 1))
                painter.drawLine(rect.topLeft(), rect.bottomRight())
                painter.drawLine(rect.topRight(), rect.bottomLeft())
            elif alpha != 255:
                painter.setPen(QPen(TRANSPARENT_MARK, 1))
                painter.drawLine(rect.bottomLeft(), rect.topRight())

            if not self.availability(slot).enabled:
                painter.fillRect(rect, wash)

            if slot == self._hover:
                painter.setPen(QPen(HOVER_RING, 1))
                painter.drawRect(rect.adjusted(0, 0, -1, -1))

            if slot == self._selected:
                # Two rings, dark outside light, as on the palette grid.
                painter.setPen(QPen(SELECTION_OUTER, 1))
                painter.drawRect(rect.adjusted(0, 0, -1, -1))
                if edge > 4:
                    painter.setPen(QPen(SELECTION_INNER, 1))
                    painter.drawRect(rect.adjusted(1, 1, -2, -2))
        if self._drop_gap >= 0:
            painter.fillRect(self._drop_bar, SELECTION_OUTER)
        painter.end()


class FavouritesScrollArea(ContentSizedScrollArea):
    """The strip's scroll area: a floor, a preferred row count, a ceiling,
    vertical scrolling only.

    **The floor is one row unless `rows_are_floor` makes it the preference.**
    The colour picker keeps the one-row floor. The Colours dock makes the
    preference the floor: its column is shared with a palette page whose own
    floor, with a document open, left a raised preference nothing to grow
    into but a blank margin, so it now costs the window one row of minimum
    height per row asked for instead. That cost is capped at the rows' height
    at the default column count, in whole rows, since few columns make big
    swatches and the floor could outgrow the screen. One row is still the
    least the floor can be, so the swatch edge is capped too, at what the
    most rows cost at the default column count: one row at a single column
    would otherwise be the whole drawing width tall. `relax_floor` drops it
    to one row for the length of a handle drag, which could otherwise never
    shrink the area.
    The preferred height is reserved even for a short collection, so adding
    colours never makes the dock jump. Every height is computed from the font
    and a row count, never from the area's own size, which would ratchet.

    **The ceiling is the preferred rows unless `ceiling_rows` raises it.** The
    colour picker's grid keeps that default. The Colours dock passes the most
    rows the preference allows, because its area sits in a splitter whose
    handle can only drag a pane as far as the pane's maximum height.

    **Only whole rows ever show.** The Colours dock sizes the area to whole
    rows first (`rows_that_fit`), so there the margin below is only a
    fallback, as it is in the colour picker and in a column shorter than the
    floor. A squeeze that leaves the area between two row heights puts the
    spare pixels in a bottom viewport margin, since a cut
    row reads as a rendering fault rather than as "there is more below". The
    margin is set on a zero timer: set from inside `resizeEvent` it recursed.
    It reads only the area's own height, which the margin cannot change.

    **Scrolling stays on the row grid, for the same reason.** The single step
    is one row, so a wheel notch now moves `wheelScrollLines` rows (Qt's own
    step was a fixed 20px, nearly two rows here, and left part-rows at both
    edges). Every bar action lands on a multiple of the row height. Over the
    strip, a wheel or touchpad delta smaller than a row is kept and added to
    the next one, so many small deltas travel as far as one notch; over the
    bar itself Qt's own route drops part of each, so they fall a little
    short. A thumb drag is free and rounds to the nearest row on release.

    No focus: a `QAbstractScrollArea` defaults to `StrongFocus` and would add a
    Tab stop that leads nowhere, since the strip itself takes no keys.
    """

    #: The height of one row in pixels changed (a font change, or a width
    #: change with fixed columns), so anything holding a pixel height for this
    #: area has to recompute it.
    row_height_changed = pyqtSignal()

    def __init__(
        self,
        strip: FavouritesStrip,
        parent=None,
        *,
        rows: int = DEFAULT_FAVOURITE_ROWS,
        ceiling_rows: int | None = None,
        rows_are_floor: bool = False,
    ) -> None:
        super().__init__(parent)
        self._rows = max(FAVOURITES_MIN_VISIBLE_ROWS, int(rows))
        self._ceiling = None if ceiling_rows is None else int(ceiling_rows)
        self._rows_are_floor = bool(rows_are_floor)
        self._floor_relaxed = False
        self._applied_row_height = None
        self._fit_pending = False
        #: (value, top row) at the first resize since the last fit.
        self._top_before: tuple[int, int] | None = None
        #: Pixels a sub-row bar move has asked for and not yet moved.
        self._scroll_remainder = 0
        #: The same for the area's own wheel events, in angle units.
        self._wheel_remainder = 0.0
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setFocusPolicy(Qt.NoFocus)
        self.setWidget(strip)
        # The heights follow the strip's font, which a theme switch may change
        # after this area's own FontChange has already been handled.
        strip.installEventFilter(self)
        bar = self.verticalScrollBar()
        bar.actionTriggered.connect(self._bar_action)
        bar.sliderReleased.connect(self._align_to_rows)
        bar.rangeChanged.connect(self._range_changed)
        self._apply_heights()

    @property
    def preferred_rows(self) -> int:
        return self._rows

    def set_preferred_rows(self, rows: int) -> None:
        """Ask for `rows` visible rows (at least one) from now on."""
        self._rows = max(FAVOURITES_MIN_VISIBLE_ROWS, int(rows))
        self._apply_heights()

    def relax_floor(self, relaxed: bool) -> None:
        """With `rows_are_floor`, drop the floor to one row while `relaxed`,
        so a handle drag can shrink the area. No effect otherwise."""
        if bool(relaxed) != self._floor_relaxed:
            self._floor_relaxed = bool(relaxed)
            self._apply_heights()

    def set_columns(self, columns: int) -> None:
        """The strip's `set_columns`, then the heights its new edge gives."""
        strip = self.widget()
        if strip is not None:
            strip.set_columns(columns)
        self._apply_heights()

    def drawing_width(self) -> int:
        """The width the strip lays a fixed-columns grid out at: the
        viewport's widest, less the scrollbar's extent whether it shows or
        not. From this area's own size, never from the strip's."""
        bar = self.verticalScrollBar().sizeHint().width()
        return max(0, self.maximumViewportSize().width() - bar)

    def resizeEvent(self, event) -> None:
        # Before the scroll area's own handler, which asks the strip's height
        # for the new width and decides on the bar from it.
        # Until the fit, Qt clamps the value against a viewport that has not
        # lost its part-row yet, so the top row is kept here and put back.
        if not self._fit_pending:
            value = self.verticalScrollBar().value()
            self._top_before = (value, round(value / self._row_height()))
        self._schedule_fit()
        strip = self.widget()
        if strip is not None and strip.drawing_width != self.drawing_width():
            self._apply_heights()
        super().resizeEvent(event)

    def _schedule_fit(self) -> None:
        if not self._fit_pending:
            self._fit_pending = True
            QTimer.singleShot(0, self._fit_viewport_to_rows)

    def _fit_viewport_to_rows(self) -> None:
        """Shrink the viewport to whole rows, the spare as a bottom margin.
        Still pending until the end: the viewport's own resize reaches
        `resizeEvent` too, and must not re-capture the clamped value."""
        edge = self._row_height()
        inner = self.height() - 2 * self.frameWidth()
        rows = max(1, inner // edge)
        spare = max(0, inner - rows * edge)
        if self.viewportMargins().bottom() != spare:
            self.setViewportMargins(0, 0, 0, spare)
        bar = self.verticalScrollBar()
        if self._top_before is not None:
            value, row = self._top_before
            # Only undo a clamp: a value set since the resize is the caller's.
            if bar.value() < value:
                bar.setValue(min(row * edge, bar.maximum()))
            self._top_before = None
        self._fit_pending = False
        self._align_to_rows()

    def _range_changed(self, *_ignored) -> None:
        if not self._fit_pending:
            self._align_to_rows()

    def _on_row_grid(self, value: int) -> int:
        bar = self.verticalScrollBar()
        edge = self._row_height()
        aligned = int(round(value / edge)) * edge
        if aligned > bar.maximum():
            aligned = (bar.maximum() // edge) * edge
        return max(bar.minimum(), aligned)

    def _align_to_rows(self, *_ignored) -> None:
        self._scroll_remainder = 0
        self._wheel_remainder = 0
        bar = self.verticalScrollBar()
        aligned = self._on_row_grid(bar.value())
        if aligned != bar.value():
            bar.setValue(aligned)

    def wheelEvent(self, event) -> None:
        # Counted in angle units: Qt's own pixel route drops its fraction on
        # every delta that moves nothing, so small deltas fell a row short.
        delta = event.angleDelta().y()
        lines = QApplication.wheelScrollLines()
        paging = event.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier)
        if not delta or lines <= 0 or paging:
            super().wheelEvent(event)
            return
        # No `inverted()` check: Qt's own scroll areas ignore it as well.
        bar = self.verticalScrollBar()
        if bar.value() == (bar.minimum() if delta > 0 else bar.maximum()):
            self._wheel_remainder = 0
            event.ignore()
            return
        if self._wheel_remainder * delta < 0:
            self._wheel_remainder = 0
        self._wheel_remainder += delta
        rows = int(self._wheel_remainder * lines / 120)
        if not rows:
            event.accept()
            return
        self._wheel_remainder -= rows * 120 / lines
        edge = self._row_height()
        page_rows = max(1, bar.pageStep() // edge)
        rows = max(-page_rows, min(page_rows, rows))
        bar.setValue(self._on_row_grid(bar.value() - rows * edge))
        event.accept()

    def _bar_action(self, action: int) -> None:
        # Qt applies the slider position after this signal, so moving it here
        # is the documented way to adjust where an action lands.
        bar = self.verticalScrollBar()
        if bar.isSliderDown():
            return
        position = bar.sliderPosition()
        if action == QAbstractSlider.SliderMove:
            edge = self._row_height()
            self._scroll_remainder += position - bar.value()
            rows = int(self._scroll_remainder / edge)
            self._scroll_remainder -= rows * edge
            position = bar.value() + rows * edge
        aligned = self._on_row_grid(position)
        if aligned != bar.sliderPosition():
            bar.setSliderPosition(aligned)

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.FontChange:
            self._apply_heights()
        super().changeEvent(event)

    def eventFilter(self, watched, event) -> bool:
        if watched is self.widget() and event.type() == QEvent.FontChange:
            self._apply_heights()
        return super().eventFilter(watched, event)

    def sizeHint(self) -> QSize:
        """The content's width, and the preferred rows' height."""
        hint = super().sizeHint()
        return QSize(hint.width(), self.rows_height(self._rows))

    def minimumSizeHint(self) -> QSize:
        """The floor, not `QAbstractScrollArea`'s default (about 70px tall).
        A layout widens its preferred height to this hint, so the default
        would claim a four-row share of the dock column for a one-row strip."""
        hint = super().minimumSizeHint()
        return QSize(hint.width(), self._floor_height())

    def ceiling_rows(self) -> int:
        """The most rows this area grows to: `ceiling_rows`, else the preference."""
        return self._rows if self._ceiling is None else max(self._rows, self._ceiling)

    def rows_height(self, rows: int) -> int:
        """The area's height when it shows exactly `rows` rows."""
        return rows * self._row_height() + 2 * self.frameWidth()

    def rows_for_height(self, height: int) -> int:
        """The inverse of `rows_height`, to the nearest whole row, clamped to
        the floor and the ceiling."""
        edge = self._row_height()
        rows = (height - 2 * self.frameWidth() + edge // 2) // edge
        return max(FAVOURITES_MIN_VISIBLE_ROWS, min(self.ceiling_rows(), rows))

    def rows_that_fit(self, room: int) -> int:
        """The most whole rows whose `rows_height` is at most `room`, clamped
        to the floor's rows and the ceiling. From the font and the edge,
        never from the area's own height."""
        rows = (room - 2 * self.frameWidth()) // self._row_height()
        return max(self.floor_rows(), min(self.ceiling_rows(), rows))

    def _row_height(self) -> int:
        strip = self.widget()
        return strip.swatch_edge() if strip is not None else MIN_SWATCH

    def _default_columns_edge(self) -> int:
        return max(MIN_SWATCH, self.drawing_width() // DEFAULT_FAVOURITE_COLUMNS)

    def floor_rows(self) -> int:
        """The rows the area is never squeezed below: one, or with
        `rows_are_floor` the preference, capped (class docstring)."""
        if not self._rows_are_floor or self._floor_relaxed:
            return FAVOURITES_MIN_VISIBLE_ROWS
        # Capped at the rows' height at the default column count, in whole
        # rows: few columns make big swatches, and the floor would follow.
        budget = self._rows * self._default_columns_edge()
        rows = min(self._rows, budget // self._row_height())
        return max(FAVOURITES_MIN_VISIBLE_ROWS, rows)

    def _floor_height(self) -> int:
        return self.rows_height(self.floor_rows())

    def _apply_heights(self) -> None:
        strip = self.widget()
        if strip is not None and strip.drawing_width != self.drawing_width():
            strip.set_drawing_width(self.drawing_width())
        if strip is not None and self._rows_are_floor:
            strip.set_max_edge(MAX_FAVOURITE_ROWS * self._default_columns_edge())
        self.setMinimumHeight(self._floor_height())
        self.setMaximumHeight(self.rows_height(self.ceiling_rows()))
        self.updateGeometry()
        row_height = self._row_height()
        if row_height != self._applied_row_height:
            first = self._applied_row_height is None
            self._applied_row_height = row_height
            self.verticalScrollBar().setSingleStep(row_height)
            if not first:
                self._schedule_fit()
                self.row_height_changed.emit()


__all__ = [
    "FAVOURITES_MIN_VISIBLE_ROWS",
    "FAVOURITE_SWATCH_IN_FONT_HEIGHTS",
    "NOT_IN_PALETTE_REASON",
    "NO_DOCUMENT_REASON",
    "FavouritesScrollArea",
    "FavouritesStrip",
]
