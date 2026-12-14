"""The Palette panel: the document's palette, as a strip of swatches.

**"Palette", permanently.** This is an indexed-first editor and the palette is
what makes it one, so the panel is named after the thing it shows rather than
after what it might also contain one day. It shares a dock with `ColoursPanel`
(see `ui/colour_dock.py`); the permanent name is what that dock's title
reads whenever this page is the one showing.

Now that there is a tool to paint with, it is where the pencil's colour comes
from on an **indexed** document: the **selected index**. A truecolour document
has no palette to select from, and its drawing colour lives in the Colours
panel - the panel the primary swatch that briefly sat here was standing in for.
The split is that this panel edits the *document's* palette, and that one holds
a colour that is not in the document at all until a pixel is written.

**Two selected entries, not one**, because the right button paints as well.
The pair is the indexed counterpart of the Colours panel's primary/secondary,
and it is a real pair rather than a fallback to the primary: a right-drag that
painted the same value as a left-drag would announce a difference it does not
have. Its default is the palette's first transparent entry, so the gesture
means "back to transparent" before anything is chosen, the sprite edit this
program exists for.

**The palette commands are `QAction`s the window owns, not handlers this panel
implements.** That was written while where they belonged was still open, and
it paid off: the two colour-kind conversions moved to the Image menu after
testing, and moving them was one line, because the behaviour was never in the
double-click handler. Recolouring an entry has no button of its own:
double-clicking the swatch does the same thing, and a button beside a gesture
that already reaches it is one more control to keep in sync for nothing.

Transparency is drawn from `transparent_indices`, **plural**. Real files carry
more than one fully transparent entry, and a Doom palette's transparent index
(usually 247, which repeats the black at index 0) can duplicate an opaque colour, so
"transparent" cannot be inferred from the colour, only from the alpha at that
index.
"""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import QRect, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPen
from PyQt5.QtWidgets import (
    QAction,
    QActionGroup,
    QHBoxLayout,
    QLabel,
    QMenu,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from daubed.core.layer import PixelKind
from daubed.core.palette_sort import (
    DEFAULT_SORT_MODE,
    SORT_KEY_CHAINS,
    SORT_MODES,
    inverse_order,
    sort_order,
)
from daubed.ui.scroll_areas import ContentSizedScrollArea

#: Sort-mode names as they appear in the View menu and the Sort button.
#: Presentation only - `SORT_MODES` in `core/palette_sort` stays the Qt-free
#: value authority. Lives here, not in `main_window.py`: `main_window`
#: imports `colour_dock` imports this module, so the reverse import would be
#: circular.
#:
#: Grouped so both menus draw a separator between single keys and compound pairs.
#: Pair mnemonics are u, m, t since I/H/L/S are taken and Qt cycles on a clash.
PALETTE_ORDER_GROUPS = (
    (
        ("index", "&Index (File Order)"),
        ("hue", "&Hue"),
        ("luminance", "&Luminance"),
        ("saturation", "&Saturation"),
    ),
    (
        ("hue+luminance", "H&ue, then Luminance"),
        ("luminance+hue", "Lu&minance, then Hue"),
        ("saturation+hue", "Sa&turation, then Hue"),
    ),
)

#: The same rows flat, for everything that only needs mode to label.
PALETTE_ORDER_LABELS = tuple(row for group in PALETTE_ORDER_GROUPS for row in group)

_ORDER_TEXT = dict(PALETTE_ORDER_LABELS)


def order_phrase(mode: str) -> str:
    """The mode's menu label as running prose, e.g. `"hue, then luminance"`.

    Derived from the label rather than a parallel table, so the note and the
    menu cannot name the same mode two different ways.
    """
    return _ORDER_TEXT[mode].replace("&", "").lower()


def chain_phrase(mode: str) -> str:
    """The mode's full key chain as prose, for a status tip.

    Index has an empty chain, so it gets its own words rather than a join
    over nothing that would leave a blank where the key belongs.
    """
    chain = SORT_KEY_CHAINS[mode]
    if not chain:
        return "the file's own order"
    return ", then ".join(chain)

#: Swatches per row. Sixteen makes a 256-entry palette a square, which is how
#: every palette editor for this kind of file draws one, so an index is found
#: by its row and column the way people already expect.
COLUMNS = 16

#: Minimum swatch edge in pixels. Small enough to fit a 16-wide grid in a
#: narrow dock, large enough that a single entry is still clickable.
MIN_SWATCH = 8

#: Rows the strip's scroll area is never squeezed shorter than. Reachable
#: without this: dragging the main window shorter and back does not restore
#: a dock's height on its own (`QMainWindow`'s own dock-splitter geometry,
#: not this panel's layout, decides that), so a squeeze-then-grow cycle used
#: to leave the palette permanently smaller than before. A floor the splitter
#: cannot cross under is what actually fixes that, not a bigger default.
MIN_VISIBLE_ROWS = 4

#: Drawn over a transparent entry, so it cannot be mistaken for opaque black,
#: which is exactly what a fully transparent RGB triple of (0,0,0) looks like.
TRANSPARENT_MARK = QColor(0xC0, 0x20, 0x20)

#: The selection ring. Two colours, drawn as concentric rectangles, because one
#: ring is invisible against a swatch of nearly its own colour, and a palette
#: is precisely a set of colours chosen to cover the range.
SELECTION_OUTER = QColor(0x00, 0x00, 0x00)
SELECTION_INNER = QColor(0xFF, 0xFF, 0xFF)

#: The hover ring. Single-colour, unlike the selection ring above,
#: **a stated departure, not an oversight.** This ring is drawn over
#: *document-palette swatches*, whose colours do not move with the window
#: theme, so a dark-theme variant of it would fix nothing: it would still
#: vanish over a near-white swatch exactly as it does today, on Light or on
#: Dark alike. The two-ring fix that already applies to the selection ring
#: is the honest fix here too; it is out of scope for the theme and logged
#: rather than done.
HOVER_RING = QColor(0xFF, 0xFF, 0xFF)

#: The secondary entry's mark: a bracket along the bottom and right edges,
#: drawn dark-outside-light for the same reason the selection ring is two
#: rings. **A corner rather than a second ring** because nothing stops the two
#: indices landing on one swatch, and a ring drawn under a ring is a ring
#: nobody can see: a bracket sits inside the selection ring and both read.
SECONDARY_OUTER = QColor(0x00, 0x00, 0x00)
SECONDARY_INNER = QColor(0xFF, 0xFF, 0xFF)

#: Bracket leg length, as a fraction of the swatch edge and as a floor in
#: pixels. `MIN_SWATCH` is 8, so the floor is what applies in a narrow dock.
SECONDARY_LEG_FRACTION = 0.4
MIN_SECONDARY_LEG = 3

#: The marked-run border: a thin single-colour rectangle, unlike the anchor's
#: two-ring mark. A run of marked swatches usually spans many colours, so a
#: fixed blue reads against far more of them than black or white alone would;
#: two rings solve "invisible against one specific colour", a cost this mark
#: does not need to pay for every swatch it touches.
MARKED_BORDER = QColor(0x40, 0x80, 0xFF)


class PaletteStrip(QWidget):
    """The grid of swatches. Owns no document; given a palette to draw.

    **A sort mode reorders the grid and nothing else.** The palette, its index
    order and the pixels are untouched, so a swatch always reports and assigns
    its real palette index whatever the view is showing. Two spaces exist here
    and confusing them is silent: a *position* is where a swatch sits on
    screen, an *index* is what it means.

    These call sites are in index space permanently, and converting any of them
    to a position makes the eyedropper pick one colour while the strip selects
    another, with nothing raising anywhere: this class's four signals, the
    window's `_picked_value`, the `palette_index=` a tool is installed with,
    and the index the recolour command reads back.
    """

    #: Index under the cursor, or -1 when the cursor is off the grid.
    hovered = pyqtSignal(int)
    #: The index the pencil will paint with. Never -1: a tool always has a
    #: colour, and "no colour selected" is not a state a pencil can be in.
    selected = pyqtSignal(int)
    #: The index the *right* button paints with. Never -1, for the same reason
    #: `selected` is not: a tool always has both values available to it.
    secondary = pyqtSignal(int)
    #: A swatch was double-clicked, the gesture that means "edit this entry".
    activated = pyqtSignal(int)
    #: The marked run changed: a plain click collapses it to the new anchor,
    #: Shift-click extends a contiguous run from the anchor, Ctrl-click toggles
    #: one member. Always contains the anchor.
    marked = pyqtSignal(tuple)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._palette = None
        self._hover = -1
        self._selected = 0
        self._secondary = 0
        #: What a palette-wide edit (Recolour Entries) would touch. The
        #: anchor (`_selected`) is always a member; see `marked_indices`.
        self._marked: tuple[int, ...] = (0,)
        #: The display permutation. `_order[position] -> index` is what paint
        #: and hit-testing both walk; `_place[index] -> position` is what an
        #: arrow key needs, since the selection is an index and the step is a
        #: screen move.
        self._sort_mode = DEFAULT_SORT_MODE
        self._order = np.empty(0, dtype=np.intp)
        self._place = np.empty(0, dtype=np.intp)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        # Height follows width through `heightForWidth`, which is Qt's
        # supported way to express it. Computing it inside `sizeHint` instead
        # (by reading `self.width()`) makes the hint depend on the widget's
        # own current size, so a layout pass changes the input to the next
        # layout pass and the widget grows every time anything re-lays it out.
        policy = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def set_palette(self, palette) -> None:
        self._palette = palette
        self._hover = -1
        self._rebuild_order()
        # Clamped rather than reset: reopening a file, or undoing a recolour,
        # should not silently move the colour under the user's hand.
        if palette is not None:
            self._selected = max(0, min(self._selected, len(palette) - 1))
            self._secondary = max(0, min(self._secondary, len(palette) - 1))
            # Same treatment: a shorter palette drops whatever fell out of
            # range, but otherwise the run survives exactly like the anchor
            # does. `PalettePanel.set_document` is what collapses this to the
            # anchor alone on a genuinely different document, the same place
            # that already re-seeds the secondary entry for that case.
            marked = tuple(sorted(i for i in self._marked if i < len(palette)))
            if self._selected not in marked:
                marked = tuple(sorted((self._selected, *marked)))
            self._marked = marked
        self.updateGeometry()
        self.update()

    def _rebuild_order(self) -> None:
        """Recompute both directions of the permutation from the palette and
        the mode.

        The only two callers are `set_palette` and `set_sort_mode`, which is
        what makes a stale order unreachable: those are the only two inputs it
        has. A shorter palette arriving under a sort mode would otherwise leave
        an order longer than the grid, and indexing it is silent.
        """
        if self._palette is None:
            self._order = np.empty(0, dtype=np.intp)
        else:
            self._order = sort_order(self._palette, self._sort_mode)
        self._place = inverse_order(self._order)

    @property
    def sort_mode(self) -> str:
        return self._sort_mode

    def set_sort_mode(self, mode: str) -> None:
        """Reorder the grid. Display only: no signal, no selection change.

        An unknown mode degrades to the default here rather than raising: the
        realistic source of one is a hand-edited settings file, and refusing to
        draw the palette at all is a worse answer than drawing it in file
        order.
        """
        if mode not in SORT_MODES:
            mode = DEFAULT_SORT_MODE
        if mode == self._sort_mode:
            return
        self._sort_mode = mode
        self._rebuild_order()
        # The hover is a position the cursor is no longer over, so it is
        # cleared and announced rather than left to the next mouse move.
        if self._hover != -1:
            self._hover = -1
            self.hovered.emit(-1)
        # Not optional: a rebuild without a repaint leaves the grid drawn in
        # the old order while hit-testing answers in the new one.
        self.update()

    @property
    def selected_index(self) -> int:
        return self._selected

    @property
    def secondary_index(self) -> int:
        return self._secondary

    @property
    def marked_indices(self) -> tuple[int, ...]:
        return self._marked

    def set_selected(self, index: int, *, force: bool = False) -> None:
        """Move the anchor and collapse the marked run to it.

        Every caller (a plain click, a double-click, an arrow key, a Swap
        Colours) moves the anchor the same way, so the collapse lives here
        once rather than being repeated at each call site: the invariant is
        "the anchor is always marked", and the only way to keep that true
        everywhere the anchor can move is to enforce it at the one place all
        of them funnel through. Shift-click and Ctrl-click bypass this method
        entirely, which is what lets them extend or toggle the run instead.

        `force` is `set_secondary`'s, for the same class of problem and now a
        second instance of it: sorting the palette for real can leave the
        anchor on the number it was already on while the colour that number
        names has moved, and the early return would then leave the readout
        naming the old RGB.
        """
        if self._palette is None or not 0 <= index < len(self._palette):
            return
        if self._marked != (index,):
            self._marked = (index,)
            self.marked.emit(self._marked)
        if index == self._selected and not force:
            self.update()
            return
        self._selected = index
        self.selected.emit(index)
        self.update()

    def set_secondary(self, index: int, *, force: bool = False) -> None:
        """`set_selected` for the right button's entry.

        `force` is for the seeded default, which has to repaint and announce
        itself even when the number is unchanged: a fresh document whose first
        transparent entry happens to match the last document's would otherwise
        leave the mark where the previous palette put it, un-redrawn, on a grid
        that now means something else.
        """
        if self._palette is None or not 0 <= index < len(self._palette):
            return
        if index == self._secondary and not force:
            return
        self._secondary = index
        self.secondary.emit(index)
        self.update()

    @property
    def palette_entries(self):
        return self._palette

    def rows(self) -> int:
        if self._palette is None:
            return 0
        return (len(self._palette) + COLUMNS - 1) // COLUMNS

    def swatch_size(self) -> int:
        return max(MIN_SWATCH, self.width() // COLUMNS)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self.rows() * max(MIN_SWATCH, width // COLUMNS)

    def sizeHint(self) -> QSize:
        """**Deliberately independent of `self.width()`.**

        A size hint that reads the widget's own current size feeds each layout
        pass into the next, and the widget ratchets outwards every time
        anything triggers a re-layout. `heightForWidth` above is where the
        width dependency belongs.
        """
        return QSize(COLUMNS * MIN_SWATCH, self.rows() * MIN_SWATCH)

    def minimumSizeHint(self) -> QSize:
        return QSize(COLUMNS * MIN_SWATCH, self.rows() * MIN_SWATCH)

    def index_at(self, x: int, y: int) -> int:
        """The palette index at a widget position, or -1 if there is none."""
        if self._palette is None:
            return -1
        size = self.swatch_size()
        column, row = x // size, y // size
        if not 0 <= column < COLUMNS or row < 0:
            return -1
        position = row * COLUMNS + column
        # The lower bound is not redundant with the guards above: `_order` is
        # numpy, so a negative position indexes from the end and hands back a
        # real, wrong index instead of raising.
        if not 0 <= position < len(self._order):
            return -1
        return int(self._order[position])

    def mousePressEvent(self, event) -> None:
        index = self.index_at(event.pos().x(), event.pos().y())
        if index >= 0:
            if event.button() == Qt.RightButton:
                self.set_secondary(index)
            elif event.modifiers() & Qt.ShiftModifier:
                self._extend_marked_run(index)
            elif event.modifiers() & Qt.ControlModifier:
                self._toggle_marked(index)
            else:
                self.set_selected(index)
        super().mousePressEvent(event)

    def _extend_marked_run(self, index: int) -> None:
        """Shift-click: mark every swatch between the anchor and `index`.

        The run is contiguous in *display position*, not in raw index, so it
        is the run the user is actually looking at under whatever sort mode
        is active. The anchor does not move.
        """
        anchor_position = int(self._place[self._selected])
        target_position = int(self._place[index])
        low, high = sorted((anchor_position, target_position))
        marked = tuple(sorted(int(self._order[p]) for p in range(low, high + 1)))
        if marked != self._marked:
            self._marked = marked
            self.marked.emit(self._marked)
            self.update()

    def _toggle_marked(self, index: int) -> None:
        """Ctrl-click: add or remove one index from the marked run.

        The anchor stays marked permanently (see `set_selected`'s docstring),
        so toggling it is a no-op rather than an error: nothing about a
        Ctrl-click on the anchor is a mistake, it just has nothing to do.
        """
        if index == self._selected:
            return
        if index in self._marked:
            marked = tuple(i for i in self._marked if i != index)
        else:
            marked = tuple(sorted((*self._marked, index)))
        if marked != self._marked:
            self._marked = marked
            self.marked.emit(self._marked)
            self.update()

    def mouseDoubleClickEvent(self, event) -> None:
        """The left button only, and that is load-bearing rather than tidy.

        `activated` means "edit this entry", and the command it reaches reads
        the *primary* selection rather than the index emitted here: it has to,
        because Return and the keybind editor reach the same command with no
        index to hand it. A right-double-click therefore sets the secondary
        entry on its press and would then open the editor on the primary one:
        recolouring a swatch the user did not click, silently.
        """
        if event.button() != Qt.LeftButton:
            super().mouseDoubleClickEvent(event)
            return
        index = self.index_at(event.pos().x(), event.pos().y())
        if index >= 0:
            self.set_selected(index)
            self.activated.emit(index)
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event) -> None:
        """Arrow keys walk the grid; Return edits the entry.

        The grid is two-dimensional on screen and one-dimensional in the
        model, so left and right step by one and up and down step by a row,
        which is what someone looking at sixteen columns expects.

        The step is taken in *position* space, so the arrows walk the grid the
        user is looking at rather than the file's order under a sort mode.
        """
        steps = {
            Qt.Key_Left: -1,
            Qt.Key_Right: 1,
            Qt.Key_Up: -COLUMNS,
            Qt.Key_Down: COLUMNS,
        }
        if event.key() in steps:
            if len(self._place) > self._selected:
                position = int(self._place[self._selected]) + steps[event.key()]
                # Bounds-checked before the lookup, not after: a negative
                # position is legal numpy and returns an index from the far
                # end, so an Up from the top row would wrap to the bottom.
                if 0 <= position < len(self._order):
                    self.set_selected(int(self._order[position]))
            event.accept()
            return
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and self._palette is not None:
            self.activated.emit(self._selected)
            event.accept()
            return
        super().keyPressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        index = self.index_at(event.pos().x(), event.pos().y())
        if index != self._hover:
            self._hover = index
            self.hovered.emit(index)
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        if self._hover != -1:
            self._hover = -1
            self.hovered.emit(-1)
            self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:
        if self._palette is None:
            return
        painter = QPainter(self)
        size = self.swatch_size()
        transparent = set(self._palette.transparent_indices)
        marked = set(self._marked)
        entries = self._palette.entries

        # Walks position -> order -> index, the same direction `index_at`
        # does, so paint and hit-testing cannot disagree on a sign error. Every
        # mark below still compares against the real index.
        for position in range(len(self._order)):
            index = int(self._order[position])
            column, row = position % COLUMNS, position // COLUMNS
            rect = QRect(column * size, row * size, size, size)
            red, green, blue, alpha = (int(v) for v in entries[index])
            painter.fillRect(rect, QColor(red, green, blue))

            if index in transparent:
                # A cross, not a checkerboard: at this size a checker pattern
                # is indistinguishable from a mid-tone.
                painter.setPen(QPen(TRANSPARENT_MARK, 1))
                painter.drawLine(rect.topLeft(), rect.bottomRight())
                painter.drawLine(rect.topRight(), rect.bottomLeft())
            elif alpha != 255:
                painter.setPen(QPen(TRANSPARENT_MARK, 1))
                painter.drawLine(rect.bottomLeft(), rect.topRight())

            if index in marked:
                # Drawn before the anchor's own two-ring mark, which is what
                # keeps that ring visible on top rather than painted under it.
                painter.setPen(QPen(MARKED_BORDER, 1))
                painter.drawRect(rect.adjusted(0, 0, -1, -1))

            if index == self._hover:
                painter.setPen(QPen(HOVER_RING, 1))
                painter.drawRect(rect.adjusted(0, 0, -1, -1))

            if index == self._selected:
                # Two rings, dark outside light. A single ring of either colour
                # vanishes against a swatch close to it, and a palette is by
                # construction a set of colours covering the whole range.
                painter.setPen(QPen(SELECTION_OUTER, 1))
                painter.drawRect(rect.adjusted(0, 0, -1, -1))
                painter.setPen(QPen(SELECTION_INNER, 1))
                painter.drawRect(rect.adjusted(1, 1, -2, -2))

            if index == self._secondary:
                # Last, and inside both rings: the two indices can land on one
                # swatch, and a mark drawn under the selection ring would be a
                # mark nobody can see on exactly the entry it matters for.
                self._draw_secondary_bracket(painter, rect, size)
        painter.end()

    @staticmethod
    def _draw_secondary_bracket(painter, rect: QRect, size: int) -> None:
        leg = max(MIN_SECONDARY_LEG, int(size * SECONDARY_LEG_FRACTION))
        for colour, inset in ((SECONDARY_OUTER, 2), (SECONDARY_INNER, 3)):
            # Clamped so a swatch at the minimum edge cannot draw a leg out of
            # its own cell and into the neighbour's.
            reach = min(leg, size - inset - 1)
            if reach < 1:
                continue
            corner_x, corner_y = rect.right() - inset, rect.bottom() - inset
            painter.setPen(QPen(colour, 1))
            painter.drawLine(corner_x - reach, corner_y, corner_x, corner_y)
            painter.drawLine(corner_x, corner_y - reach, corner_x, corner_y)


class PaletteScrollArea(ContentSizedScrollArea):
    """A content-sized scroll area with the palette grid's row floor.

    Public (not `_`-prefixed) because `ui/palette_dialogs.py`'s Load Palette
    preview wraps a `PaletteStrip` the same way this panel does and for the
    same reason: without it, a strip forced to a fixed size cannot compress
    when the dialog is resized smaller than that, and the layout overlaps
    instead of scrolling. The `sizeHint` it inherits is what stops the strip's
    grid from staying at a first-pass guess of near zero.
    """

    def resizeEvent(self, event) -> None:
        """Keep the `MIN_VISIBLE_ROWS` floor in the swatch size this width
        actually produces, not the narrowest one possible.

        The strip's swatch edge grows with width (`swatch_size()`), so "four
        rows" is a different pixel count at every dock width: a floor fixed
        to `MIN_SWATCH` only guarantees four rows at the *narrowest* swatch,
        and undershoots everywhere wider. Recomputed on every resize because
        that is the only event that can change which width answer applies.
        """
        super().resizeEvent(event)
        widget = self.widget()
        if widget is not None:
            edge = max(MIN_SWATCH, self.viewport().width() // COLUMNS)
            self.setMinimumHeight(MIN_VISIBLE_ROWS * edge)


class PalettePanel(QWidget):
    """The palette viewer and the pencil's colour source. Never owns a
    document; receives one."""

    #: Declared and **still unemitted**, so the window can wire both panels
    #: the same way. It stays that way on purpose: this panel's edits are
    #: `QAction`s the window owns, so the window already knows when one runs
    #: and refreshes itself. It would start firing if the panel ever grew an
    #: edit of its own.
    document_changed = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)

        self._document = None
        # Whether the last `set_document` had a palette to show. Half of the
        # guard on seeding the secondary entry. See `set_document`.
        self._had_palette = False

        self.strip = PaletteStrip()
        self.strip.setToolTip(
            "Click a swatch to set the entry the tools paint with; right-click "
            "one to set the entry the right button paints with. Shift-click or "
            "Ctrl-click marks swatches; double-click edits an entry."
        )
        self.strip.hovered.connect(self._on_hover)
        # The readout serves both: hovering previews an entry, selecting pins
        # one. Two labels for the two would double the dock's text width for
        # no information the one label cannot carry.
        self.strip.selected.connect(self._on_hover)

        # **A scroll area, not the strip added directly.** The strip draws a
        # full 16x16 grid at its natural size regardless of how much height
        # the dock is actually given. Without this, a dock squeezed shorter
        # than that just clips the bottom rows off-widget with nothing able
        # to reach them. `QScrollArea` keeps its own minimum small (it does
        # not inherit the strip's), so this adds a scrollbar as a fallback
        # rather than raising what the dock demands by default.
        self.strip_scroll = PaletteScrollArea()
        self.strip_scroll.setWidgetResizable(True)
        self.strip_scroll.setWidget(self.strip)
        self.strip_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.strip_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        # **A floor of `MIN_VISIBLE_ROWS` rows, not `QScrollArea`'s own
        # default minimum.** `QScrollArea.minimumSizeHint()` reserves room
        # for a viewport plus frame even with no content and both scrollbars
        # off, about 70px measured, and a bare `QWidget` in the same spot
        # contributes 0px when the panel has no document open, an
        # unconditional floor that would push the whole window's minimum
        # height up by that much regardless of whether anything needs
        # scrolling. An explicit minimum overrides it in the surrounding
        # layout's minimum-size math, so this sets a *chosen* floor instead:
        # small enough not to inflate the window's own minimum size, tall
        # enough that a squeeze-then-regrow of the main window never leaves
        # fewer than four rows reachable without scrolling. Regrowing does
        # not restore a dock's prior height on its own; `QMainWindow`'s
        # dock-splitter geometry decides that, not this layout, and it does
        # not give the space back proportionally on its own.
        #
        # Set once here at the narrowest possible swatch, purely so the
        # floor is never briefly absent before the first `resizeEvent`;
        # `PaletteScrollArea.resizeEvent` is what keeps it correct for
        # whatever width the dock actually has, which the swatch edge scales
        # with.
        self.strip_scroll.setMinimumHeight(MIN_VISIBLE_ROWS * MIN_SWATCH)

        self.readout = QLabel()
        self.readout.setTextInteractionFlags(Qt.TextSelectableByMouse)
        # **Ignored horizontally, so its text cannot widen the dock.** This
        # label is empty until the cursor is over a swatch and then gains
        # twenty-odd characters, and a label contributes its text width to the
        # layout's minimum, so without this, moving the mouse across the
        # palette pushes the whole dock wider, and it never comes back.
        self.readout.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.note = QLabel()
        self.note.setWordWrap(True)

        #: Exchanges the two entries. **A button here rather than the key
        #: alone**, and it is not decoration: the Colours panel's own Swap
        #: button is the pair's only visible control, and that panel is not
        #: even the page this dock shows on an indexed document, so without
        #: this the swap exists only as an unlabelled key on the one document
        #: kind the command was added for.
        #:
        #: The window gives it the command as its *default action*, which is
        #: what keeps one enabled state rather than two: the button follows the
        #: `QAction` instead of the panel deciding separately when a swap is
        #: possible. Inert until it is given one, which is the honest state for
        #: a panel nobody has wired to a window.
        self.swap_button = QToolButton()
        self.swap_button.setText("Swap")
        self.swap_button.setToolButtonStyle(Qt.ToolButtonTextOnly)

        self.load_button = QToolButton()
        self.load_button.setText("Load...")
        self.load_button.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.load_button.setEnabled(False)

        #: Holds the window's Recolour Entries command, on a row of its own:
        #: the first row has no width left for it at the default window size.
        self.recolour_button = QToolButton()
        self.recolour_button.setText("Recolour...")
        self.recolour_button.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.recolour_button.setEnabled(False)

        #: The per-image sort override. **A button, not a right-click context
        #: menu on the grid**: a right-click there already sets the second
        #: entry (long before this feature existed, "the gesture
        #: the whole feature hangs off"), and popping a menu on top of that
        #: gesture would fire on every ordinary use of it, not just the rare
        #: one meant to change the sort.
        self.sort_button = QToolButton()
        self.sort_button.setText("Sort")
        self.sort_button.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.sort_button.setPopupMode(QToolButton.InstantPopup)
        self.sort_button.setToolTip(
            "Change how this image's palette view is sorted. Display only: "
            "never touches the file, and does not change the default new "
            "images open in."
        )
        sort_menu = QMenu(self.sort_button)
        sort_group = QActionGroup(self)
        sort_group.setExclusive(True)
        #: Mode to its checkable action, so `_sync_sort_menu` can tick the
        #: right one without rebuilding the group on every popup.
        self._sort_mode_actions: dict[str, QAction] = {}
        for number, group in enumerate(PALETTE_ORDER_GROUPS):
            if number:
                sort_menu.addSeparator()
            for mode, text in group:
                action = QAction(text, self, checkable=True)
                action.setStatusTip(
                    f"Sort this image's palette view by {chain_phrase(mode)} "
                    "(display only)."
                )
                action.triggered.connect(
                    lambda _checked=False, target=mode: self.set_sort_mode(target)
                )
                sort_group.addAction(action)
                sort_menu.addAction(action)
                self._sort_mode_actions[mode] = action
        # Synced on every show rather than only when `set_sort_mode` runs:
        # the persisted default can move this grid too (a new document
        # opening, or the View menu's own default changing), and neither of
        # those calls this menu at all.
        sort_menu.aboutToShow.connect(self._sync_sort_menu)
        self.sort_button.setMenu(sort_menu)

        button_row = QHBoxLayout()
        button_row.addWidget(self.swap_button)
        button_row.addWidget(self.sort_button)
        button_row.addWidget(self.load_button)
        button_row.addStretch(1)
        second_row = QHBoxLayout()
        second_row.addWidget(self.recolour_button)
        second_row.addStretch(1)

        body = QVBoxLayout()
        # Stretch 1, and no trailing `addStretch` competing for the same
        # surplus: the grid is what should grow into extra dock height, not
        # blank space below the note. `QScrollArea.sizeHint()` cannot be
        # trusted for the *baseline* ask (see `PaletteScrollArea`), but
        # stretch-based distribution hands this item the surplus outright
        # rather than relying on that baseline once there is more than one
        # stretched item to divide leftover space between.
        body.addWidget(self.strip_scroll, 1)
        body.addWidget(self.readout)
        body.addLayout(button_row)
        body.addLayout(second_row)
        body.addWidget(self.note)

        self.setLayout(body)

        self.set_document(None)

    @property
    def selected_index(self) -> int:
        return self.strip.selected_index

    @property
    def secondary_index(self) -> int:
        return self.strip.secondary_index

    @property
    def document(self):
        return self._document

    @property
    def sort_mode(self) -> str:
        return self.strip.sort_mode

    def set_sort_mode(self, mode: str) -> None:
        """Reorder the grid for the current image only. Display only.

        Delegates to the strip and then refreshes the note, which is the only
        other place the mode is said out loud: without the second call, the
        grid reorders while the note still names the previous mode.
        """
        self.strip.set_sort_mode(mode)
        self._refresh_note()

    def set_document(self, document) -> None:
        """Show `document`'s palette, or the relevant empty state.

        Two different empty states, and conflating them would be a lie: no
        image open at all, versus a truecolour image which genuinely has no
        palette rather than an unloaded one.

        **The secondary entry is seeded only on a palette this panel has not
        shown before**, and neither obvious identity test answers that on its
        own. Converting to indexed mutates the *same* `Document` in place, so a
        document check alone would skip the seed on the commonest way an
        indexed image comes into being here; recolouring an entry builds a
        *new* `Palette`, so a palette check alone would re-seed on exactly the
        refresh the guard exists to survive. Both together do answer it.
        """
        previous = self._document
        self._document = document
        palette = None if document is None else document.palette
        self.strip.set_palette(palette)
        if palette is not None and (document is not previous or not self._had_palette):
            # The first transparent entry, so a right-drag means "back to
            # transparent" before the user has chosen anything, which is the
            # sprite edit this program exists for. Forced, because the number
            # may match what a different palette left behind.
            transparent = palette.transparent_indices
            self.strip.set_secondary(transparent[0] if transparent else 0, force=True)
            # A marked run has no honest meaning carried over from a different
            # document, even when every index in it happens to still be in
            # range. `set_selected` with the same index still collapses it:
            # it only skips the anchor move, not the mark reset.
            self.strip.set_selected(self.strip.selected_index)
        self._had_palette = palette is not None
        self.readout.setText("")
        # With no palette, suppress the menu entirely rather than showing
        # a column of disabled items.
        self.sort_button.setEnabled(palette is not None)
        self._refresh_note()

    def _sync_sort_menu(self) -> None:
        """Tick the action for the mode the grid is actually showing.

        Run every time the menu is about to open rather than only from
        `set_sort_mode`: the grid can also move from a document swap or the
        View menu's own default, neither of which calls this menu at all.
        """
        action = self._sort_mode_actions.get(self.strip.sort_mode)
        if action is not None:
            action.setChecked(True)

    def _refresh_note(self) -> None:
        """Rebuild the note label from the current document and sort mode.

        Called by `set_document` and `set_sort_mode` both, which is what
        keeps the note and the grid from disagreeing about which mode is
        showing.
        """
        document = self._document
        palette = None if document is None else document.palette
        if document is None:
            self.note.setText("No image open.")
        elif palette is None:
            self.note.setText(
                "This is a truecolour image, so it has no palette. Its colours "
                "live in the pixels."
            )
        else:
            transparent = palette.transparent_indices
            summary = f"{len(palette)} colours"
            if transparent:
                marked = ", ".join(str(i) for i in transparent)
                summary += f" - transparent: {marked}"
            elif document.kind is PixelKind.INDEX8:
                summary += " - none transparent"
            mode = self.strip.sort_mode
            # Nothing appended in Index mode: absence means the file's real
            # order, so a sorted mode is the only one worth naming.
            if mode != DEFAULT_SORT_MODE:
                summary += f" - sorted by {order_phrase(mode)} (display only)"
            # The right button's entry has no control of its own, so the panel
            # is where the gesture has to be said out loud.
            summary += "\nRight-click a swatch to set the second entry."
            self.note.setText(summary)

    def _on_hover(self, index: int) -> None:
        palette = self.strip.palette_entries
        if index < 0 or palette is None:
            self.readout.setText("")
            return
        red, green, blue, alpha = (int(v) for v in palette.entries[index])
        self.readout.setText(
            f"{index}  #{red:02X}{green:02X}{blue:02X}  "
            f"rgba({red}, {green}, {blue}, {alpha})"
        )
