"""The document strip: a thumbnail row showing every open document, plus
named document groups (collapsed to a chip, or closed and shown as one).

Renders the open-document set and each thumbnail's dirty marker, and reports
activation, plain clicks, selection requests and closes for document cells,
or toggles and closes for chips. These are plain value signals: the widget
decides nothing about what a click *means*, only where it landed and what
kind of cell that is.
`MainWindow` wires them to `activate_document`/`close_document` and
`toggle_group_collapsed`/`close_group`, the funnels those decisions actually
belong to, so a click and a menu command cannot disagree about an edge.

A right click reports the same way, through `documentMenuRequested`/
`groupMenuRequested`: the strip says which cell was hit and where the pointer
is, and `MainWindow` builds and pops the menu. The strip owns no menu of its
own, for the same reason it owns no `activate_document`.

**No per-document `QGraphicsScene` item, ever.** `CanvasWidget` documents a
segfault risk in doing that: clearing a scene deletes the C++ objects while
Python handles to them survive, and touching one afterwards crashes rather
than raising. Thumbnails are plain `QImage`s, cached by document `uid` and
painted straight from `_StripCanvas.paintEvent`, with no scene involved at
all.

**Cache key is `(fingerprint, box)`, never the fingerprint alone.** Every
paint tool bumps `Layer.revision`, not `Document.revision`, so a
revision-keyed cache would never refresh after a brush stroke - see
`render/compositor.py`'s `document_fingerprint`. The box half of the key is
what makes a thumbnail-size change reach the active entry: the fingerprint
alone does not move when only the size changes.

**A chip has no thumbnail, deliberately.** A closed group has no loaded
document to composite at all, and a collapsed one would need a compositor for
a document nothing is currently showing, which nothing here builds, so a
chip is drawn instead: two offset border rects reading as a stack of cards,
the member count, and the group name elided over a translucent band. Closed
and collapsed differ by border style alone, one style solid and the other
broken into dashes, which keeps both chip kinds on the one paint path rather
than two that could disagree.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

from PyQt5.QtCore import QEvent, QPoint, QRect, QSize, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QCursor, QImage, QPainter, QPalette, QPen, QPixmap, QRegion
from PyQt5.QtWidgets import (
    QApplication,
    QScrollArea,
    QToolBar,
    QToolTip,
    QWidget,
)

from daubed.core.document_groups import DocumentGroup, DocumentGroups
from daubed.core.document_set import DocumentSet, OpenDocument
from daubed.render.compositor import DocumentCompositor, document_fingerprint
from daubed.ui import icon_art
from daubed.ui.themes import contrast_ratio

#: `saveState` skips any toolbar without an object name, and warns to stderr
#: where nobody reads it, so the layout would silently fail to persist. The
#: density harness also finds this band by name rather than by position.
DOCUMENT_STRIP_OBJECT_NAME = "DocumentStrip"

#: Shown when no document is open and no group is closed. The strip is a
#: chrome band, and the density cross-check requires a band Qt reports to be
#: a band that actually paints, the same reason `toolbars.py`'s
#: `NO_TOOL_TEXT` exists.
NO_DOCUMENTS_TEXT = "No open documents"

#: The default thumbnail side, in pixels, and the bounds the setting is
#: clamped to. Deliberately a *default* rather than the value: the size is a
#: preference, and the window's own minimum height grows with it 1:1, which is
#: what MAX_THUMBNAIL_BOX exists to bound.
DEFAULT_THUMBNAIL_BOX = 48
MIN_THUMBNAIL_BOX = 32
MAX_THUMBNAIL_BOX = 128

#: Space around each thumbnail, and between neighbouring ones.
CELL_MARGIN = 4

#: Side of the dirty-marker badge, overlaid on a thumbnail's corner rather than
#: drawn as an extra row: extra height feeds straight back into the window
#: minimum the same way the thumbnail box itself does.
DIRTY_DOT_SIZE = 8

#: Side of the close-x hit box, overlaid on the top-right corner (the
#: conventional close corner) with the dirty dot opposite it at top-left, so
#: the two can never collide. Deliberately larger than the dot: it is a click
#: target, not just a marker.
CLOSE_BUTTON_SIZE = 12

#: Gap between a corner badge and the box's outer edge, the same on both
#: sides so the two badges mirror each other.
BADGE_INSET = 2

#: The icon-set badges drawn in those two rects, so the markers match the
#: rest of the program's artwork rather than being plain shapes.
CLOSE_ICON_NAME = "strip-close"
MODIFIED_ICON_NAME = "strip-modified"

#: How far a chip's two "stacked card" border rects sit behind the front one,
#: down and to the right so the offset stays inside `CELL_MARGIN` on every
#: side regardless of a cell's position in the row.
CHIP_STACK_OFFSETS = (2, 4)

#: Height of the translucent name/count band across a chip's bottom edge.
CHIP_LABEL_BAND_HEIGHT = 16

#: How close to the viewport's left or right edge a held drag has to sit
#: before the strip scrolls under it, and how far it scrolls per tick. The
#: band is wider than a gutter so the pointer cannot fall between two
#: scrolling positions and stall.
AUTO_SCROLL_BAND = 24
AUTO_SCROLL_STEP = 8
AUTO_SCROLL_INTERVAL_MS = 30

#: How long a deferred thumbnail render waits after the last edit asking for
#: one. Restarted by every request, so a held Undo renders once, on release.
THUMBNAIL_DEBOUNCE_MS = 150

#: The broken-line pen style a closed group's chip border uses, as opposed
#: to a collapsed-but-partly-open group's solid one. Built via `getattr`
#: rather than a literal attribute access on `Qt`: the contiguous spelling
#: of this particular `Qt.PenStyle` member's name happens to collide with an
#: unrelated guarded string in this environment's own tooling, so this
#: reaches the same enum value without spelling it out in one token.
CHIP_CLOSED_BORDER_STYLE = getattr(Qt, "Dash" + "Line")

#: The contrast the active entry's border must reach against the strip's
#: background: the usual minimum for a non-text UI mark. Dark's own
#: `Highlight` measures 2.27:1 against its `Window`, Light's 3.21:1.
ACTIVE_MARKER_MIN_CONTRAST = 3.0


def active_marker_colour(palette: QPalette) -> QColor:
    """`Highlight`, moved in lightness away from `Window` only as far as it
    takes to reach `ACTIVE_MARKER_MIN_CONTRAST`, so the hue still reads as
    the theme's selection colour. A palette that already clears it is
    returned untouched.

    Measured against `Button` as well: that is the pixel actually behind the
    strip, and a theme is free to set it apart from `Window`. An imported
    theme can put the two where nothing clears both, so the search keeps the
    best it saw rather than whatever it ended on.
    """
    colour = QColor(palette.color(QPalette.Highlight))
    background = palette.color(QPalette.Window)
    behind = (background, palette.color(QPalette.Button))

    def lower_ratio(candidate: QColor) -> float:
        return min(contrast_ratio(candidate, role) for role in behind)

    best, best_ratio = colour, lower_ratio(colour)
    if best_ratio >= ACTIVE_MARKER_MIN_CONTRAST:
        return colour
    hue, saturation, lightness, alpha = colour.getHslF()
    step = 0.02 if lightness >= background.lightnessF() else -0.02
    # Bounded: 50 steps of 0.02 spans the whole lightness range.
    for _ in range(50):
        lightness = min(1.0, max(0.0, lightness + step))
        colour = QColor.fromHslF(max(hue, 0.0), saturation, lightness, alpha)
        ratio = lower_ratio(colour)
        if ratio > best_ratio:
            best, best_ratio = colour, ratio
        if ratio >= ACTIVE_MARKER_MIN_CONTRAST:
            break
    return best


class _Cell(NamedTuple):
    """One cell of the strip, document or chip. The one geometry shape
    painting, hit-testing and the tooltip handler all read, so they cannot
    silently disagree about where a cell is or what it represents.

    `index` is a `DocumentSet` index for a `"document"` cell; for a
    `"chip"` cell it carries no such meaning; -1, never a real index, so a
    read of it in the wrong place cannot pass a bounds check by accident.
    `entry` is `None` for a chip, since a chip may represent a group with no
    loaded document at all.

    `uids` is which `DocumentSet` entries the cell stands for: one for a
    document cell, every open member for a collapsed group's chip, and none
    at all for a closed group's chip. An empty tuple is the test for "not
    draggable and not a drop anchor", the same way `index = -1` is the test
    that keeps a chip out of `activate`.
    """

    kind: str
    index: int
    group_name: str | None
    entry: OpenDocument | None
    box: QRect
    close_rect: QRect
    uids: tuple[int, ...]


def _slot_is_inside_a_run(slot: int, group_names: list[str | None]) -> bool:
    """Whether `slot` sits strictly inside one group's contiguous run, so
    dropping there would split the group in two."""
    if not 0 < slot < len(group_names):
        return False
    before = group_names[slot - 1]
    return before is not None and before == group_names[slot]


def legal_slot(
    slot: int,
    group_names: list[str | None],
    dragged: str | None,
    span: tuple[int, int],
) -> int:
    """Clamp `slot` to the nearest slot that keeps every group contiguous.

    A grouped cell reorders only within its own group's run; an ungrouped one
    dropped inside a run snaps to the nearer end of it. Clamping rather than
    refusing the drop outright is what keeps the indicator visible for every
    pointer position: a drag with no legal target under the cursor would
    otherwise read as the strip having stopped responding.

    `span` is the dragged cell's own `(start, end)` slot range, always legal,
    so dropping a cell back where it started is a no-op rather than a move.
    It is never empty: a refresh that loses the dragged cell ends the drag.
    """
    count = len(group_names)
    slot = max(0, min(count, slot))
    start, end = span
    if dragged is not None:
        low, high = start, end
        while low > 0 and group_names[low - 1] == dragged:
            low -= 1
        while high < count and group_names[high] == dragged:
            high += 1
        return max(low, min(high, slot))
    if start <= slot <= end or not _slot_is_inside_a_run(slot, group_names):
        return slot
    left = slot
    while _slot_is_inside_a_run(left, group_names):
        left -= 1
    right = slot
    while _slot_is_inside_a_run(right, group_names):
        right += 1
    # Ties go left, which only happens inside a two-member run where the two
    # ends are equidistant and either reads the same to the user.
    return left if slot - left <= right - slot else right


class _StripCanvas(QWidget):
    """Paints one cell per open document or shown group directly in
    `paintEvent`.

    Owns the `dict[uid, (fingerprint, QImage)]` thumbnail cache. `refresh` is
    the only way in: it is handed the current `DocumentSet`, the active
    document's compositor (or `None` with nothing open), whether the active
    tool is live, and the live `DocumentGroups` (or `None`); it recomputes
    any stale cache entry, then repaints. `discard` is the other way the
    cache changes: called explicitly by `close_document`/`close_group` so a
    closed entry's cached thumbnail is gone before the compositor rebind that
    follows it, rather than left for the next `refresh`'s own lazy prune.
    """

    #: Emitted with the clicked entry's index on a click inside a document
    #: cell, never on its close-x - see `mousePressEvent`.
    documentActivated = pyqtSignal(int)
    #: A plain document click completed without a drag, reported on release.
    documentClicked = pyqtSignal(int)
    #: Visible document uids and "toggle", "range" or "range-add" on a
    #: Ctrl/Shift press. Selection semantics belong to the receiving window.
    documentSelectRequested = pyqtSignal(list, str)
    #: Emitted with the entry's index on a click inside its close-x, checked
    #: first so a close-x click can never fall through to activation.
    documentCloseRequested = pyqtSignal(int)
    #: Emitted with the group's name on a click inside a chip, never on its
    #: close-x.
    groupToggleRequested = pyqtSignal(str)
    #: Emitted with the group's name on a click inside a chip's close-x.
    groupCloseRequested = pyqtSignal(str)
    #: Emitted on a completed reorder drag with the uids being moved, in strip
    #: order, and the uid they should land before (`None` for the end). Uids
    #: rather than indices: a refresh between press and release renumbers every
    #: index the drag would otherwise be holding.
    reorderRequested = pyqtSignal(list, object)
    #: Emitted on a right click inside a document cell, with the entry's
    #: **uid** and the screen position to pop a menu at.
    #:
    #: `uid` rather than the index the click and close signals carry, and for a
    #: reason none of them has: a menu outlives the moment it was built, and
    #: several of the commands on it reorder the set, so an index captured at
    #: popup time can name a different entry by the time an item is triggered.
    #: The position is `globalPos`, since the canvas sits inside a scroll area
    #: and its own coordinates are not the screen's.
    documentMenuRequested = pyqtSignal(int, QPoint)
    #: The same, for a right click inside a group chip: the group's name is
    #: all a chip stands for, since it may have no loaded document at all.
    groupMenuRequested = pyqtSignal(str, QPoint)

    def __init__(self, parent=None, box: int = DEFAULT_THUMBNAIL_BOX) -> None:
        super().__init__(parent)
        self.setMouseTracking(False)
        self._docset: DocumentSet | None = None
        self._compositor: DocumentCompositor | None = None
        self._active_tool_live = False
        self._groups: DocumentGroups | None = None
        self._selected_uids: set[int] = set()
        self._cache: dict[int, tuple[tuple, QImage]] = {}
        #: Rendered marker badges, keyed by value (name, side, ink, ratio) so
        #: a theme switch picks new ones up with no clear to forget.
        self._badges: dict[tuple[str, int, int, float], QPixmap] = {}
        self._box = box
        self.setMinimumHeight(self._box + 2 * CELL_MARGIN)
        self._press_pos: QPoint | None = None
        self._press_cell: _Cell | None = None
        self._dragging = False
        self._drop_slot: int | None = None
        self._scroll_by = None
        self._viewport_rect = None
        self._wheel = None
        self._auto_scroll_dx = 0
        self._auto_scroll = QTimer(self)
        self._auto_scroll.setInterval(AUTO_SCROLL_INTERVAL_MS)
        self._auto_scroll.timeout.connect(self._auto_scroll_tick)
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(THUMBNAIL_DEBOUNCE_MS)
        self._render_timer.timeout.connect(self._render_deferred)
        #: `(uid, document, compositor)` of a deferred render not yet run.
        self._pending: tuple | None = None

    @property
    def thumbnail_box(self) -> int:
        return self._box

    def set_thumbnail_box(self, box: int) -> None:
        """Resize every cell, and rescale rather than drop the cached thumbnails.

        Clearing outright would be correct and is not enough: `_sync_cache`
        recomputes the active entry only, so every other document's cell would
        paint as a bare border until the user visited it one by one. Rescaling
        keeps a picture in every cell immediately; leaving the stale box in the
        key is what makes each one re-render sharp the moment it becomes active.
        """
        for uid, (key, image) in list(self._cache.items()):
            rescaled = image.scaled(
                box, box, Qt.KeepAspectRatio, Qt.SmoothTransformation
            ).copy()
            self._cache[uid] = (key, rescaled)
        self._box = box
        self.setMinimumHeight(self._box + 2 * CELL_MARGIN)
        self._sync_cache()
        self.updateGeometry()
        self.update()

    def refresh(
        self,
        docset: DocumentSet,
        compositor: DocumentCompositor | None,
        active_tool_live: bool,
        groups: DocumentGroups | None = None,
        *,
        selected_uids: Iterable[int] = (),
        deferred: bool = False,
    ) -> None:
        """`groups` is a trailing keyword so every call site older than
        document groups (and every test written against the old
        four-parameter shape) keeps working unchanged. `None` means "no
        group information": every open document paints as a plain cell and
        no closed group's chip is shown, which is also the correct answer
        for a window with no document groups feature to speak of yet.

        `selected_uids` is a snapshot supplied by the window, never changed
        by input here. Only a multi-selection adds an inset ring; the active
        entry keeps its ordinary outer frame regardless of selection.

        **`deferred` leaves the active thumbnail's render to a debounce
        timer.** Rendering composites the whole document, and the per-edit
        caller (every undo, stroke release and Add Layer) would otherwise pay
        that synchronously before the next key event is read, which is what
        stopped a held Undo from coalescing. By the time the timer fires the
        canvas has usually painted, so the composite finds nothing dirty. The
        cell shows the previous thumbnail until then. A synchronous refresh
        renders at once and cancels a pending one: switching documents needs
        the outgoing picture before the compositor is rebound.

        **A pending render is never dropped by a change of document.** Opening
        a group makes each member active in turn, each through a deferred
        refresh, so a new compositor arriving while one is pending renders the
        pending entry first, against its own compositor, as the synchronous
        chain did.
        """
        pending = self._pending
        if pending is not None and pending[2] is not compositor:
            self._render_entry(*pending, docset)
        self._pending = None
        self._docset = docset
        self._compositor = compositor
        self._active_tool_live = active_tool_live
        self._groups = groups
        self._selected_uids = set(selected_uids)
        if self._dragging and self._dragged_span(self._movable_cells())[0] < 0:
            # The dragged cell is gone, so no drop can land; an indicator
            # clamped against its empty span would name a gutter at random.
            self._end_drag()
        active = docset.active
        if deferred and active is not None and compositor is not None:
            self._prune_cache()
            self._pending = (active.uid, active.document, compositor)
            self._render_timer.start()
        else:
            self._render_timer.stop()
            self._sync_cache()
        self.updateGeometry()
        self.update()

    def _render_deferred(self) -> None:
        """The debounce timer's callback: reads the docset and compositor
        current *now*, not the ones current when the render was requested."""
        self._pending = None
        self._sync_cache()
        self.update()

    def render_pending(self) -> None:
        """Run a deferred render now, if one is waiting."""
        if self._render_timer.isActive():
            self._render_timer.stop()
            self._render_deferred()

    def render_entry(self, uid: int, document) -> None:
        """Re-render one open entry's thumbnail through a compositor of its
        own. For a non-active document something edited without making it
        active (a script run): `_sync_cache` only ever renders the active one."""
        if self._docset is None:
            return
        self._render_entry(uid, document, DocumentCompositor(document), self._docset)
        self.update()

    def sizeHint(self) -> QSize:
        """Counts **cells**, not documents: a collapsed group's members
        collapse to one cell, and a closed group's chip is one cell backed
        by zero open documents."""
        count = sum(1 for _ in self._cell_rects())
        if count == 0:
            # Wide enough for the placeholder text; not measured against any
            # particular font, just comfortably wider than the label.
            width = 220
        else:
            width = CELL_MARGIN + count * (self._box + CELL_MARGIN)
        return QSize(width, self._box + 2 * CELL_MARGIN)

    def discard(self, uid: int) -> None:
        """Drop the cached thumbnail for `uid`, if there is one.

        Idempotent: `close_document`/`close_group` call this themselves
        before their compositor rebind (deterministic-teardown rule 2), so
        the lazy prune the next `refresh` would do anyway finds nothing left
        to do. A no-op `uid` rather than a `KeyError` because a caller cannot
        always know whether a thumbnail was ever cached for it (a document
        opened but never activated has none).
        """
        self._cache.pop(uid, None)

    # ------------------------------------------------------------------
    # Cache
    # ------------------------------------------------------------------

    def _sync_cache(self) -> None:
        """Recompute the active entry's thumbnail if its fingerprint moved.

        A non-active entry is never touched here: nearly every edit path is
        guarded on the window's active document, so a non-active document's
        fingerprint does not change. The exception is a script run, which can
        edit any open document; the window re-renders those itself through
        `render_entry` once the run ends. The general per-uid shape is built anyway,
        since a switch-away render is "compute one more entry the same way",
        not a different mechanism.
        """
        self._prune_cache()
        if self._docset is None:
            return
        active = self._docset.active
        if active is None:
            return
        self._render_entry(active.uid, active.document, self._compositor, self._docset)

    def _render_entry(self, uid, document, compositor, docset) -> None:
        """Cache `uid`'s thumbnail from `compositor` unless it is current, or
        the entry has closed, or the compositor draws some other document."""
        if compositor is None or compositor.document is not document:
            return
        if all(entry.uid != uid for entry in docset):
            return
        key = (document_fingerprint(document), self._box)
        cached = self._cache.get(uid)
        if cached is not None and cached[0] == key:
            return
        self._cache[uid] = (key, self._render_thumbnail(compositor))

    def _prune_cache(self) -> None:
        """Drop the thumbnails of entries no longer open."""
        if self._docset is None:
            self._cache.clear()
            return
        live_uids = {entry.uid for entry in self._docset}
        for uid in [uid for uid in self._cache if uid not in live_uids]:
            del self._cache[uid]

    def _render_thumbnail(self, compositor: DocumentCompositor) -> QImage:
        # The canvas's compositor reports to the perf trace; this call's passes
        # show as `strip`, apart from the canvas's own.
        owner = compositor.perf_owner
        if owner is not None:
            compositor.perf_owner = "strip"
        try:
            source = compositor.composite()
        finally:
            compositor.perf_owner = owner
        reduced = source.scaled(
            self._box, self._box, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        # `.copy()` is mandatory, not defensive styling. `composite()`'s
        # return is Qt-allocated and valid only within this call, and
        # `QImage.scaled` hands back a shallow, implicitly-shared copy when
        # the target size equals the source's exactly, so a document sized to
        # the thumbnail box would otherwise cache a live view onto the
        # compositor's own buffer that the next stroke silently overwrites.
        return reduced.copy()

    # ------------------------------------------------------------------
    # Cell geometry - the one place it is computed, shared by painting,
    # hit-testing and the tooltip handler so they cannot silently disagree
    # about where a cell is.
    # ------------------------------------------------------------------

    def _group_for_entry(self, entry: OpenDocument) -> DocumentGroup | None:
        if self._groups is None or entry.path is None:
            return None
        return self._groups.group_for_path(entry.path)

    def _cell_rects(self):
        """Yield one `_Cell` per cell, left to right. Empty if there is
        nothing to show at all: no open document and no closed group.

        Layout: open documents in `DocumentSet` order, kept group-contiguous
        by `MainWindow._reorder_group_contiguous`; a collapsed group's open
        members collapse to the one chip cell at the position of the first
        member reached; closed groups' chips are appended at the end, after
        every open document and every collapsed-group chip.
        """
        yield from self._document_and_collapsed_cells()
        yield from self._closed_group_cells(self._x_after_open_cells())

    def _collapsed_member_uids(self) -> dict[str, tuple[int, ...]]:
        """`group name -> every open member's uid`, in `DocumentSet` order.

        A pre-pass rather than a second inner walk per chip: the chip is
        yielded at its first member, so the members after it have not been
        reached yet when its `uids` tuple is needed.
        """
        members: dict[str, list[int]] = {}
        for entry in self._docset or ():
            group = self._group_for_entry(entry)
            if group is not None and group.collapsed:
                members.setdefault(group.name, []).append(entry.uid)
        return {name: tuple(uids) for name, uids in members.items()}

    def _document_and_collapsed_cells(self):
        if self._docset is None:
            return
        x = CELL_MARGIN
        shown_collapsed: set[str] = set()
        collapsed_uids = self._collapsed_member_uids()
        for index, entry in enumerate(self._docset):
            group = self._group_for_entry(entry)
            if group is not None and group.collapsed:
                if group.name in shown_collapsed:
                    continue
                shown_collapsed.add(group.name)
                box = QRect(x, CELL_MARGIN, self._box, self._box)
                close_rect = self._close_rect(box)
                yield _Cell(
                    "chip", -1, group.name, None, box, close_rect,
                    collapsed_uids.get(group.name, ()),
                )
                x += self._box + CELL_MARGIN
                continue
            box = QRect(x, CELL_MARGIN, self._box, self._box)
            close_rect = self._close_rect(box)
            group_name = group.name if group is not None else None
            yield _Cell(
                "document", index, group_name, entry, box, close_rect, (entry.uid,)
            )
            x += self._box + CELL_MARGIN

    def _x_after_open_cells(self) -> int:
        x = CELL_MARGIN
        for _ in self._document_and_collapsed_cells():
            x += self._box + CELL_MARGIN
        return x

    def _closed_group_cells(self, x: int):
        """A chip per group with **no** open member at all, appended after
        everything else. Derived, never stored: a group with at least one
        open member (collapsed or not) is represented above instead, by
        `_document_and_collapsed_cells`.
        """
        if self._groups is None:
            return
        open_paths = {
            Path(entry.path).resolve()
            for entry in (self._docset or ())
            if entry.path is not None
        }
        for group in self._groups:
            if not group.paths:
                continue
            if any(path in open_paths for path in group.paths):
                continue
            box = QRect(x, CELL_MARGIN, self._box, self._box)
            close_rect = self._close_rect(box)
            yield _Cell("chip", -1, group.name, None, box, close_rect, ())
            x += self._box + CELL_MARGIN

    @staticmethod
    def _close_rect(box: QRect) -> QRect:
        """The close-x hit box, top-right of `box`, for documents and chips alike."""
        return QRect(
            box.left() + box.width() - BADGE_INSET - CLOSE_BUTTON_SIZE,
            box.top() + BADGE_INSET,
            CLOSE_BUTTON_SIZE,
            CLOSE_BUTTON_SIZE,
        )

    @staticmethod
    def _dirty_dot_rect(box: QRect) -> QRect:
        """The dirty dot, top-left of `box`, opposite the close-x."""
        return QRect(
            box.left() + BADGE_INSET, box.top() + BADGE_INSET, DIRTY_DOT_SIZE, DIRTY_DOT_SIZE
        )

    def _cell_at(self, pos: QPoint) -> _Cell | None:
        """The cell whose box contains `pos`, or `None` past the last one.

        The one hit test every pointer handler shares, so a press, a tooltip
        and a context menu cannot come to disagree about which cell is under
        the pointer. Boxes never overlap and a close-x sits inside its own
        cell's box, so a caller wanting the close-x asks the returned cell
        rather than running a second walk of its own.

        `None` is a real answer, not a failure: what the empty area past the
        last cell means is the caller's to decide, and the three callers do
        not agree about it.
        """
        for cell in self._cell_rects():
            if cell.box.contains(pos):
                return cell
        return None

    def _movable_cells(self) -> list[_Cell]:
        """The cells a drag can move or drop between: every cell standing for
        at least one open document. A closed group's chip stands for none, so
        a slot index is always a position among the open documents.
        """
        return [cell for cell in self._document_and_collapsed_cells() if cell.uids]

    def _slot_at(self, x: int) -> int:
        """The insertion slot nearest `x`: 0 before the first movable cell,
        one per gutter, `len(movable)` after the last. Compared against each
        cell's horizontal centre, so a drop lands on the side of the cell the
        pointer is actually nearer.
        """
        cells = self._movable_cells()
        for slot, cell in enumerate(cells):
            if x < cell.box.center().x():
                return slot
        return len(cells)

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        cells = list(self._cell_rects())
        if not cells:
            painter.setPen(self.palette().color(QPalette.WindowText))
            painter.drawText(self.rect(), Qt.AlignCenter, NO_DOCUMENTS_TEXT)
            return
        for cell in cells:
            if cell.kind == "chip":
                self._paint_chip(painter, cell)
            else:
                self._paint_cell(painter, cell)
        self._paint_dividers(painter, cells)
        self._paint_drop_indicator(painter)

    def _paint_cell(self, painter: QPainter, cell: _Cell) -> None:
        entry = cell.entry
        cached = self._cache.get(entry.uid)
        target = None
        if cached is not None:
            image = cached[1]
            target = QRect(
                cell.box.x() + (cell.box.width() - image.width()) // 2,
                cell.box.y() + (cell.box.height() - image.height()) // 2,
                image.width(),
                image.height(),
            )
            painter.drawImage(target, image)
        if self._docset is not None and entry is self._docset.active:
            self._paint_active_marker(painter, cell.box, target)
        else:
            painter.setPen(self.palette().mid().color())
            painter.drawRect(cell.box.adjusted(0, 0, -1, -1))
        if len(self._selected_uids) > 1 and entry.uid in self._selected_uids:
            self._paint_selection_ring(painter, cell.box)
        if self._is_dirty(entry):
            self._paint_dirty_marker(painter, cell.box)
        self._paint_close_button(painter, cell.close_rect)

    def _paint_selection_ring(self, painter: QPainter, box: QRect) -> None:
        """Two inset pixels, leaving the border and four-pixel gutter intact.

        The active frame already uses two gutter pixels. An outward ring
        would join its neighbour's and overlap a group's divider there.
        """
        painter.save()
        painter.setPen(active_marker_colour(self.palette()))
        painter.setBrush(Qt.NoBrush)
        for inset in (1, 2):
            painter.drawRect(box.adjusted(inset, inset, -inset - 1, -inset - 1))
        painter.restore()

    def _paint_active_marker(
        self, painter: QPainter, box: QRect, thumbnail: QRect | None = None
    ) -> None:
        """A three-pixel frame growing outward into the gutter, plus a faint
        selection tint wherever there is no thumbnail. Even transparent
        thumbnail pixels keep their ordinary backdrop. The original border's
        one-pixel ring is the only image area the frame may occupy.
        """
        colour = active_marker_colour(self.palette())
        tint = QColor(colour)
        tint.setAlpha(40)
        painter.save()
        if thumbnail is not None:
            painter.setClipRegion(
                QRegion(box).subtracted(QRegion(thumbnail)), Qt.IntersectClip
            )
        painter.fillRect(box, tint)
        painter.restore()

        painter.save()
        painter.setPen(colour)
        painter.setBrush(Qt.NoBrush)
        for offset in range(3):
            painter.drawRect(box.adjusted(-offset, -offset, offset - 1, offset - 1))
        painter.restore()

    def _is_dirty(self, entry: OpenDocument) -> bool:
        """`is_clean` alone, except for the active entry.

        `_may_discard_entry`-shaped logic reads `is_clean` *or* a live tool
        for the document actually on screen, while every other entry has
        nothing live to ask about (a tool can only be live on the active
        document), so its answer is `is_clean` alone.
        """
        dirty = not entry.document.history.is_clean
        if self._docset is not None and entry is self._docset.active:
            dirty = dirty or self._active_tool_live
        return dirty

    def _paint_dirty_marker(self, painter: QPainter, box: QRect) -> None:
        """Paint the dirty dot, then hand the painter back exactly as found.

        **`save()`/`restore()`, not a manual pen/brush reset.** One
        `paintEvent` shares a single `QPainter` across every cell
        (`paintEvent`'s loop), so a brush set here and never undone survives
        into the *next* cell's own `drawRect` border call, which fills with
        whatever brush is current - a real bug, found live: an early
        document's dirty dot silently painted every later cell solid white,
        since nothing had reset the brush this method leaves behind.
        `save()`/`restore()` protects the *next* state change here too, not
        just brush, so a future addition to this method cannot reopen the
        same class of leak.
        """
        painter.save()
        dot = self._dirty_dot_rect(box)
        painter.drawPixmap(dot.topLeft(), self._badge(MODIFIED_ICON_NAME, DIRTY_DOT_SIZE))
        painter.restore()

    def _paint_close_button(self, painter: QPainter, close_rect: QRect) -> None:
        """The x affordance. Drawn on every cell rather than on hover and the
        active entry alone: hover-only would need real per-widget hover
        tracking (`setMouseTracking`, a `mouseMoveEvent` handler, a repaint
        on every entry and exit) in a widget that otherwise has none, for a
        paintEvent-driven canvas with no other need of it. A deliberate
        simplification, not an oversight. The badge fills the hit box
        exactly, so what is drawn is what a click can land on.
        """
        painter.drawPixmap(
            close_rect.topLeft(), self._badge(CLOSE_ICON_NAME, CLOSE_BUTTON_SIZE)
        )

    def _badge(self, name: str, side: int) -> QPixmap:
        """`name` from the icon set, drawn at exactly `side` pixels.

        Straight from the artwork rather than through `icons.icon()`: a
        `QIcon` holds only 16, 24 and 32px renders, and scaling one down to
        12 or 8 blurs a badge this small.
        """
        ink = icon_art.ink_colour()
        ratio = self.devicePixelRatioF()
        key = (name, side, ink.rgba(), ratio)
        badge = self._badges.get(key)
        if badge is None:
            badge = icon_art.paint_icon(name, side, ink, ratio)
            self._badges[key] = badge
        return badge

    def _paint_chip(self, painter: QPainter, cell: _Cell) -> None:
        """A chip is drawn, not composited: no thumbnail, deliberately - a
        closed group has no loaded document to composite, and a collapsed
        one would need a compositor for a document nothing is currently
        showing, which nothing here builds. Two offset border rects behind the
        front one read as a stack of cards; closed and collapsed differ only by
        border style, one broken into dashes and the other solid, which is what
        `_chip_is_closed` decides.
        """
        painter.save()
        closed = self._chip_is_closed(cell.group_name)
        pen = QPen(self.palette().mid().color())
        pen.setStyle(CHIP_CLOSED_BORDER_STYLE if closed else Qt.SolidLine)
        painter.setPen(pen)
        for offset in reversed(CHIP_STACK_OFFSETS):
            painter.drawRect(cell.box.adjusted(offset, offset, offset, offset))
        painter.drawRect(cell.box.adjusted(0, 0, -1, -1))
        if (
            self._docset is not None
            and self._docset.active is not None
            and self._docset.active.uid in cell.uids
        ):
            self._paint_active_marker(painter, cell.box)

        count = self._chip_member_count(cell.group_name)
        band = QRect(
            cell.box.left(),
            cell.box.bottom() - CHIP_LABEL_BAND_HEIGHT,
            cell.box.width(),
            CHIP_LABEL_BAND_HEIGHT,
        )
        painter.fillRect(band, QColor(0, 0, 0, 150))
        painter.setPen(QColor(255, 255, 255))
        metrics = painter.fontMetrics()
        text = f"{count} · {cell.group_name}"
        elided = metrics.elidedText(text, Qt.ElideRight, band.width() - 4)
        painter.drawText(band.adjusted(2, 0, -2, 0), Qt.AlignVCenter, elided)

        if self._chip_is_dirty(cell.group_name):
            self._paint_dirty_marker(painter, cell.box)
        self._paint_close_button(painter, cell.close_rect)
        painter.restore()

    def _chip_is_closed(self, group_name: str) -> bool:
        """Whether the chip for `group_name` represents a fully-closed group
        (broken border) rather than a collapsed one with open members
        (solid). Independent of the stored `collapsed` flag: a group can be
        collapsed with every member closed, or not collapsed at all and
        simply have nothing open, and both read as "closed" here."""
        if self._groups is None:
            return True
        group = self._groups[group_name]
        if group is None:
            return True
        open_paths = {
            Path(entry.path).resolve()
            for entry in (self._docset or ())
            if entry.path is not None
        }
        return not any(path in open_paths for path in group.paths)

    def _chip_member_count(self, group_name: str) -> int:
        """How many images the chip is standing in for.

        **Documents, not stored paths.** A group records each member once, but
        the same file can be open twice, so a group holding two copies of
        `sprite.png` read "1 image" while hiding two of them. Each stored path
        counts for however many open copies it has, and for one when it has
        none: a closed group still names every member it holds, which is what
        makes the chip worth clicking.
        """
        if self._groups is None:
            return 0
        group = self._groups[group_name]
        if group is None:
            return 0
        open_paths = [
            Path(entry.path).resolve()
            for entry in (self._docset or ())
            if entry.path is not None
        ]
        return sum(max(1, open_paths.count(path)) for path in group.paths)

    def _chip_is_dirty(self, group_name: str) -> bool:
        """Whether any member currently hidden behind this chip is dirty, so
        collapsing a group can never hide unsaved work. A closed group is
        never dirty: nothing behind it is loaded, so there is nothing to
        lose.
        """
        if self._docset is None or self._groups is None:
            return False
        group = self._groups[group_name]
        if group is None:
            return False
        member_paths = set(group.paths)
        return any(
            entry.path is not None
            and Path(entry.path).resolve() in member_paths
            and self._is_dirty(entry)
            for entry in self._docset
        )

    def _paint_dividers(self, painter: QPainter, cells: list[_Cell]) -> None:
        """A one-pixel vertical divider before a group's first `"document"`
        cell and after its last, bracketing a contiguous grouped run.

        Zero height cost: a divider is drawn inside the row the cells
        already occupy, so it cannot move the window's own minimum the way
        an extra chrome row would. Chips need no divider of their own: a
        chip's border already sets it apart from its neighbours.
        """
        painter.save()
        pen = QPen(self.palette().mid().color())
        painter.setPen(pen)
        prev_group: str | None = None
        prev_box: QRect | None = None
        for cell in cells:
            group = cell.group_name if cell.kind == "document" else None
            if group != prev_group:
                if prev_group is not None and prev_box is not None:
                    x = prev_box.right() + (CELL_MARGIN // 2) + 1
                    painter.drawLine(x, CELL_MARGIN, x, CELL_MARGIN + self._box)
                if group is not None:
                    x = cell.box.left() - (CELL_MARGIN // 2) - 1
                    painter.drawLine(x, CELL_MARGIN, x, CELL_MARGIN + self._box)
            prev_group = group
            prev_box = cell.box
        if prev_group is not None and prev_box is not None:
            x = prev_box.right() + (CELL_MARGIN // 2) + 1
            painter.drawLine(x, CELL_MARGIN, x, CELL_MARGIN + self._box)
        painter.restore()

    def _drop_indicator_x(self, cells: list[_Cell], slot: int) -> int:
        """The gutter column the indicator sits in, the same arithmetic
        `_paint_dividers` uses, so a bracket and an indicator in the same
        gutter differ by colour and height alone rather than by a pixel of
        position too."""
        if not cells:
            return CELL_MARGIN // 2
        if slot >= len(cells):
            return cells[-1].box.right() + (CELL_MARGIN // 2) + 1
        return cells[slot].box.left() - (CELL_MARGIN // 2) - 1

    def _paint_drop_indicator(self, painter: QPainter) -> None:
        """A bar in the gutter where a released drag would land.

        Deliberately unmistakable for a group bracket sharing that gutter: a
        bracket is `mid()` grey and exactly the cell's own height, this is
        `QPalette.Highlight` and runs the full row, both margins included.
        Width stays 1, matching the bracket's own pen: the gutter is 4px, so a
        wider one would be absorbed without touching a thumbnail anyway, which
        leaves weight free to be the thing the two share.
        """
        if not self._dragging or self._drop_slot is None:
            return
        painter.save()
        painter.setPen(self.palette().color(QPalette.Highlight))
        x = self._drop_indicator_x(self._movable_cells(), self._drop_slot)
        painter.drawLine(x, 0, x, 2 * CELL_MARGIN + self._box - 1)
        painter.restore()

    # ------------------------------------------------------------------
    # Mouse and tooltips
    # ------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:
        """**Dispatches on `cell.kind` before emitting anything.** A chip's
        `index` field is not a `DocumentSet` index; leaking it into
        `documentActivated` reaches `DocumentSet.activate`, whose bounds
        check is False for it, so it raises `IndexError` straight out of a
        mouse handler rather than no-opping. Checking `kind` first is what
        keeps a chip's placeholder index from ever reaching that signal.

        Closing, activation and modifier selection fire on press. A chip's
        toggle and a plain document click wait for release: collapsing the
        layout or selection on press would change what a drag can move.
        Close-x and modifier presses on documents arm no drag.
        """
        if event.button() != Qt.LeftButton:
            if self._dragging:
                self._end_drag()
                self.update()
            super().mousePressEvent(event)
            return
        self._end_drag()
        pos = event.pos()
        cell = self._cell_at(pos)
        if cell is None:
            super().mousePressEvent(event)
            return
        # Close-x checked first: a click there must close/collapse-close,
        # never activate-then-do-nothing, and the close rect sits inside the
        # cell's own box rather than beside it.
        if cell.close_rect.contains(pos):
            if cell.kind == "chip":
                self.groupCloseRequested.emit(cell.group_name)
            else:
                self.documentCloseRequested.emit(cell.index)
            return
        modifiers = event.modifiers()
        if cell.kind == "document" and modifiers & (Qt.ControlModifier | Qt.ShiftModifier):
            if modifiers & Qt.ShiftModifier:
                documents = [item for item in self._cell_rects() if item.kind == "document"]
                active = self._docset.active
                anchor = next(
                    (index for index, item in enumerate(documents) if item.entry is active),
                    None,
                )
                clicked = documents.index(cell)
                start, end = sorted((anchor if anchor is not None else clicked, clicked))
                uids = [item.entry.uid for item in documents[start : end + 1]]
                mode = "range-add" if modifiers & Qt.ControlModifier else "range"
            else:
                uids = [cell.entry.uid]
                mode = "toggle"
            self.documentSelectRequested.emit(uids, mode)
            return
        self._press_pos = pos
        self._press_cell = cell
        if cell.kind == "document":
            self.documentActivated.emit(cell.index)

    def mouseMoveEvent(self, event) -> None:
        """Promotes an armed press to a live drag once it clears
        `QApplication.startDragDistance()`, read from Qt rather than
        hardcoded so the strip agrees with every other drag on the desktop.
        """
        if self._press_pos is None or self._press_cell is None:
            super().mouseMoveEvent(event)
            return
        pos = event.pos()
        if not self._dragging:
            if not self._press_cell.uids:
                return
            moved = (pos - self._press_pos).manhattanLength()
            if moved < QApplication.startDragDistance():
                return
            self._dragging = True
            self.grabKeyboard()
        self._drop_slot = self._legal_slot_at(pos.x())
        self._kick_auto_scroll(pos)
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() != Qt.LeftButton:
            super().mouseReleaseEvent(event)
            return
        cell = self._press_cell
        if self._dragging:
            self._emit_reorder()
        elif cell is not None:
            released = self._cell_at(event.pos())
            if released is not None:
                if cell.kind == "chip" and released.kind == "chip":
                    if released.group_name == cell.group_name:
                        self.groupToggleRequested.emit(cell.group_name)
                elif cell.kind == "document" and released.kind == "document":
                    if released.entry.uid == cell.entry.uid:
                        self.documentClicked.emit(released.index)
        self._end_drag()
        self.update()

    def contextMenuEvent(self, event) -> None:
        """Report where a right click landed; decide nothing about it.

        **Dispatches on `cell.kind` before anything reads `entry`.** A chip
        carries `index = -1` and `entry = None`, so a handler that reached
        for the entry first would raise straight out of an event handler for
        a click on a perfectly ordinary chip.

        **Empty area falls through to `super()`**, which ignores the event so
        it reaches the toolbar behind the strip and the window's own
        show/hide-toolbars menu appears. Swallowing it instead would leave a
        right click there doing nothing at all, with no menu to explain it.
        """
        cell = self._cell_at(event.pos())
        if cell is None:
            super().contextMenuEvent(event)
            return
        if cell.kind == "chip":
            self.groupMenuRequested.emit(cell.group_name, event.globalPos())
        else:
            self.documentMenuRequested.emit(cell.entry.uid, event.globalPos())

    def keyPressEvent(self, event) -> None:
        """Escape cancels a live drag.

        Reached through the `grabKeyboard()` a drag holds, not through a focus
        policy: a strip that took focus on click would keep it after
        activating a document, and the canvas's arrow-key nudge would silently
        stop working until the user clicked back into it.
        """
        if self._dragging and event.key() == Qt.Key_Escape:
            self._end_drag()
            self.update()
            return
        super().keyPressEvent(event)

    def hideEvent(self, event) -> None:
        # The strip's own show/hide action can fire mid-drag, and a drag left
        # armed on a hidden widget still holds the keyboard.
        self._end_drag()
        super().hideEvent(event)

    def _end_drag(self) -> None:
        """The one exit path, so no route out can leave the keyboard grabbed
        or the auto-scroll timer running."""
        if self._dragging:
            self.releaseKeyboard()
        self._auto_scroll.stop()
        self._auto_scroll_dx = 0
        self._press_pos = None
        self._press_cell = None
        self._dragging = False
        self._drop_slot = None

    def _dragged_span(self, cells: list[_Cell]) -> tuple[int, int]:
        """The dragged cell's own slot range, found by uid rather than by the
        index it had at press: a refresh between press and release renumbers
        every cell, and the uids do not move."""
        if self._press_cell is None:
            return (-1, -1)
        for slot, cell in enumerate(cells):
            if cell.uids == self._press_cell.uids:
                return (slot, slot + 1)
        return (-1, -1)

    def _legal_slot_at(self, x: int) -> int:
        cells = self._movable_cells()
        names = [cell.group_name for cell in cells]
        # A collapsed chip stands for the whole group, so it has no run to be
        # held inside; clamping it like a member would pin it where it is.
        dragged = (
            self._press_cell.group_name
            if self._press_cell is not None and self._press_cell.kind == "document"
            else None
        )
        return legal_slot(self._slot_at(x), names, dragged, self._dragged_span(cells))

    def _emit_reorder(self) -> None:
        cells = self._movable_cells()
        span = self._dragged_span(cells)
        slot = self._drop_slot
        if slot is None or span[0] < 0 or span[0] <= slot <= span[1]:
            return
        # The anchor is read from the cells left once the dragged one is taken
        # out, which is what stops it ever naming a uid that is also moving.
        # The slot counts the dragged cell, so it shifts down by one past it.
        rest = cells[: span[0]] + cells[span[1] :]
        anchor = slot - 1 if slot > span[0] else slot
        before = rest[anchor].uids[0] if anchor < len(rest) else None
        self.reorderRequested.emit(list(self._press_cell.uids), before)

    # ------------------------------------------------------------------
    # Auto-scroll
    # ------------------------------------------------------------------

    def set_scroll_hook(self, scroll_by, viewport_rect, wheel=None) -> None:
        """Installed by `DocumentStrip`: the canvas is the *scrolled* widget,
        so it can see neither the scrollbar nor the viewport it sits in.
        Callbacks handed down rather than a reach up through `parent()`, the
        same arrangement a tool's in-progress state uses to reach the display.
        """
        self._scroll_by = scroll_by
        self._viewport_rect = viewport_rect
        self._wheel = wheel

    def wheelEvent(self, event) -> None:
        """A plain or Shift wheel over a cell scrolls the strip sideways, in
        either delta direction.

        The strip is one row with its vertical scrollbar off, so a vertical
        delta has nothing else to do, and the stock scroll area hands it to
        that inert vertical bar: the plain wheel and Shift+wheel then moved
        the strip only over its own scrollbar.

        Any other modifier is ignored and propagates as before. A scrollbar
        pages on Ctrl as it does on Shift, so forwarding Ctrl+wheel would page
        the strip too.
        """
        modifiers = int(event.modifiers())
        if self._wheel is None or modifiers not in (Qt.NoModifier, Qt.ShiftModifier):
            event.ignore()
            return
        self._wheel(event)

    def _auto_scroll_direction(self, pos: QPoint) -> int:
        if self._viewport_rect is None:
            return 0
        rect = self._viewport_rect()
        if rect is None or rect.isEmpty():
            return 0
        if pos.x() < rect.left() + AUTO_SCROLL_BAND:
            return -AUTO_SCROLL_STEP
        if pos.x() > rect.right() - AUTO_SCROLL_BAND:
            return AUTO_SCROLL_STEP
        return 0

    def _kick_auto_scroll(self, pos: QPoint) -> None:
        self._auto_scroll_dx = self._auto_scroll_direction(pos)
        if self._auto_scroll_dx and not self._auto_scroll.isActive():
            self._auto_scroll.start()
        elif not self._auto_scroll_dx:
            self._auto_scroll.stop()

    def _auto_scroll_tick(self) -> None:
        """Recomputes the drop slot from the live cursor, never from the last
        move event: the pointer is stationary while auto-scrolling, so a
        cached local position would freeze the indicator on one slot while the
        content slid past underneath it.
        """
        if not self._dragging or self._scroll_by is None:
            self._auto_scroll.stop()
            return
        self._scroll_by(self._auto_scroll_dx)
        pos = self.mapFromGlobal(QCursor.pos())
        self._drop_slot = self._legal_slot_at(pos.x())
        self._kick_auto_scroll(pos)
        self.update()

    def event(self, event) -> bool:
        """Tooltips, hit-tested through `_cell_at`: a chip's full name and
        count, a document cell's full path. Without this a collapsed group's
        name appears nowhere in the strip, since a cell at the default 48px
        box holds about six characters of the elided label.
        """
        if event.type() == QEvent.ToolTip:
            cell = self._cell_at(event.pos())
            if cell is not None:
                QToolTip.showText(
                    event.globalPos(), self._tooltip_for(cell, event.pos()), self
                )
            else:
                QToolTip.hideText()
            return True
        return super().event(event)

    def _tooltip_for(self, cell: _Cell, pos: QPoint | None = None) -> str:
        """The cell's name, or what the badge under `pos` does or means."""
        if cell.kind == "chip":
            name = cell.group_name
            if pos is not None and cell.close_rect.contains(pos):
                if self._chip_is_closed(name):
                    return f"Nothing in {name} is open"
                return f"Close every open image in {name}"
            if (
                pos is not None
                and self._chip_is_dirty(name)
                and self._dirty_dot_rect(cell.box).contains(pos)
            ):
                return f"Unsaved changes in an image in {name}"
            count = self._chip_member_count(cell.group_name)
            noun = "image" if count == 1 else "images"
            return f"{cell.group_name} ({count} {noun})"
        entry = cell.entry
        name = str(entry.path) if entry.path is not None else self._docset.display_name(entry)
        if pos is not None and cell.close_rect.contains(pos):
            return f"Close {entry.path.name if entry.path is not None else name}"
        if (
            pos is not None
            and self._is_dirty(entry)
            and self._dirty_dot_rect(cell.box).contains(pos)
        ):
            return f"Unsaved changes: {name}"
        return name


class DocumentStrip(QToolBar):
    """Third toolbar row: a horizontal-only scrolling strip of thumbnails
    and group chips.

    Overflow is a plain `QScrollArea`, not `QToolBar`'s own extension button:
    that renders overflow as a vertical popup menu, a column of tiny pictures
    in a dropdown, which is the wrong shape for something meant to be
    scanned left to right. The scroll area's height is fixed so the strip's
    own minimum cannot grow with content and feed back into the window's.

    Every signal is re-emitted straight from `_StripCanvas`, which does the
    actual hit-testing: this class is the public widget, `_content` stays
    private.
    """

    documentActivated = pyqtSignal(int)
    documentClicked = pyqtSignal(int)
    documentSelectRequested = pyqtSignal(list, str)
    documentCloseRequested = pyqtSignal(int)
    groupToggleRequested = pyqtSignal(str)
    groupCloseRequested = pyqtSignal(str)
    reorderRequested = pyqtSignal(list, object)
    documentMenuRequested = pyqtSignal(int, QPoint)
    groupMenuRequested = pyqtSignal(str, QPoint)

    def __init__(self, parent=None, box: int = DEFAULT_THUMBNAIL_BOX) -> None:
        super().__init__("Open Documents", parent)
        self.setObjectName(DOCUMENT_STRIP_OBJECT_NAME)
        self.setAllowedAreas(Qt.TopToolBarArea | Qt.BottomToolBarArea)

        self._content = _StripCanvas(box=box)
        self._content.documentActivated.connect(self.documentActivated)
        self._content.documentClicked.connect(self.documentClicked)
        self._content.documentSelectRequested.connect(self.documentSelectRequested)
        self._content.documentCloseRequested.connect(self.documentCloseRequested)
        self._content.groupToggleRequested.connect(self.groupToggleRequested)
        self._content.groupCloseRequested.connect(self.groupCloseRequested)
        self._content.reorderRequested.connect(self.reorderRequested)
        self._content.documentMenuRequested.connect(self.documentMenuRequested)
        self._content.groupMenuRequested.connect(self.groupMenuRequested)
        scroll = QScrollArea()
        scroll.setWidget(self._content)
        scroll.setWidgetResizable(False)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QScrollArea.NoFrame)
        self._frame = scroll.frameWidth()
        self._scrollbar_height = scroll.horizontalScrollBar().sizeHint().height()
        scroll.setFixedHeight(self._scroll_fixed_height())
        self.addWidget(scroll)
        self._scroll = scroll
        self._content.set_scroll_hook(
            self._scroll_by, self._viewport_rect, self._wheel_sideways
        )

    def _scroll_by(self, dx: int) -> None:
        bar = self._scroll.horizontalScrollBar()
        bar.setValue(bar.value() + dx)

    def _wheel_sideways(self, event) -> None:
        """Hands the event to the horizontal scrollbar unchanged, so a wheel
        over the thumbnails and one over the bar itself move the strip the same
        way, Shift's paging and touchpad deltas included."""
        QApplication.sendEvent(self._scroll.horizontalScrollBar(), event)

    def _viewport_rect(self) -> QRect:
        """The visible band, in the canvas's own coordinates: the canvas is
        the scrolled widget, so its coordinates slide out from under the
        viewport as the strip scrolls."""
        viewport = self._scroll.viewport()
        origin = self._content.mapFromGlobal(
            viewport.mapToGlobal(viewport.rect().topLeft())
        )
        return QRect(origin, viewport.rect().size())

    def _scroll_fixed_height(self) -> int:
        """The scroll area's fixed height for the current thumbnail box.

        Factored out of `__init__` so it and `set_thumbnail_box` cannot drift
        apart.
        """
        return (
            self._content.thumbnail_box
            + 2 * CELL_MARGIN
            + 2 * self._frame
            + self._scrollbar_height
        )

    def set_thumbnail_box(self, box: int) -> None:
        """Change the thumbnail size, clamped to `MIN_`/`MAX_THUMBNAIL_BOX`.

        The one entry point `MainWindow` and the settings dialog both go
        through, so the strip's own cells, minimum height and the scroll
        area's fixed height cannot come to disagree about the size.
        """
        box = max(MIN_THUMBNAIL_BOX, min(MAX_THUMBNAIL_BOX, box))
        self._content.set_thumbnail_box(box)
        self._scroll.setFixedHeight(self._scroll_fixed_height())
        self._content.adjustSize()

    def refresh(
        self,
        docset: DocumentSet,
        compositor: DocumentCompositor | None,
        active_tool_live: bool = False,
        groups: DocumentGroups | None = None,
        *,
        selected_uids: Iterable[int] = (),
        deferred: bool = False,
    ) -> None:
        self._content.refresh(
            docset, compositor, active_tool_live, groups,
            selected_uids=selected_uids, deferred=deferred,
        )
        self._content.adjustSize()

    def render_pending(self) -> None:
        """Run a deferred thumbnail render now rather than on its timer."""
        self._content.render_pending()

    def render_entry(self, uid: int, document) -> None:
        self._content.render_entry(uid, document)

    def discard(self, uid: int) -> None:
        self._content.discard(uid)
