"""Keep a dock's height across a window squeeze, so the column it shares with a
neighbour does not hand that height to the neighbour for good.

**Why Qt alone loses it.** Once the Colours dock reaches its minimum height
(at the default 1100x800 window it already does with an RGBA document),
making the window smaller takes the rest out of the Tools dock above it
(238px down to 137px at the window's minimum, measured offscreen with an RGBA
document). Growing the window back splits the new height by each dock's
stretch weighted by its *current* size, which now favours Colours, so Tools
comes back at 171px and Colours at 437px; under `xcb` with real fonts the tool
grid then scrolls. Nothing in this program causes it; the dock column simply
has no memory of what Tools was before.

**The right column leaks the same way, so it has a keeper of its own**, on
Layers, with History above it as the neighbour. History sits nearer its
minimum height, so a deep squeeze stops it there and takes the rest from
Layers; the regrowth then left History at
251px and Layers at 365px where they opened at 205px and 411px (`xcb`, the
default window), and the next launch restored that as the saved split.

**The height kept is the one the user had, not a computed fit.** The target is
the last height the dock reached for any reason other than the window's own
resize: the first settled layout after show, a separator drag, a neighbour
shown or hidden, a restored or rearranged layout. One rule covers all of them
with no separator hit-testing, and a fit height would fight a user who dragged
the separator either way. **A resize that comes with the neighbour's minimum
moving is not a target either**: the Colours dock's floor follows its document
kind, so opening an RGBA document in a squeezed window pushes Tools down with
no window resize, and recording that would keep Tools short on regrow.

**Growth only, and only out of the growth.** On a window resize that makes
the column taller while the dock began it below its target, the dock takes the
column's new height first, up to the target: `min(target, before + growth)`.
That also trims a step that began below the target where Qt's own split
carried the dock past it, so that step lands on the target. **Then the
neighbour's turn**: the neighbour's height is recorded alongside the target,
and until the column is back to the two together the dock holds at its target
and the growth goes to the neighbour. A squeeze takes from both docks once
Colours is above its own floor (no document or an indexed one at the default
size), and without this Qt's split of the regained height leaves Tools about
90px taller and Colours as much shorter than before the squeeze. Neither dock
ends a growth step shorter than it began it, so a split recorded at a bigger
window (while maximised, say) cannot starve either. The price is that such a
split is not restored exactly: past the remembered column the keeper stands
aside, and Qt's own split of the rest can leave the dock above its target.
Shrinks are left to Qt.

**Only when the two docks share a column**: both visible, docked, in the same
area, not tabbed together, stacked one above the other, and no third visible
dock in that area. Any other arrangement leaves the keeper inert. **A dock tabbed with
the neighbour stands in for it while its tab is the one shown**: Qt parks the
other tab offscreen, still visible, so measuring History behind the Palette
Preview tab saw no shared column, and a squeeze then left History at 280px
and Layers at 336px under `xcb`. **A tab switch is not a drag either**: the
tab made current is fitted from its stale parked size, so a switch while
squeezed would otherwise make the squeezed height the target. Only a switch
into the same slot height, though: hiding the current tab also drops the tab
bar, and the taller slot that leaves is a real new target.

**The two-dock `resizeDocks` form, not the single-dock one.** Asking for the
dock's height alone lands short, by 8 to 27px across the offscreen tests;
naming the neighbour's height as the remainder of the column lands exactly. `resizeDocks` only
invalidates the window's layout, so the keeper activates it at once: applied
later, the resulting dock resize would look like a user's drag and replace the
target with the capped height.

**What is persisted, and why `saveState` is not enough.** `saveState` carries
the split the window closed with, which loses two things. Closing while
squeezed saves the squeezed split, and the next launch has no target to grow
back toward: under `xcb`, Tools closed at 170px came back at 123px and stayed
short at the default size. And on any restored launch, Colours' minimum as
read before show (357px under `xcb`, 386px offscreen, against 285px once
shown) is still in force at the first layout, so Tools opened 72px short of
the 331px it was saved at even with no squeeze. So each keeper's record (its
target, the neighbour's target and the last settled dock and column heights)
is saved beside the blob, and seeded back before show when that same blob is
restored.

**A relaunch is a window resize from the state the session closed in.** The
first settle after a seed flushes the posted layout requests first, so the
window's split no longer holds Colours at its pre-show minimum when the
column is measured (the dock's own minimum is already current by then), then
grows the dock out of the column's growth since the close, the same
`min(target, before + growth)` as a live regrow, and never below the height it
closed at. It does not use the live rule's gate: after a steady split the
dock is already at its target, so that gate would leave the stale-minimum
split in place. Past the remembered column the seeded settle puts the dock
back at its target rather than standing aside, which after a stale-minimum
layout is the better result. A column shorter than the saved one leaves Qt's
split alone, as a live shrink does.
"""

from __future__ import annotations

from PyQt5.QtCore import QEvent, QObject, QSize, Qt, QTimer
from PyQt5.QtWidgets import QApplication, QDockWidget, QMainWindow, QTabBar


class DockHeightKeeper(QObject):
    """Restores `dock`'s height when `window` grows back after a squeeze,
    taking the height from `neighbour`, the dock below or above it."""

    def __init__(
        self, window: QMainWindow, dock: QDockWidget, neighbour: QDockWidget
    ) -> None:
        super().__init__(window)
        self._window = window
        self._dock = dock
        self._neighbour = neighbour
        self._target: int | None = None
        #: The neighbour's height when the target was last recorded.
        self._neighbour_target: int | None = None
        self._retarget_neighbour = False
        self._dock_before = 0
        self._column_before: int | None = None
        # The window size the last settle saw. A dock resize while the window
        # reads differently is the window's own doing, whatever order Qt
        # delivers the two resize events in.
        self._window_size: QSize | None = None
        self._window_resized = False
        self._neighbour_floor_before: int | None = None
        self._scheduled = False
        self._applying = False
        self._seed_pending = False
        # Which tab of the dock's group was current at the last settle.
        self._current_at_settle: QDockWidget | None = None
        window.installEventFilter(self)
        # Every dock, so a tab later grouped with `dock` is already watched;
        # the filter only acts on whichever of the group is current.
        for other in window.findChildren(QDockWidget):
            other.installEventFilter(self)
        dock.installEventFilter(self)

    @property
    def target(self) -> int | None:
        return self._target

    def record(self) -> dict[str, int] | None:
        """What a relaunch needs to resume from, or None with no settled
        shared column to describe."""
        if None in (self._target, self._neighbour_target, self._column_before):
            return None
        return {
            "target": self._target,
            "neighbour_target": self._neighbour_target,
            "dock": self._dock_before,
            "column": self._column_before,
        }

    def seed(self, record: dict[str, int]) -> None:
        """Resume from a `record()` saved with the layout just restored.
        Before show only: the first settle after it is the seeded one."""
        self._target = record["target"]
        self._neighbour_target = record["neighbour_target"]
        self._dock_before = record["dock"]
        self._column_before = record["column"]
        self._seed_pending = True

    def settle_now(self) -> None:
        """Settle at once rather than on the zero timer, so a save straight
        after a dock resize records its consequences, not the ones before it."""
        self._settle()

    def eventFilter(self, watched, event) -> bool:
        if event.type() != QEvent.Resize:
            return False
        if watched is self._window:
            self._window_resized = True
            self._schedule()
        elif watched is self._current_dock() and not self._applying:
            # Pending covers a squeeze and return before the settle, where the
            # sizes match again; Qt resizes the docks before the window's filter.
            if self._window_resized or self._window.size() != self._window_size:
                return False
            if event.size().height() != event.oldSize().height():
                # A neighbour whose floor moved up to its height pushed this
                # dock; one still above its floor (a switch at room) did not.
                floor = self._neighbour_floor()
                floor_moved = (
                    floor != self._neighbour_floor_before
                    and self._current_neighbour().height() <= floor
                )
                # A tab just made current, fitted from its stale parked size
                # into an unchanged slot, is Qt's doing, not a drag.
                switched = (
                    self._current_at_settle is not None
                    and watched is not self._current_at_settle
                    and event.size().height() == self._dock_before
                )
                if self._target is not None and not floor_moved and not switched:
                    self._target = event.size().height()
                    self._retarget_neighbour = True
                self._schedule()
        return False

    def _schedule(self) -> None:
        if not self._scheduled:
            self._scheduled = True
            QTimer.singleShot(0, self._settle)

    def _current_dock(self) -> QDockWidget:
        """The dock, or the dock tabbed with it whose tab is the shown one.

        Every member of the group gets this keeper's filter, so a resize of
        whichever tab is current is seen."""
        if not self._dock.visibleRegion().isEmpty():
            return self._dock
        for other in self._window.tabifiedDockWidgets(self._dock):
            if other.isVisible() and not other.visibleRegion().isEmpty():
                return other
        return self._dock

    def _current_neighbour(self) -> QDockWidget:
        """The neighbour, or the dock tabbed with it whose tab is the shown one.

        Qt parks a tab that is not current offscreen and leaves it visible, so
        its height goes stale and its geometry is nowhere near the column."""
        if not self._neighbour.visibleRegion().isEmpty():
            return self._neighbour
        for other in self._window.tabifiedDockWidgets(self._neighbour):
            if other.isVisible() and not other.visibleRegion().isEmpty():
                return other
        return self._neighbour

    def _tab_bar_height(self, member: QDockWidget) -> int:
        """The height of the tab bar on `member`'s top or bottom edge that
        holds its tab, if any: `resizeDocks` scales its request to the column,
        tab bar included. Matched by tab title as well as edge, since a bar
        between two stacked groups touches both."""
        box = member.geometry()
        title = member.windowTitle()
        for bar in self._window.findChildren(QTabBar, options=Qt.FindDirectChildrenOnly):
            edge = bar.geometry()
            if not bar.isVisible() or edge.left() > box.right() or box.left() > edge.right():
                continue
            if title not in (bar.tabText(index) for index in range(bar.count())):
                continue
            if edge.top() == box.bottom() + 1 or edge.bottom() == box.top() - 1:
                return edge.height()
        return 0

    def _neighbour_floor(self) -> int:
        return self._current_neighbour().minimumSizeHint().height()

    def _shares_column(self) -> bool:
        window, dock, neighbour = self._window, self._current_dock(), self._current_neighbour()
        for one in (dock, neighbour):
            if not one.isVisible() or one.isFloating():
                return False
        area = window.dockWidgetArea(dock)
        if area == Qt.NoDockWidgetArea or window.dockWidgetArea(neighbour) != area:
            return False
        if neighbour in window.tabifiedDockWidgets(dock):
            return False
        tabbed = set(window.tabifiedDockWidgets(dock))
        tabbed.update(window.tabifiedDockWidgets(neighbour))
        for other in window.findChildren(QDockWidget):
            if other in (dock, neighbour) or other in tabbed:
                continue
            if (
                other.isVisible()
                and not other.isFloating()
                and window.dockWidgetArea(other) == area
            ):
                return False
        one, two = dock.geometry(), neighbour.geometry()
        same_column = one.left() <= two.right() and two.left() <= one.right()
        stacked = one.bottom() < two.top() or two.bottom() < one.top()
        return same_column and stacked

    def _settle(self) -> None:
        self._scheduled = False
        resized, self._window_resized = self._window_resized, False
        if not self._window.isVisible():
            return
        seeded, self._seed_pending = self._seed_pending, False
        if seeded:
            # The window layout still holds the neighbour at its pre-show
            # minimum until its queued request runs, so the split read below would be that.
            QApplication.sendPostedEvents(None, QEvent.LayoutRequest)
        self._neighbour_floor_before = self._neighbour_floor()
        self._current_at_settle = self._current_dock()
        if not self._shares_column():
            self._column_before = None
            self._window_size = self._window.size()
            return
        neighbour = self._current_neighbour()
        height = self._current_dock().height()
        column = height + neighbour.height()
        if self._target is None or self._retarget_neighbour:
            if self._target is None:
                self._target = height
            self._neighbour_target = neighbour.height()
            self._retarget_neighbour = False
        elif seeded and self._column_before is not None:
            if column >= self._column_before:
                growth = column - self._column_before
                desired = max(
                    self._dock_before, min(self._target, self._dock_before + growth)
                )
                if desired != height:
                    height, column = self._apply(neighbour, desired, column)
        elif (
            resized
            and self._column_before is not None
            and column > self._column_before
            and (
                self._dock_before < self._target
                or self._column_before < self._target + self._neighbour_target
            )
        ):
            growth = column - self._column_before
            # Past its target the dock holds, so the neighbour takes the growth.
            desired = max(self._dock_before, min(self._target, self._dock_before + growth))
            if desired != height:
                height, column = self._apply(neighbour, desired, column)
        self._dock_before = height
        self._column_before = column
        self._window_size = self._window.size()

    def _apply(self, neighbour: QDockWidget, desired: int, column: int) -> tuple[int, int]:
        """Give the dock `desired` of `column`; return the dock and column
        heights that resulted."""
        dock = self._current_dock()
        self._applying = True
        try:
            self._window.resizeDocks(
                [dock, neighbour],
                [
                    desired + self._tab_bar_height(dock),
                    column - desired + self._tab_bar_height(neighbour),
                ],
                Qt.Vertical,
            )
            self._window.layout().activate()
        finally:
            self._applying = False
        height = dock.height()
        return height, height + neighbour.height()
