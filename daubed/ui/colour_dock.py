"""The Colour dock: one slot shared by the Palette and Colours panels.

**Only one of the two panels can ever be useful at once.** A document is
entirely indexed or entirely RGBA (`PixelKind`'s own docstring), so on any
given document exactly one of `PalettePanel` / `ColoursPanel` has anything to
offer. The other one's `set_document` merely explains why it is inert. This
dock shows only the panel that can act, in a `QStackedWidget`, rather than
giving the useless one permanent screen space in the column with the least of
it.

**Both panels are always fed the document, whichever page is showing.** The
window reaches into both regardless of visibility: the tool context reads
`palette_panel.selected_index` and `colours_panel.primary_color` together, and
the eyedropper, the settings dialog and undo/redo all set state on whichever
panel is not currently the document's kind. Feeding only the visible one would
leave the hidden one's state stale the moment the document's kind changed back.

**One object name, permanently, regardless of which page is showing.** Qt's
`saveState` matches a dock by object name, not by title. A name that varied
with the document would silently orphan every saved layout the moment the kind
changed. The title is free to flip; the identity is not.

**The stack, not a swapped central widget.** `QStackedWidget`'s size hint is
the deterministic max over its pages; `takeWidget()`/`setWidget()` reruns size
negotiation on every document open, which is the shape behind two recorded
Palette-dock defects (the hover readout widening the dock, `PaletteStrip
.sizeHint()` reading its own width). Both were a widget's own geometry
feeding back into the next layout pass. A stack cannot do that: a hidden
page's geometry never enters the visible one's calculation. Its *height*
floor follows the shown page, though (`_fit_stack_to_page`): a stack's minimum
otherwise counts hidden pages too, and the Colours page's 275px floor held an
indexed document's favourites strip to 1.27 rows at the default window size.

**The favourites strip sits below the stack, not on either page.** Favourites
are app state rather than per-kind state, so they belong to neither panel and
show on both. **The strip's floor is its row preference**: with a document
open the Palette page is already at its own floor at the default window
size, so a preference the strip could fall below was never reached, and
raising it only added a blank margin. Each row asked for costs the window a
row of minimum height and comes out of the Tools dock instead. That floor is
capped (`FavouritesScrollArea`), so a column too short for the preference
shows the whole rows that fit, the stack taking the rest. **There is no
readout label under it, deliberately**: measured at the default window size,
the label's 23px was the difference between the Tools dock fitting and
scrolling, so a swatch's colour and reason travel on the strip's tooltip
instead.

**The stack and the strip share a vertical splitter, for its handle.** A
splitter gives a stretch-free pane its remembered size and puts the rest of
the column in the stack. It keeps
no state of its own: dragging its handle writes the row preference
(`favourite_rows_dragged`), a whole number of rows, which survives width,
theme and font changes where pixels would not. The floor is dropped to one
row for the length of a drag, which could not shrink the strip otherwise.
Only a drag that moved the pane counts; a resize never writes it.

**One row of Add, Set, Remove and More..., not a button per operation.**
Load, Save, Import and Clear live on the More menu: a second row of buttons
would cost the column another line for things used far less often than Add.
Add and Set both take the drawing colour and both work on the selected slot,
inserting after it or replacing it, so the canvas Picker followed by Set is
how a colour is eyedropped into a chosen slot; the Picker never learns the
strip exists. Reordering is a drag on the strip itself. The
menu's items are the window's own registry actions, handed over with
`set_favourite_actions`, so a shortcut bound to one works with the menu shut
and the menu, the shortcut and the reasons can never disagree. Every control
greys with a reason, computed here because this dock owns everything the
reasons depend on: the document, the strip and both drawing colours. What the
controls *do* is the window's business.

The one exception is the Load Stock Set submenu, which the dock builds itself
from `STOCK_SETS` and which emits `stock_set_requested` with a set's key. Its
items are not registry actions: nobody needs a key to load a stock set, and a
row per set would only lengthen the keybind editor.
"""

from __future__ import annotations

from PyQt5.QtCore import QEvent, Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QAction,
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QMenu,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from daubed.core.availability import Availability
from daubed.core.favourites import (
    FULL_REASON,
    NOTHING_TO_SAVE_REASON,
    FavouriteColours,
    to_hex,
)
from daubed.core.layer import PixelKind
from daubed.core.stock_favourites import STOCK_SETS
from daubed.ui.colours_panel import ColoursPanel
from daubed.ui.favourites_strip import (
    NO_DOCUMENT_REASON,
    FavouritesScrollArea,
    FavouritesStrip,
)
from daubed.ui.palette_panel import PalettePanel
from daubed.ui.settings import (
    DEFAULT_FAVOURITE_COLUMNS,
    DEFAULT_FAVOURITE_ROWS,
    MAX_FAVOURITE_ROWS,
)

#: Restored layouts are matched by object name, so this is not cosmetic, and it
#: does not change when the title does. See the module docstring.
COLOUR_DOCK_OBJECT_NAME = "ColourDock"

#: Identical in both panels before the merge, so no compromise was needed.
DEFAULT_WIDTH_IN_FONT_HEIGHTS = 12.5

NOTHING_SELECTED_REASON = "Click a favourite to select it first."
EMPTY_REASON = "There are no favourites yet."

#: Each control's tip while it is enabled; a greyed one carries its reason.
ADD_TIP = (
    "Add the current drawing colour to the favourites: after the selected one, "
    "or at the end."
)
#: The strip's gestures, which nothing else on it shows.
FAVOURITE_GESTURES_TIP = (
    "Click for the primary colour, right-click for the secondary. "
    "Drag to reorder; double-click to edit."
)
SET_TIP = "Change the selected favourite to the current drawing colour."
REMOVE_TIP = "Remove the selected favourite."
MORE_TIP = (
    "Load, save or import palette files of favourites, load a stock set, "
    "or clear them."
)
STOCK_TIP = "Replace the favourites with a set daubED comes with."
LOAD_TIP = "Replace the favourites with the colours of a palette file."
SAVE_TIP = "Save every favourite as a palette file."
CLEAR_TIP = "Remove every favourite."
IMPORT_TIP = "Append colours from a palette file to the favourites."

#: The More menu's command ids, in menu order; a separator precedes Clear.
FAVOURITE_MENU_COMMANDS = (
    "favourites-load",
    "favourites-save",
    "favourites-import",
    "favourites-clear",
)


class ColourDock(QDockWidget):
    """Hosts `PalettePanel` and `ColoursPanel`, showing whichever the open
    document's pixel kind can use. Never owns a document; receives one."""

    #: Re-emitted from whichever panel fires it. Both are declared and
    #: currently unemitted (see each panel's own docstring), kept only so the
    #: window can wire every dock in `MainWindow.panels` identically.
    document_changed = pyqtSignal()
    #: The user dragged the favourites handle to a new whole number of rows.
    #: Never emitted for a squeeze, a resize or `apply_favourite_rows`.
    favourite_rows_dragged = pyqtSignal(int)
    #: A Load Stock Set item was picked; carries the set's `key`.
    stock_set_requested = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__("Colours", parent)
        self.setObjectName(COLOUR_DOCK_OBJECT_NAME)

        self._document = None

        self.palette_panel = PalettePanel()
        self.colours_panel = ColoursPanel()
        self.palette_panel.document_changed.connect(self.document_changed)
        self.colours_panel.document_changed.connect(self.document_changed)

        self._empty_page = QLabel("No image open.")
        self._empty_page.setWordWrap(True)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._empty_page)
        self.stack.addWidget(self.palette_panel)
        self.stack.addWidget(self.colours_panel)
        self._page_vertical_policies = {
            page: page.sizePolicy().verticalPolicy()
            for page in (self._empty_page, self.palette_panel, self.colours_panel)
        }
        self._fitted_page = None

        self.favourites_strip = FavouritesStrip()
        self.favourites_scroll = FavouritesScrollArea(
            self.favourites_strip, ceiling_rows=MAX_FAVOURITE_ROWS, rows_are_floor=True
        )
        self.favourites_splitter = QSplitter(Qt.Vertical)
        self.favourites_splitter.setChildrenCollapsible(False)
        self.favourites_splitter.addWidget(self.stack)
        self.favourites_splitter.addWidget(self.favourites_scroll)
        self.favourites_splitter.setStretchFactor(0, 1)
        self.favourites_splitter.setStretchFactor(1, 0)
        #: The pane height a handle move is measured from: the press, then
        #: each handled move. None until the handle is first pressed.
        self._drag_from_height: int | None = None
        self._handle_presses = 0
        self._snapping = False
        self._reapply_pending = False
        #: The stack floor the last re-fit used; a different one needs another.
        self._fitted_stack_floor: int | None = None

        self.add_favourite_button = _text_button("Add")
        self.set_favourite_button = _text_button("Set")
        self.remove_favourite_button = _text_button("Remove")
        self.more_favourites_button = _text_button("More...")
        self.favourites_menu = QMenu(self.more_favourites_button)
        self.more_favourites_button.setMenu(self.favourites_menu)
        self.more_favourites_button.setPopupMode(QToolButton.InstantPopup)
        self.more_favourites_button.setToolTip(MORE_TIP)
        self.more_favourites_button.setStatusTip(MORE_TIP)
        # Built once: set_favourite_actions only re-adds it, never a second one.
        self.stock_favourites_menu = QMenu("Load Stock Set", self.favourites_menu)
        self.stock_favourites_menu.setToolTipsVisible(True)
        # On menuAction(): a tip set on the QMenu itself never reaches the status bar.
        self.stock_favourites_menu.menuAction().setStatusTip(STOCK_TIP)
        for stock in STOCK_SETS:
            item = QAction(stock.name.replace("&", "&&"), self.stock_favourites_menu)
            item.setToolTip(stock.tip)
            item.setStatusTip(stock.tip)
            item.setMenuRole(QAction.NoRole)
            item.triggered.connect(
                lambda _checked=False, key=stock.key: self.stock_set_requested.emit(key)
            )
            self.stock_favourites_menu.addAction(item)
        self._favourite_actions: dict = {}
        button_row = QHBoxLayout()
        for button in self.favourite_buttons:
            button_row.addWidget(button)
        button_row.addStretch(1)

        container = QWidget()
        body = QVBoxLayout(container)
        # The bare stack had no margins, so the pages keep their old inset.
        body.setContentsMargins(0, 0, 0, 0)
        body.addWidget(self.favourites_splitter, 1)
        body.addLayout(button_row)
        self.setWidget(container)

        self.favourites_splitter.splitterMoved.connect(self._favourites_handle_moved)
        self.favourites_splitter.handle(1).installEventFilter(self)
        self.favourites_splitter.installEventFilter(self)
        self.favourites_scroll.row_height_changed.connect(self._schedule_reapply)
        self.favourites_scroll.set_columns(DEFAULT_FAVOURITE_COLUMNS)
        self.apply_favourite_rows(DEFAULT_FAVOURITE_ROWS)

        self.favourites_strip.hovered.connect(self._favourite_hovered)
        self._favourite_hovered(-1)
        self.favourites_strip.slot_selected.connect(self._favourite_selected)
        self.palette_panel.strip.selected.connect(self._update_favourite_buttons)
        self.colours_panel.primary_changed.connect(self._update_favourite_buttons)

        self.set_document(None)

    @property
    def document(self):
        return self._document

    @property
    def favourite_buttons(self) -> tuple[QToolButton, ...]:
        """Add, Set, Remove and More..., in row order."""
        return (
            self.add_favourite_button,
            self.set_favourite_button,
            self.remove_favourite_button,
            self.more_favourites_button,
        )

    @property
    def favourite_actions(self) -> dict:
        """The More menu's actions by command id, empty until the window hands
        them over."""
        return dict(self._favourite_actions)

    def set_favourite_actions(self, actions: dict) -> None:
        """Fill the More menu with `actions`, keyed by `FAVOURITE_MENU_COMMANDS`,
        in that order with the Load Stock Set submenu after Load and a
        separator before Clear. The window owns them; the dock only places
        them and keeps their enabled state and reasons."""
        self.favourites_menu.clear()
        self._favourite_actions = {}
        for command_id in FAVOURITE_MENU_COMMANDS:
            action = actions[command_id]
            if command_id == "favourites-clear":
                self.favourites_menu.addSeparator()
            self.favourites_menu.addAction(action)
            self._favourite_actions[command_id] = action
            if command_id == "favourites-load":
                self.favourites_menu.addMenu(self.stock_favourites_menu)
        self._update_favourite_buttons()

    def favourite_menu_availability(self) -> dict[str, Availability]:
        """Whether each More menu command can run now, and if not, why.
        Answered here rather than per action so a bare dock can be asked too."""
        favourites = self.favourites
        nonempty = len(favourites) > 0
        return {
            "favourites-load": Availability(True),
            "favourites-save": (
                Availability(True) if nonempty else Availability(False, NOTHING_TO_SAVE_REASON)
            ),
            "favourites-import": (
                Availability(False, FULL_REASON) if favourites.is_full else Availability(True)
            ),
            "favourites-clear": (
                Availability(True) if nonempty else Availability(False, EMPTY_REASON)
            ),
        }

    @property
    def favourites(self) -> FavouriteColours:
        return self.favourites_strip.favourites

    def set_favourites(self, favourites: FavouriteColours) -> None:
        """Show `favourites` in the strip. The dock holds no model of its own:
        whoever owns the favourites hands the new value over after each change."""
        self.favourites_strip.set_favourites(favourites)
        self._update_favourite_buttons()

    def apply_favourite_rows(self, rows: int) -> None:
        """Make `rows` the strip's preferred rows and move the handle to show
        that many, or the whole rows that fit if fewer, the stack taking the
        rest. Emits nothing."""
        self.favourites_scroll.set_preferred_rows(rows)
        self._reapply_favourite_rows()

    def apply_favourite_columns(self, columns: int) -> None:
        """Lay the strip out `columns` swatches wide (0 for Auto), keeping
        the preferred rows. Emits nothing."""
        self.favourites_scroll.set_columns(columns)
        self._reapply_favourite_rows()

    def _stack_floor(self) -> int:
        # As QSplitter enforces it (qSmartMinSize): an explicit minimum replaces the hint.
        explicit = self.stack.minimumHeight()
        return explicit if explicit > 0 else self.stack.minimumSizeHint().height()

    def _pane_room(self) -> int | None:
        """The most the pane can have: the splitter's height less the stack's
        floor. None until the splitter has been laid out."""
        total = sum(self.favourites_splitter.sizes())
        if total <= 0:
            return None
        return total - self._stack_floor()

    def _rows_to_show(self) -> int:
        """The preferred rows, or the whole rows that fit if fewer: a column
        too short for the preference must not leave a blank band."""
        area = self.favourites_scroll
        room = self._pane_room()
        if room is None:
            return area.preferred_rows
        return min(area.preferred_rows, area.rows_that_fit(room))

    def _reapply_favourite_rows(self) -> None:
        self._reapply_pending = False
        self._fitted_stack_floor = self._stack_floor()
        area = self.favourites_scroll
        self._set_pane_height(area.rows_height(self._rows_to_show()))

    def _schedule_reapply(self) -> None:
        # Deferred: a row height changes from inside the splitter's own resize,
        # and a `setSizes` there would start a second resize inside the first.
        if not self._reapply_pending:
            self._reapply_pending = True
            QTimer.singleShot(0, self._reapply_favourite_rows)

    def _set_pane_height(self, height: int) -> None:
        splitter = self.favourites_splitter
        total = sum(splitter.sizes())
        self._snapping = True
        try:
            splitter.setSizes([max(1, total - height), height])
        finally:
            self._snapping = False

    def eventFilter(self, watched, event) -> bool:
        if watched is self.favourites_splitter:
            # Re-fit when the room changes: the splitter's own spring-back
            # restores the remembered height, which may be a fitted one.
            if event.type() == QEvent.Resize:
                self._schedule_reapply()
            elif (
                event.type() == QEvent.LayoutRequest
                and self._stack_floor() != self._fitted_stack_floor
            ):
                self._schedule_reapply()
        elif watched is self.favourites_splitter.handle(1):
            if event.type() == QEvent.MouseButtonPress:
                self._drag_from_height = self.favourites_splitter.sizes()[1]
                # The preference is the strip's floor, which a drag down
                # could never get past.
                self._handle_presses += 1
                self.favourites_scroll.relax_floor(True)
            elif event.type() == QEvent.MouseButtonRelease:
                # Deferred: a non-opaque splitter applies the move in the
                # handle's own release handler, after this filter.
                presses = self._handle_presses
                QTimer.singleShot(0, lambda: self._restore_favourites_floor(presses))
        return super().eventFilter(watched, event)

    def _restore_favourites_floor(self, presses: int | None = None) -> None:
        # A press since the release that scheduled this is a new drag.
        if presses is None or presses == self._handle_presses:
            self.favourites_scroll.relax_floor(False)

    def hideEvent(self, event) -> None:
        # A press whose release never came (the dock hidden mid-drag).
        self._restore_favourites_floor()
        super().hideEvent(event)

    def _favourites_handle_moved(self, _pos: int, _index: int) -> None:
        """Snap a handle drag to whole rows and report a new row count.

        `splitterMoved` comes only from the handle, never from a resize, which
        is what keeps a squeeze from writing the preference. A move that left
        the pane where it was, or snaps back to the rows it showed (a pull
        against a stack already at its floor, a bare click, a nudge smaller
        than a row), restores the preferred rows, or the whole rows that fit,
        rather than reporting:
        the splitter has just remembered the squeezed height as the pane's
        size, and keeping it would stop the strip springing back.

        So a pull up that cannot reach the preference changes nothing: a
        short column leaves spare pixels in the stack for the pane to move
        into, but the rows that fit there are the rows a fitted pane already
        shows, and writing them would make a pull *up* lower the preference.
        No drag records more rows than fit.
        """
        if self._snapping:
            return
        area = self.favourites_scroll
        height = self.favourites_splitter.sizes()[1]
        if height == self._drag_from_height:
            self._reapply_favourite_rows()
            return
        rows = area.rows_for_height(height)
        room = self._pane_room()
        if room is not None:
            rows = min(rows, area.rows_that_fit(room))
        start = self._drag_from_height
        # Snapped back to the rows it showed: a fitted pane's rows are not the preference.
        if start is not None and rows == area.rows_for_height(start):
            self._reapply_favourite_rows()
            return
        self._set_pane_height(area.rows_height(rows))
        self._drag_from_height = self.favourites_splitter.sizes()[1]
        if rows != area.preferred_rows:
            area.set_preferred_rows(rows)
            self.favourite_rows_dragged.emit(rows)

    def drawing_colour(self) -> tuple[int, int, int, int] | None:
        """The RGBA Add would take: the selected palette entry on an indexed
        document, the primary colour otherwise, None with nothing open."""
        document = self._document
        if document is None:
            return None
        if document.kind is PixelKind.INDEX8 and document.palette is not None:
            index = self.palette_panel.selected_index
            if not 0 <= index < len(document.palette):
                return None
            return tuple(int(c) for c in document.palette.entries[index])
        return self.colours_panel.primary_color

    def add_availability(self) -> Availability:
        colour = self.drawing_colour()
        if colour is None:
            return Availability(False, NO_DOCUMENT_REASON)
        return self.favourites.add_availability(colour)

    def set_availability(self) -> Availability:
        """Whether Set can put the drawing colour in the selected slot."""
        slot = self.favourites_strip.selected_slot
        if not 0 <= slot < len(self.favourites):
            return Availability(False, NOTHING_SELECTED_REASON)
        colour = self.drawing_colour()
        if colour is None:
            return Availability(False, NO_DOCUMENT_REASON)
        return self.favourites.replace_availability(slot, colour)

    def select_favourite(self, slot: int) -> None:
        """Select `slot` (or none with -1) as a program, not a click: emits
        nothing, but the buttons that act on the selection follow it."""
        self.favourites_strip.set_selected_slot(slot)
        self._update_favourite_buttons()

    def set_document(self, document) -> None:
        """Feed both panels, then show and title whichever one the document's
        `kind` can use. `kind` rather than `palette` because it names the
        thing actually being decided; `Document.validate()` keeps the two
        equivalent, so either predicate would answer the same way."""
        self._document = document
        self.palette_panel.set_document(document)
        self.colours_panel.set_document(document)
        # Also the strip's only repaint after a palette edit on the same document.
        self.favourites_strip.set_document(document)

        if document is None:
            self.stack.setCurrentWidget(self._empty_page)
            self.setWindowTitle("Colours")
        elif document.kind is PixelKind.INDEX8:
            self.stack.setCurrentWidget(self.palette_panel)
            self.setWindowTitle("Palette")
        else:
            self.stack.setCurrentWidget(self.colours_panel)
            self.setWindowTitle("Colours")
        if self.stack.currentWidget() is not self._fitted_page:
            self._fit_stack_to_page()
        self._update_favourite_buttons()

    def _fit_stack_to_page(self) -> None:
        """Give the stack the shown page's height floor, not the tallest page's.
        Vertical only: the width stays the max over the pages (module docstring)."""
        current = self.stack.currentWidget()
        for page, vertical in self._page_vertical_policies.items():
            policy = page.sizePolicy()
            policy.setVerticalPolicy(vertical if page is current else QSizePolicy.Ignored)
            page.setSizePolicy(policy)
        self._fitted_page = current
        self.stack.updateGeometry()

    def _update_favourite_buttons(self, *_ignored) -> None:
        states = [
            (self.add_favourite_button, self.add_availability(), ADD_TIP),
            (self.set_favourite_button, self.set_availability(), SET_TIP),
            (
                self.remove_favourite_button,
                Availability(True)
                if self.favourites_strip.selected_slot >= 0
                else Availability(False, NOTHING_SELECTED_REASON),
                REMOVE_TIP,
            ),
        ]
        menu_states = self.favourite_menu_availability()
        for command_id, action in self._favourite_actions.items():
            states.append((action, menu_states[command_id], _MENU_TIPS[command_id]))
        for control, availability, tip in states:
            text = tip if availability.enabled else availability.reason
            control.setEnabled(availability.enabled)
            control.setToolTip(text)
            control.setStatusTip(text)

    def reset_favourite_interaction(self) -> None:
        """The strip's `reset_interaction`, keeping the gestures tooltip it clears."""
        self.favourites_strip.reset_interaction()
        self._favourite_hovered(-1)

    def _favourite_hovered(self, slot: int) -> None:
        description = self.favourite_description(slot)
        self.favourites_strip.setToolTip(
            f"{description}\n{FAVOURITE_GESTURES_TIP}" if description else FAVOURITE_GESTURES_TIP
        )

    def _favourite_selected(self, slot: int) -> None:
        self._update_favourite_buttons()

    def favourite_description(self, slot: int) -> str:
        """`slot`'s colour, then either the index it applies as or why it
        cannot be applied. Empty for no slot."""
        strip = self.favourites_strip
        if not 0 <= slot < len(strip.favourites):
            return ""
        text = to_hex(strip.favourites[slot])
        availability = strip.availability(slot)
        if not availability.enabled:
            return f"{text}: {availability.reason}"
        index = strip.palette_index(slot)
        return text if index is None else f"{text}: index {index}"


_MENU_TIPS = {
    "favourites-load": LOAD_TIP,
    "favourites-save": SAVE_TIP,
    "favourites-import": IMPORT_TIP,
    "favourites-clear": CLEAR_TIP,
}


def _text_button(text: str) -> QToolButton:
    button = QToolButton()
    button.setText(text)
    button.setToolButtonStyle(Qt.ToolButtonTextOnly)
    return button
