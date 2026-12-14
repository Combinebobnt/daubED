"""The Colour Wheel dock: the drawing colour's wheel, edited live while painting.

**A dock of its own, not the wheel back on the Colours page.** The Colours page
keeps compact slider rows and exact entry, the user's call after using a wheel
there; this is a separate panel the user can show, hide, tab or float.

**A view of `ColoursPanel`, owning no colour state.** It edits the active slot's
`TrackedColour` in place and asks the panel to announce it, so every change
reaches the tools along the one path a Colours slider move takes. One active
slot, two views of it: clicking a swatch here or on the Colours page moves both.

**Live, with no undo**, the same as the Colours page: a drawing colour is not
document state, and there is no OK to wait for.

**Only Value and Alpha rows.** The wheel sets hue and saturation but neither of
these, and both change how the disc reads. Exact RGB and HSV entry is the
Colours page's job, and every extra row here costs wheel height.

**Focus stays on the canvas.** Mouse controls take no focus, the scroll area
included (a scroll area defaults to strong focus and would catch every click
on a child that declines it). The spin boxes and hex field take focus to be
typed into, and `field_settled` asks the window to hand it back once an edit
finishes. Row labels carry no mnemonics, which would collide with the menu
bar's. A floated dock is its own window, so clicking it takes the keyboard
until the canvas is clicked.

**When a colour is remembered (a settle).** Recent is fed at the end of a
drag (the wheel's release, a slider's release), and for any other edit once
the edits pause for `SETTLE_DELAY_MS`, only when the colour differs from the
last one settled. So a wheel drag is one Recent entry, not one per mouse move,
and a run of spin-arrow clicks, mouse-wheel notches or slider page steps is
one entry rather than ten that flush Recent's whole capacity. A pending settle
lands at once when the edit visibly ends (Enter or focus-out in a field, a
Recent click), when the slot changes and when the dock hides. A change made
elsewhere (a Colours slider, Swap, the eyedropper) re-seeds that value rather
than being credited here.
"""

from __future__ import annotations

from PyQt5.QtCore import QEvent, QObject, Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QDockWidget,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from daubed.core.favourites import FavouriteColours
from daubed.ui.colour_dialog import PickerControls, PickerSwatchGrid
from daubed.ui.colours_panel import INDEXED_REASON, ColoursPanel, Swatch
from daubed.ui.scroll_areas import ContentSizedScrollArea

COLOUR_WHEEL_OBJECT_NAME = "ColourWheelDock"

#: The rows shown under the wheel; see the module docstring.
WHEEL_DOCK_ROWS = ("v", "a")

#: No mnemonics: inside the main window `&V` and `&A` would take Alt+V and
#: Alt+A from the View and Adjustments menus.
WHEEL_DOCK_LABELS = {"v": "V", "a": "A"}

NO_IMAGE_REASON = "No image open."

#: The pause that ends a run of stepped edits; restarted by each step.
SETTLE_DELAY_MS = 400

SLOT_TIPS = (
    "The colour the left mouse button paints with. Click to edit it here.",
    "The colour the right mouse button paints with. Click to edit it here.",
)

RECENT_TIP = (
    "Colours you settle on here or keep with OK in a picker, newest first, "
    "until daubED closes. Click one to use it."
)


class ColourWheelDock(QDockWidget):
    """The active drawing colour's wheel, value, alpha, hex and Recent row."""

    #: Declared so the window wires every panel the same way. Never emitted.
    document_changed = pyqtSignal()
    #: A spin box or the hex field finished an edit; the window may refocus
    #: the canvas.
    field_settled = pyqtSignal(QObject)
    #: The colour settled on a new value worth remembering in Recent.
    colour_settled = pyqtSignal(tuple)

    def __init__(self, parent, panel: ColoursPanel) -> None:
        super().__init__("Colour Wheel", parent)
        self.setObjectName(COLOUR_WHEEL_OBJECT_NAME)
        self._panel = panel
        self._announcing = False
        self._settled = panel.active_tracked.rgba
        # The colour a stepped edit left, held until the steps pause.
        self._pending: tuple | None = None
        self._settle_timer = QTimer(self)
        self._settle_timer.setSingleShot(True)
        self._settle_timer.setInterval(SETTLE_DELAY_MS)
        self._settle_timer.timeout.connect(self.flush_settle)

        self.slot_swatches = (Swatch(), Swatch())
        for slot, (swatch, tip) in enumerate(zip(self.slot_swatches, SLOT_TIPS)):
            swatch.setToolTip(tip)
            swatch.setAccessibleName(("Primary", "Secondary")[slot] + " colour")
            swatch.setFocusPolicy(Qt.NoFocus)
            swatch.clicked.connect(lambda _=False, s=slot: panel.set_active_slot(s))

        self.controls = PickerControls(
            panel.active_tracked,
            rows=WHEEL_DOCK_ROWS,
            labels=WHEEL_DOCK_LABELS,
            hex_label="Hex",
            slider_focus=Qt.NoFocus,
            parent=self,
        )
        self.controls.edited.connect(self._on_edited)
        self.wheel = self.controls.wheel
        # Takes the leftover height; the disc is painted centred in its rect.
        self.wheel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.wheel.pick_finished.connect(self._settle)
        self.hex_edit = self.controls.hex_edit
        self.fields = self.controls.fields
        # Bound methods, not lambdas: a focus-out while the dock is being
        # destroyed still finishes the edit, and PyQt drops a dead receiver's method.
        for field in self.fields.values():
            field.slider.sliderReleased.connect(self._settle)
            field.spin.editingFinished.connect(self._on_field_finished)
        self.hex_edit.editingFinished.connect(self._on_field_finished)

        self.recent = PickerSwatchGrid((), "Recent", RECENT_TIP)
        self.recent.setAccessibleName("Recent colours")
        self.recent.chosen.connect(self._on_recent_chosen)
        self.recent.installEventFilter(self)

        self.reason = QLabel()
        self.reason.setWordWrap(True)

        slot_row = QHBoxLayout()
        for swatch in self.slot_swatches:
            slot_row.addWidget(swatch)
        slot_row.addStretch(1)

        hex_row = QHBoxLayout()
        hex_row.addWidget(self.controls.hex_label)
        hex_row.addWidget(self.hex_edit)
        hex_row.addStretch(1)

        rows = QGridLayout()
        rows.setVerticalSpacing(2)
        for row, key in enumerate(WHEEL_DOCK_ROWS):
            rows.addWidget(self.controls.labels[key], row, 0)
            rows.addWidget(self.fields[key], row, 1)

        contents = QWidget()
        body = QVBoxLayout(contents)
        body.setContentsMargins(4, 4, 4, 4)
        body.setSpacing(4)
        body.addLayout(slot_row)
        body.addWidget(self.wheel, 1)
        body.addLayout(hex_row)
        body.addLayout(rows)
        self.recent_caption = QLabel("Recent")
        self.recent_caption.setToolTip(RECENT_TIP)
        body.addWidget(self.recent_caption)
        body.addWidget(self.recent)
        body.addWidget(self.reason)

        # Scrolls rather than growing the column, as Palette Preview does.
        self.scroll = ContentSizedScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setFocusPolicy(Qt.NoFocus)
        self.scroll.setWidget(contents)
        self.setWidget(self.scroll)

        panel.primary_changed.connect(self._on_panel_changed)
        panel.secondary_changed.connect(self._on_panel_changed)
        panel.active_slot_changed.connect(self._on_panel_changed)

        self._resync()
        self.set_document(None)

    # ------------------------------------------------------------------
    # The colour
    # ------------------------------------------------------------------

    def _resync(self) -> None:
        panel = self._panel
        for slot, swatch in enumerate(self.slot_swatches):
            swatch.set_color(panel.primary_color if slot == 0 else panel.secondary_color)
            swatch.set_active(panel.active_slot == slot)
        # Re-pointed every time: Reset builds the panel fresh tracked colours.
        self.controls.set_colour(panel.active_tracked)
        self._mark_recent()

    def _on_panel_changed(self, *_args) -> None:
        if not self._announcing:
            # Before the reseed: the pending colour was this dock's edit.
            self.flush_settle()
        self._resync()
        if not self._announcing:
            self._settled = self._panel.active_tracked.rgba

    def _on_edited(self) -> None:
        self._announcing = True
        try:
            self._panel.announce_active()
        finally:
            self._announcing = False
        if self._dragging():
            # A drag after a run of steps: the steps' colour is its own entry.
            self.flush_settle()
        else:
            self._pending = self._panel.active_tracked.rgba
            self._settle_timer.start()

    def _dragging(self) -> bool:
        return self.wheel.is_tracking or any(
            field.slider.isSliderDown() for field in self.fields.values()
        )

    def _settle(self) -> None:
        """A drag ended: remember the colour it reached."""
        self._settle_timer.stop()
        self._pending = None
        self._remember(self._panel.active_tracked.rgba)

    def flush_settle(self) -> None:
        """Land a pending stepped edit now rather than after the pause."""
        self._settle_timer.stop()
        rgba, self._pending = self._pending, None
        if rgba is not None:
            self._remember(rgba)

    def _remember(self, rgba) -> None:
        if rgba != self._settled:
            self._settled = rgba
            self.colour_settled.emit(rgba)

    def _on_field_finished(self) -> None:
        self.flush_settle()
        self.field_settled.emit(self.sender())

    def _on_recent_chosen(self, rgba) -> None:
        tracked = self._panel.active_tracked
        if tuple(rgba) == tracked.rgba:
            return
        tracked.set_rgba(rgba)
        self._on_edited()
        self.flush_settle()

    def hideEvent(self, event) -> None:
        self.flush_settle()
        super().hideEvent(event)

    def eventFilter(self, watched, event) -> bool:
        # A right click must not move the strip's independent slot ring.
        if (
            watched is self.recent
            and event.type() in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick)
            and event.button() == Qt.RightButton
        ):
            return True
        return super().eventFilter(watched, event)

    # ------------------------------------------------------------------
    # Recent
    # ------------------------------------------------------------------

    def set_recent(self, colours) -> None:
        """Show the window's recent colours; the dock holds no store."""
        self.recent.set_favourites(FavouriteColours(tuple(colours)))
        self._mark_recent()

    def _mark_recent(self) -> None:
        colours = self.recent.favourites.colours
        rgba = self._panel.active_tracked.rgba
        self.recent.set_selected_slot(colours.index(rgba) if rgba in colours else -1)

    # ------------------------------------------------------------------
    # Document
    # ------------------------------------------------------------------

    def set_document(self, document) -> None:
        """Disabled, with the Colours page's reason, unless truecolour."""
        from daubed.core.layer import PixelKind

        indexed = document is not None and document.kind is PixelKind.INDEX8
        enabled = document is not None and not indexed
        for widget in (
            *self.slot_swatches,
            self.wheel,
            self.hex_edit,
            self.controls.hex_label,
            *self.fields.values(),
            *self.controls.labels.values(),
            self.recent_caption,
            self.recent,
        ):
            widget.setEnabled(enabled)
        reason = "" if enabled else (INDEXED_REASON if indexed else NO_IMAGE_REASON)
        self.reason.setText(reason)
        self.reason.setVisible(bool(reason))


__all__ = [
    "COLOUR_WHEEL_OBJECT_NAME",
    "ColourWheelDock",
]
