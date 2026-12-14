"""daubED's own colour picker: a wheel plus exact RGB, HSV, alpha and hex.

**Ours rather than `QColorDialog`, so it is the same picker everywhere.** Qt
hands that dialog to the platform where it can: the GTK chooser under a GTK
platform theme, `NSColorPanel` on macOS, and its own widget dialog elsewhere.
Even the widget dialog speaks different conventions from the Colours dock: S
and V run 0-255 where the dock shows percent, its HTML field takes `#RRGGBB`
with alpha only in a separate box, and its preview paints a half-transparent
colour as a flat opaque block. This dialog speaks the dock's: RRGGBBAA hex,
S/V in percent, hue kept through grey, alpha shown over checks.

**Assembled from parts that already exist.** `ColourWheel`, `TrackedColour`
and the hex field come from `colours_panel`, the spin-and-slider rows are
`OptionSliderField`, and the Old/New previews are the dock's own `Swatch`.
This module imports from those, never the reverse.

**One colour model, the one the dock uses.** `TrackedColour` holds the
hue-through-grey rule, so a grey a caller opens with keeps its hue,
and the HSV handed back is the dialog's exact value rather than one
recomputed from rounded RGB (which moves a low-saturation hue by a degree
or more). A wheel pick sets hue and saturation; RGB is derived, never the
reverse.

**Nothing changes until OK.** No live preview, so Cancel needs no undo: it is
the caller's existing `None` path.

**The optional grids are snapshots, not another palette.** Recent colours
(picker accepts and Colour Wheel dock settles), settings defaults and
favourites come from the caller and hold no separate store here. Every
swatch sets an RGBA colour, even when the caller is recolouring an indexed
palette entry. The canvas eyedropper covers picking
from an image once this dialog is closed; there is no screen picker.

**Keyboard**: every row label has a mnemonic and is the buddy of its spin box,
the sliders take focus only on click, so each row is one Tab stop, and the
wheel takes no focus at all (every value it sets has a spin box). Enter in the
hex field or a spin box commits that field and then presses OK: Qt 5.15's
line edit and spin box both apply the value and ignore Return, which then
reaches the dialog's default button.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from PyQt5.QtCore import QEvent, QObject, Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from daubed.core.availability import Availability
from daubed.core.favourites import FavouriteColours, to_hex
from daubed.ui.colours_panel import (
    GRADIENT_KEYS,
    HSV_KEYS,
    PERCENT_KEYS,
    RGB_KEYS,
    SLIDER_ROWS,
    ColourWheel,
    Swatch,
    TrackedColour,
    from_percent,
    hex_entry,
    parse_hex_input,
    slider_gradient_stops,
    to_percent,
)
from daubed.ui.favourites_strip import FavouritesScrollArea, FavouritesStrip
from daubed.ui.option_fields import OptionSliderField

#: The wheel's edge in the dialog, in logical pixels.
WHEEL_EDGE = 200

#: Each row's label, with its mnemonic. `He&x` rather than `&Hex`, which
#: would collide with Hue's `&H`.
ROW_LABELS = {"r": "&R", "g": "&G", "b": "&B", "h": "&H", "s": "&S", "v": "&V", "a": "&A"}
HEX_LABEL = "He&x"

#: Larger than the dock's swatches, in the stylesheet like theirs: a
#: stylesheet `min-width` is re-applied at polish, over `setMinimumSize`.
SWATCH_STYLE = "QToolButton { border: none; min-width: 56px; min-height: 32px; }"

#: Extra space above each grid caption, so a caption reads as heading the grid
#: below it rather than trailing the one above.
CAPTION_GAP = 4

OLD_TIP = "The colour this picker opened with. Click it to go back to that colour."
NEW_TIP = "The colour OK will set."


@dataclass(frozen=True)
class ColourSwatches:
    """An open-time snapshot; `remember` records changed picker accepts only
    (the Colour Wheel dock feeds the same Recent list on its own)."""

    recent: tuple[tuple[int, int, int, int], ...]
    defaults: tuple[tuple[int, int, int, int], ...]
    favourites: tuple[tuple[int, int, int, int], ...]
    remember: Callable[[tuple[int, int, int, int]], None] | None = None


#: Only an accept or a settle that changed the colour is kept, and only until exit.
RECENT_EMPTY_TIP = (
    "A colour you change in a picker and keep with OK, or settle on in the "
    "Colour Wheel panel, appears here until daubED closes."
)


class PickerSwatchGrid(FavouritesStrip):
    """A picker edits any RGBA colour, independent of a document's palette."""

    #: Shows colours, owns none: no drag to reorder, and the dialog's own
    #: double-click (pick and accept) is the only one.
    EDITABLE = False

    def __init__(self, colours, section: str, empty_tip: str, parent=None) -> None:
        super().__init__(parent)
        self._section = section
        self._empty_tip = empty_tip
        self.setFocusPolicy(Qt.NoFocus)
        self.set_favourites(FavouriteColours(colours))
        self.hovered.connect(self._show_tooltip)
        self._show_tooltip(-1)

    def availability(self, slot: int) -> Availability:
        return Availability(True)

    def _show_tooltip(self, slot: int) -> None:
        self.setToolTip(
            f"{self._section}: {to_hex(self.favourites[slot])[1:].upper()}"
            if slot >= 0
            else self._empty_tip
        )


#: Every row, in `SLIDER_ROWS` order.
ALL_ROWS = tuple(key for key, *_ in SLIDER_ROWS)

#: Alpha's tip where no swatch is selected: the dock's text names its selected swatch.
ALPHA_TIP = "Opacity, from 0 (clear) to 255 (solid)."


class PickerControls(QObject):
    """The wheel, the hex field and the spin-and-slider rows, editing one
    `TrackedColour`. Owns the widgets but places none of them: the dialog puts
    the wheel beside the rows, the Colour Wheel dock above them.

    `edited` fires after each user change that moved the colour, never for an
    unchanged hex re-entry, so a caller announcing the colour live does not
    re-run a live tool for nothing.
    """

    edited = pyqtSignal()

    def __init__(
        self,
        colour: TrackedColour,
        *,
        rows: tuple[str, ...] = ALL_ROWS,
        labels: dict[str, str] | None = None,
        hex_label: str = HEX_LABEL,
        slider_focus=Qt.ClickFocus,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._colour = colour
        labels = ROW_LABELS if labels is None else labels

        self.wheel = ColourWheel()
        self.wheel.picked_hs.connect(self._on_wheel_picked)

        self.hex_edit = hex_entry()
        self.hex_edit.editingFinished.connect(self._on_hex_edited)
        self.hex_label = QLabel(hex_label)
        self.hex_label.setBuddy(self.hex_edit)

        #: Key to its spin-and-slider row, in `SLIDER_ROWS` order.
        self.fields: dict[str, OptionSliderField] = {}
        #: Key to its row label, the spin box's buddy.
        self.labels: dict[str, QLabel] = {}
        for key, _label, maximum, tip in SLIDER_ROWS:
            if key not in rows:
                continue
            if key == "a":
                tip = ALPHA_TIP
            field = OptionSliderField(0, maximum, gradient="")
            field.setToolTip(tip)
            field.setStatusTip(tip)
            field.slider.setFocusPolicy(slider_focus)
            # A bound method, not a lambda: a spin box commits typed text on
            # focus-out, which can come while its owner is being destroyed.
            field.valueChanged.connect(self._on_field_value)
            label = QLabel(labels[key])
            label.setBuddy(field.spin)
            self.fields[key] = field
            self.labels[key] = label

    @property
    def colour(self) -> TrackedColour:
        return self._colour

    def set_colour(self, colour: TrackedColour) -> None:
        """Edit `colour` from now on, and show it."""
        self._colour = colour
        self.sync()

    def _changed(self, before) -> None:
        self.sync()
        if self._snapshot() != before:
            self.edited.emit()

    def _snapshot(self):
        return self._colour.rgba, self._colour.hsv

    def _on_wheel_picked(self, hue: int, saturation: int) -> None:
        """Hue and saturation from the wheel; value and alpha stay."""
        before = self._snapshot()
        self._colour.set_hsv_component(0, hue)
        self._colour.set_hsv_component(1, saturation)
        self._changed(before)

    def _on_field_value(self, amount: int) -> None:
        sender = self.sender()
        for key, field in self.fields.items():
            if field is sender:
                self._on_field_edited(key, amount)
                return

    def _on_field_edited(self, key: str, amount: int) -> None:
        before = self._snapshot()
        if key in RGB_KEYS:
            self._colour.set_rgb_channel(RGB_KEYS.index(key), amount)
        elif key in HSV_KEYS:
            self._colour.set_hsv_component(
                HSV_KEYS.index(key),
                from_percent(amount) if key in PERCENT_KEYS else amount,
            )
        else:
            self._colour.set_alpha(amount)
        self._changed(before)

    def _on_hex_edited(self) -> None:
        """Commit on Enter or focus-out. An unchanged value is not re-applied:
        that would recompute HSV from RGB and lose an exact hue."""
        before = self._snapshot()
        rgba = parse_hex_input(self.hex_edit.text())
        if rgba != self._colour.rgba:
            self._colour.set_rgba(rgba)
        self._changed(before)

    def sync(self) -> None:
        """Push the colour out to every control, emitting nothing back."""
        red, green, blue, alpha = self._colour.rgba
        hue, saturation, value = self._colour.hsv
        blocked = self.hex_edit.blockSignals(True)
        self.hex_edit.setText(f"{red:02X}{green:02X}{blue:02X}{alpha:02X}")
        self.hex_edit.blockSignals(blocked)
        for key, amount in zip(
            ALL_ROWS, (red, green, blue, hue, saturation, value, alpha)
        ):
            if key in self.fields:
                self.fields[key].show_value(
                    to_percent(amount) if key in PERCENT_KEYS else amount
                )
        for key in GRADIENT_KEYS:
            if key in self.fields:
                self.fields[key].set_gradient(slider_gradient_stops(key, hue))
        self.wheel.set_value(value)
        self.wheel.set_marker(hue, saturation)


class ColourDialog(QDialog):
    """Pick one RGBA colour. Read `rgba` and `hsv` after `exec_()` accepts."""

    def __init__(
        self,
        rgba,
        title: str,
        parent=None,
        *,
        hsv=None,
        swatches: ColourSwatches | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self._start = TrackedColour(rgba, hsv)
        self._colour = TrackedColour(self._start.rgba, self._start.hsv)

        self.controls = PickerControls(self._colour, parent=self)
        self.controls.edited.connect(self._sync)
        self.wheel = self.controls.wheel
        self.wheel.setFixedSize(WHEEL_EDGE, WHEEL_EDGE)
        self.hex_edit = self.controls.hex_edit
        #: Key to its spin-and-slider row, in `SLIDER_ROWS` order.
        self.fields: dict[str, OptionSliderField] = self.controls.fields

        self.old_swatch = Swatch()
        self.old_swatch.setStyleSheet(SWATCH_STYLE)
        self.old_swatch.set_color(self._start.rgba)
        self.old_swatch.setToolTip(OLD_TIP)
        self.old_swatch.setAccessibleName("Old colour")
        # A tab stop: it is the only control that restores the start colour.
        self.old_swatch.setFocusPolicy(Qt.TabFocus)
        self.old_swatch.clicked.connect(self.restore_start)
        self.new_swatch = Swatch()
        self.new_swatch.setStyleSheet(SWATCH_STYLE)
        self.new_swatch.setToolTip(NEW_TIP)
        self.new_swatch.setAccessibleName("New colour")
        self.new_swatch.setFocusPolicy(Qt.NoFocus)

        rows = QGridLayout()
        # Sliders take click focus only, so the spin box is the row's one Tab stop.
        for row, key in enumerate(ALL_ROWS):
            rows.addWidget(self.controls.labels[key], row, 0)
            rows.addWidget(self.fields[key], row, 1)

        swatch_row = QHBoxLayout()
        swatch_row.addWidget(QLabel("Old"))
        swatch_row.addWidget(self.old_swatch)
        swatch_row.addSpacing(12)
        swatch_row.addWidget(QLabel("New"))
        swatch_row.addWidget(self.new_swatch)
        swatch_row.addStretch(1)

        hex_row = QHBoxLayout()
        hex_row.addWidget(self.controls.hex_label)
        hex_row.addWidget(self.hex_edit)
        hex_row.addStretch(1)

        controls = QVBoxLayout()
        controls.addLayout(swatch_row)
        controls.addLayout(hex_row)
        controls.addLayout(rows)
        controls.addStretch(1)

        body = QHBoxLayout()
        self.swatch_grids: dict[str, PickerSwatchGrid] = {}
        #: The section name shown above each grid, keyed like `swatch_grids`.
        self.swatch_captions: dict[str, QLabel] = {}
        self.favourites_scroll: FavouritesScrollArea | None = None
        if swatches is None:
            body.addWidget(self.wheel, 0, Qt.AlignTop)
        else:
            column = QWidget()
            column.setFixedWidth(WHEEL_EDGE)
            left = QVBoxLayout(column)
            left.setContentsMargins(0, 0, 0, 0)
            left.addWidget(self.wheel)
            for key, section, name, tip in (
                (
                    "recent", "Recent", "Recent colours",
                    RECENT_EMPTY_TIP,
                ),
                (
                    "defaults", "Defaults", "Default colours",
                    "Default drawing colours, transparent and starter colours.",
                ),
                (
                    "favourites", "Favourites", "Favourite colours",
                    "Colours you add to Favourites appear here.",
                ),
            ):
                grid = PickerSwatchGrid(getattr(swatches, key), section, tip)
                grid.setAccessibleName(name)
                grid.chosen.connect(self._on_swatch_picked)
                grid.installEventFilter(self)
                self.swatch_grids[key] = grid
                caption = QLabel(section)
                caption.setToolTip(tip)
                self.swatch_captions[key] = caption
                left.addSpacing(CAPTION_GAP)
                left.addWidget(caption)
                if key == "favourites":
                    self.favourites_scroll = FavouritesScrollArea(grid, rows=2)
                    left.addWidget(self.favourites_scroll)
                else:
                    left.addWidget(grid)
            left.addStretch(1)
            body.addWidget(column, 0, Qt.AlignTop)
        body.addLayout(controls, 1)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(body)
        layout.addWidget(self.buttons)

        self._set_tab_order()
        self._sync()

    def _set_tab_order(self) -> None:
        """Hex, each row's spin box, Old, then the button box.

        The buttons are deliberately left out of the chain. Tab resolves the
        `QDialogButtonBox` node itself through its focus proxy (OK), so moving
        OK away from that node strands it after Cancel, and Tab from Cancel
        then goes back to OK instead of round to the hex field. Measured.
        """
        chain: list[QWidget] = [self.hex_edit]
        chain += [self.fields[key].spin for key, *_ in SLIDER_ROWS]
        chain.append(self.old_swatch)
        for first, second in zip(chain, chain[1:]):
            QWidget.setTabOrder(first, second)

    # ------------------------------------------------------------------
    # The colour
    # ------------------------------------------------------------------

    @property
    def rgba(self) -> tuple[int, int, int, int]:
        return self._colour.rgba

    @property
    def hsv(self) -> tuple[int, int, int]:
        """`(h 0-359, s 0-255, v 0-255)`, exactly as edited."""
        return self._colour.hsv

    def restore_start(self) -> None:
        """Put the colour back to what the dialog opened with, HSV included."""
        self._colour.set_rgba_hsv(self._start.rgba, self._start.hsv)
        self._sync()

    def _on_swatch_picked(self, rgba) -> None:
        self._colour.set_rgba(rgba)
        self._sync()

    def eventFilter(self, watched, event) -> bool:
        if watched in self.swatch_grids.values() and event.type() in (
            QEvent.MouseButtonPress,
            QEvent.MouseButtonDblClick,
        ):
            # A right click must not move the strip's independent slot ring.
            if event.button() == Qt.RightButton:
                return True
            if (
                event.type() == QEvent.MouseButtonDblClick
                and event.button() == Qt.LeftButton
            ):
                slot = watched.slot_at(event.pos().x(), event.pos().y())
                if slot >= 0:
                    self._on_swatch_picked(watched.favourites[slot])
                    self.accept()
                    return True
        return super().eventFilter(watched, event)

    def _sync(self) -> None:
        """Push the colour out to every view of it, emitting nothing back."""
        self.controls.sync()
        self.new_swatch.set_color(self._colour.rgba)
        for grid in self.swatch_grids.values():
            colours = grid.favourites.colours
            grid.set_selected_slot(colours.index(self.rgba) if self.rgba in colours else -1)


def ask_colour_hsv(
    parent, rgba, title: str, *, hsv=None, swatches: ColourSwatches | None = None
):
    """`(rgba, hsv)` as picked, or None if cancelled. `hsv` seeds the
    remembered hue, so a grey opens on the caller's hue rather than red."""
    dialog = ColourDialog(rgba, title, parent, hsv=hsv, swatches=swatches)
    try:
        if dialog.exec_() != QDialog.Accepted:
            return None
        if (
            swatches is not None and swatches.remember is not None
            and dialog.rgba != dialog._start.rgba
        ):
            swatches.remember(dialog.rgba)
        return dialog.rgba, dialog.hsv
    finally:
        dialog.deleteLater()


def ask_colour(
    parent, rgba, title: str, *, hsv=None, swatches: ColourSwatches | None = None
):
    """The picked RGBA, or None if cancelled."""
    chosen = ask_colour_hsv(parent, rgba, title, hsv=hsv, swatches=swatches)
    return None if chosen is None else chosen[0]


__all__ = [
    "RECENT_EMPTY_TIP",
    "ColourDialog",
    "ColourSwatches",
    "PickerSwatchGrid",
    "ask_colour",
    "ask_colour_hsv",
]
