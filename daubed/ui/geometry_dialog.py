"""The Resize Image / Canvas Size dialog: one class, a mode flag.

**One dialog rather than two.** Both ask for a new size through the same
width/height boxes, the same pixels-or-percentage choice and the same
maintain-aspect-ratio checkbox; the only thing that differs is the 3x3 anchor
selector, which only Canvas Size needs (Resize Image has nowhere for existing
content to be placed, since every pixel is resampled rather than kept). A
second class would duplicate every one of those and drift the moment one
changed without the other.

**Modal, applied once, on Accept.** `operation_dialog.OperationDialog` is the
precedent this follows rather than `offsets_dialog.OffsetsDialog`'s modeless,
apply-live shape: an operation's parameter dialog collects values locally and
hands them back only after `exec_()` returns `Accepted`, which is what lets a
Cancel discard a half-typed size instead of needing to undo a written one.
Sizing a whole document has no live-preview surface the way a sprite-offset
crosshair does, so there is nothing modelessness would buy here.

**Reopens on the last accepted answer** (`remembered=`, `opening_state`),
undo or not, the program-wide rule `dialog_memory` records. Restore Defaults
puts back what it opens on with no memory: the image's own size.

**Plain `QSpinBox`, not `OptionSpinBox`.** The latter exists so an unmodified
letter typed into a focused box still reaches a tool shortcut, which matters
only while the canvas coexists with the box, as it does for the modeless
offsets editor. A modal `exec_()` blocks the main window's event loop
entirely, so no tool shortcut can fire while this is open; `settings_dialog`'s
own width/height boxes are the same plain `QSpinBox` for the same reason.

**The width and height boxes always agree on one pixel size (`self._pixels`),
whatever unit is currently displayed.** Switching units re-renders the same
pixels through `pixels_to_percent`/`percent_to_pixels` rather than reinterpreting
whatever number happens to be sitting in the box, so 50% of a 200px image
reads as 100px after switching back to Pixels, not as "whatever 50 pixels is".
A reentrancy flag (`self._updating`) guards the pair: maintaining aspect ratio
writes the other box's value, which would otherwise fire that box's own
`valueChanged` and write back into this one.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from PyQt5.QtCore import QSize, Qt
from PyQt5.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from daubed.core.geom_ops import Anchor
from daubed.core.geometry import Size
from daubed.core.layer import PixelKind
from daubed.core.transform import RESAMPLE_CHOICES, RESAMPLE_TIPS, Resample
from daubed.ui.icons import DialogIconButton

#: The largest edge this dialog will ask for. Matches the range
#: `settings_dialog`'s own "New image size" boxes already use: a bound taken
#: from a precedent already shipped rather than invented fresh here.
MAX_DIMENSION = 10000

#: The percentage range's own ceiling. Independent of `MAX_DIMENSION` because
#: the two units answer different questions (an absolute pixel cap against a
#: multiple of the original), and 1000% of a 1px image is still 1 pixel away
#: from useful while nowhere near `MAX_DIMENSION`.
MAX_PERCENT = 1000

UNIT_PIXELS = "Pixels"
UNIT_PERCENT = "Percent"


class Mode(Enum):
    """Which of the two commands is driving this dialog."""

    RESIZE = "resize"
    CANVAS_SIZE = "canvas_size"


class FillChoice(Enum):
    """What a Canvas Size expansion places in the region the old canvas did
    not cover. `TRANSPARENT` is the only choice ever offered on an indexed
    document: the other four need to become a palette index, and mapping an
    arbitrary colour onto the nearest one is not built."""

    TRANSPARENT = "transparent"
    PRIMARY = "primary"
    SECONDARY = "secondary"
    WHITE = "white"
    BLACK = "black"


#: The combo's build order; Transparent first, as the one choice an indexed document keeps.
FILL_ORDER: tuple[FillChoice, ...] = (
    FillChoice.TRANSPARENT,
    FillChoice.PRIMARY,
    FillChoice.SECONDARY,
    FillChoice.WHITE,
    FillChoice.BLACK,
)

FILL_LABELS: dict[FillChoice, str] = {
    FillChoice.TRANSPARENT: "Transparent",
    FillChoice.PRIMARY: "Primary Colour",
    FillChoice.SECONDARY: "Secondary Colour",
    FillChoice.WHITE: "White",
    FillChoice.BLACK: "Black",
}

FILL_INDEXED_UNAVAILABLE = (
    "Not available on an indexed document: this fill would have to become a "
    "palette index, and mapping an arbitrary colour onto the nearest one is "
    "not built yet."
)

#: `core.transform.RESAMPLE_CHOICES` in order; Move's Sampling reads the same
#: table, so the two never label a mode differently. `NEAREST` is first: the
#: default. Indexed documents can use it and RotSprite, the two that only copy.
RESAMPLE_ORDER: tuple[Resample, ...] = tuple(member for member, _ in RESAMPLE_CHOICES)

RESAMPLE_LABELS: dict[Resample, str] = dict(RESAMPLE_CHOICES)

RESAMPLE_INDEXED_UNAVAILABLE = (
    "Not available on an indexed document: blending palette indices is "
    "arithmetic on labels, not colours. An indexed image can use Nearest "
    "Neighbor or RotSprite."
)

#: The same two refusals when the active image is truecolour but another
#: selected one is indexed, which narrows what the whole run can take.
FILL_SELECTION_INDEXED_UNAVAILABLE = (
    "Not available while an indexed image is among those selected: its fill "
    "would have to become a palette index, and mapping an arbitrary colour "
    "onto the nearest one is not built yet."
)
RESAMPLE_SELECTION_INDEXED_UNAVAILABLE = (
    "Not available while an indexed image is among those selected: blending "
    "palette indices is arithmetic on labels, not colours. Nearest Neighbor "
    "and RotSprite work on every image."
)


#: The dialog's window title per mode. Not the menu text: the menu keeps its
#: own ampersanded, ellipsis-carrying wording, and a dialog title is a
#: different string read in a different place.
MODE_TITLES = {
    Mode.RESIZE: "Resize Image",
    Mode.CANVAS_SIZE: "Canvas Size",
}

#: The 3x3 grid's layout, row-major, matching `geom_ops.Anchor`'s own naming.
_ANCHOR_GRID: tuple[tuple[Anchor, ...], ...] = (
    (Anchor.TOP_LEFT, Anchor.TOP, Anchor.TOP_RIGHT),
    (Anchor.LEFT, Anchor.CENTER, Anchor.RIGHT),
    (Anchor.BOTTOM_LEFT, Anchor.BOTTOM, Anchor.BOTTOM_RIGHT),
)

#: Each button's accessible name ends in this. Written out rather than taken
#: from the enum's value, which spells the middle one "center".
_ANCHOR_LABELS: dict[Anchor, str] = {
    Anchor.TOP_LEFT: "top left",
    Anchor.TOP: "top",
    Anchor.TOP_RIGHT: "top right",
    Anchor.LEFT: "left",
    Anchor.CENTER: "centre",
    Anchor.RIGHT: "right",
    Anchor.BOTTOM_LEFT: "bottom left",
    Anchor.BOTTOM: "bottom",
    Anchor.BOTTOM_RIGHT: "bottom right",
}

#: The glyph a button wears, keyed by its `(column, row)` step from the chosen
#: one: the marker on the chosen button and an arrow pointing straight away
#: from it on each neighbour, diagonals included. A button two steps away on
#: either axis is not in here and stays blank, as in Paint.NET and GIMP.
ANCHOR_GLYPHS: dict[tuple[int, int], str] = {
    (0, 0): "anchor-marker",
    (0, -1): "anchor-arrow-up",
    (1, -1): "anchor-arrow-up-right",
    (1, 0): "anchor-arrow-right",
    (1, 1): "anchor-arrow-down-right",
    (0, 1): "anchor-arrow-down",
    (-1, 1): "anchor-arrow-down-left",
    (-1, 0): "anchor-arrow-left",
    (-1, -1): "anchor-arrow-up-left",
}

#: One of the sizes `icons` renders at, so the glyph is never rescaled.
ANCHOR_ICON_SIZE = 16


@dataclass(frozen=True)
class GeometryAnswer:
    """What a Resize Image or Canvas Size dialog was accepted with."""

    unit: str
    source: Size
    result: Size
    percent: tuple[int, int]
    maintain_aspect: bool
    anchor: Anchor
    fill: FillChoice
    resample: Resample


def opening_state(
    answer: GeometryAnswer | None, current: Size
) -> tuple[str, Size, tuple[int, int]]:
    """The unit, pixel size and box values a dialog opens on over `current`.

    A remembered pixel size is reused only over an image the size it was
    applied to (the undo case): from any other size it would be a guess, so
    the image's own size is offered instead. Percent carries across sizes and
    is always reused, and the boxes show the remembered percentages
    themselves, since pixels read back as percent drift on odd sizes. Over
    the size it was applied to, Percent reopens on the pixels applied, which
    a whole percent may not reach (333 of 1000).
    """
    if answer is None:
        return UNIT_PIXELS, current, (current.w, current.h)
    if answer.unit == UNIT_PERCENT:
        if current == answer.source:
            return UNIT_PERCENT, answer.result, answer.percent
        return UNIT_PERCENT, scaled_by_percent(current, *answer.percent), answer.percent
    if current == answer.source:
        return UNIT_PIXELS, answer.result, (answer.result.w, answer.result.h)
    return UNIT_PIXELS, current, (current.w, current.h)


def select_enabled_data(combo: QComboBox, data, fallback_index: int = 0) -> None:
    """Select `combo`'s item carrying `data`, or `fallback_index` when that
    item is missing or greyed. Code can select a disabled item, so the
    check is needed."""
    index = combo.findData(data)
    if index < 0 or not combo.model().item(index).isEnabled():
        index = fallback_index
    combo.setCurrentIndex(index)


def percent_to_pixels(value: int, original: int) -> int:
    """`value` percent of `original`, at least 1 pixel."""
    return max(1, round(original * value / 100))


def pixels_to_percent(value: int, original: int) -> int:
    """`value` pixels expressed as a percentage of `original`, at least 1%."""
    return max(1, round(value / original * 100))


def scaled_by_percent(size: Size, percent_w: int, percent_h: int) -> Size:
    """`size` scaled by the two percentages, each clamped to 1..MAX_DIMENSION."""
    return Size(
        min(MAX_DIMENSION, percent_to_pixels(percent_w, size.w)),
        min(MAX_DIMENSION, percent_to_pixels(percent_h, size.h)),
    )


def aspect_locked_height(original: Size, new_width: int) -> int:
    """The height that keeps `original`'s own aspect ratio at `new_width`."""
    return max(1, round(new_width * original.h / original.w))


def aspect_locked_width(original: Size, new_height: int) -> int:
    """The width that keeps `original`'s own aspect ratio at `new_height`."""
    return max(1, round(new_height * original.w / original.h))


class AnchorSelector(QWidget):
    """A 3x3 grid of exclusive buttons choosing where existing content sits
    within a resized canvas. `geom_ops.Anchor` names the nine positions; this
    is only the picker, so a caller reads `selected` rather than this widget
    carrying any opinion about what a `Geometry` does with the choice.

    The selection determines which glyph each button wears; the buttons
    resolve its outline against their own faces.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons: dict[Anchor, DialogIconButton] = {}
        self._cells: dict[Anchor, tuple[int, int]] = {}
        #: Each button's current glyph name, "" for blank.
        self._glyphs: dict[Anchor, str] = {}
        grid = QGridLayout(self)
        grid.setSpacing(2)
        for row, anchors in enumerate(_ANCHOR_GRID):
            for column, anchor in enumerate(anchors):
                button = DialogIconButton()
                button.setCheckable(True)
                button.setFixedSize(28, 28)
                button.setIconSize(QSize(ANCHOR_ICON_SIZE, ANCHOR_ICON_SIZE))
                button.setAccessibleName(f"Anchor {_ANCHOR_LABELS[anchor]}")
                button.setToolTip("Where the existing image sits on the new canvas.")
                button.toggled.connect(self._on_toggled)
                self._group.addButton(button)
                self._buttons[anchor] = button
                self._cells[anchor] = (column, row)
                grid.addWidget(button, row, column)
        self.set_selected(Anchor.CENTER)

    @property
    def selected(self) -> Anchor:
        for anchor, button in self._buttons.items():
            if button.isChecked():
                return anchor
        return Anchor.CENTER  # unreachable: the group is exclusive and seeded

    def set_selected(self, anchor: Anchor) -> None:
        self._buttons[anchor].setChecked(True)

    def glyph(self, anchor: Anchor) -> str:
        """The icon name `anchor`'s button wears, or "" for none."""
        return self._glyphs[anchor]

    def reload_icons(self) -> None:
        """Give every button the glyph for its step from the chosen anchor."""
        chosen_column, chosen_row = self._cells[self.selected]
        for anchor, button in self._buttons.items():
            column, row = self._cells[anchor]
            name = ANCHOR_GLYPHS.get((column - chosen_column, row - chosen_row), "")
            self._glyphs[anchor] = name
            button.set_icon_name(name)

    def _on_toggled(self, checked: bool) -> None:
        # The exclusive group toggles the old button off first; only the new
        # one's "on" names the anchor to draw from.
        if checked:
            self.reload_icons()


class GeometryDialog(QDialog):
    """Ask for a new size, in the shape `mode` calls for.

    Holds no document reference beyond the original size it was built from:
    like `OperationDialog`, everything it collects is read back by the caller
    through `result_size()` (and `anchor_value()` in Canvas Size mode) only
    after `exec_()` returns `Accepted`, and applying it is the caller's job.
    """

    def __init__(
        self,
        size: Size,
        mode: Mode,
        parent: QWidget | None = None,
        *,
        kind: PixelKind | None = None,
        size_note: str = "",
        indexed_by_selection: bool = False,
        remembered: GeometryAnswer | None = None,
    ) -> None:
        # `indexed_by_selection`: `kind` is INDEX8 because another selected
        # image is, not the active one, so the greyed items say so.
        # `remembered`: the last accepted answer, which the dialog opens on.
        super().__init__(parent)
        fill_unavailable, resample_unavailable = (
            (FILL_SELECTION_INDEXED_UNAVAILABLE, RESAMPLE_SELECTION_INDEXED_UNAVAILABLE)
            if indexed_by_selection
            else (FILL_INDEXED_UNAVAILABLE, RESAMPLE_INDEXED_UNAVAILABLE)
        )
        self._original = size
        self._mode = mode
        self._pixels = size
        self._updating = False
        # The box last typed in: with the aspect lock on, the other box is derived.
        self._led_by_height = False
        self.setWindowTitle(MODE_TITLES[mode])

        layout = QVBoxLayout(self)

        unit_row = QHBoxLayout()
        unit_label = QLabel("&Units:")
        unit_row.addWidget(unit_label)
        self.unit_combo = QComboBox()
        unit_label.setBuddy(self.unit_combo)
        self.unit_combo.addItem(UNIT_PIXELS)
        self.unit_combo.addItem(UNIT_PERCENT)
        self.unit_combo.currentTextChanged.connect(self._on_unit_changed)
        unit_row.addWidget(self.unit_combo)
        unit_row.addStretch(1)
        layout.addLayout(unit_row)

        # Only for a run over several images whose sizes differ.
        self.size_note = QLabel(size_note)
        self.size_note.setWordWrap(True)
        self.size_note.setVisible(bool(size_note))
        layout.addWidget(self.size_note)

        form = QFormLayout()
        self.width_box = QSpinBox()
        self.width_box.setRange(1, MAX_DIMENSION)
        self.width_box.setValue(size.w)
        self.width_box.valueChanged.connect(self._on_width_changed)
        form.addRow("&Width", self.width_box)

        self.height_box = QSpinBox()
        self.height_box.setRange(1, MAX_DIMENSION)
        self.height_box.setValue(size.h)
        self.height_box.valueChanged.connect(self._on_height_changed)
        form.addRow("&Height", self.height_box)
        layout.addLayout(form)

        self.maintain_aspect = QCheckBox("&Maintain aspect ratio")
        self.maintain_aspect.setChecked(True)
        layout.addWidget(self.maintain_aspect)

        self.anchor = AnchorSelector()
        # Canvas Size is the only mode with somewhere for existing content to
        # be placed; Resize Image resamples every pixel, so there is nothing
        # an anchor could mean there.
        self.anchor.setVisible(mode is Mode.CANVAS_SIZE)
        layout.addWidget(self.anchor)

        self.fill_row = QWidget()
        fill_layout = QHBoxLayout(self.fill_row)
        fill_layout.setContentsMargins(0, 0, 0, 0)
        fill_label = QLabel("&Fill:")
        fill_layout.addWidget(fill_label)
        self.fill_combo = QComboBox()
        fill_label.setBuddy(self.fill_combo)
        for choice in FILL_ORDER:
            self.fill_combo.addItem(FILL_LABELS[choice], choice)
            if choice is not FillChoice.TRANSPARENT and kind is PixelKind.INDEX8:
                index = self.fill_combo.count() - 1
                self.fill_combo.setItemData(index, fill_unavailable, Qt.ToolTipRole)
                self.fill_combo.model().item(index).setEnabled(False)
        fill_layout.addWidget(self.fill_combo)
        fill_layout.addStretch(1)
        layout.addWidget(self.fill_row)
        # Only Canvas Size fills anything; Resize Image has no fill question.
        self.fill_row.setVisible(mode is Mode.CANVAS_SIZE)

        self.resample_row = QWidget()
        resample_layout = QHBoxLayout(self.resample_row)
        resample_layout.setContentsMargins(0, 0, 0, 0)
        resample_label = QLabel("&Resample:")
        resample_layout.addWidget(resample_label)
        self.resample_combo = QComboBox()
        resample_label.setBuddy(self.resample_combo)
        for index, filter in enumerate(RESAMPLE_ORDER):
            self.resample_combo.addItem(RESAMPLE_LABELS[filter], filter)
            self.resample_combo.setItemData(index, RESAMPLE_TIPS[filter], Qt.ToolTipRole)
            if not filter.selects and kind is PixelKind.INDEX8:
                self.resample_combo.setItemData(index, resample_unavailable, Qt.ToolTipRole)
                self.resample_combo.model().item(index).setEnabled(False)
        resample_layout.addWidget(self.resample_combo)
        resample_layout.addStretch(1)
        layout.addWidget(self.resample_row)
        # Resize Image only, and only for a known kind: a caller that forgot
        # `kind` gets no combo whose modes the document might not honour.
        self.resample_row.setVisible(
            mode is Mode.RESIZE and kind in (PixelKind.RGBA8, PixelKind.INDEX8)
        )

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(
            self.restore_defaults
        )
        layout.addWidget(buttons)

        if remembered is not None:
            self._apply_opening(*opening_state(remembered, size))
            self.maintain_aspect.setChecked(remembered.maintain_aspect)
            self.anchor.set_selected(remembered.anchor)
            select_enabled_data(self.fill_combo, remembered.fill)
            select_enabled_data(self.resample_combo, remembered.resample)

    # ------------------------------------------------------------------
    # Remembered values
    # ------------------------------------------------------------------

    def _apply_opening(self, unit: str, pixels: Size, boxes: tuple[int, int]) -> None:
        # Held under `_updating` so neither the unit switch nor the aspect
        # lock rewrites the restored boxes.
        self._updating = True
        try:
            self.unit_combo.blockSignals(True)
            self.unit_combo.setCurrentText(unit)
            self.unit_combo.blockSignals(False)
            ceiling = MAX_PERCENT if unit == UNIT_PERCENT else MAX_DIMENSION
            self.width_box.setRange(1, ceiling)
            self.height_box.setRange(1, ceiling)
            self.width_box.setValue(boxes[0])
            self.height_box.setValue(boxes[1])
            self._pixels = pixels
        finally:
            self._updating = False

    def restore_defaults(self) -> None:
        """Put every field back to what the dialog opens on with no memory.
        Changes only the widgets: the memory moves on the next OK."""
        self._apply_opening(*opening_state(None, self._original))
        self.maintain_aspect.setChecked(True)
        self.anchor.set_selected(Anchor.CENTER)
        self.fill_combo.setCurrentIndex(0)
        self.resample_combo.setCurrentIndex(0)

    def answer(self) -> GeometryAnswer:
        """The fields as they stand, for the caller to remember on OK."""
        if self._unit() == UNIT_PERCENT:
            percent = (self.width_box.value(), self.height_box.value())
            if self.maintain_aspect.isChecked():
                # The derived box rounds through pixels (50% of 7px reads 57%).
                typed = percent[1] if self._led_by_height else percent[0]
                percent = (typed, typed)
        else:
            percent = (
                min(MAX_PERCENT, pixels_to_percent(self._pixels.w, self._original.w)),
                min(MAX_PERCENT, pixels_to_percent(self._pixels.h, self._original.h)),
            )
        return GeometryAnswer(
            unit=self._unit(),
            source=self._original,
            result=self._pixels,
            percent=percent,
            maintain_aspect=self.maintain_aspect.isChecked(),
            anchor=self.anchor.selected,
            fill=self.fill_combo.currentData(),
            resample=self.resample_combo.currentData(),
        )

    # ------------------------------------------------------------------
    # Unit conversion
    # ------------------------------------------------------------------

    def _unit(self) -> str:
        return self.unit_combo.currentText()

    def _display_from_pixels(self, value: int, original_dim: int) -> int:
        if self._unit() == UNIT_PERCENT:
            return min(MAX_PERCENT, pixels_to_percent(value, original_dim))
        return min(MAX_DIMENSION, value)

    def _pixels_from_display(self, value: int, original_dim: int) -> int:
        pixels = (
            percent_to_pixels(value, original_dim)
            if self._unit() == UNIT_PERCENT
            else value
        )
        return max(1, min(MAX_DIMENSION, pixels))

    def _on_unit_changed(self, _text: str) -> None:
        """Re-render `self._pixels` in the new unit. Never reinterprets
        whatever number the boxes already show, which is what keeps a switch
        back to Pixels exact rather than compounding rounding twice."""
        self._updating = True
        try:
            ceiling = MAX_PERCENT if self._unit() == UNIT_PERCENT else MAX_DIMENSION
            self.width_box.setRange(1, ceiling)
            self.height_box.setRange(1, ceiling)
            self.width_box.setValue(
                self._display_from_pixels(self._pixels.w, self._original.w)
            )
            self.height_box.setValue(
                self._display_from_pixels(self._pixels.h, self._original.h)
            )
        finally:
            self._updating = False

    # ------------------------------------------------------------------
    # Size editing
    # ------------------------------------------------------------------

    def _on_width_changed(self, value: int) -> None:
        if self._updating:
            return
        self._updating = True
        self._led_by_height = False
        try:
            pixel_w = self._pixels_from_display(value, self._original.w)
            pixel_h = self._pixels.h
            if self.maintain_aspect.isChecked():
                pixel_h = max(
                    1, min(MAX_DIMENSION, aspect_locked_height(self._original, pixel_w))
                )
                self.height_box.setValue(
                    self._display_from_pixels(pixel_h, self._original.h)
                )
            self._pixels = Size(pixel_w, pixel_h)
        finally:
            self._updating = False

    def _on_height_changed(self, value: int) -> None:
        if self._updating:
            return
        self._updating = True
        self._led_by_height = True
        try:
            pixel_h = self._pixels_from_display(value, self._original.h)
            pixel_w = self._pixels.w
            if self.maintain_aspect.isChecked():
                pixel_w = max(
                    1, min(MAX_DIMENSION, aspect_locked_width(self._original, pixel_h))
                )
                self.width_box.setValue(
                    self._display_from_pixels(pixel_w, self._original.w)
                )
            self._pixels = Size(pixel_w, pixel_h)
        finally:
            self._updating = False

    # ------------------------------------------------------------------
    # Result
    # ------------------------------------------------------------------

    def result_size(self) -> Size:
        """The chosen size, in pixels. Meaningful only after `exec_()`
        returns `Accepted`, the same contract `OperationDialog.values()`
        carries."""
        return self._pixels

    def result_size_for(self, size: Size) -> Size:
        """The chosen size for an image of `size`, in a run over several.

        Pixels gives every image `result_size()`; Percent scales each by the
        percentages shown. The size the dialog was built from always answers
        `result_size()`, so the active image gets what a single run gives it.
        """
        if self._unit() != UNIT_PERCENT or size == self._original:
            return self.result_size()
        return scaled_by_percent(size, self.width_box.value(), self.height_box.value())

    def anchor_value(self) -> Anchor:
        """The chosen anchor. Only meaningful in `Mode.CANVAS_SIZE`; Resize
        Image never reads this, since `geom_ops.scaled` takes none."""
        return self.anchor.selected

    def fill_choice(self) -> FillChoice:
        """The chosen fill. Only meaningful in `Mode.CANVAS_SIZE`; resolving
        `PRIMARY`/`SECONDARY` into an actual colour is the caller's job, since
        this dialog holds no reference to the Colours panel."""
        return self.fill_combo.currentData()

    def resample_filter(self) -> Resample:
        """The chosen resample filter. Only meaningful in `Mode.RESIZE`;
        wherever the row is hidden (`kind` left unset) this still answers
        `Resample.NEAREST`, the combo's first entry, and on an indexed
        document only Nearest or RotSprite can be picked, so a caller need
        not branch on document kind to read it."""
        return self.resample_combo.currentData()


__all__ = [
    "FILL_LABELS",
    "FILL_ORDER",
    "MAX_DIMENSION",
    "MAX_PERCENT",
    "FILL_SELECTION_INDEXED_UNAVAILABLE",
    "RESAMPLE_INDEXED_UNAVAILABLE",
    "RESAMPLE_LABELS",
    "RESAMPLE_ORDER",
    "RESAMPLE_SELECTION_INDEXED_UNAVAILABLE",
    "UNIT_PERCENT",
    "UNIT_PIXELS",
    "AnchorSelector",
    "FillChoice",
    "GeometryAnswer",
    "GeometryDialog",
    "Mode",
    "aspect_locked_height",
    "aspect_locked_width",
    "opening_state",
    "percent_to_pixels",
    "pixels_to_percent",
    "scaled_by_percent",
]
