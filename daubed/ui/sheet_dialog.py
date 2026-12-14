"""The prompt behind Import Sprite Sheet and Slice into Layers: a grid, or
detection.

**No geometry lives here.** Every figure the readout shows (the cell count,
the empty count, the unused strips, the detected boxes and their cell), every
click hit and every refusal comes from `core.sheet`, so the dialog and the
slice itself cannot disagree about which cells a grid takes. The dialog only
gathers numbers and shows what the core says about them.

**Detection runs when its mode is entered and when the merge distance
changes**, never on an unrelated field, and each merge value's result is
kept. A sheet near the size cap takes about half a second to detect, so the
merge spin box waits a moment for typing to settle before running it. A
click on a box in the preview leaves it out; changing the merge distance
changes the boxes, so it brings every box back.

**OK is greyed with the reason in the readout**, rather than accepted and then
refused: a grid with no whole cell, more cells than one slice allows, or only
empty cells to keep has nothing to slice, and the readout already knows why.

**It opens on the last accepted grid** when the caller passes one. A
remembered cell or count too large for this sheet falls back to its default
rather than being clamped; margin and spacing are kept as they were, and the
readout explains a combination that leaves no whole cell.

**The preview is the sheet's own thumbnail with the grid drawn over it**, the
same subsample-then-expand render the Layers panel uses, so a large sheet
costs a box-sized render rather than a sheet-sized one. It is painted into a
Qt-allocated pixmap; nothing here paints into numpy memory.
"""

from __future__ import annotations

from PyQt5.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from daubed.core import sheet
from daubed.core.document import Document
from daubed.core.geometry import Point, Rect, Size
from daubed.core.sheet import Align, SheetGrid, SliceRefused
from daubed.render.layer_thumbnail import render_layer_thumbnail
from daubed.ui.geometry_dialog import MAX_DIMENSION
from daubed.ui.settings import MAX_SLICER_MERGE, SlicerGrid, SlicerMode

#: The preview's long side, in pixels.
PREVIEW_BOX = 256
#: Cell outlines, and the wash over a cell the slice will skip.
GRID_COLOUR = QColor(255, 0, 255)
SKIPPED_WASH = QColor(0, 0, 0, 110)
#: How near a click must land to a box to hit it, in preview pixels.
CLICK_TOLERANCE = 4
#: How long the merge spin box waits for typing to settle before detecting.
DETECT_DEBOUNCE_MS = 150
ALIGN_CHOICES = (
    ("Bottom centre", Align.BOTTOM),
    ("Centre", Align.CENTRE),
    ("Top left", Align.TOP_LEFT),
)


#: The preview's hover text in By detection mode, the one mode it takes clicks.
PREVIEW_DETECT_TIP = (
    "Click a box to leave that sprite out, and again to put it back. "
    "Changing the merge distance brings every box back."
)


class _PreviewLabel(QLabel):
    """The preview, reporting a click as a point relative to its pixmap's
    top-left corner. The pixmap is centred, and the label can be wider."""

    clicked = pyqtSignal(QPointF)

    def mousePressEvent(self, event) -> None:
        pixmap = self.pixmap()
        if event.button() != Qt.LeftButton or pixmap is None or pixmap.isNull():
            super().mousePressEvent(event)
            return
        area = self.contentsRect()
        left = area.x() + (area.width() - pixmap.width()) // 2
        top = area.y() + (area.height() - pixmap.height()) // 2
        self.clicked.emit(QPointF(event.x() - left + 0.5, event.y() - top + 0.5))


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


class SheetSliceDialog(QDialog):
    """Ask how to cut `source` (a one-layer document) into cells."""

    def __init__(
        self,
        source: Document,
        title: str,
        parent: QWidget | None = None,
        *,
        remembered: SlicerGrid | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self._source = source
        start = remembered if remembered is not None else SlicerGrid()
        self._thumbnail = render_layer_thumbnail(
            sheet.sheet_layer(source), source.palette, PREVIEW_BOX
        )

        layout = QVBoxLayout(self)
        self.preview = _PreviewLabel()
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(PREVIEW_BOX + 1, self._thumbnail.height() + 1)
        layout.addWidget(self.preview)

        self.by_size_radio = QRadioButton("By cell &size")
        self.by_count_radio = QRadioButton("By &count")
        self.by_detection_radio = QRadioButton("By &detection")
        self.by_detection_radio.setToolTip(
            "Find each sprite on a plain background, wherever it sits and "
            "whatever its size."
        )
        self._mode_radios = {
            SlicerMode.SIZE: self.by_size_radio,
            SlicerMode.COUNT: self.by_count_radio,
            SlicerMode.DETECT: self.by_detection_radio,
        }
        self._mode_group = QButtonGroup(self)
        modes = QHBoxLayout()
        for radio in self._mode_radios.values():
            self._mode_group.addButton(radio)
            modes.addWidget(radio)
        self._mode_radios[SlicerMode(start.mode)].setChecked(True)
        modes.addStretch(1)
        layout.addLayout(modes)

        # A square cell on the shorter side: on a square sheet that is the
        # whole sheet, so the first readout is one honest cell. Clamped as the
        # spin boxes clamp, or an unchanged accept would remember the limit.
        side = min(source.size.w, source.size.h, MAX_DIMENSION)
        self._default_cell = (side, side)
        # A remembered cell or count that cannot fit this sheet falls back to
        # the default rather than clamping, which would make a shape nobody chose.
        cell = start.cell
        if cell is None or cell[0] > source.size.w or cell[1] > source.size.h:
            cell = self._default_cell
        count = start.count
        if count[0] > source.size.w or count[1] > source.size.h:
            count = SlicerGrid().count
        self.cell_w = self._spin(cell[0], 1)
        self.cell_h = self._spin(cell[1], 1)
        self.columns = self._spin(count[0], 1)
        self.rows = self._spin(count[1], 1)
        self.margin_x = self._spin(start.margin[0], 0)
        self.margin_y = self._spin(start.margin[1], 0)
        self.spacing_x = self._spin(start.spacing[0], 0)
        self.spacing_y = self._spin(start.spacing[1], 0)

        form = QFormLayout()
        form.addRow("Cell &width x height:", self._pair(self.cell_w, self.cell_h))
        form.addRow("C&olumns x rows:", self._pair(self.columns, self.rows))
        form.addRow("&Margin x, y:", self._pair(self.margin_x, self.margin_y))
        form.addRow("S&pacing x, y:", self._pair(self.spacing_x, self.spacing_y))
        self.merge = QSpinBox()
        self.merge.setRange(0, MAX_SLICER_MERGE)
        self.merge.setValue(max(0, min(int(start.merge), MAX_SLICER_MERGE)))
        self.merge.setSuffix(" px")
        self.merge.setToolTip(
            "Pieces this many empty pixels apart or closer count as one "
            "sprite, so a detached muzzle flash stays with its gun."
        )
        form.addRow("Mer&ge distance:", self.merge)
        self.align_combo = QComboBox()
        for label, align in ALIGN_CHOICES:
            self.align_combo.addItem(label, align.value)
        self.align_combo.setCurrentIndex(
            max(0, self.align_combo.findData(start.align))
        )
        self.align_combo.setToolTip(
            "Where each sprite sits in the shared cell. Bottom centre keeps "
            "frames standing on one ground line."
        )
        form.addRow("&Align in cell:", self.align_combo)
        layout.addLayout(form)

        self.skip_empty_box = QCheckBox("S&kip empty cells")
        self.skip_empty_box.setChecked(start.skip_empty)
        self.skip_empty_box.setToolTip(
            "Leave out cells with nothing visible in them. The layers keep "
            "their grid numbers either way."
        )
        layout.addWidget(self.skip_empty_box)

        self.readout = QLabel()
        self.readout.setWordWrap(True)
        layout.addWidget(self.readout)

        self._buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        layout.addWidget(self._buttons)

        # Detection results per merge value: boxes, or the refusal's text.
        self._detected: dict[int, list[Rect] | str] = {}
        self._background_label: str | None = None
        self._left_out: set[int] = set()
        self._detect_timer = QTimer(self)
        self._detect_timer.setSingleShot(True)
        self._detect_timer.setInterval(DETECT_DEBOUNCE_MS)
        self._detect_timer.timeout.connect(self._refresh)

        for box in (
            self.cell_w, self.cell_h, self.columns, self.rows,
            self.margin_x, self.margin_y, self.spacing_x, self.spacing_y,
        ):
            box.valueChanged.connect(self._refresh)
        self._mode_group.buttonToggled.connect(self._on_mode_toggled)
        self.skip_empty_box.toggled.connect(self._refresh)
        self.merge.valueChanged.connect(self._on_merge_changed)
        self.align_combo.currentIndexChanged.connect(self._refresh)
        self.preview.clicked.connect(self._on_preview_clicked)
        self._refresh()

    @staticmethod
    def _spin(value: int, minimum: int) -> QSpinBox:
        box = QSpinBox()
        box.setRange(minimum, MAX_DIMENSION)
        box.setValue(max(minimum, min(int(value), MAX_DIMENSION)))
        return box

    @staticmethod
    def _pair(first: QSpinBox, second: QSpinBox) -> QWidget:
        row = QWidget()
        pair = QHBoxLayout(row)
        pair.setContentsMargins(0, 0, 0, 0)
        pair.addWidget(first)
        pair.addWidget(QLabel("x"))
        pair.addWidget(second)
        return row

    @property
    def ok_button(self):
        return self._buttons.button(QDialogButtonBox.Ok)

    def mode(self) -> SlicerMode:
        for mode, radio in self._mode_radios.items():
            if radio.isChecked():
                return mode
        return SlicerMode.SIZE

    def by_count(self) -> bool:
        return self.mode() is SlicerMode.COUNT

    def detecting(self) -> bool:
        return self.mode() is SlicerMode.DETECT

    def align(self) -> Align:
        return Align(self.align_combo.currentData())

    def boxes(self) -> list[Rect]:
        """The detected boxes at the current merge distance. Raises
        `SliceRefused` when detection refuses this sheet."""
        found = self._detection(self.merge.value())
        if isinstance(found, str):
            raise SliceRefused(found)
        return found

    def kept(self) -> set[int]:
        """The 0-based indices of the boxes not left out."""
        found = self._detection(self.merge.value())
        count = 0 if isinstance(found, str) else len(found)
        return set(range(count)) - self._left_out

    def skip_empty(self) -> bool:
        return self.skip_empty_box.isChecked()

    def answer(self) -> SlicerGrid:
        """Every field as it stands, for remembering. A cell still at this
        sheet's default is None, so the next sheet gets its own default."""
        cell = (self.cell_w.value(), self.cell_h.value())
        return SlicerGrid(
            mode=self.mode(),
            cell=None if cell == self._default_cell else cell,
            count=(self.columns.value(), self.rows.value()),
            margin=(self.margin_x.value(), self.margin_y.value()),
            spacing=(self.spacing_x.value(), self.spacing_y.value()),
            skip_empty=self.skip_empty(),
            merge=self.merge.value(),
            align=self.align().value,
        )

    def grid(self) -> SheetGrid:
        """The grid the fields describe. Raises `SliceRefused` for one that
        cannot be a grid (a count that does not fit, say)."""
        margin = Point(self.margin_x.value(), self.margin_y.value())
        spacing = Point(self.spacing_x.value(), self.spacing_y.value())
        if self.by_count():
            return sheet.grid_from_count(
                self._source.size,
                self.columns.value(),
                self.rows.value(),
                margin=margin,
                spacing=spacing,
            )
        return SheetGrid(
            cell=Size(self.cell_w.value(), self.cell_h.value()),
            margin=margin,
            spacing=spacing,
        )

    def _detection(self, merge: int) -> list[Rect] | str:
        found = self._detected.get(merge)
        if found is None:
            try:
                if self._background_label is None:
                    self._background_label = sheet.detect_background(self._source).label
                found = sheet.detect_boxes(self._source, merge)
            except SliceRefused as refusal:
                found = str(refusal)
            self._detected[merge] = found
        return found

    def _on_mode_toggled(self, _button, checked: bool) -> None:
        if checked:
            self._refresh()

    def _on_merge_changed(self) -> None:
        # The boxes are about to change, so every one comes back.
        self._left_out.clear()
        if self.merge.value() in self._detected:
            self._detect_timer.stop()
            self._refresh()
        else:
            self._detect_timer.start()
            self._refresh()

    def _on_preview_clicked(self, point: QPointF) -> None:
        # Mid-debounce the preview shows no boxes, so a click has nothing to hit.
        if (
            not self.detecting()
            or self._thumbnail.isNull()
            or self._detect_timer.isActive()
        ):
            return
        found = self._detection(self.merge.value())
        if isinstance(found, str):
            return
        scale = self._thumbnail.width() / self._source.size.w
        hit = sheet.box_at(
            found, (point.x() / scale, point.y() / scale), CLICK_TOLERANCE / scale
        )
        if hit is None:
            return
        self._left_out ^= {hit}
        self._refresh()

    def _refresh(self) -> None:
        mode = self.mode()
        detecting = mode is SlicerMode.DETECT
        for box in (self.cell_w, self.cell_h):
            box.setEnabled(mode is SlicerMode.SIZE)
        for box in (self.columns, self.rows):
            box.setEnabled(mode is SlicerMode.COUNT)
        for box in (self.margin_x, self.margin_y, self.spacing_x, self.spacing_y):
            box.setEnabled(not detecting)
        self.skip_empty_box.setEnabled(not detecting)
        self.merge.setEnabled(detecting)
        self.align_combo.setEnabled(detecting)
        self.preview.setToolTip(PREVIEW_DETECT_TIP if detecting else "")

        if detecting:
            text, ok, rects, skipped = self._assess_detection()
        else:
            text, ok, rects, skipped = self._assess()
            if not self.skip_empty():
                skipped = (False,) * len(rects)
        self.readout.setText(text)
        self.ok_button.setEnabled(ok)
        self._paint_preview(rects, skipped)

    def _assess_detection(self):
        """`(readout, ok, boxes, left-out flags)` for detection."""
        if self._detect_timer.isActive():
            # Typing in the merge spin box: the boxes shown are not this value's.
            return "Detecting...", False, [], ()
        found = self._detection(self.merge.value())
        if isinstance(found, str):
            return found, False, [], ()
        left_out = tuple(i in self._left_out for i in range(len(found)))
        keep = self.kept()
        refusal = sheet.slice_boxes_refusal(self._source, found, keep)
        if refusal is not None:
            return refusal, False, found, left_out
        cell = sheet.boxes_cell(found, keep)
        out = f" ({len(self._left_out)} left out)" if self._left_out else ""
        each = "each in" if len(keep) > 1 else "in"
        text = (
            f"{_plural(len(found), 'sprite')} found{out}, {each} a "
            f"{cell.w}x{cell.h} cell; background: {self._background_label}."
        )
        return text, True, found, left_out

    def _assess(self):
        """`(readout, ok, rects, empty flags)` for the current fields."""
        size = self._source.size
        try:
            grid = self.grid()
            rects = sheet.grid_cells(size, grid)
            empty = sheet.empty_cells(self._source, grid)
        except SliceRefused as refusal:
            return str(refusal), False, [], ()
        unused = sheet.unused_extent(size, grid)
        empties = sum(empty)
        text = (
            f"{_plural(len(rects), 'cell')} of {grid.cell.w}x{grid.cell.h} "
            f"({empties} empty), {unused.w} px unused at right, "
            f"{unused.h} px unused at bottom."
        )
        if self.skip_empty() and empties == len(rects):
            return (
                f"All {len(rects)} cells are empty, so there is nothing to slice.",
                False, rects, empty,
            )
        return text, True, rects, empty

    def _paint_preview(self, rects, washed) -> None:
        image = self._thumbnail
        if image.isNull():
            self.preview.clear()
            return
        # One pixel wider and taller, so the closing edges at the sheet's
        # extent land on the pixmap instead of just past it.
        pixmap = QPixmap(image.width() + 1, image.height() + 1)
        pixmap.fill(self.palette().base().color())
        painter = QPainter(pixmap)
        painter.drawImage(0, 0, image)
        scale = image.width() / self._source.size.w
        pen = QPen(GRID_COLOUR)
        pen.setCosmetic(True)
        painter.setPen(pen)
        for rect, is_washed in zip(rects, washed):
            cell = QRectF(
                rect.x * scale, rect.y * scale, rect.w * scale, rect.h * scale
            )
            if is_washed:
                painter.fillRect(cell, SKIPPED_WASH)
            painter.drawRect(cell)
        painter.end()
        self.preview.setPixmap(pixmap)
