"""The Reference panel: an image kept in view while drawing, never part of
the document.

**Not a layer and not document state.** The panel holds straight-alpha RGBA
pixels read from a file, so an indexed sprite can have a truecolour
reference; nothing here makes an edit, records history or reaches a save.
`document_changed` exists only so the window wires every panel alike.

**Several remembered, one shown.** The combo lists every reference added;
only the shown one's pixels are in memory, the rest are paths, so a list of
large photos costs one photo. The list and the canvas settings are app
settings, per window rather than per document: a per-document link would
need a path written into the document or a path table that goes stale on
every rename.

**Picking happens here, not with the canvas Picker.** That tool samples the
active layer only, which is what makes pick-then-draw round-trip; a
reference showing through a transparent pixel would break that silently. A
left click here picks the drawing colour, a right click the second colour,
and a drag keeps picking. On an indexed document the pick is the nearest
palette entry, never a transparent one, and the status bar says so.

**On the canvas it is paint only**: drawn under the document (showing where
the document is transparent) or over it at an opacity, clipped to the
document, never in the tiling ring. Off by default, and withheld while the
panel is closed, so it only shows while its controls are there to say so.

**Focus stays on the canvas.** Mouse controls take no focus; the offset
spin boxes do, and `field_settled` asks the window to hand it back.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PyQt5.QtCore import QObject, QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPen
from PyQt5.QtWidgets import (
    QComboBox,
    QDockWidget,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from daubed import session_log
from daubed.core.reference import (
    ReferencePlacement,
    ReferenceSize,
    pick_from_reference,
)
from daubed.io import formats
from daubed.io.reference import load_reference
from daubed.ui.drops import droppable_paths
from daubed.ui.scroll_areas import ContentSizedScrollArea
from daubed.ui.settings import (
    DEFAULT_REFERENCE_OPACITY,
    MAX_REFERENCE_OFFSET,
    default_reference,
)

REFERENCE_OBJECT_NAME = "ReferenceDock"

PLACEMENT_LABELS = (
    (ReferencePlacement.OFF, "Off"),
    (ReferencePlacement.UNDER, "Under the image"),
    (ReferencePlacement.OVER, "Over the image"),
)
SIZE_LABELS = (
    (ReferenceSize.FIT, "Fit to image"),
    (ReferenceSize.ACTUAL, "Actual pixels"),
)

NO_IMAGE_PICK = "No image open to pick a colour into."
EMPTY_VIEW_TEXT = "Open or drop an image to keep it in view."

#: Each mouse-wheel notch zooms the view by this factor.
WHEEL_ZOOM_STEP = 1.25
MIN_VIEW_SCALE = 1 / 64
MAX_VIEW_SCALE = 64.0

VIEW_TIP = (
    "Left click picks the drawing colour, right click the second colour; drag "
    "to keep picking. Wheel zooms, middle drag pans."
)
PLACEMENT_TIP = (
    "Draw the reference on the canvas. Under shows it wherever the image is "
    "transparent; Over lays it on top at the opacity below. Never saved."
)


class ReferenceView(QWidget):
    """The reference image with its own zoom and pan. Fit until the user
    zooms; `fit` returns to it."""

    #: A click or drag over pixel (x, y); True for the right button.
    pixel_picked = pyqtSignal(int, int, bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFocusPolicy(Qt.NoFocus)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumHeight(self.fontMetrics().height() * 8)
        self.setMouseTracking(False)
        self.setToolTip(VIEW_TIP)
        self.setAccessibleName("Reference image")
        self._image: QImage | None = None
        #: None while fitted; else the scale and the image origin in widget px.
        self._scale: float | None = None
        self._origin = QPointF()
        self._pan_from: QPointF | None = None
        self._picking: bool | None = None
        self._last_pick: tuple[int, int] | None = None

    @property
    def image(self) -> QImage | None:
        return self._image

    def set_image(self, image: QImage | None) -> None:
        self._image = image
        self._last_pick = None
        self.fit()

    def fit(self) -> None:
        self._scale = None
        self.update()

    @property
    def fitted(self) -> bool:
        return self._scale is None

    def transform(self) -> tuple[float, QPointF]:
        """The view's scale and where the image's top left sits."""
        image = self._image
        if image is None or image.isNull():
            return 1.0, QPointF()
        if self._scale is not None:
            return self._scale, QPointF(self._origin)
        scale = min(self.width() / image.width(), self.height() / image.height())
        scale = max(scale, MIN_VIEW_SCALE)
        return scale, QPointF(
            (self.width() - image.width() * scale) / 2,
            (self.height() - image.height() * scale) / 2,
        )

    def image_point(self, pos: QPointF) -> tuple[int, int] | None:
        """The image pixel under widget point `pos`, or None off the image."""
        image = self._image
        if image is None:
            return None
        scale, origin = self.transform()
        x = int((pos.x() - origin.x()) // scale)
        y = int((pos.y() - origin.y()) // scale)
        if 0 <= x < image.width() and 0 <= y < image.height():
            return x, y
        return None

    def widget_point(self, x: float, y: float) -> QPointF:
        scale, origin = self.transform()
        return QPointF(origin.x() + x * scale, origin.y() + y * scale)

    def zoom_about(self, pos: QPointF, factor: float) -> None:
        if self._image is None:
            return
        scale, origin = self.transform()
        new = min(max(scale * factor, MIN_VIEW_SCALE), MAX_VIEW_SCALE)
        # The image point under the pointer stays under it.
        self._origin = QPointF(
            pos.x() - (pos.x() - origin.x()) * new / scale,
            pos.y() - (pos.y() - origin.y()) * new / scale,
        )
        self._scale = new
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().base())
        image = self._image
        if image is None:
            painter.setPen(self.palette().color(self.palette().PlaceholderText))
            painter.drawText(self.rect(), Qt.AlignCenter | Qt.TextWordWrap, EMPTY_VIEW_TEXT)
            return
        scale, origin = self.transform()
        # Nearest at or above 100%, where each pixel should read as a block.
        painter.setRenderHint(QPainter.SmoothPixmapTransform, scale < 1.0)
        painter.drawImage(
            QRectF(origin.x(), origin.y(), image.width() * scale, image.height() * scale),
            image,
            QRectF(0, 0, image.width(), image.height()),
        )
        if self._last_pick is not None:
            x, y = self._last_pick
            centre = self.widget_point(x + 0.5, y + 0.5)
            radius = max(4.0, scale / 2 + 2)
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.setBrush(Qt.NoBrush)
            for colour, width in ((QColor(0, 0, 0), 3), (QColor(255, 255, 255), 1)):
                painter.setPen(QPen(colour, width))
                painter.drawEllipse(centre, radius, radius)

    def wheelEvent(self, event) -> None:
        steps = event.angleDelta().y() / 120
        if steps:
            self.zoom_about(QPointF(event.pos()), WHEEL_ZOOM_STEP ** steps)
        event.accept()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MiddleButton:
            scale, origin = self.transform()
            self._scale, self._origin = scale, origin
            self._pan_from = QPointF(event.pos())
        elif event.button() in (Qt.LeftButton, Qt.RightButton):
            self._picking = event.button() == Qt.RightButton
            self._last_pick = None
            self._pick_at(QPointF(event.pos()))
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._pan_from is not None:
            pos = QPointF(event.pos())
            self._origin += pos - self._pan_from
            self._pan_from = pos
            self.update()
        elif self._picking is not None:
            self._pick_at(QPointF(event.pos()))
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MiddleButton:
            self._pan_from = None
        elif event.button() in (Qt.LeftButton, Qt.RightButton):
            self._picking = None
        event.accept()

    def _pick_at(self, pos: QPointF) -> None:
        point = self.image_point(pos)
        if point is None or point == self._last_pick:
            return
        self._last_pick = point
        self.update()
        self.pixel_picked.emit(point[0], point[1], bool(self._picking))


class ReferenceDock(QDockWidget):
    """The Reference panel: the list, the view and the canvas controls."""

    #: Declared so the window wires every panel the same way. Never emitted.
    document_changed = pyqtSignal()
    #: A pick: the value (`None` when nothing was picked), the slot, the message.
    picked = pyqtSignal(object, bool, str)
    #: What the canvas should draw: a `(QImage, placement, opacity, size,
    #: offset)` tuple, or None.
    canvas_changed = pyqtSignal(object)
    #: The list or a canvas setting changed; the window stores `preferences()`.
    preferences_changed = pyqtSignal()
    #: A spin box finished an edit; the window may refocus the canvas.
    field_settled = pyqtSignal(QObject)

    def __init__(self, parent=None) -> None:
        super().__init__("Reference", parent)
        self.setObjectName(REFERENCE_OBJECT_NAME)
        self.setAcceptDrops(True)
        self._document = None
        self._paths: list[str] = []
        self._shown: str | None = None
        #: The shown reference's pixels, kept alive under `_image`.
        self._pixels: np.ndarray | None = None
        self._image: QImage | None = None
        self._applying = False

        self.combo = QComboBox()
        self.combo.setFocusPolicy(Qt.NoFocus)
        self.combo.setAccessibleName("Reference images")
        self.combo.setToolTip("The reference shown. Every one added stays listed.")
        self.combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setMinimumContentsLength(8)
        self.combo.activated.connect(self._on_combo_activated)
        self.open_button = QPushButton("Open...")
        self.open_button.setFocusPolicy(Qt.NoFocus)
        self.open_button.setToolTip("Add an image to the list and show it.")
        self.open_button.clicked.connect(self.open_dialog)
        self.remove_button = QPushButton("Remove")
        self.remove_button.setFocusPolicy(Qt.NoFocus)
        self.remove_button.setToolTip("Take the shown image off the list.")
        self.remove_button.clicked.connect(self.remove_shown)

        self.view = ReferenceView()
        self.view.pixel_picked.connect(self._on_pixel_picked)
        self.fit_button = QPushButton("Fit")
        self.fit_button.setFocusPolicy(Qt.NoFocus)
        self.fit_button.setToolTip("Fit the whole reference in the panel again.")
        self.fit_button.clicked.connect(self.view.fit)

        self.placement_combo = QComboBox()
        self.placement_combo.setFocusPolicy(Qt.NoFocus)
        self.placement_combo.setToolTip(PLACEMENT_TIP)
        for placement, label in PLACEMENT_LABELS:
            self.placement_combo.addItem(label, placement)
        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setFocusPolicy(Qt.NoFocus)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(DEFAULT_REFERENCE_OPACITY)
        self.opacity_slider.setAccessibleName("Reference opacity")
        self.opacity_value = QLabel()
        self.opacity_value.setMinimumWidth(self.fontMetrics().horizontalAdvance("100%"))
        self.size_combo = QComboBox()
        self.size_combo.setFocusPolicy(Qt.NoFocus)
        self.size_combo.setToolTip(
            "Fit scales the reference to fit inside the image, centred. Actual "
            "pixels draws one reference pixel per image pixel."
        )
        for mode, label in SIZE_LABELS:
            self.size_combo.addItem(label, mode)
        self.offset_x = QSpinBox()
        self.offset_y = QSpinBox()
        for spin, axis in ((self.offset_x, "X"), (self.offset_y, "Y")):
            spin.setRange(-MAX_REFERENCE_OFFSET, MAX_REFERENCE_OFFSET)
            spin.setSuffix(" px")
            spin.setAccessibleName(f"Reference offset {axis}")
            spin.setToolTip("Moves the reference on the canvas, in image pixels.")
            spin.editingFinished.connect(self._on_field_finished)

        self.placement_combo.currentIndexChanged.connect(self._on_canvas_setting)
        self.opacity_slider.valueChanged.connect(self._on_canvas_setting)
        self.size_combo.currentIndexChanged.connect(self._on_canvas_setting)
        self.offset_x.valueChanged.connect(self._on_canvas_setting)
        self.offset_y.valueChanged.connect(self._on_canvas_setting)

        list_row = QHBoxLayout()
        list_row.addWidget(self.combo, 1)
        list_row.addWidget(self.open_button)
        list_row.addWidget(self.remove_button)

        fit_row = QHBoxLayout()
        fit_row.addStretch(1)
        fit_row.addWidget(self.fit_button)

        opacity_row = QHBoxLayout()
        opacity_row.addWidget(self.opacity_slider, 1)
        opacity_row.addWidget(self.opacity_value)
        offset_row = QHBoxLayout()
        offset_row.addWidget(self.offset_x)
        offset_row.addWidget(self.offset_y)

        grid = QGridLayout()
        grid.setVerticalSpacing(2)
        for row, (label, field) in enumerate((
            ("On canvas", self.placement_combo),
            ("Opacity", opacity_row),
            ("Size", self.size_combo),
            ("Offset", offset_row),
        )):
            grid.addWidget(QLabel(label), row, 0)
            if isinstance(field, QWidget):
                grid.addWidget(field, row, 1)
            else:
                grid.addLayout(field, row, 1)
        grid.setColumnStretch(1, 1)

        contents = QWidget()
        body = QVBoxLayout(contents)
        body.setContentsMargins(4, 4, 4, 4)
        body.setSpacing(4)
        body.addLayout(list_row)
        body.addWidget(self.view, 1)
        body.addLayout(fit_row)
        body.addLayout(grid)
        # Scrolls rather than growing the column, as the Colour Wheel does.
        self.scroll = ContentSizedScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setFocusPolicy(Qt.NoFocus)
        self.scroll.setWidget(contents)
        self.setWidget(self.scroll)

        # Closing the panel takes the reference off the canvas (the setting is
        # kept), so it never shows with no control there to explain it. Keyed
        # on `isHidden` and the toggle action, which a tab switch leaves alone;
        # `visibilityChanged` fires on one.
        # `toggled` fires before Qt's own `triggered` handler shows or hides
        # the dock, so a menu click is caught on `triggered`, connected after it.
        self.toggleViewAction().toggled.connect(lambda _shown: self.refresh_canvas())
        self.toggleViewAction().triggered.connect(lambda _shown: self.refresh_canvas())

        self._sync_controls()

    # ------------------------------------------------------------------
    # The list
    # ------------------------------------------------------------------

    @property
    def paths(self) -> list[str]:
        return list(self._paths)

    @property
    def shown_path(self) -> str | None:
        return self._shown

    @property
    def pixels(self) -> np.ndarray | None:
        return self._pixels

    def open_dialog(self) -> None:
        start = str(Path(self._shown).parent) if self._shown else ""
        chosen, _ = QFileDialog.getOpenFileNames(
            self, "Open reference image", start, formats.filter_string()
        )
        if chosen:
            self.add_paths(chosen)

    def add_paths(self, paths, *, report_errors: bool = True) -> bool:
        """Load each of `paths` and show the last that loads; a failure is
        reported (when asked) and not added. True if any loaded."""
        loaded = False
        for path in paths:
            path = str(Path(path).resolve())
            if self._show(path, report_errors=report_errors):
                if path not in self._paths:
                    self._paths.append(path)
                loaded = True
        self._refresh_combo()
        self._sync_controls()
        self._emit_canvas()
        self._changed()
        return loaded

    def remove_shown(self) -> None:
        if self._shown is None:
            return
        index = self._paths.index(self._shown)
        self._paths.remove(self._shown)
        self._set_pixels(None, None)
        # The next entry, else the one before; dropped if it no longer loads.
        while self._paths:
            index = min(index, len(self._paths) - 1)
            if self._show(self._paths[index], report_errors=False):
                break
            del self._paths[index]
        self._refresh_combo()
        self._sync_controls()
        self._emit_canvas()
        self._changed()

    def _show(self, path: str, *, report_errors: bool) -> bool:
        try:
            pixels = load_reference(path)
        except Exception as exc:
            # As broad as document open: any failure means this did not load.
            session_log.error(f"Reference failed: {path} ({type(exc).__name__}: {exc})")
            if report_errors:
                QMessageBox.critical(
                    self, "Could not open file",
                    f"{Path(path).name}\n\n{type(exc).__name__}: {exc}",
                )
            return False
        self._set_pixels(path, pixels)
        return True

    def _set_pixels(self, path: str | None, pixels: np.ndarray | None) -> None:
        self._shown = path
        if pixels is None:
            self._pixels = self._image = None
        else:
            self._pixels = np.ascontiguousarray(pixels, dtype=np.uint8)
            h, w = self._pixels.shape[:2]
            # Qt only reads this image; `_pixels` keeps its buffer alive.
            self._image = QImage(self._pixels.data, w, h, w * 4, QImage.Format_RGBA8888)
        self.view.set_image(self._image)

    def _refresh_combo(self) -> None:
        self.combo.blockSignals(True)
        try:
            self.combo.clear()
            for path in self._paths:
                self.combo.addItem(Path(path).name, path)
                self.combo.setItemData(self.combo.count() - 1, path, Qt.ToolTipRole)
            # -1 when nothing is shown, so the combo never names a file the
            # view is not showing.
            self.combo.setCurrentIndex(
                self._paths.index(self._shown) if self._shown in self._paths else -1
            )
        finally:
            self.combo.blockSignals(False)

    def _on_combo_activated(self, index: int) -> None:
        path = self.combo.itemData(index)
        if not path or path == self._shown:
            return
        # A failed load leaves the shown reference as it was; only the
        # unreadable entry goes.
        if not self._show(path, report_errors=True):
            self._paths.remove(path)
        self._refresh_combo()
        self._sync_controls()
        self._emit_canvas()
        self._changed()

    # ------------------------------------------------------------------
    # Canvas settings
    # ------------------------------------------------------------------

    @property
    def placement(self) -> ReferencePlacement:
        return self.placement_combo.currentData()

    @property
    def opacity(self) -> float:
        return self.opacity_slider.value() / 100

    @property
    def size_mode(self) -> ReferenceSize:
        return self.size_combo.currentData()

    @property
    def offset(self) -> tuple[float, float]:
        return float(self.offset_x.value()), float(self.offset_y.value())

    def canvas_reference(self):
        """What the canvas should draw, or None: nothing shown, placement Off,
        or the panel closed. The pixels travel with the image, so the canvas
        keeps its buffer alive whatever the panel loads next."""
        if (
            self._image is None
            or self.placement is ReferencePlacement.OFF
            or self.isHidden()
        ):
            return None
        return (self._image, self.placement, self.opacity, self.size_mode,
                self.offset, self._pixels)

    def _on_canvas_setting(self, *_args) -> None:
        self._sync_controls()
        if self._applying:
            return
        self._emit_canvas()
        self._changed()

    def _sync_controls(self) -> None:
        self.opacity_value.setText(f"{self.opacity_slider.value()}%")
        has_image = self._image is not None
        self.remove_button.setEnabled(has_image)
        self.fit_button.setEnabled(has_image)
        self.combo.setEnabled(bool(self._paths))
        on_canvas = self.placement is not ReferencePlacement.OFF
        for widget in (self.opacity_slider, self.opacity_value, self.size_combo,
                       self.offset_x, self.offset_y):
            widget.setEnabled(on_canvas)

    def _emit_canvas(self) -> None:
        self.canvas_changed.emit(self.canvas_reference())

    def refresh_canvas(self) -> None:
        """Re-send what the canvas should draw, after a show or hide the
        toggle action did not see (one made before the window first shows)."""
        self._emit_canvas()

    def _on_field_finished(self) -> None:
        self.field_settled.emit(self.sender())

    def _changed(self) -> None:
        if not self._applying:
            self.preferences_changed.emit()

    # ------------------------------------------------------------------
    # Remembering
    # ------------------------------------------------------------------

    def preferences(self) -> dict:
        return {
            "paths": list(self._paths),
            "shown": self._shown,
            "placement": self.placement.value,
            "opacity": self.opacity_slider.value(),
            "size": self.size_mode.value,
            "offset_x": self.offset_x.value(),
            "offset_y": self.offset_y.value(),
        }

    def apply_preferences(self, prefs: dict) -> None:
        """Restore a stored list and settings. A listed file that fails to
        load is dropped with no prompt: nothing should open a box at startup."""
        values = {**default_reference(), **prefs}
        self._applying = True
        try:
            self.placement_combo.setCurrentIndex(
                [p.value for p, _ in PLACEMENT_LABELS].index(values["placement"]))
            self.opacity_slider.setValue(values["opacity"])
            self.size_combo.setCurrentIndex(
                [m.value for m, _ in SIZE_LABELS].index(values["size"]))
            self.offset_x.setValue(values["offset_x"])
            self.offset_y.setValue(values["offset_y"])
            self._paths = list(values["paths"])
            self._set_pixels(None, None)
            shown = values["shown"]
            if shown in self._paths and not self._show(shown, report_errors=False):
                self._paths.remove(shown)
        finally:
            self._applying = False
        self._refresh_combo()
        self._sync_controls()
        self._emit_canvas()

    # ------------------------------------------------------------------
    # Picking and the document
    # ------------------------------------------------------------------

    def set_document(self, document) -> None:
        """The document a pick lands in: its kind and palette."""
        self._document = document

    def _on_pixel_picked(self, x: int, y: int, secondary: bool) -> None:
        if self._pixels is None:
            return
        document = self._document
        if document is None:
            self.picked.emit(None, secondary, NO_IMAGE_PICK)
            return
        result = pick_from_reference(self._pixels[y, x], document.kind, document.palette)
        self.picked.emit(result.value, secondary, result.message)

    # ------------------------------------------------------------------
    # Drops
    # ------------------------------------------------------------------

    def dragEnterEvent(self, event) -> None:
        if droppable_paths(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    dragMoveEvent = dragEnterEvent

    def dropEvent(self, event) -> None:
        paths = droppable_paths(event.mimeData())
        if paths:
            event.acceptProposedAction()
            self.add_paths(paths)


__all__ = ["REFERENCE_OBJECT_NAME", "ReferenceDock", "ReferenceView"]
