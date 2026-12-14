"""Image > Image Statistics: per-channel numbers and the extreme colours of
the image, or of the selection when there is one.

**Modeless and read-only, holding no document of its own.** The window calls
`mark_stale` after anything that can change the answer, and the dialog asks
the window for the current document when it recomputes, the same shape as
the Sprite Offsets editor. Nothing here edits, so nothing here records.

**Recomputing is automatic while cheap, and waits for Refresh otherwise.**
Change notices restart one short single-shot timer, so a run of edits costs
one compute. Before an automatic compute the cost is estimated as scope
pixels times composited layers times a rate learned from the last compute of
the same document kind (indexed and truecolour kept apart, since they differ
by two orders of magnitude, and a single layer apart from a blended stack).
Only a compute large enough for its per-pixel cost to dominate is learned
from. An estimate rather than the last duration,
because the last duration belongs to whatever document was current: a fast
compute on a small sprite followed by a switch to a layered 5000x5000 image
would otherwise start a multi-second compute after every stroke. Over the
budget the dialog says "Out of date" and enables Refresh instead; opening it
and pressing Refresh always compute, with a cancellable progress bar when
the estimate says it will take a while.

**Under Frame View it describes the frame on show**, the active layer alone,
because that is the image the user is looking at. Playback is not tracked: it
keeps describing the active layer while frames play.

**A real pixel's swatch picks its colour when clicked** (the right button or
Shift fills the secondary slot), through the window's eyedropper route. The
mean and median swatches pick too on truecolour, but on an indexed document
they are not palette entries, and snapping one to the nearest entry would
present a guess as a fact, so there they are inert.
"""

from __future__ import annotations

import time

from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
    QDialogButtonBox,
    QGridLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from daubed.core import image_stats
from daubed.core.frames import frame_position, frame_sequence
from daubed.core.layer import PixelKind
from daubed.core.progress import Cancelled
from daubed.ui import progress
from daubed.ui.colour_swatch import ColourSwatch
from daubed.ui.tool_window import ToolWindowDialog

#: Seconds an automatic recompute may be expected to take before the dialog
#: waits for Refresh instead.
AUTO_REFRESH_BUDGET = 0.25

#: How long a burst of change notices is gathered into one recompute.
DEBOUNCE_MS = 200

#: Seconds per scope pixel per layer before the first measurement, set
#: high on purpose: a first guess that is too low freezes the window once.
#: Keyed by document kind and whether one layer or a blended stack is read,
#: since a stack's per-layer rate measured half a single layer's at 1500x1500.
INITIAL_RATES = {
    ("indexed", "single"): 1e-8,
    ("indexed", "stack"): 1e-8,
    ("truecolour", "single"): 3e-7,
    ("truecolour", "stack"): 3e-7,
}

#: A compute is learned from only at or over this many units: under it the
#: fixed cost swamps the per-pixel one (a 1-pixel selection measured 1000x
#: the whole-image rate), and a learned rate that high greys small images.
MIN_LEARNING_UNITS = 100_000

STALE_TEXT = "Out of date. Press Refresh to recompute."
NO_DOCUMENT_TEXT = "No image open."
NO_PIXELS_TEXT = "No visible pixels to count."
PER_CHANNEL_TIP = (
    "Taken channel by channel, so this colour need not occur anywhere in the image."
)
INDEXED_PER_CHANNEL_TIP = (
    PER_CHANNEL_TIP + " Not a palette entry, so clicking it picks nothing."
)
PICK_TIP = "Click to make this the primary colour; right-click or Shift-click for the secondary."

#: The pickable swatch's side, larger than the status bar's.
STATS_SWATCH_SIZE = 24


class StatsSwatch(ColourSwatch):
    """A `ColourSwatch` that says when it is clicked, and with which slot."""

    clicked = pyqtSignal(bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedSize(STATS_SWATCH_SIZE, STATS_SWATCH_SIZE)
        self._clickable = False

    @property
    def clickable(self) -> bool:
        return self._clickable

    def set_clickable(self, clickable: bool) -> None:
        self._clickable = clickable
        self.setCursor(Qt.PointingHandCursor if clickable else Qt.ArrowCursor)

    def mouseReleaseEvent(self, event) -> None:
        if self._clickable and self.colour is not None and self.rect().contains(event.pos()):
            secondary = event.button() == Qt.RightButton or bool(
                event.modifiers() & Qt.ShiftModifier
            )
            if event.button() in (Qt.LeftButton, Qt.RightButton):
                self.clicked.emit(secondary)
        super().mouseReleaseEvent(event)


class ImageStatsDialog(ToolWindowDialog):
    """The statistics of the window's current document, kept up to date.

    A tool window of the main window, so tool letters and Ctrl+Z still work
    after a swatch click has given it focus.
    """

    #: A picked colour: a palette index (int) or an RGBA tuple of ints, and
    #: whether it is for the secondary slot.
    colour_chosen = pyqtSignal(object, bool)

    def __init__(self, window) -> None:
        super().__init__(window)
        self._window = window
        self.setWindowTitle("Image Statistics")
        self.setModal(False)
        self._stats: image_stats.ImageStats | None = None
        self._header_text = ""
        self.rates = dict(INITIAL_RATES)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(DEBOUNCE_MS)
        self._timer.timeout.connect(self._auto_refresh)

        layout = QVBoxLayout(self)
        self.header = QLabel()
        self.header.setObjectName("statsHeader")
        layout.addWidget(self.header)

        self.empty_label = QLabel()
        self.empty_label.setObjectName("statsEmpty")
        layout.addWidget(self.empty_label)

        self.body = QWidget()
        body = QVBoxLayout(self.body)
        body.setContentsMargins(0, 0, 0, 0)
        body.addLayout(self._build_table())
        body.addLayout(self._build_colours())
        self.counts_label = QLabel()
        self.counts_label.setObjectName("statsCounts")
        body.addWidget(self.counts_label)
        layout.addWidget(self.body)

        self.stale_label = QLabel(STALE_TEXT)
        self.stale_label.setObjectName("statsStale")
        self.stale_label.hide()
        layout.addWidget(self.stale_label)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Close)
        self.copy_button = QPushButton("&Copy")
        self.copy_button.setToolTip("Copy the whole report to the clipboard as text.")
        self.refresh_button = QPushButton("&Refresh")
        self.refresh_button.setToolTip("Recompute from the image as it is now.")
        self.buttons.addButton(self.copy_button, QDialogButtonBox.ActionRole)
        self.buttons.addButton(self.refresh_button, QDialogButtonBox.ActionRole)
        self.copy_button.clicked.connect(self.copy_report)
        self.refresh_button.clicked.connect(self.refresh_from_document)
        self.buttons.rejected.connect(self.close)
        layout.addWidget(self.buttons)
        self._show_empty(NO_DOCUMENT_TEXT)

    # Building

    def _build_table(self) -> QGridLayout:
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        self.cells: dict[tuple[str, str], QLabel] = {}
        for column, (heading, _) in enumerate(image_stats.COLUMNS, start=1):
            label = QLabel(f"<b>{heading}</b>")
            grid.addWidget(label, 0, column, Qt.AlignRight)
        for row, name in enumerate(image_stats.STAT_ROWS, start=1):
            grid.addWidget(QLabel(name.capitalize()), row, 0)
            for column, (_, attr) in enumerate(image_stats.COLUMNS, start=1):
                cell = QLabel()
                cell.setTextInteractionFlags(Qt.TextSelectableByMouse)
                grid.addWidget(cell, row, column, Qt.AlignRight)
                self.cells[(name, attr)] = cell
        return grid

    def _build_colours(self) -> QGridLayout:
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        self.swatches: dict[str, StatsSwatch] = {}
        self.colour_labels: dict[str, QLabel] = {}
        self._colour_values: dict[str, object] = {}
        names = ("Mean colour", "Median colour", "Darkest", "Brightest",
                 "Most saturated", "Most common")
        for row, name in enumerate(names):
            swatch = StatsSwatch()
            swatch.clicked.connect(lambda secondary, n=name: self._swatch_clicked(n, secondary))
            text = QLabel()
            text.setTextInteractionFlags(Qt.TextSelectableByMouse)
            grid.addWidget(QLabel(name), row, 0)
            grid.addWidget(swatch, row, 1)
            grid.addWidget(text, row, 2)
            grid.setColumnStretch(2, 1)
            self.swatches[name] = swatch
            self.colour_labels[name] = text
        return grid

    # Refreshing

    def mark_stale(self) -> None:
        """Something the statistics read may have changed."""
        if self.isVisible():
            self._timer.start()

    def _scope(self, document):
        """`(frame, rate key)` for `document`: the layer Frame View shows, or
        None, and which `rates` entry predicts its cost."""
        frame = document.active_index if self._window.canvas.frame_view_enabled else None
        kind = "indexed" if document.kind is PixelKind.INDEX8 else "truecolour"
        layers = 1 if frame is not None else image_stats.composite_layer_count(document)
        depth = "single" if layers == 1 else "stack"
        return frame, (kind, depth)

    def estimate(self, document) -> float:
        """Seconds a compute of `document` is expected to take."""
        frame, key = self._scope(document)
        return image_stats.cost_units(document, frame=frame) * self.rates[key]

    def _auto_refresh(self) -> None:
        if not self.isVisible():
            return
        document = self._window.document
        if document is not None and self.estimate(document) > AUTO_REFRESH_BUDGET:
            self._show_stale()
            return
        self.refresh_from_document()

    def refresh_from_document(self) -> None:
        """Recompute now, whatever it costs."""
        self._timer.stop()
        document = self._window.document
        if document is None:
            self._show_empty(NO_DOCUMENT_TEXT)
            return
        frame, key = self._scope(document)
        units = image_stats.cost_units(document, frame=frame)
        slow = units * self.rates[key] > AUTO_REFRESH_BUDGET
        started = time.perf_counter()
        try:
            if slow:
                with progress.open_progress(self, "Image Statistics") as reporter:
                    stats = image_stats.compute(document, frame=frame, progress=reporter)
            else:
                stats = image_stats.compute(document, frame=frame)
        except Cancelled:
            self._show_stale()
            return
        if stats is not None and units >= MIN_LEARNING_UNITS:
            self.rates[key] = (time.perf_counter() - started) / units
        self.stale_label.hide()
        if stats is None:
            self._show_empty(NO_PIXELS_TEXT)
            return
        self._show(stats, self._header(document, stats))

    def _header(self, document, stats) -> str:
        if stats.frame is None:
            return image_stats.scope_line(stats)
        layer = document.layers[stats.frame]
        position = frame_position(document, stats.frame)
        line = image_stats.scope_line(stats)
        if position is None:
            where = f"Layer '{layer.name}' (hidden, not a frame)"
        else:
            where = f"Frame {position + 1} of {len(frame_sequence(document))}"
        return where + line[len("Frame"):]

    def _show_stale(self) -> None:
        """Keep the old numbers on show, but stop them picking: they may
        name another document's palette index."""
        self.stale_label.show()
        for swatch in self.swatches.values():
            swatch.set_clickable(False)
        self._colour_values.clear()

    def _show_empty(self, text: str) -> None:
        self._stats = None
        self.header.setText("")
        self.header.hide()
        self.empty_label.setText(text)
        self.empty_label.show()
        self.body.hide()
        self.stale_label.hide()
        self.copy_button.setEnabled(False)

    def _show(self, stats, header: str) -> None:
        self._stats = stats
        self._header_text = header
        self.header.setText(header)
        self.header.show()
        self.empty_label.hide()
        self.body.show()
        self.copy_button.setEnabled(True)
        for name, row in zip(image_stats.STAT_ROWS, stats.channels):
            for _, attr in image_stats.COLUMNS:
                self.cells[(name, attr)].setText(
                    image_stats.format_value(attr, getattr(row, attr))
                )
        for label, found, note in image_stats.colour_rows(stats):
            swatch = self.swatches[label]
            swatch.set_colour(found.rgba)
            self.colour_labels[label].setText(f"{image_stats.describe_colour(found)}  ({note})")
            per_channel = label in ("Mean colour", "Median colour")
            if stats.is_indexed:
                value = None if per_channel else found.index
            else:
                value = tuple(found.rgba)
            self._colour_values[label] = value
            swatch.set_clickable(value is not None)
            if per_channel:
                swatch.setToolTip(
                    INDEXED_PER_CHANNEL_TIP if stats.is_indexed
                    else PER_CHANNEL_TIP + " " + PICK_TIP
                )
            else:
                swatch.setToolTip(PICK_TIP)
        self.counts_label.setText("\n".join(image_stats.count_lines(stats)))

    # Actions

    @property
    def stats(self) -> image_stats.ImageStats | None:
        return self._stats

    @property
    def is_stale(self) -> bool:
        return self.stale_label.isVisibleTo(self)

    def _swatch_clicked(self, name: str, secondary: bool) -> None:
        value = self._colour_values.get(name)
        if value is not None:
            self.colour_chosen.emit(value, secondary)

    def copy_report(self) -> None:
        if self._stats is None:
            return
        QApplication.clipboard().setText(image_stats.report_text(self._stats, self._header_text))


__all__ = [
    "AUTO_REFRESH_BUDGET",
    "DEBOUNCE_MS",
    "ImageStatsDialog",
    "StatsSwatch",
]
