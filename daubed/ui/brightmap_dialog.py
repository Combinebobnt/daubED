"""Choose a brightmap recipe and preview it without touching source history.

Mode availability is batch-wide. The grid keeps the active palette (or the
first usable palette if there is none), independent of which image qualifies
for the preview. Indices refer to numbers, not matched colours, so neither
the palette nor the preview is allowed to trim the typed set.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from PyQt5.QtCore import QRect, QSignalBlocker, QSize, Qt
from PyQt5.QtGui import QImage, QPainter
from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from daubed.core import brightmap
from daubed.core.brightmap import BrightmapAnswer
from daubed.core.document import Document, save_flatten
from daubed.core.document_set import OpenDocument
from daubed.core.options import ChoiceOption
from daubed.ui.index_set_grid import IndexSetGrid
from daubed.ui.option_fields import field_for_option

_PREVIEW_SIDE = 1024
_MODE = ChoiceOption(
    "mode", "Mode",
    (("indices", "Palette indices"), ("brightness", "Brightness"), ("selection", "Selection")),
    BrightmapAnswer().mode,
)


class _BrightmapPreview(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.image = QImage()
        self._source_size = QSize()
        self.setMinimumSize(224, 224)
        self.setAccessibleName("Brightmap preview")

    def sizeHint(self) -> QSize:
        return QSize(280, 240)

    def show_levels(self, levels: np.ndarray, source_size: QSize) -> None:
        height, width = levels.shape
        image = QImage(width, height, QImage.Format_Grayscale8)
        bits = image.bits()
        bits.setsize(image.sizeInBytes())
        rows = np.frombuffer(bits, dtype=np.uint8).reshape(height, image.bytesPerLine())
        rows[:, :width] = levels
        self.image = image
        self._source_size = source_size
        self.update()

    def clear(self) -> None:
        self.image = QImage()
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().base())
        if not self.image.isNull():
            size = self._source_size.scaled(self.size(), Qt.KeepAspectRatio)
            size = size.expandedTo(QSize(1, 1))
            target = QRect(0, 0, size.width(), size.height())
            target.moveCenter(self.rect().center())
            painter.drawImage(target, self.image)
        painter.end()


class BrightmapDialog(QDialog):
    """Edit one answer to apply to the supplied source entries on acceptance."""

    def __init__(
        self,
        active: OpenDocument,
        sources: Sequence[OpenDocument],
        parent: QWidget | None = None,
        *,
        remembered: BrightmapAnswer | None = None,
        display_name: Callable[[OpenDocument], str],
        marked_indices: Callable[[], tuple[int, ...]],
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Make Brightmap")
        self._active = active
        self._sources = tuple(sources)
        self._display_name = display_name
        self._marked_indices = marked_indices
        self._indices_error = ""
        self._flat_document: Document | None = None
        self._flat: np.ndarray | None = None
        start = remembered if remembered is not None else BrightmapAnswer()

        # Probe a nonempty set that fits every indexed palette. Editable
        # answer values affect OK, not whether the mode can be chosen.
        disabled = []
        index_sources = []
        for mode, _label in _MODE.choices:
            probe = BrightmapAnswer(mode=mode, indices=(0,))
            reasons = [brightmap.refusal(entry.document, probe) for entry in self._sources]
            if not reasons or all(reasons):
                disabled.append((mode, reasons[0] if reasons else brightmap.refusal(None, probe)))
            elif mode == "indices":
                index_sources = [
                    entry for entry, reason in zip(self._sources, reasons) if not reason
                ]
        # Every source that permits either other mode also permits Brightness.
        mode = _MODE.default if start.mode in dict(disabled) else _MODE.clamp(start.mode)
        self._palette_entry = (
            active if active.document.palette is not None else next(iter(index_sources), None)
        )
        palette = self._palette_entry.document.palette if self._palette_entry is not None else None

        outer = QVBoxLayout(self)
        self.batch_note = QLabel()
        self.batch_note.setWordWrap(True)
        self.batch_note.setVisible(len(self._sources) > 1)
        outer.addWidget(self.batch_note)

        body = QHBoxLayout()
        outer.addLayout(body, 1)
        controls = QVBoxLayout()
        body.addLayout(controls)
        mode_form = QFormLayout()
        controls.addLayout(mode_form)
        self.mode = field_for_option(_MODE, mode, self._refresh, disabled_choices=tuple(disabled))
        mode_form.addRow("&Mode:", self.mode)

        self.index_page = QWidget()
        index_layout = QVBoxLayout(self.index_page)
        index_layout.setContentsMargins(0, 0, 0, 0)
        if self._palette_entry is not None and self._palette_entry is not active:
            palette_note = QLabel(f"Palette: {display_name(self._palette_entry)}")
            palette_note.setTextFormat(Qt.PlainText)
            palette_note.setWordWrap(True)
            index_layout.addWidget(palette_note)
        self.grid = IndexSetGrid(palette)
        self.grid.set_indices(start.indices)
        index_layout.addWidget(self.grid, 0, Qt.AlignHCenter)

        self.ranges = QLineEdit(brightmap.format_index_ranges(start.indices))
        self.ranges.setPlaceholderText("For example: 161, 173-178")
        self.ranges.setToolTip(
            "Enter indices or inclusive ranges from 0 to 255, separated by commas or spaces."
        )
        ranges_form = QFormLayout()
        ranges_form.addRow("&Indices:", self.ranges)
        index_layout.addLayout(ranges_form)

        index_buttons = QHBoxLayout()
        self.hot_button = QPushButton("Hot Colours")
        self.hot_button.setToolTip(
            "Pick bright reds, oranges and yellows from this palette as a starting set. "
            "Edit the result: fire and blood can share the same reds."
        )
        self.hot_button.setEnabled(palette is not None)
        self.marked_button = QPushButton("Use Marked Swatches")
        self.marked_button.setEnabled(self._palette_entry is active)
        self.marked_button.setToolTip(
            "Replace this set with the active image's marked palette swatches."
            if self._palette_entry is active else
            "The active image's marked swatches cannot be used with another image's palette."
        )
        self.clear_button = QPushButton("Clear")
        for button in (self.hot_button, self.marked_button, self.clear_button):
            button.setAutoDefault(False)
            index_buttons.addWidget(button)
        index_layout.addLayout(index_buttons)
        controls.addWidget(self.index_page)

        self.brightness_page = QWidget()
        brightness_form = QFormLayout(self.brightness_page)
        brightness_form.setContentsMargins(0, 0, 0, 0)
        controls.addWidget(self.brightness_page)
        levels_form = QFormLayout()
        controls.addLayout(levels_form)
        self.fields = {}
        for option in brightmap.OPTIONS:
            field = field_for_option(
                option, getattr(start, option.name), self._refresh, allow_slider=True,
            )
            if option.tip:
                field.setToolTip(option.tip)
            self.fields[option.name] = field
            form = levels_form if option.name == "level" else brightness_form
            form.addRow(f"{option.label}:", field)
        controls.addStretch(1)

        self.preview = _BrightmapPreview()
        body.addWidget(self.preview, 1)
        self.readout = QLabel()
        self.readout.setTextFormat(Qt.PlainText)
        self.readout.setWordWrap(True)
        outer.addWidget(self.readout)
        self.batch_details = QPlainTextEdit()
        self.batch_details.setReadOnly(True)
        self.batch_details.setAccessibleName("Brightmap batch details")
        self.batch_details.setFixedHeight(4 * self.batch_details.fontMetrics().lineSpacing() + 10)
        outer.addWidget(self.batch_details)

        self._buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        outer.addWidget(self._buttons)
        self.finished.connect(self._drop_flatten)

        self.ranges.textChanged.connect(self._ranges_edited)
        self.grid.indices_changed.connect(self._show_indices)
        if palette is not None:
            self.hot_button.clicked.connect(
                lambda: self._show_indices(brightmap.hot_indices(palette))
            )
        self.marked_button.clicked.connect(self._use_marked_indices)
        self.clear_button.clicked.connect(lambda: self._show_indices(()))
        self._refresh()

    @property
    def ok_button(self) -> QPushButton:
        return self._buttons.button(QDialogButtonBox.Ok)

    def answer(self) -> BrightmapAnswer:
        """Return the current answer. The caller only persists an accepted one."""
        return BrightmapAnswer(
            mode=self.mode.currentData(), indices=self.grid.indices(),
            **{name: field.value() for name, field in self.fields.items()},
        )

    def _ranges_edited(self, text: str) -> None:
        try:
            indices = brightmap.parse_index_ranges(text)
        except ValueError as error:
            self._indices_error = str(error)
        else:
            self._indices_error = ""
            self.grid.set_indices(indices)
        self._refresh()

    def _show_indices(self, indices: tuple[int, ...]) -> None:
        self._indices_error = ""
        self.grid.set_indices(indices)
        with QSignalBlocker(self.ranges):
            self.ranges.setText(brightmap.format_index_ranges(indices))
        self._refresh()

    def _use_marked_indices(self) -> None:
        if self._palette_entry is self._active:
            self._show_indices(self._marked_indices())

    def _palette_notes(self, answer: BrightmapAnswer) -> list[str]:
        entry = self._palette_entry
        if answer.mode != "indices" or entry is None:
            return []
        palette = entry.document.palette
        differing = 0
        absent: dict[tuple[int, ...], list[str]] = {}
        for source in self._sources:
            other = source.document.palette
            if other is None:
                continue
            differing += not np.array_equal(palette.entries, other.entries)
            missing = tuple(index for index in answer.indices if index >= len(other))
            if missing:
                absent.setdefault(missing, []).append(self._display_name(source))

        notes = []
        if differing:
            who = "the active palette" if entry is self._active else "the grid's palette"
            noun = "image has" if differing == 1 else "images have"
            count = f"{differing} selected {noun}"
            notes.append(f"{count} a different palette from {who}. Indices are applied by number.")
        for missing, names in absent.items():
            indices = brightmap.format_index_ranges(missing)
            notes.append(f"Absent indices in {', '.join(names)}: {indices}.")
        return notes

    def _show_preview(self, source: OpenDocument, answer: BrightmapAnswer) -> str:
        doc = source.document
        # Hold only the last preview's flatten, not a full buffer per batch entry.
        if self._flat_document is not doc:
            self._flat = save_flatten(doc)
            self._flat_document = doc
        step = (max(doc.size.w, doc.size.h) + _PREVIEW_SIDE - 1) // _PREVIEW_SIDE
        levels = brightmap.brightmap_levels(doc, answer, self._flat, step=step)
        self.preview.show_levels(levels, QSize(doc.size.w, doc.size.h))
        bright = int(np.count_nonzero(levels))
        unit = "sampled pixels" if step > 1 else "pixels"
        count = f"{bright} of {levels.size} {unit} bright ({bright / levels.size:.1%})."
        if source is not self._active:
            return f"Preview: {self._display_name(source)}. {count}"
        return count

    def _drop_flatten(self) -> None:
        """Do not retain the full flatten while the caller builds the output."""
        self._flat_document = None
        self._flat = None

    def _refresh(self, _value=None) -> None:
        answer = self.answer()
        self.index_page.setVisible(answer.mode == "indices")
        self.brightness_page.setVisible(answer.mode == "brightness")

        total = len(self._sources)
        eligible = []
        refused: dict[str, list[str]] = {}
        lines = []
        details = []
        if answer.mode == "indices" and self._indices_error:
            lines.append(self._indices_error)
        else:
            for entry in self._sources:
                reason = brightmap.refusal(entry.document, answer)
                if reason:
                    refused.setdefault(reason, []).append(self._display_name(entry))
                else:
                    eligible.append(entry)
            if not eligible and not refused:
                lines.append(brightmap.refusal(None, answer))
            elif total == 1 and refused:
                lines.extend(refused)
            (details if total > 1 else lines).extend(self._palette_notes(answer))

        if total > 1:
            limit = str(total) if len(eligible) == total else f"up to {total}"
            self.batch_note.setText(f"Makes {limit} brightmaps, one per selected image.")
            batch = f"{len(eligible)} of {total} will be made"
            if refused:
                skipped = "\n".join(
                    f"{', '.join(names)}: {reason}" for reason, names in refused.items()
                )
                lines.append(f"{batch}; {total - len(eligible)} skipped.")
                details.insert(0, f"Skipped: {skipped}")
            else:
                lines.append(f"{batch}.")
        self.ok_button.setEnabled(bool(eligible))
        if eligible:
            source = next((entry for entry in eligible if entry is self._active), eligible[0])
            lines.insert(0, self._show_preview(source, answer))
        else:
            self.preview.clear()
        self.readout.setText("\n".join(lines))
        detail_text = "\n".join(details)
        if self.batch_details.toPlainText() != detail_text:
            self.batch_details.setPlainText(detail_text)
        self.batch_details.setVisible(bool(details))
