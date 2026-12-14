"""The New Image dialog behind `File > New`.

Modal, collect-then-read-on-accept, the same contract `palette_dialogs.py`
and `geometry_dialog.py` already carry: values are read off the widgets only
after `exec_()` returns `QDialog.Accepted`, and applying them is the caller's
job. Nothing here builds a document, so a cancelled dialog costs nothing.

**A palette comes from a file or from another open image, never from a
bundled asset or a generated ramp.** The palette is the document in an
indexed image, so inventing one would be inventing the thing the user came
here to choose; both routes hand back a palette that came from real file
data.

`LoadPaletteDialog` is deliberately not reused. That one is bound to an
existing document, since `consequences_for(document, palette)` needs one to
compare against, and the whole point here is that no document exists yet.
The consequence line below is the same idea against `blank_fill_index`
instead, computed by the same function that decides the fill, so the dialog
cannot describe an outcome different from the one it produces.
"""

from __future__ import annotations

import os

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
)

from daubed.core.document import blank_fill_index
from daubed.core.geometry import Size
from daubed.core.layer import PixelKind
from daubed.core.palette import Palette
from daubed.io import palette_io
from daubed.ui.geometry_dialog import MAX_DIMENSION
from daubed.ui.palette_panel import (
    MIN_SWATCH,
    MIN_VISIBLE_ROWS,
    PaletteScrollArea,
    PaletteStrip,
)

NO_OPEN_INDEXED = "No indexed image is open to copy a palette from."


class NewImageDialog(QDialog):
    """Size, colour mode, and where an indexed image's palette comes from."""

    def __init__(
        self,
        size: Size,
        white_background: bool,
        document_set=None,
        parent=None,
        *,
        indexed: bool = False,
    ) -> None:
        """`indexed` opens on the Indexed radio, for pre-filling from a last
        answer. No palette comes with it, so OK waits for one to be chosen."""
        super().__init__(parent)
        self.setWindowTitle("New Image")
        self._file_palettes: tuple[Palette, ...] = ()
        self._file_source = ""

        self._width = self._size_box(size.w)
        self._height = self._size_box(size.h)

        self._truecolour_radio = QRadioButton("Truecolour (RGBA)")
        self._indexed_radio = QRadioButton("Indexed (palette)")
        (self._indexed_radio if indexed else self._truecolour_radio).setChecked(True)
        mode_group = QButtonGroup(self)
        mode_group.addButton(self._truecolour_radio)
        mode_group.addButton(self._indexed_radio)

        self._from_file_radio = QRadioButton("From a file:")
        self._from_file_radio.setChecked(True)
        self._browse_button = QPushButton("Browse...")
        self._file_label = QLabel("(none chosen)")
        self._block_combo = QComboBox()
        self._block_combo.setEnabled(False)

        self._from_open_radio = QRadioButton("Copy from an open image:")
        self._open_combo = QComboBox()
        self._open_documents = self._indexed_entries(document_set)
        for entry in self._open_documents:
            self._open_combo.addItem(_entry_label(entry, document_set))
        if not self._open_documents:
            # Disabled and labelled rather than hidden: a control that
            # vanishes reads as a missing feature, not as an empty one.
            self._from_open_radio.setEnabled(False)
            self._from_open_radio.setToolTip(NO_OPEN_INDEXED)
            self._open_combo.setEnabled(False)
            self._open_combo.addItem(NO_OPEN_INDEXED)

        source_group = QButtonGroup(self)
        source_group.addButton(self._from_file_radio)
        source_group.addButton(self._from_open_radio)

        self._palette_box = QGroupBox("Palette")
        self._palette_box.setLayout(self._palette_layout())

        self._preview = PaletteStrip()
        # A scroll area with the same floor `LoadPaletteDialog` uses, for the
        # reason recorded there: a 16-row block drawn at its natural size does
        # not compress, and forcing it to overlaps the text below instead.
        self._preview_scroll = PaletteScrollArea()
        self._preview_scroll.setWidgetResizable(True)
        self._preview_scroll.setWidget(self._preview)
        self._preview_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._preview_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._preview_scroll.setMinimumHeight(MIN_VISIBLE_ROWS * MIN_SWATCH)

        self._white_box = QCheckBox("Fill with white")
        self._white_box.setChecked(white_background)

        self._consequence = QLabel()
        self._consequence.setWordWrap(True)

        self._buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)

        form = QFormLayout()
        form.addRow("Width:", self._width)
        form.addRow("Height:", self._height)
        form.addRow(self._truecolour_radio)
        form.addRow(self._indexed_radio)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self._palette_box)
        layout.addWidget(self._preview_scroll, 1)
        layout.addWidget(self._white_box)
        layout.addWidget(self._consequence)
        layout.addWidget(self._buttons)
        self.resize(400, 560)

        self._browse_button.clicked.connect(self._browse_for_palette)
        self._block_combo.currentIndexChanged.connect(self._refresh)
        self._open_combo.currentIndexChanged.connect(self._refresh)
        for button in (
            self._truecolour_radio,
            self._indexed_radio,
            self._from_file_radio,
            self._from_open_radio,
        ):
            button.toggled.connect(self._refresh)
        self._white_box.toggled.connect(self._refresh)

        self._refresh()

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    def _size_box(self, value: int) -> QSpinBox:
        box = QSpinBox()
        box.setRange(1, MAX_DIMENSION)
        box.setValue(max(1, min(int(value), MAX_DIMENSION)))
        return box

    def _palette_layout(self) -> QVBoxLayout:
        file_row = QHBoxLayout()
        file_row.addWidget(self._from_file_radio)
        file_row.addWidget(self._browse_button)
        file_row.addWidget(self._file_label, 1)

        block_row = QHBoxLayout()
        block_row.addWidget(QLabel("Block:"))
        block_row.addWidget(self._block_combo, 1)

        open_row = QHBoxLayout()
        open_row.addWidget(self._from_open_radio)
        open_row.addWidget(self._open_combo, 1)

        box_layout = QVBoxLayout()
        box_layout.addLayout(file_row)
        box_layout.addLayout(block_row)
        box_layout.addLayout(open_row)
        return box_layout

    @staticmethod
    def _indexed_entries(document_set) -> tuple:
        if document_set is None:
            return ()
        return tuple(
            entry
            for entry in document_set
            if entry.document.kind is PixelKind.INDEX8
            and entry.document.palette is not None
        )

    # ------------------------------------------------------------------
    # Interaction
    # ------------------------------------------------------------------

    def _browse_for_palette(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Palette for the new image", os.getcwd(),
            palette_io.palette_filter_string(),
        )
        if not path:
            return
        try:
            palette_set = palette_io.read_palettes(path)
        except (palette_io.PaletteReadError, OSError) as exc:
            QMessageBox.critical(
                self, "Could not read palette", f"{os.path.basename(path)}\n\n{exc}"
            )
            return
        self._file_palettes = palette_set.palettes
        self._file_source = palette_set.source
        self._file_label.setText(palette_set.source)
        self._block_combo.blockSignals(True)
        self._block_combo.clear()
        self._block_combo.addItems(list(palette_set.block_labels))
        self._block_combo.setEnabled(len(palette_set.palettes) > 1)
        self._block_combo.blockSignals(False)
        self._from_file_radio.setChecked(True)
        self._indexed_radio.setChecked(True)
        self._refresh()

    def _refresh(self) -> None:
        indexed = self._indexed_radio.isChecked()
        self._palette_box.setEnabled(indexed)
        palette = self.chosen_palette()
        self._preview.set_palette(palette)
        self._preview_scroll.setEnabled(indexed)

        if not indexed:
            self._consequence.setText("")
        elif palette is None:
            self._consequence.setText(
                "Choose a palette: an indexed image is defined by one."
            )
        else:
            white = self._white_box.isChecked()
            index, warning = blank_fill_index(palette, white)
            # No warning means the fill got exactly what the checkbox asked for.
            role = "white" if white else "transparent"
            self._consequence.setText(
                warning
                if warning is not None
                else f"{len(palette)} colours. Background: index {index} ({role})."
            )
        self._buttons.button(QDialogButtonBox.Ok).setEnabled(
            not indexed or palette is not None
        )

    # ------------------------------------------------------------------
    # Accessors, meaningful only after `exec_()` returns `Accepted`
    # ------------------------------------------------------------------

    def result_size(self) -> Size:
        return Size(self._width.value(), self._height.value())

    def chosen_palette(self) -> Palette | None:
        """The palette for the new document, or None for truecolour."""
        if not self._indexed_radio.isChecked():
            return None
        if self._from_open_radio.isChecked():
            index = self._open_combo.currentIndex()
            if 0 <= index < len(self._open_documents):
                return self._open_documents[index].document.palette
            return None
        if not self._file_palettes:
            return None
        block = max(0, min(self._block_combo.currentIndex(), len(self._file_palettes) - 1))
        return self._file_palettes[block]

    def white_background(self) -> bool:
        return self._white_box.isChecked()


def _entry_label(entry, document_set=None) -> str:
    """The combo's row for one open image.

    **Named through the set, not from the entry alone.** Two open copies of
    one file are two rows reading identically, and the combo selects by index
    so it still works, which is exactly why it goes unnoticed: the user picks
    one of two rows they cannot tell apart. `DocumentSet.display_name` numbers
    them only when a duplicate is actually open.
    """
    if document_set is None:
        name = entry.base_name
    else:
        name = document_set.display_name(entry)
    palette = entry.document.palette
    return f"{name} ({len(palette)} colours)"


__all__ = ["NewImageDialog", "NO_OPEN_INDEXED"]
