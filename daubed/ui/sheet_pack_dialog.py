"""The prompt behind Pack into Sheet: columns, margin and spacing.

**No geometry lives here.** Every figure in the readout and every refusal
comes from `core.sheet`, the same split as the slicing dialog, so the readout
and the pack cannot disagree about the sheet's size.

**OK is greyed with the reason in the readout**, never accepted and then
refused.

It opens on the last accepted margin and spacing. Columns start at a
near-square sheet for this document's frame count, since a remembered count
would mean something different for a different number of frames.
"""

from __future__ import annotations

import math

from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from daubed.core import sheet
from daubed.core.document import Document
from daubed.core.frames import frame_sequence
from daubed.core.geometry import Point
from daubed.core.sheet import PackLayout, PackRefused
from daubed.ui.geometry_dialog import MAX_DIMENSION
from daubed.ui.settings import PackerLayout


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


class SheetPackDialog(QDialog):
    """Ask how to lay `source`'s frames out on one sheet."""

    def __init__(
        self,
        source: Document,
        parent: QWidget | None = None,
        *,
        remembered: PackerLayout | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Pack into Sheet")
        self._source = source
        self._frames = len(frame_sequence(source))
        start = remembered if remembered is not None else PackerLayout()

        layout = QVBoxLayout(self)
        frames = max(self._frames, 1)
        self.columns = QSpinBox()
        self.columns.setRange(1, frames)
        self.columns.setValue(math.ceil(math.sqrt(frames)))
        self.margin_x = self._spin(start.margin[0])
        self.margin_y = self._spin(start.margin[1])
        self.spacing_x = self._spin(start.spacing[0])
        self.spacing_y = self._spin(start.spacing[1])

        form = QFormLayout()
        form.addRow("C&olumns:", self.columns)
        form.addRow("&Margin x, y:", self._pair(self.margin_x, self.margin_y))
        form.addRow("S&pacing x, y:", self._pair(self.spacing_x, self.spacing_y))
        layout.addLayout(form)

        self.readout = QLabel()
        self.readout.setWordWrap(True)
        layout.addWidget(self.readout)

        self._buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        layout.addWidget(self._buttons)

        self.columns.setValue(self._first_packable_columns())
        for box in (
            self.columns, self.margin_x, self.margin_y, self.spacing_x, self.spacing_y,
        ):
            box.valueChanged.connect(self._refresh)
        self._refresh()

    def _first_packable_columns(self) -> int:
        # Opens on a count that packs (a palette with no transparent colour
        # needs one dividing the frames), counting down from the squarest.
        squarest = self.columns.value()
        for columns in range(squarest, 0, -1):
            self.columns.setValue(columns)
            try:
                sheet.check_pack(self._source, self.layout_answer())
            except PackRefused:
                continue
            return columns
        return squarest

    @staticmethod
    def _spin(value: int) -> QSpinBox:
        box = QSpinBox()
        box.setRange(0, MAX_DIMENSION)
        box.setValue(max(0, min(int(value), MAX_DIMENSION)))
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

    def layout_answer(self) -> PackLayout:
        """The layout the fields describe."""
        return PackLayout(
            columns=self.columns.value(),
            margin=Point(self.margin_x.value(), self.margin_y.value()),
            spacing=Point(self.spacing_x.value(), self.spacing_y.value()),
        )

    def answer(self) -> PackerLayout:
        """The fields worth remembering."""
        return PackerLayout(
            margin=(self.margin_x.value(), self.margin_y.value()),
            spacing=(self.spacing_x.value(), self.spacing_y.value()),
        )

    def _refresh(self) -> None:
        text, ok = self._assess()
        self.readout.setText(text)
        self.ok_button.setEnabled(ok)

    def _assess(self) -> tuple[str, bool]:
        try:
            columns, rows, size = sheet.check_pack(self._source, self.layout_answer())
        except PackRefused as refusal:
            return str(refusal), False
        cell = self._source.size
        lines = [
            f"{_plural(self._frames, 'frame')} in {columns} x {rows} cells of "
            f"{cell.w}x{cell.h}, sheet {size.w}x{size.h}."
        ]
        lines.extend(sheet.pack_notes(self._source))
        return "\n".join(lines), True
