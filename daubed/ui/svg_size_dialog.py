"""The size an SVG drawing is rasterised at when it is opened or imported.

An SVG has no pixel size of its own, so every prompting open asks once per
file, prefilled with the size the drawing declares (fitted under the size cap).

**The aspect is always kept, with no checkbox.** resvg fits a drawing into the
size it is given rather than stretching it, so a free pair of boxes would let
the user type a size that does not come back; a non-proportional size is
Image > Resize afterwards. **Only the side the user last edited is returned**
(`SvgSize`): resvg derives the other itself (`SvgSizeInfo.height_for`), and
handing it both lets the other bind, so the side the user typed may not come
back.

**Each box's maximum keeps the other side within the cap** (a 1:10 drawing's
width tops out at 1000), rather than both at the cap, where a clamped other
side would silently disagree with what resvg renders. A drawing more than
`MAX_SIDE` times longer than it is wide can only be driven by its long side,
so its short side's box is disabled, and so is one whose size is only an
estimate (`SvgSizeInfo.precision`): there the short side's maximum could let
the long side past the cap, while the long side loads as a square box
(`svg_doc.load`), which no side can pass.

`ask_svg_size` is the patch target, the same arrangement as `prompts`: an
unanswered modal under the `offscreen` platform aborts the test process.
"""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from daubed.io.svg_doc import MAX_SIDE, SvgSize, SvgSizeInfo


def drawn_note(info: SvgSizeInfo) -> str:
    """The line naming the drawing's own size, and the cap when it applied.
    A size known only as a lower bound names just its long side."""
    w, h = info.drawn.w, info.drawn.h
    if info.precision == "over":
        note = f"Drawn over {max(w, h)} pixels {'wide' if w >= h else 'tall'}"
    elif info.precision == "about":
        note = f"Drawn at about {w} x {h}"
    else:
        note = f"Drawn at {w} x {h}"
    if max(w, h) > MAX_SIDE:
        note += f", fitted to {MAX_SIDE}"
    return note


class SvgSizeDialog(QDialog):
    """Width and height boxes locked to the drawing's aspect, OK and Cancel."""

    def __init__(self, name: str, info: SvgSizeInfo, parent: QWidget | None = None):
        super().__init__(parent)
        self._info = info
        self._updating = False
        self._driven = "width" if info.default().width is not None else "height"
        self.setWindowTitle("Open SVG Drawing")

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(name))
        self.drawn_label = QLabel(drawn_note(info))
        layout.addWidget(self.drawn_label)

        form = QFormLayout()
        self.width_box = QSpinBox()
        self.width_box.setRange(1, info.max_width)
        self.width_box.setValue(info.fitted.w)
        self.width_box.valueChanged.connect(self._on_width_changed)
        form.addRow("&Width", self.width_box)

        self.height_box = QSpinBox()
        self.height_box.setRange(1, info.max_height)
        self.height_box.setValue(info.fitted.h)
        self.height_box.valueChanged.connect(self._on_height_changed)
        form.addRow("&Height", self.height_box)
        wide = info.drawn.w >= info.drawn.h
        estimated = info.precision != "exact"
        self.width_box.setEnabled(
            info.height_for(1) <= MAX_SIDE and not (estimated and not wide)
        )
        self.height_box.setEnabled(
            info.width_for(1) <= MAX_SIDE and not (estimated and wide)
        )
        layout.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _on_width_changed(self, value: int) -> None:
        if self._updating:
            return
        self._updating = True
        try:
            self._driven = "width"
            self.height_box.setValue(self._info.height_for(value))
        finally:
            self._updating = False

    def _on_height_changed(self, value: int) -> None:
        if self._updating:
            return
        self._updating = True
        try:
            self._driven = "height"
            self.width_box.setValue(self._info.width_for(value))
        finally:
            self._updating = False

    def result_size(self) -> SvgSize:
        """The side last edited, or the default's side if neither was.
        Meaningful only after `exec_()` returns `Accepted`."""
        if self._driven == "width":
            return SvgSize(width=self.width_box.value())
        return SvgSize(height=self.height_box.value())


def ask_svg_size(parent, path: Path, info: SvgSizeInfo) -> SvgSize | None:
    """Ask what size to rasterise `path` at. None on Cancel."""
    dialog = SvgSizeDialog(Path(path).name, info, parent)
    if dialog.exec_() != QDialog.Accepted:
        return None
    return dialog.result_size()
