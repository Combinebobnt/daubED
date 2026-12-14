"""The `Image > Offset...` dialog: how far to slide the image, wrapping.

A separate small dialog rather than another `GeometryDialog` mode. That one
is built around a width/height pair with percent/pixel units, an aspect lock
and an anchor grid, none of which mean anything for a roll; the two share the
form idiom (a `QFormLayout` of spin boxes over a button box) rather than the
class.

**The Half button is the one-click "show me my seam" action.** Rolling by
half the canvas on both axes brings the four corners together into the middle
of the image, which is where a tiling texture's seam actually is and where a
brush can reach it.

Reopens on the last accepted amount (`remembered=`), clamped by the spin
ranges into the current image; Restore Defaults puts back 0, 0.
"""

from __future__ import annotations

from dataclasses import dataclass

from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from daubed.core.geometry import Size


@dataclass(frozen=True)
class OffsetAnswer:
    """What an Offset dialog was accepted with."""

    dx: int
    dy: int


class OffsetDialog(QDialog):
    """Pick an `(dx, dy)` for a wrapped roll of a `size`-shaped image."""

    def __init__(
        self,
        size: Size,
        parent=None,
        *,
        several: bool = False,
        remembered: OffsetAnswer | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Offset")
        self._size = size

        self._x = QSpinBox(self)
        self._x.setRange(-size.w, size.w)
        self._x.setSuffix(" px")
        self._x.setToolTip("How far to slide the image right; negative is left.")

        self._y = QSpinBox(self)
        self._y.setRange(-size.h, size.h)
        self._y.setSuffix(" px")
        self._y.setToolTip("How far to slide the image down; negative is up.")

        form = QFormLayout()
        form.addRow("&Horizontal", self._x)
        form.addRow("&Vertical", self._y)

        # "Hal&f", not "&Half": `&Horizontal` above already owns H in this
        # dialog, and two widgets sharing a mnemonic is a clash Qt resolves by
        # cycling rather than activating.
        self._half = QPushButton("Hal&f", self)
        self._half.setToolTip(
            "Slide by half the image on both axes, which brings the four "
            "corners together in the middle so the seam can be painted out."
            + (
                " With several images selected, each slides by half of the "
                "active image's size, not its own."
                if several
                else ""
            )
        )
        self._half.clicked.connect(self._fill_half)
        form.addRow("", self._half)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults,
            parent=self,
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(
            self.restore_defaults
        )
        if remembered is not None:
            self._x.setValue(remembered.dx)
            self._y.setValue(remembered.dy)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)

    def _fill_half(self) -> None:
        self._x.setValue(self._size.w // 2)
        self._y.setValue(self._size.h // 2)

    def restore_defaults(self) -> None:
        self._x.setValue(0)
        self._y.setValue(0)

    def result_delta(self) -> tuple[int, int]:
        return int(self._x.value()), int(self._y.value())

    def answer(self) -> OffsetAnswer:
        return OffsetAnswer(*self.result_delta())


__all__ = ["OffsetAnswer", "OffsetDialog"]
