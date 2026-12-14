"""The colour under the cursor, drawn rather than described.

Sits in the status bar beside the numeric readout and answers the one question
the numbers cannot: what the pixel actually looks like. The numbers stay the
precise reading.

**Composited over the canvas's own transparency checkerboard**, so a
half-transparent red reads as pale pink over checks and a fully transparent
pixel reads as bare checkerboard. The alternative, painting the stored RGB
flat, makes alpha 0 and alpha 255 of the same colour identical on screen,
which in a program built for indexed sprite work is precisely the distinction
that matters: a palette entry's RGB is still stored when its alpha is zero,
so a flat swatch would confidently show the colour of a hole.

**Painted in `paintEvent` rather than filled with a stylesheet**, which is the
same trap the Colours panel's own swatch documents from the other side. A
stylesheet background wins over the disabled palette, so a greyed swatch keeps
painting its colour and looks exactly as live as an enabled one; and this one
changes on every mouse move, where a stylesheet means a full style recalc per
move rather than one fill.
"""

from __future__ import annotations

from PyQt5.QtGui import QBrush, QColor, QPainter
from PyQt5.QtWidgets import QWidget

from daubed.ui.canvas_widget import checker_pixmap

#: Side of the swatch, in pixels. Square, and small on purpose: it is spending
#: width in a status bar whose message area is already the tightest thing in
#: the window, so it is sized to sit beside a line of text rather than to be
#: looked at on its own.
SWATCH_SIZE = 16


class ColourSwatch(QWidget):
    """One sampled RGBA, composited over the transparency checkerboard."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._rgba: tuple[int, int, int, int] | None = None
        self.setFixedSize(SWATCH_SIZE, SWATCH_SIZE)

    @property
    def colour(self) -> tuple[int, int, int, int] | None:
        """The sample on show, or `None` while there is nothing to show."""
        return self._rgba

    def set_colour(self, rgba) -> None:
        """Show `rgba`, or nothing at all when given `None`.

        `None` is not a colour and does not paint one: it blanks the swatch,
        matching the position and colour labels beside it, which blank
        together so a stale reading can never sit beside a live one.
        """
        value = None if rgba is None else tuple(int(channel) for channel in rgba)
        if value == self._rgba:
            return
        self._rgba = value
        self.update()

    def paintEvent(self, event) -> None:
        """Checkerboard, then the colour over it, then a border.

        The border is not decoration: without it an opaque colour matching the
        status bar's own background has no edge, and the swatch reads as a gap
        where a reading should be. Taken from the palette rather than fixed so
        it follows the window theme.
        """
        if self._rgba is None:
            return
        painter = QPainter(self)
        # Inset by the border's own width so the fill does not paint under it.
        rect = self.rect().adjusted(0, 0, -1, -1)
        painter.fillRect(rect, QBrush(checker_pixmap()))
        painter.fillRect(rect, QColor(*self._rgba))
        painter.setPen(self.palette().mid().color())
        painter.drawRect(rect)
        painter.end()
