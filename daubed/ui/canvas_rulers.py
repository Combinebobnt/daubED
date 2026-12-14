"""Pixel rulers along the top and left of the canvas, shown from the View menu.

**Coordinates are scene coordinates, which are image pixels.** 0 is the
image's top-left edge, the same origin the status bar's position readout
uses, so the two never disagree. A tick marks a pixel *boundary*, and the
label `k` sits just after the boundary at `k` (right of it on the top ruler,
below it on the left one), so it reads as "pixel k starts here".

**Off-image coordinates are shown, negative included.** The overscroll
margin lets the view reach past every edge, so the ruler keeps counting
there: `-16` left of the image, `w` and beyond right of it. The image's own
span is drawn on a different shade from the space outside it, so the edge
reads at a glance even where no tick lands on it.

**The tile copies keep raw coordinates.** The ring's copies sit at negative
and past-the-end scene coordinates, and the rulers say exactly that, with
only the centre copy on the in-image shade. Wrapping the labels to each
copy's own pixel would put one label at two places on screen; the status
readout already names the real pixel under a copy.

**Chrome colours, not canvas colours.** Everything is painted from the
widget's own `QPalette`, read fresh on every paint: `Window` outside the
image, `Base` over it, `WindowText` for major ticks and labels, `Mid` for
minor ticks and the edge, `Highlight` for the hovered pixel. Every theme,
custom ones included, gets rulers without a colour of its own.

**Positions come from the view's own transform, rounded half-up to a whole
device pixel**, which is where the viewport puts the image's own pixel
boundaries (measured along a striped image under nearest-neighbour at
devicePixelRatio 1 and 2). The unrounded float misses by a column at some
boundaries at 1.25 and 1.75 at dpr 1; `mapFromScene`, which rounds to a whole
logical pixel, misses at 1.25 at dpr 2. Python's `round` would not
do either: it sends halves to even, and 1.25 makes exact halves. Each tick is
a one-device-pixel cosmetic line, like the pixel grid's. The horizontal ruler
spans exactly the viewport's columns and the vertical one its rows, which is
what makes the two transforms the same one.

Both rulers are children of the view, not of its viewport, so the tool
cursor, the canvas's mouse handling and drops all stay off them by
construction. Each reads only the view's transform, its document's size and
the hovered pixel and the step series the view pushes in (a ruler never
reads settings); the tick maths is `render/ruler_ticks.py`.
"""

from __future__ import annotations

import math

from PyQt5.QtCore import QLineF, QPointF, QRectF, Qt
from PyQt5.QtGui import QFont, QFontMetrics, QFontMetricsF, QPainter, QPalette, QPen
from PyQt5.QtWidgets import QWidget

from daubed.render.ruler_ticks import DECIMAL, TickSeries, ruler_ticks

#: The ruler font's size against the widget font's.
RULER_FONT_SCALE = 0.8
#: Added to the ruler font's height to give the ruler's thickness: room for
#: a label above and the minor ticks below it.
RULER_PADDING = 8
#: Logical pixels between a label's top and the ruler's outer edge.
LABEL_INSET = 1
#: Logical pixels between a boundary's tick and the start of its label.
LABEL_GAP = 3
#: Clear space after a label before the next one may start.
LABEL_TRAILING = 8
#: How far a minor tick reaches in from the ruler's inner edge.
MINOR_TICK_LENGTH = 4
#: Below this many logical pixels per image pixel the hover marker is a line
#: rather than a band, since a band that narrow reads as a smudge.
HOVER_BAND_MIN = 3.0


def ruler_font(base: QFont) -> QFont:
    """`base` at `RULER_FONT_SCALE` of its size, by points or by pixels."""
    font = QFont(base)
    if base.pointSizeF() > 0:
        font.setPointSizeF(base.pointSizeF() * RULER_FONT_SCALE)
    elif base.pixelSize() > 0:
        font.setPixelSize(max(1, round(base.pixelSize() * RULER_FONT_SCALE)))
    return font


def ruler_thickness(base: QFont) -> int:
    """How deep a ruler is for a widget whose font is `base`."""
    return QFontMetrics(ruler_font(base)).height() + RULER_PADDING


class RulerWidget(QWidget):
    """One ruler, `Qt.Horizontal` along the top or `Qt.Vertical` down the left."""

    def __init__(self, orientation: Qt.Orientation, view) -> None:
        super().__init__(view)
        self._orientation = orientation
        self._view = view
        #: The hovered image pixel along this ruler's axis, or None.
        self._hover: int | None = None
        #: Which numbers the ticks count in, pushed by the view.
        self._series: TickSeries = DECIMAL
        self.setAttribute(Qt.WA_OpaquePaintEvent)

    @property
    def orientation(self) -> Qt.Orientation:
        return self._orientation

    @property
    def hover(self) -> int | None:
        return self._hover

    def set_hover(self, pixel: int | None) -> None:
        if pixel != self._hover:
            self._hover = pixel
            self.update()

    @property
    def series(self) -> TickSeries:
        return self._series

    def set_series(self, series: TickSeries) -> None:
        if series != self._series:
            self._series = series
            self.update()

    def _horizontal(self) -> bool:
        return self._orientation == Qt.Horizontal

    def _length(self) -> int:
        return self.width() if self._horizontal() else self.height()

    def _depth(self) -> int:
        return self.height() if self._horizontal() else self.width()

    def position_of(self, boundary: float) -> float:
        """Where scene coordinate `boundary` falls along this ruler, in
        logical pixels, rounded half-up to a whole device pixel: where the
        viewport puts that image pixel boundary."""
        transform = self._view.viewportTransform()
        if self._horizontal():
            exact = transform.map(QPointF(boundary, 0.0)).x()
        else:
            exact = transform.map(QPointF(0.0, boundary)).y()
        dpr = self.devicePixelRatioF()
        return math.floor(exact * dpr + 0.5) / dpr

    def _span(self, start: float, end: float, depth_from: float, depth: float) -> QRectF:
        if self._horizontal():
            return QRectF(start, depth_from, end - start, depth)
        return QRectF(depth_from, start, depth, end - start)

    def _line(self, at: float, depth_from: float, depth_to: float) -> QLineF:
        if self._horizontal():
            return QLineF(at, depth_from, at, depth_to)
        return QLineF(depth_from, at, depth_to, at)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt's name
        palette = self.palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.fillRect(self.rect(), palette.color(QPalette.Window))
        depth = float(self._depth())
        length = float(self._length())
        document = self._view.document
        size = None if document is None else document.size
        if size is not None and not size.is_empty:
            extent = size.w if self._horizontal() else size.h
            self._paint_contents(painter, palette, extent, length, depth)
        edge = QPen(palette.color(QPalette.Mid), 0)
        edge.setCosmetic(True)
        painter.setPen(edge)
        painter.drawLine(self._line_along_inner_edge(length, depth))
        painter.end()

    def _line_along_inner_edge(self, length: float, depth: float) -> QLineF:
        inner = depth - 1.0
        if self._horizontal():
            return QLineF(0.0, inner, length, inner)
        return QLineF(inner, 0.0, inner, length)

    def _paint_contents(
        self, painter: QPainter, palette: QPalette, extent: int, length: float, depth: float
    ) -> None:
        image_start, image_end = self.position_of(0), self.position_of(extent)
        painter.fillRect(
            self._span(image_start, image_end, 0.0, depth), palette.color(QPalette.Base)
        )
        if self._hover is not None:
            low, high = self.position_of(self._hover), self.position_of(self._hover + 1)
            if high - low < HOVER_BAND_MIN:
                low = math.floor((low + high) / 2.0)
                high = low + 1.0
            painter.fillRect(
                self._span(low, high, 0.0, depth), palette.color(QPalette.Highlight)
            )

        transform = self._view.viewportTransform()
        scale = transform.m11() if self._horizontal() else transform.m22()
        start = -(transform.dx() if self._horizontal() else transform.dy()) / scale
        font = ruler_font(self.font())
        metrics = QFontMetricsF(font)
        widest = max(abs(math.floor(start)), abs(math.ceil(start + length / scale)))
        spacing = (
            metrics.horizontalAdvance("-" + "0" * len(str(widest)))
            + LABEL_GAP
            + LABEL_TRAILING
        )
        ticks = ruler_ticks(scale, start, length, spacing, series=self._series)

        major_pen = QPen(palette.color(QPalette.WindowText), 0)
        major_pen.setCosmetic(True)
        minor_pen = QPen(palette.color(QPalette.Mid), 0)
        minor_pen.setCosmetic(True)
        painter.setFont(font)
        baseline = LABEL_INSET + metrics.ascent()
        for boundary in ticks.boundaries:
            at = self.position_of(boundary)
            if not ticks.is_major(boundary):
                painter.setPen(minor_pen)
                painter.drawLine(self._line(at, depth - MINOR_TICK_LENGTH, depth))
                continue
            painter.setPen(major_pen)
            painter.drawLine(self._line(at, 0.0, depth))
            text = str(boundary)
            if self._horizontal():
                painter.drawText(QPointF(at + LABEL_GAP, baseline), text)
            else:
                # Rotated a quarter turn anticlockwise, reading upward, so its
                # first character sits just below the boundary.
                painter.save()
                painter.translate(baseline, at + LABEL_GAP + metrics.horizontalAdvance(text))
                painter.rotate(-90.0)
                painter.drawText(QPointF(0.0, 0.0), text)
                painter.restore()


class RulerCorner(QWidget):
    """The square where the two rulers meet: blank, in the rulers' shade."""

    def __init__(self, view) -> None:
        super().__init__(view)
        self.setAttribute(Qt.WA_OpaquePaintEvent)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt's name
        palette = self.palette()
        painter = QPainter(self)
        painter.fillRect(self.rect(), palette.color(QPalette.Window))
        pen = QPen(palette.color(QPalette.Mid), 0)
        pen.setCosmetic(True)
        painter.setPen(pen)
        right, bottom = self.width() - 1.0, self.height() - 1.0
        painter.drawLine(QLineF(right, 0.0, right, bottom))
        painter.drawLine(QLineF(0.0, bottom, right, bottom))
        painter.end()


__all__ = [
    "RULER_FONT_SCALE",
    "RulerCorner",
    "RulerWidget",
    "ruler_font",
    "ruler_thickness",
]
