"""A histogram, painted, with optional draggable level markers under it.

**Painted with `QPainter` in `paintEvent`, and it constructs no QImage.** The
bars are 256 rectangles at most, so there is no pixel buffer to allocate and
the Qt-allocation rule has nothing to bite on. That is deliberately different
from the canvas preview, which blits real pixels and so does need one.

**The markers live on this widget rather than on a separate overlay.** One
widget owning both the bars and the marks is what keeps a mark and the level
it names from disagreeing about where level 128 is on screen. A widget with
no markers set is a plain histogram and ignores the mouse.

**The curve editor does not lay one of these behind its graph**, for the
same reason: this widget's margin and marker strip are not the graph's, so
its level 128 would sit a few pixels off the graph's. It paints the same bars
through `paint_bars` instead, with the graph's own level-to-x mapping.

**The view owns no rule about where a marker may go.** A drag reports the
level under the pointer through `marker_dragged` and the view keeps showing
the old position until its owner calls `set_markers` back. Levels refuses to
let its input black and white cross and derives gamma from a position between
them; those are Levels' rules, and a histogram that knew them would be a
Levels widget rather than a reusable one.
"""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import QSizePolicy, QWidget

#: The percentile the bars are scaled to rather than the maximum, so one
#: spike (level 0 under a sprite's black outline is the usual one) does not
#: flatten every other bar to invisibility. The spike is drawn clipped.
SCALE_PERCENTILE = 99.5


def bar_scale(counts: np.ndarray) -> float:
    """The count a full-height bar stands for: the `SCALE_PERCENTILE` count,
    or the largest count when that percentile is zero, as it is for a
    histogram with only a level or two filled, or 1 for an empty one."""
    if not counts.any():
        return 1.0
    scale = float(np.percentile(counts, SCALE_PERCENTILE))
    return scale if scale > 0 else float(counts.max())


def paint_bars(
    painter: QPainter, counts: np.ndarray, lefts, width: float, rect: QRectF, ink
) -> None:
    """Fill one bar per non-zero level of `counts`, rising from
    `rect.bottom()` to at most `rect.height()` at `bar_scale`.

    **The caller owns the horizontal geometry**: bar `level` starts at
    `lefts[level]` and is `width` wide. Shared by `HistogramView` and the
    curve editor's pane, which map a level to x differently (256 equal
    columns across the plot here, the curve's own input axis there), so a
    bar painted for one could not land where the other draws that level.
    """
    heights = np.minimum(counts / bar_scale(counts), 1.0) * rect.height()
    for level in np.flatnonzero(heights):
        top = rect.bottom() - heights[level]
        painter.fillRect(QRectF(lefts[level], top, width, heights[level]), ink)


class HistogramView(QWidget):
    """256 bars of level counts, plus zero or more draggable markers.

    `marker_dragged(key, level)` carries a float level in 0..255, unclamped
    to any rule but the widget's own ends, on every move between the press on
    a marker and its release. A press alone reports nothing.
    """

    marker_dragged = pyqtSignal(str, float)

    #: Horizontal inset, so a marker at level 0 or 255 is drawn whole.
    MARGIN = 6
    #: Height of the strip under the bars that the marker triangles sit in.
    MARKER_STRIP = 12
    #: How near a marker a press has to land, in pixels, to grab it.
    GRAB_RADIUS = 6
    BAR_HEIGHT = 96

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._counts = np.zeros(256, dtype=np.float64)
        self._tint: QColor | None = None
        #: `{key: (level, fill)}`, in drawing order.
        self._markers: dict[str, tuple[float, QColor]] = {}
        self._dragging: str | None = None
        self._grab_offset = 0.0
        self.setMinimumSize(128 + 2 * self.MARGIN, 48)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def sizeHint(self) -> QSize:
        """One bar per pixel across, a fixed height. Never read back from the
        widget's own size, which would make it grow every time it is laid
        out."""
        return QSize(256 + 2 * self.MARGIN, self.BAR_HEIGHT + self.MARKER_STRIP)

    # ------------------------------------------------------------------
    # Content
    # ------------------------------------------------------------------

    def set_histogram(self, counts, tint: QColor | None = None) -> None:
        """Show `counts`, a 256-entry array of level counts. `tint` colours
        the bars; None paints them in the palette's text colour."""
        counts = np.asarray(counts, dtype=np.float64).reshape(-1)
        if counts.shape != (256,):
            raise ValueError(f"expected 256 counts, got {counts.shape}")
        self._counts = counts
        self._tint = tint
        self.update()

    @property
    def counts(self) -> np.ndarray:
        return self._counts

    def set_markers(self, markers) -> None:
        """Show `markers`, `{key: (level, fill QColor)}`. An empty mapping
        removes them all and turns the mouse handling off."""
        self._markers = {
            key: (float(level), QColor(fill)) for key, (level, fill) in markers.items()
        }
        if self._dragging not in self._markers:
            self._dragging = None
        self.update()

    def marker_level(self, key: str) -> float:
        return self._markers[key][0]

    def scale(self) -> float:
        """The count a full-height bar stands for."""
        return bar_scale(self._counts)

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------

    def _plot_rect(self) -> QRectF:
        height = max(1.0, float(self.height() - self.MARKER_STRIP))
        return QRectF(self.MARGIN, 0.0, max(1.0, self.width() - 2.0 * self.MARGIN), height)

    def x_for_level(self, level: float) -> float:
        """Where `level` sits across this widget, in widget pixels."""
        rect = self._plot_rect()
        return rect.left() + rect.width() * (float(level) / 255.0)

    def level_for_x(self, x: float) -> float:
        rect = self._plot_rect()
        level = (float(x) - rect.left()) / rect.width() * 255.0
        return max(0.0, min(255.0, level))

    def _marker_at(self, x: float) -> str | None:
        """The nearest marker within grab reach, the later-drawn one on a
        tie, so the one painted on top is the one a press takes."""
        best, best_distance = None, None
        for key, (level, _) in self._markers.items():
            distance = abs(self.x_for_level(level) - x)
            if distance <= self.GRAB_RADIUS and (
                best_distance is None or distance <= best_distance
            ):
                best, best_distance = key, distance
        return best

    # ------------------------------------------------------------------
    # Mouse
    # ------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.LeftButton or not self._markers:
            super().mousePressEvent(event)
            return
        self._dragging = self._marker_at(event.pos().x())
        if self._dragging is not None:
            # A press anywhere within grab reach must not nudge the marker to
            # the pointer, so a drag moves it by the pointer's offset instead.
            level = self._markers[self._dragging][0]
            self._grab_offset = self.level_for_x(event.pos().x()) - level

    def mouseMoveEvent(self, event) -> None:
        if self._dragging is None:
            super().mouseMoveEvent(event)
            return
        level = self.level_for_x(event.pos().x()) - self._grab_offset
        self.marker_dragged.emit(self._dragging, max(0.0, min(255.0, level)))

    def mouseReleaseEvent(self, event) -> None:
        self._dragging = None
        super().mouseReleaseEvent(event)

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        palette = self.palette()
        enabled = self.isEnabled()
        rect = self._plot_rect()
        painter.fillRect(self.rect(), palette.window())
        painter.fillRect(rect, palette.base())

        if enabled and self._tint is not None:
            ink = QColor(self._tint)
        else:
            ink = palette.text().color() if enabled else palette.mid().color()
        column = rect.width() / 256.0
        lefts = rect.left() + np.arange(256) * column
        paint_bars(painter, self._counts, lefts, max(column, 1.0), rect, ink)

        painter.setRenderHint(QPainter.Antialiasing, True)
        outline = palette.text().color() if enabled else palette.mid().color()
        painter.setPen(QPen(outline, 1))
        tip_y = rect.bottom() + 1.0
        base_y = float(self.height() - 1)
        half = (self.MARKER_STRIP - 2) / 2.0
        for level, fill in self._markers.values():
            x = self.x_for_level(level)
            painter.setBrush(fill if enabled else palette.mid())
            painter.drawPolygon(
                QPolygonF(
                    [QPointF(x, tip_y), QPointF(x - half, base_y), QPointF(x + half, base_y)]
                )
            )
        painter.end()


__all__ = ["SCALE_PERCENTILE", "HistogramView", "bar_scale", "paint_bars"]
