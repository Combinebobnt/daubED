"""Range bars: a colour strip with one range drawn under it, draggable by its
markers. `HueRangeBar` is the circular hue bar; `BandRangeBar` the linear
0..100 bar a range's saturation and lightness bands are set on.

**A range is four numbers: core start and core end, then the falloff widths
before the start and after the end.** On the hue bar the core edges are
absolute angles (0..359) and the core runs from its start up through
increasing hue to its end, so a start above the end is a range straddling 0:
Reds, 345 to 15, is the everyday case, not an edge case. Widths rather than
two more absolute positions mean no drag of a falloff marker can carry it past
the core edge it hangs off, so no bar can report crossed falloff markers.

**The bar owns the geometric rules; its owner owns the values.** A drag
reports the bounds it would produce through `bounds_dragged` and the bar keeps
drawing the old range until its owner calls `set_bounds` back, the same
arrangement as `HistogramView`'s markers. What a drag may produce is decided
here, because only the bar sees the pointer's unreduced travel: a core edge
dragged past the other passes through it and the two swap roles (start 100,
end 130, start dragged to 150 gives 130..150, and the handle under the pointer
is now the end), falloffs stay on their side, a falloff is clamped to its
widest, and a hue core never widens past 359 degrees, since equal edges mean
a single hue and a full turn has no way to be written down.

**The hue bar is a window onto the circle starting at `view_start`**, its
spectrum drawn rotated to match, so its owner can centre the range being
edited and a range straddling 0 draws in one piece. `view_changed` carries
every move of the window so a strip drawn beneath can follow. It never moves
during a drag; on release it re-centres only if the range no longer fits.

**Painted with `QPainter` in `paintEvent`, one rect per degree.** The hue
strip is a per-degree fill from a 360-row RGB sample (`SPECTRUM` unless the
owner sets another), so it can show the spectrum inside a range's bands; a
band bar's strip is a linear gradient its owner sets. Neither constructs a
QImage, so the Qt-allocation rule has nothing to bite on.

**Which marker a press takes depends on the row it lands in.** A falloff of
width 0 sits exactly on its core edge, so a single row would leave one of the
two unreachable. Core edges and the core body answer presses on the spectrum
and the band; falloff markers answer presses on the strip below the band.
"""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import QEvent, QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QLinearGradient, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import QSizePolicy, QToolTip, QWidget

#: The widest a hue falloff may be, in degrees: half the circle.
MAX_FALLOFF = 180

#: The widest a hue core may be: equal edges are a zero-width core, so a full
#: turn cannot be expressed and 359 is as wide as a core gets.
MAX_CORE_WIDTH = 359

#: Margin, in degrees, a range keeps from either end of the hue bar's window
#: before a release re-centres it.
RECENTRE_MARGIN = 15

CORE = "core"
CORE_START = "core_start"
CORE_END = "core_end"
FALLOFF_START = "falloff_start"
FALLOFF_END = "falloff_end"

#: The side of each marker that widens its range when dragged towards: a press
#: on that side of two coincident markers takes this one.
_OUTWARD = {CORE_START: -1, CORE_END: 1, FALLOFF_START: -1, FALLOFF_END: 1}


def spectrum_rgb() -> np.ndarray:
    """Hues 0..359 at full saturation and value, one `(r, g, b)` row per
    degree, as uint8."""
    sixths = np.arange(360, dtype=np.float64)[:, None] / 60.0
    k = (np.array([5.0, 3.0, 1.0]) + sixths) % 6.0
    rgb = 1.0 - np.clip(np.minimum(k, 4.0 - k), 0.0, 1.0)
    return np.round(rgb * 255.0).astype(np.uint8)


SPECTRUM = spectrum_rgb()


#: How far inside a band edge the sample aims, in percent: rounding to uint8
#: moves lightness by up to 0.2 and chroma by up to 0.4, and a sample that
#: lands just outside a hard edge would show the range changing nothing.
_EDGE_INSET = 0.5


def _inside(value: float, low: float, high: float) -> float:
    if high - low <= 2 * _EDGE_INSET:
        return (low + high) / 2.0
    lo = low + (_EDGE_INSET if low > 0 else 0.0)
    hi = high - (_EDGE_INSET if high < 100 else 0.0)
    return min(max(value, lo), hi)


def banded_spectrum(saturation_band, lightness_band) -> np.ndarray:
    """The 360 hues as a range with these bands would see them: `SPECTRUM`
    itself when both are unlimited, otherwise each hue at HLS lightness
    `clamp(50, low, high)` and chroma `clamp(100, low, high)`, capped at the
    most chroma that lightness allows. Bands are `(low, high)` in percent."""
    s_low, s_high = sorted(saturation_band)
    l_low, l_high = sorted(lightness_band)
    if s_low <= 0 and s_high >= 100 and l_low <= 0 and l_high >= 100:
        return SPECTRUM
    lightness = _inside(50.0, l_low, l_high) / 100.0
    chroma = min(_inside(100.0, s_low, s_high) / 100.0, 1.0 - abs(2.0 * lightness - 1.0))
    full = SPECTRUM.astype(np.float64) / 255.0
    rgb = lightness + (full - 0.5) * chroma
    return np.round(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)


class RangeBar(QWidget):
    """A strip with one range's core and falloffs beneath it.

    `bounds_dragged(core_start, core_end, falloff_before, falloff_after)`
    carries the bounds a drag would produce on every move between a press on
    the range and its release. A press alone reports nothing.
    """

    bounds_dragged = pyqtSignal(int, int, int, int)

    #: Horizontal inset, so a marker at either end is drawn whole.
    MARGIN = 6
    SPECTRUM_HEIGHT = 16
    #: The row the core and falloffs are drawn in, under the spectrum.
    BAND_HEIGHT = 10
    #: The row under the band that the falloff triangles sit in.
    MARKER_STRIP = 12
    #: How near a marker a press has to land, in pixels, to grab it.
    GRAB_RADIUS = 6
    #: How far a core edge's bracket feet reach into the core, in pixels.
    FOOT = 5

    #: The span the bar shows, in its own units.
    SPAN = 360.0
    MAX_FALLOFF = 180
    UNIT = " deg"

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._core_start = 0
        self._core_end = 0
        self._falloff_left = 0
        self._falloff_right = 0
        self._dragging: str | None = None
        self._press_angle = 0.0
        self._press_bounds = (0.0, 0.0, 0.0, 0.0)
        #: What a tooltip calls the range, e.g. "Reds".
        self.label = ""
        self.setMouseTracking(True)
        self.setMinimumSize(180 + 2 * self.MARGIN, self._height())
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def _height(self) -> int:
        return self.SPECTRUM_HEIGHT + self.BAND_HEIGHT + self.MARKER_STRIP

    def sizeHint(self) -> QSize:
        """A fixed width and height. Never read back from the widget's own
        size, which would make it grow every layout pass."""
        return QSize(360 + 2 * self.MARGIN, self._height())

    # ------------------------------------------------------------------
    # Content
    # ------------------------------------------------------------------

    def _clamp_falloff(self, width: float) -> float:
        return max(0.0, min(float(self.MAX_FALLOFF), float(width)))

    def set_bounds(
        self, core_start: float, core_end: float, falloff_left: float, falloff_right: float
    ) -> None:
        """Show the range with these bounds, reduced to what the bar can show."""
        self._core_start, self._core_end = self._reduce_core(core_start, core_end)
        self._falloff_left = round(self._clamp_falloff(falloff_left))
        self._falloff_right = round(self._clamp_falloff(falloff_right))
        self.update()

    def bounds(self) -> tuple[int, int, int, int]:
        """`(core_start, core_end, falloff_left, falloff_right)` as shown."""
        return (self._core_start, self._core_end, self._falloff_left, self._falloff_right)

    def is_dragging(self) -> bool:
        return self._dragging is not None

    def core_width(self) -> float:
        return float(self._core_end - self._core_start)

    def marker_angles(self) -> dict[str, float]:
        """Where each marker sits, in the bar's units."""
        return {
            FALLOFF_START: self._core_start - self._falloff_left,
            CORE_START: self._core_start,
            CORE_END: self._core_end,
            FALLOFF_END: self._core_end + self._falloff_right,
        }

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------

    def _view_start(self) -> float:
        return 0.0

    def _plot_left(self) -> float:
        return float(self.MARGIN)

    def _plot_width(self) -> float:
        return max(1.0, self.width() - 2.0 * self.MARGIN)

    def _band_bottom(self) -> float:
        return float(self.SPECTRUM_HEIGHT + self.BAND_HEIGHT)

    def x_for_angle(self, angle: float) -> float:
        """Where `angle` sits across this widget, relative to the view and
        not reduced, so an angle outside the view maps outside the strip."""
        offset = float(angle) - self._view_start()
        return self._plot_left() + self._plot_width() * (offset / self.SPAN)

    def angle_for_x(self, x: float) -> float:
        """The angle under `x`, not clamped and not reduced, so a drag's
        travel stays continuous past either end of the widget."""
        offset = (float(x) - self._plot_left()) / self._plot_width() * self.SPAN
        return self._view_start() + offset

    def _copies(self, angle: float) -> list[float]:
        return [angle] if 0 <= angle <= self.SPAN else []

    def _in_core(self, angle: float) -> bool:
        return self._core_start <= angle <= self._core_end

    def _arc_rects(self, start: float, width: float, top: float, height: float) -> list[QRectF]:
        lo, hi = max(0.0, start), min(self.SPAN, start + width)
        if hi <= lo:
            return []
        left = self.x_for_angle(lo)
        return [QRectF(left, top, self.x_for_angle(hi) - left, height)]

    def part_at(self, x: float, y: float) -> str | None:
        """The part a press at `(x, y)` takes: a marker key, `CORE`, or None.

        The nearest marker within grab reach in the row pressed wins; on a tie
        the one whose outward side holds the press, so coincident markers can
        both still be pulled apart.
        """
        if y >= self._band_bottom():
            keys = (FALLOFF_START, FALLOFF_END)
        else:
            keys = (CORE_START, CORE_END)
        angles = self.marker_angles()
        best, best_score = None, None
        for key in keys:
            for copy in self._copies(angles[key]):
                marker_x = self.x_for_angle(copy)
                distance = abs(marker_x - x)
                if distance > self.GRAB_RADIUS:
                    continue
                score = (distance, 0 if (x - marker_x) * _OUTWARD[key] >= 0 else 1)
                if best_score is None or score < best_score:
                    best, best_score = key, score
        if best is not None:
            return best
        if y < self._band_bottom() and self._in_core(self.angle_for_x(x)):
            return CORE
        return None

    # ------------------------------------------------------------------
    # Dragging
    # ------------------------------------------------------------------

    def _reduce_core(self, start: float, end: float) -> tuple[int, int]:
        """The core edges as stored: clamped to the span, start first."""
        start, end = sorted((round(start), round(end)))
        top = round(self.SPAN)
        return max(0, min(top, start)), max(0, min(top, end))

    def _dragged_core(self, part: str, start: float, end: float, delta: float):
        """The core `(start, end)` after dragging `part` by `delta` from
        `(start, end)`, crossing edges swapping roles."""
        raise NotImplementedError

    def _dragged(self, part: str, delta: float) -> tuple[float, float, float, float]:
        start, end, left, right = self._press_bounds
        if part in (CORE, CORE_START, CORE_END):
            start, end = self._dragged_core(part, start, end, delta)
        elif part == FALLOFF_START:
            left = self._clamp_falloff(left - delta)
        elif part == FALLOFF_END:
            right = self._clamp_falloff(right + delta)
        return start, end, left, right

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.LeftButton:
            super().mousePressEvent(event)
            return
        self._dragging = self.part_at(event.pos().x(), event.pos().y())
        # Drags move by the pointer's travel, never to the pointer, so a press
        # anywhere within grab reach does not nudge what it took.
        self._press_angle = self.angle_for_x(event.pos().x())
        self._press_bounds = tuple(float(b) for b in self.bounds())
        if self._dragging == CORE:
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging is None:
            self._update_cursor(event.pos().x(), event.pos().y())
            super().mouseMoveEvent(event)
            return
        delta = self.angle_for_x(event.pos().x()) - self._press_angle
        start, end, left, right = self._dragged(self._dragging, delta)
        self.bounds_dragged.emit(*self._reported(start, end), round(left), round(right))

    def _reported(self, start: float, end: float) -> tuple[int, int]:
        return round(start), round(end)

    def mouseReleaseEvent(self, event) -> None:
        was_dragging = self._dragging is not None
        self._dragging = None
        self._update_cursor(event.pos().x(), event.pos().y())
        super().mouseReleaseEvent(event)
        if was_dragging and event.button() == Qt.LeftButton:
            self._released()

    def _released(self) -> None:
        """Called once a drag ends."""

    # ------------------------------------------------------------------
    # Hover: cursor and tooltip
    # ------------------------------------------------------------------

    def _update_cursor(self, x: float, y: float) -> None:
        part = self.part_at(x, y)
        if part is None:
            self.unsetCursor()
        elif part == CORE:
            self.setCursor(Qt.OpenHandCursor)
        else:
            self.setCursor(Qt.SizeHorCursor)

    def _part_names(self) -> dict[str, str]:
        raise NotImplementedError

    def tooltip_at(self, x: float, y: float) -> str:
        """What hovering at `(x, y)` explains: the part under it and its value,
        or nothing off the range."""
        part = self.part_at(x, y)
        if part is None:
            return ""
        names = self._part_names()
        if part == CORE:
            return names[CORE]
        value = {
            CORE_START: self._core_start,
            CORE_END: self._core_end,
            FALLOFF_START: self._falloff_left,
            FALLOFF_END: self._falloff_right,
        }[part]
        return f"{names[part]}: {round(value) % 360 if self.SPAN == 360 else value}{self.UNIT}"

    def event(self, event) -> bool:
        if event.type() == QEvent.ToolTip:
            # Off the range, the widget's own tooltip (what the bar is) if set.
            text = self.tooltip_at(event.pos().x(), event.pos().y()) or self.toolTip()
            if text:
                QToolTip.showText(event.globalPos(), text, self)
            else:
                QToolTip.hideText()
                event.ignore()
            return True
        return super().event(event)

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def _paint_strip(self, painter: QPainter, rect: QRectF) -> None:
        raise NotImplementedError

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        palette = self.palette()
        enabled = self.isEnabled()
        left, width = self._plot_left(), self._plot_width()
        painter.fillRect(self.rect(), palette.window())
        self._paint_strip(painter, QRectF(left, 0.0, width, float(self.SPECTRUM_HEIGHT)))

        top, height = float(self.SPECTRUM_HEIGHT), float(self.BAND_HEIGHT)
        painter.fillRect(QRectF(left, top, width, height), palette.base())
        core = QColor(palette.highlight().color() if enabled else palette.mid().color())
        wing = QColor(core)
        wing.setAlpha(110)
        arcs = [
            (self._core_start - self._falloff_left, self._falloff_left, wing),
            (self._core_end, self._falloff_right, wing),
            (self._core_start, self.core_width(), core),
        ]
        for start, span, fill in arcs:
            for rect in self._arc_rects(start, span, top, height):
                painter.fillRect(rect, fill)

        outline = palette.text().color() if enabled else palette.mid().color()
        angles = self.marker_angles()
        bottom = self._band_bottom()
        # Start draws as "[" and end as "]": feet pointing into the core.
        for key, inward in ((CORE_START, 1), (CORE_END, -1)):
            for copy in self._copies(angles[key]):
                x = round(self.x_for_angle(copy))
                painter.fillRect(QRectF(x - 1, 0.0, 2.0, bottom), outline)
                foot_left = x - 1 if inward > 0 else x + 1 - self.FOOT
                for foot_top in (0.0, bottom - 2.0):
                    painter.fillRect(QRectF(foot_left, foot_top, float(self.FOOT), 2.0), outline)

        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(QPen(outline, 1))
        painter.setBrush(palette.base() if enabled else palette.mid())
        tip_y = bottom + 1.0
        base_y = float(self.height() - 1)
        half = (self.MARKER_STRIP - 2) / 2.0
        for key in (FALLOFF_START, FALLOFF_END):
            for copy in self._copies(angles[key]):
                x = self.x_for_angle(copy)
                painter.drawPolygon(
                    QPolygonF(
                        [QPointF(x, tip_y), QPointF(x - half, base_y), QPointF(x + half, base_y)]
                    )
                )
        painter.end()


class HueRangeBar(RangeBar):
    """A hue range on a window onto the hue circle.

    `bounds_dragged` carries angles reduced to 0..359 and widths clamped to
    0..180. `view_changed(view_start)` carries every move of the window.
    """

    view_changed = pyqtSignal(int)

    def __init__(self, parent=None) -> None:
        self._view = 0
        self._spectrum = SPECTRUM
        super().__init__(parent)

    def set_spectrum(self, rgb) -> None:
        """Draw `rgb`, 360 `(r, g, b)` rows, one per hue, as the strip."""
        rgb = np.asarray(rgb, dtype=np.uint8)
        self._spectrum = rgb if rgb.shape == (360, 3) else rgb.reshape(360, 3)
        self.update()

    def spectrum(self) -> np.ndarray:
        return self._spectrum

    def view_start(self) -> int:
        return self._view

    def set_view_start(self, angle: float) -> None:
        view = round(angle) % 360
        if view != self._view:
            self._view = view
            self.update()
            self.view_changed.emit(view)

    def _view_start(self) -> float:
        return float(self._view)

    def _extent(self) -> tuple[float, float]:
        """Where the range plus falloffs starts on the circle, and how wide."""
        b = self.bounds()
        return b[0] - b[2], self.core_width() + b[2] + b[3]

    def centre_on_range(self) -> None:
        """Move the window so the range plus falloffs sits at its centre."""
        start, width = self._extent()
        self.set_view_start(start + width / 2.0 - 180.0)

    def recentre_if_clipped(self) -> None:
        """Re-centre when the range plus falloffs no longer sits inside the
        window with `RECENTRE_MARGIN` to spare at both ends. A range too wide
        for any window to fit is left where it is."""
        start, width = self._extent()
        if width >= 360 - 2 * RECENTRE_MARGIN:
            return
        offset = (start - self._view) % 360
        if offset < RECENTRE_MARGIN or offset + width > 360 - RECENTRE_MARGIN:
            self.centre_on_range()

    def _released(self) -> None:
        self.recentre_if_clipped()

    def x_for_hue(self, hue: float) -> float:
        """Where `hue`, read modulo 360, sits on the strip."""
        return self.x_for_angle(self._view + (float(hue) - self._view) % 360.0)

    def core_width(self) -> float:
        return float((self._core_end - self._core_start) % 360)

    def _reduce_core(self, start: float, end: float) -> tuple[int, int]:
        return round(start) % 360, round(end) % 360

    def _reported(self, start: float, end: float) -> tuple[int, int]:
        return round(start) % 360, round(end) % 360

    def marker_angles(self) -> dict[str, float]:
        """Where each marker sits on the circle, in 0..359."""
        return {key: angle % 360 for key, angle in super().marker_angles().items()}

    def _in_core(self, angle: float) -> bool:
        offset = (angle - self._core_start) % 360
        return 0 <= offset <= self.core_width()

    def _copies(self, angle: float) -> list[float]:
        """`angle` (0..359) and the same angle a turn on, where they land in
        the window: a marker on its seam is drawn, and grabbable, at both ends."""
        lo = self._view
        return [a for a in (angle, angle + 360) if lo <= a <= lo + 360]

    def _arc_rects(self, start: float, width: float, top: float, height: float) -> list[QRectF]:
        """The one or two rects an arc from `start` covers, split where it
        crosses the window's seam."""
        rects = []
        lo_view = float(self._view)
        first = lo_view + (start - lo_view) % 360.0
        for begin in (first - 360.0, first):
            lo = max(lo_view, begin)
            hi = min(lo_view + 360.0, begin + width)
            if hi > lo:
                left = self.x_for_angle(lo)
                rects.append(QRectF(left, top, self.x_for_angle(hi) - left, height))
        return rects

    def _dragged_core(self, part, start, end, delta):
        if part == CORE:
            return start + delta, end + delta
        width = (end - start) % 360
        if part == CORE_START:
            remaining = width - delta
            if remaining >= 0:
                return end - min(remaining, MAX_CORE_WIDTH), end
            return end, end + min(-remaining, MAX_CORE_WIDTH)
        remaining = width + delta
        if remaining >= 0:
            return start, start + min(remaining, MAX_CORE_WIDTH)
        return start - min(-remaining, MAX_CORE_WIDTH), start

    def _part_names(self) -> dict[str, str]:
        label = self.label or "the range"
        return {
            CORE: "Drag to move the whole range",
            CORE_START: f"Start of {label}",
            CORE_END: f"End of {label}",
            FALLOFF_START: "Falloff before start",
            FALLOFF_END: "Falloff after end",
        }

    def _paint_strip(self, painter: QPainter, rect: QRectF) -> None:
        colours = self._spectrum.tolist()
        for column in range(360):
            red, green, blue = colours[(self._view + column) % 360]
            x0 = rect.left() + rect.width() * column / 360.0
            x1 = rect.left() + rect.width() * (column + 1) / 360.0
            painter.fillRect(
                QRectF(x0, rect.top(), x1 - x0, rect.height()), QColor(red, green, blue)
            )


class BandRangeBar(RangeBar):
    """A saturation or lightness band on a linear 0..100 strip.

    `bounds_dragged` carries `(low, high, falloff_below, falloff_above)`, the
    ends clamped to 0..100 and the falloffs to 0..100.
    """

    SPAN = 100.0
    MAX_FALLOFF = 100
    UNIT = " %"

    def __init__(self, measure: str, parent=None) -> None:
        #: "saturation" or "lightness", as a tooltip names the band.
        self.measure = measure
        self._stops: list[tuple[float, QColor]] = [
            (0.0, QColor(0, 0, 0)),
            (1.0, QColor(255, 255, 255)),
        ]
        super().__init__(parent)

    def set_stops(self, stops) -> None:
        """Paint the strip as a gradient through `(position 0..1, QColor)` stops."""
        self._stops = [(float(position), QColor(colour)) for position, colour in stops]
        self.update()

    def _copies(self, angle: float) -> list[float]:
        """A falloff reaching past either end is drawn, and grabbed, there."""
        return [max(0.0, min(self.SPAN, angle))]

    def _dragged_core(self, part, start, end, delta):
        if part == CORE:
            delta = max(-start, min(self.SPAN - end, delta))
            return start + delta, end + delta
        if part == CORE_START:
            moved = max(0.0, min(self.SPAN, start + delta))
            return (moved, end) if moved <= end else (end, moved)
        moved = max(0.0, min(self.SPAN, end + delta))
        return (start, moved) if moved >= start else (moved, start)

    def _part_names(self) -> dict[str, str]:
        band = f"{self.label} {self.measure} band".strip()
        return {
            CORE: "Drag to move the whole band",
            CORE_START: f"Low end of {band}",
            CORE_END: f"High end of {band}",
            FALLOFF_START: "Falloff below",
            FALLOFF_END: "Falloff above",
        }

    def _paint_strip(self, painter: QPainter, rect: QRectF) -> None:
        gradient = QLinearGradient(rect.topLeft(), rect.topRight())
        for position, colour in self._stops:
            gradient.setColorAt(position, colour)
        painter.fillRect(rect, gradient)


__all__ = [
    "CORE",
    "CORE_END",
    "CORE_START",
    "FALLOFF_END",
    "FALLOFF_START",
    "MAX_CORE_WIDTH",
    "MAX_FALLOFF",
    "SPECTRUM",
    "BandRangeBar",
    "HueRangeBar",
    "RangeBar",
    "banded_spectrum",
    "spectrum_rgb",
]
