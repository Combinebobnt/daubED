"""The editor for a `GradientOption`: a ramp bar with a handle per stop, a
colour button for the selected stop, and its own Undo and Redo.

In its own module because `option_fields.py` is already long, and imported
lazily by `field_for_option` since this one imports `OptionColourButton`
from there.

**A stop may land on a neighbour's position but never cross it.** Two stops
at one position are a hard step, which the metal looks need, so landing on a
neighbour has a meaning. Crossing one would re-sort the list under the hand
and change which stop is being dragged.

**It keeps its own undo**, for `OptionCurveField`'s reason: nothing reaches
the document until the dialog is accepted, so a mis-dragged stop has no
history item to take back. A step is the stop list plus the selected stop.

**Stops carry alpha only where the option allows it** (`GradientOption.alpha`).
Otherwise every path drops a fourth channel, as the field always did. A
position may be fractional either way (an imported gradient's), and survives
being shown; a drag or a nudge lands on whole positions.

**Stops carry a midpoint only where the option allows it**
(`GradientOption.midpoints`), by the same rule: otherwise a third element is
dropped. Every edit keeps the midpoints of the stops it does not remove, and
goes back through `canonical_stops`, so a midpoint left without a gap to
divide (on what is now the last stop, or at a hard step) resets to 0.5.

**The bar draws what `RampDrawing` says**: the blend, Smooth and flat Steps,
the gradient itself. A stop added by clicking takes the continuous colour
under it, never a band's.

**A midpoint is a diamond in the handle row**, between two stops where they
blend half and half, drawn only where the segment has room on screen for it
to be told apart from its stops' handles (a hidden one still applies). A
press tries the stop handles first, then the diamonds, then adds a stop, so a
diamond squeezed against a handle never takes a stop's drag away. Dragging
one sets its fraction of the gap, held to `MIDPOINT_RANGE` and rounded to a
hundredth; right-clicking resets it. Adding a stop inside a segment resets
both halves to half and half: the colour at the click is still the
gradient's, but a moved midpoint cannot be carried exactly into two halves.
Grabbing a diamond selects its segment's left stop, so the Midpoint box
follows the drag.

**Spin boxes edit the selected stop**: its position, its opacity where the
option allows alpha, and its midpoint toward the next stop where it allows
midpoints. A box commits through `valueChanged` with keyboard tracking off,
so a write happens only when the user changes the value (a step, or typing
then Return or leaving the box), each one undo step. Position keeps two
decimals, and Qt rounds both a shown value and the box's range to them,
which sets two traps. A Spread Evenly stop at 255/7 shows 36.43, so every
display of a box blocks its signals: unblocked, showing the rounded value
would report it as a change and write it back, moving the stop. A neighbour
at 36.426 gives the box a maximum of 36.43, so a write is held to the true
neighbours rather than the box's rounded range, or typing the maximum would
cross the neighbour. Return in a box lands its value and stays there, kept
from the dialog's default button as Enter on the bar is, so typing a
position does not apply the operation. The readout below them is for
refusals only.

**The Stops menu lists the operation's stop sources first** (`set_sources`,
Gradient Map's palette range among them), each replacing the stops as one
undo step, and one that cannot apply to this image greyed with its reason as
the tooltip rather than left out. **A strip above the bar shows where the
image lands on the gradient** (`set_histogram`), one column over each
position, and only while a histogram is set, so a field with no document
keeps its height.

**The bar takes Tab focus and its own keys**, so the editor works without a
mouse: digits and `+`/`-` select, the arrows nudge and change opacity, Enter
opens the colour dialog and the Menu key the Stops menu. They are local to
the focused bar, like a text box's, so the command registry declares none.

**Pick Colour from Image takes the selected stop's colour off the canvas**
(`set_pick`), as one undo step. `ModalPickGrab` captures a primary click
outside the modal dialog on X11, then the field passes the global point to
the window's `pick`. A point `pick` answers None for leaves the stops alone.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from PyQt5.QtCore import QEvent, QPoint, QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt5.QtGui import (
    QColor,
    QImage,
    QKeySequence,
    QPainter,
    QPen,
    QPolygonF,
)
from PyQt5.QtWidgets import (
    QAction,
    QHBoxLayout,
    QLabel,
    QMenu,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from daubed.core.gradient_map import (
    BLACK_TO_WHITE,
    DEFAULT_MIDPOINT,
    MAX_STOPS,
    MIDPOINT_RANGE,
    MIN_STOPS,
    RampDrawing,
    canonical_stops,
)
from daubed.core.gradient_map import drawn_ramp as core_drawn_ramp
from daubed.ui import modal_pick
from daubed.ui.histogram_view import paint_bars
from daubed.ui.option_fields import (
    OptionColourButton,
    OptionDoubleSpinBox,
    OptionSpinBox,
    UnitLabel,
)

FLOOR_REASON = "A gradient needs at least two stops."
CEILING_REASON = "A gradient holds at most {count} stops."
MIDPOINT_TIP = (
    "Where the selected stop and the next blend half and half, as a share "
    "of the gap between them."
)
MIDPOINT_LAST_REASON = "The last stop has no next stop to blend toward."
MIDPOINT_HARD_STEP_REASON = (
    "The next stop shares this stop's position, a hard step with no gap to blend across."
)

#: Decimals the Position box shows, so a spread or imported stop's fractional
#: position reads within a hundredth of where it is.
POSITION_DECIMALS = 2

#: The checkerboard behind a translucent ramp, in bar pixels.
CHECKER = 6

#: Up and Down change the selected stop's opacity by this, the larger with Ctrl.
OPACITY_STEP, OPACITY_STEP_LARGE = 4, 16

#: A digit or a selection key with one of these held belongs to something else.
#: Shift is not one (`+` needs it on most layouts), nor is the keypad.
_FOREIGN_MODIFIERS = Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier

PICK_LABEL = "Pick Colour from Image"


def paint_checker(painter: QPainter, rect: QRectF) -> None:
    """The checkerboard a translucent ramp is drawn over."""
    light, dark = QColor(255, 255, 255), QColor(204, 204, 204)
    painter.save()
    painter.setClipRect(rect)
    painter.fillRect(rect, light)
    top = int(rect.top())
    for row, y in enumerate(range(top, int(rect.bottom()) + 1, CHECKER)):
        for column, x in enumerate(range(int(rect.left()), int(rect.right()) + 1, CHECKER)):
            if (row + column) % 2:
                painter.fillRect(x, y, CHECKER, CHECKER, dark)
    painter.restore()


def ramp_strip(ramp, alpha: bool) -> QImage:
    """A `(256, 4)` ramp as a 256 x 1 image, opaque unless `alpha`."""
    image = QImage(256, 1, QImage.Format_ARGB32 if alpha else QImage.Format_RGB32)
    for x in range(256):
        red, green, blue, opacity = (int(c) for c in ramp[x])
        image.setPixel(x, 0, QColor(red, green, blue, opacity if alpha else 255).rgba())
    return image


def _stops_tuple(stops, alpha: bool = False, midpoints: bool = False) -> tuple:
    """`stops` in canonical form, with any fourth channel dropped unless
    `alpha` and any third element (a midpoint) unless `midpoints`."""
    kept = []
    for stop in stops:
        colour = tuple(stop[1]) if alpha else tuple(stop[1])[:3]
        kept.append((stop[0], colour, *stop[2:3]) if midpoints else (stop[0], colour))
    return canonical_stops(tuple(kept))


def _rgba(colour) -> tuple:
    return tuple(colour) if len(colour) == 4 else (*colour, 255)


def _midpoint(stop) -> float:
    return stop[2] if len(stop) > 2 else DEFAULT_MIDPOINT


class GradientStopsBar(QWidget):
    """The ramp and its handles. Click a handle to select it, drag to move
    it, click empty bar space to add a stop, right-click a handle or press
    Delete to remove one. Drag a midpoint's diamond to move it, right-click
    it to reset it. Focused, it takes the keys `keyPressEvent` lists."""

    stops_changed = pyqtSignal(tuple)
    selection_changed = pyqtSignal(int)
    #: A reason an edit was refused (the stop floor or ceiling).
    refused = pyqtSignal(str)
    #: One gesture begins and ends, for the field's undo, as `CurveGraph`.
    edit_started = pyqtSignal()
    edit_finished = pyqtSignal()
    #: Enter or Return asks for the selected stop's colour dialog.
    colour_requested = pyqtSignal()
    #: The Menu key asks for the Stops menu, at this global point.
    menu_requested = pyqtSignal(QPoint)

    MARGIN = 8
    BAR_HEIGHT = 22
    HANDLE = 7
    GRAB_RADIUS = 7
    DIAMOND = 4
    DIAMOND_GRAB_RADIUS = 6

    def __init__(self, parent=None, *, alpha: bool = False, midpoints: bool = False) -> None:
        super().__init__(parent)
        self._stops: tuple = BLACK_TO_WHITE
        self._selected = 0
        self._dragging: int | None = None
        #: The segment whose diamond is held, or None.
        self._dragging_midpoint: int | None = None
        self._gesture = False
        self.alpha = alpha
        self.midpoints = midpoints
        self._drawing = RampDrawing()
        self.min_stops = MIN_STOPS
        self.max_stops = MAX_STOPS
        self.setMinimumSize(160, self.BAR_HEIGHT + self.HANDLE + 2 * self.MARGIN)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        # Strong, so Tab reaches the bar and its keys work without a mouse.
        self.setFocusPolicy(Qt.StrongFocus)

    def sizeHint(self):
        """256 levels across, one pane pixel per position."""
        return QSize(256 + 2 * self.MARGIN, self.minimumHeight())

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    @property
    def stops(self) -> tuple:
        return self._stops

    @property
    def selected(self) -> int:
        return self._selected

    def set_stops(self, stops, selected: int | None = None) -> None:
        """Display `stops` without reporting them as an edit."""
        self._stops = self._canonical(stops)
        if selected is not None:
            self._selected = selected
        self._selected = max(0, min(len(self._stops) - 1, self._selected))
        self._dragging = None
        self._dragging_midpoint = None
        self.update()

    def replace_stops(self, stops, selected: int = 0) -> None:
        """`set_stops` reported as an edit, for the field's menu verbs."""
        self.set_stops(stops, selected)
        self._emit()
        self.selection_changed.emit(self._selected)

    def _canonical(self, stops) -> tuple:
        return _stops_tuple(stops, self.alpha, self.midpoints)

    def set_drawing(self, drawing: RampDrawing) -> None:
        """Draw the gradient as the image will go through it, its alpha over
        a checkerboard only when the image takes it."""
        if drawing == self._drawing:
            return
        self._drawing = drawing
        self.update()

    def ramp(self) -> np.ndarray:
        """The continuous `(256, 4)` gradient: its blend, Smooth and midpoints."""
        return core_drawn_ramp(self._stops, replace(self._drawing, steps=0))

    def drawn_ramp(self) -> np.ndarray:
        """`ramp` with the drawing's flat Steps applied, as the bar paints it."""
        return core_drawn_ramp(self._stops, self._drawing)

    def select(self, index: int) -> None:
        index = max(0, min(len(self._stops) - 1, index))
        if index != self._selected:
            self._selected = index
            self.update()
        self.selection_changed.emit(index)

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------

    def _bar_rect(self) -> QRectF:
        return QRectF(
            self.MARGIN,
            self.MARGIN,
            max(1.0, self.width() - 2 * self.MARGIN),
            self.BAR_HEIGHT,
        )

    def x_for(self, position: int) -> float:
        rect = self._bar_rect()
        return rect.left() + rect.width() * (position + 0.5) / 256.0

    def position_at(self, x: float) -> int:
        rect = self._bar_rect()
        position = int((x - rect.left()) / rect.width() * 256.0)
        return max(0, min(255, position))

    def handle_at(self, pos) -> int | None:
        """The stop whose handle is under `pos`, preferring the selected one
        where handles overlap, then one with room to move, then the last one
        drawn (the topmost). Without the room rule, two stops stacked at 255
        would always hand back the later one, which cannot move at all."""
        rect = self._bar_rect()
        if pos.y() < rect.bottom():
            return None
        hits = [
            index
            for index, stop in enumerate(self._stops)
            if abs(self.x_for(stop[0]) - pos.x()) <= self.GRAB_RADIUS
        ]
        if not hits:
            return None
        if self._selected in hits:
            return self._selected
        movable = [index for index in hits if self._limits(index)[0] < self._limits(index)[1]]
        return (movable or hits)[-1]

    def diamonds(self) -> list[tuple[int, float]]:
        """`(segment, x)` for each midpoint drawn: a segment with a gap at
        least three handles wide on screen, so a diamond is never lost under
        its stops' handles. Empty where the bar holds no midpoints."""
        if not self.midpoints:
            return []
        shown = []
        for segment in range(len(self._stops) - 1):
            left, right = self._stops[segment][0], self._stops[segment + 1][0]
            if self.x_for(right) - self.x_for(left) < 3 * self.HANDLE:
                continue
            middle = left + _midpoint(self._stops[segment]) * (right - left)
            shown.append((segment, self.x_for(middle)))
        return shown

    def midpoint_at(self, pos) -> int | None:
        """The segment whose diamond is under `pos`, nearest first."""
        if pos.y() < self._bar_rect().bottom():
            return None
        near = [
            (abs(x - pos.x()), segment)
            for segment, x in self.diamonds()
            if abs(x - pos.x()) <= self.DIAMOND_GRAB_RADIUS
        ]
        return min(near)[1] if near else None

    def midpoint_for(self, segment: int, x: float) -> float:
        """The midpoint putting `segment`'s diamond under `x`: its fraction of
        the gap from the left stop, held to `MIDPOINT_RANGE`, to a hundredth."""
        rect = self._bar_rect()
        position = (x - rect.left()) / rect.width() * 256.0 - 0.5
        left, right = self._stops[segment][0], self._stops[segment + 1][0]
        fraction = (position - left) / (right - left)
        low, high = MIDPOINT_RANGE
        return round(max(low, min(high, fraction)), 2)

    def _limits(self, index: int) -> tuple[int, int]:
        """The positions stop `index` may move between, inclusive."""
        stops = self._stops
        low = stops[index - 1][0] if index > 0 else 0
        high = stops[index + 1][0] if index < len(stops) - 1 else 255
        return low, high

    # ------------------------------------------------------------------
    # Editing
    # ------------------------------------------------------------------

    def _emit(self) -> None:
        self.update()
        self.stops_changed.emit(self._stops)

    def move_stop(self, index: int, position: int) -> None:
        """Move stop `index`, held between its neighbours inclusive."""
        low, high = self._limits(index)
        self._place(index, max(low, min(high, int(position))))

    def place_stop(self, index: int, position) -> None:
        """Move stop `index` to `position` as given, fractional or whole,
        held between its neighbours inclusive."""
        low, high = self._limits(index)
        self._place(index, max(low, min(high, position)))

    def _place(self, index: int, position) -> None:
        stops = list(self._stops)
        if position == stops[index][0]:
            return
        stops[index] = (position, *stops[index][1:])
        self._stops = self._canonical(stops)
        self._emit()

    def nudge_stop(self, index: int, steps: int) -> None:
        """Move stop `index` by `steps` whole positions, held between its
        neighbours. A fractional stop first rounds to the nearest whole
        position. A neighbour on a fraction holds it at the last whole
        position short of that neighbour, or on the neighbour itself when no
        whole position lies ahead, so a press never moves a stop backwards."""
        current = self._stops[index][0]
        low, high = self._limits(index)
        target = math.floor(current + 0.5) + steps
        if steps > 0:
            target = min(target, math.floor(high))
            if target <= current:
                target = high
        else:
            target = max(target, math.ceil(low))
            if target >= current:
                target = low
        self._place(index, target)

    def add_stop(self, position: int) -> int | None:
        """Add a stop at `position` coloured as the continuous gradient
        already is there, after any stop sharing the position. None when at
        the ceiling."""
        if len(self._stops) >= self.max_stops:
            self.refused.emit(CEILING_REASON.format(count=self.max_stops))
            return None
        rgba = tuple(int(c) for c in self.ramp()[position])
        colour = rgba if self.alpha else rgba[:3]
        index = sum(1 for stop in self._stops if stop[0] <= position)
        stops = list(self._stops)
        new = (position, colour)
        if 0 < index < len(stops) and stops[index - 1][0] == position:
            # On top of a stop nothing is split, so the new stop leads its segment.
            new = (position, colour, *stops[index - 1][2:3])
        elif 0 < index < len(stops):
            # The split segment's midpoint resets: it cannot carry into both halves.
            stops[index - 1] = stops[index - 1][:2]
        stops.insert(index, new)
        self._stops = self._canonical(stops)
        self._selected = index
        self._emit()
        self.selection_changed.emit(index)
        return index

    def remove_stop(self, index: int) -> bool:
        """Drop stop `index`, refusing below the floor with a reason. The
        merged segment keeps the left stop's midpoint."""
        if len(self._stops) <= self.min_stops:
            self.refused.emit(FLOOR_REASON)
            return False
        stops = list(self._stops)
        del stops[index]
        # Canonical, or a midpoint left on the new last stop would linger until
        # the next edit dropped it, an undo step that changes nothing shown.
        self._stops = self._canonical(stops)
        # A drag still held would otherwise move whichever stop took this
        # index, or one past the end.
        self._dragging = None
        self._dragging_midpoint = None
        if index < self._selected:
            self._selected -= 1
        self._selected = max(0, min(len(stops) - 1, self._selected))
        self._emit()
        self.selection_changed.emit(self._selected)
        return True

    def set_midpoint(self, segment: int, midpoint: float) -> None:
        """Set the midpoint of the segment after stop `segment`."""
        stops = list(self._stops)
        stops[segment] = (*stops[segment][:2], midpoint)
        new = self._canonical(stops)
        if new != self._stops:
            self._stops = new
            self._emit()

    def set_stop_colour(self, index: int, colour) -> None:
        """Recolour stop `index`; a fourth channel is kept only when the bar
        allows alpha."""
        stops = list(self._stops)
        colour = tuple(int(c) for c in colour[: 4 if self.alpha else 3])
        stops[index] = (stops[index][0], colour, *stops[index][2:])
        new = self._canonical(stops)
        if new == self._stops:
            return
        self._stops = new
        self._emit()

    def step_opacity(self, index: int, steps: int) -> None:
        """Change stop `index`'s alpha by `steps`, held to 0..255."""
        red, green, blue, alpha = _rgba(self._stops[index][1])
        self.set_stop_colour(index, (red, green, blue, max(0, min(255, alpha + steps))))

    def mousePressEvent(self, event) -> None:
        index = self.handle_at(event.pos())
        segment = self.midpoint_at(event.pos()) if index is None else None
        if event.button() == Qt.RightButton:
            if index is not None:
                self.edit_started.emit()
                self.remove_stop(index)
                self.edit_finished.emit()
            elif segment is not None:
                self.edit_started.emit()
                self.select(segment)
                self.set_midpoint(segment, DEFAULT_MIDPOINT)
                self.edit_finished.emit()
            return
        if event.button() != Qt.LeftButton:
            return
        self._gesture = True
        self.edit_started.emit()
        if segment is not None:
            # Its left stop is selected, so the Midpoint box follows the drag.
            self.select(segment)
            self._dragging_midpoint = segment
            self.update()
            return
        if index is None:
            index = self.add_stop(self.position_at(event.pos().x()))
        else:
            self.select(index)
        self._dragging = index

    def mouseMoveEvent(self, event) -> None:
        if self._dragging_midpoint is not None:
            segment = self._dragging_midpoint
            self.set_midpoint(segment, self.midpoint_for(segment, event.pos().x()))
            return
        if self._dragging is None:
            return
        self.move_stop(self._dragging, self.position_at(event.pos().x()))

    def mouseReleaseEvent(self, event) -> None:
        self._dragging = None
        if self._dragging_midpoint is not None:
            self._dragging_midpoint = None
            self.update()
        if self._gesture:
            self._gesture = False
            self.edit_finished.emit()

    def keyPressEvent(self, event) -> None:
        """Delete removes the selected stop; Left and Right move it by 1,
        by 10 with Ctrl (Paint.NET's step); Up and Down change its opacity
        by `OPACITY_STEP`, `OPACITY_STEP_LARGE` with Ctrl, where the bar
        allows alpha. Each of those presses is one undo step. 1 to 9 and 0
        select the first to tenth stop (the last if there are fewer), `+`
        or `=` the next and `-` the previous. Enter or Return asks for the
        colour dialog and is kept from the dialog's default button; the
        Menu key asks for the Stops menu. Tab stays focus traversal, or
        leaving a bar of many stops would take a press per stop.

        Handled here rather than as actions carrying literal keys, which
        the keybind editor could not see; a key on a focused widget is
        local to it, like a text box's."""
        key = event.key()
        plain = not event.modifiers() & _FOREIGN_MODIFIERS
        if Qt.Key_0 <= key <= Qt.Key_9 and plain and self.isEnabled():
            self.select(9 if key == Qt.Key_0 else key - Qt.Key_1)
            event.accept()
            return
        if key in (Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus) and plain and self.isEnabled():
            self.select(self._selected + (-1 if key == Qt.Key_Minus else 1))
            event.accept()
            return
        foreign = event.modifiers() & (Qt.AltModifier | Qt.MetaModifier)
        if key in (Qt.Key_Up, Qt.Key_Down) and self.alpha and not foreign and self.isEnabled():
            step = OPACITY_STEP_LARGE if event.modifiers() & Qt.ControlModifier else OPACITY_STEP
            self.edit_started.emit()
            self.step_opacity(self._selected, step if key == Qt.Key_Up else -step)
            self.edit_finished.emit()
            event.accept()
            return
        if key in (Qt.Key_Return, Qt.Key_Enter) and plain and self.isEnabled():
            self.colour_requested.emit()
            event.accept()
            return
        if key == Qt.Key_Menu and self.isEnabled():
            x = round(self.x_for(self._stops[self._selected][0]))
            self.menu_requested.emit(
                self.mapToGlobal(QPoint(x, round(self._bar_rect().bottom()) + self.HANDLE))
            )
            event.accept()
            return
        if key in (Qt.Key_Delete, Qt.Key_Backspace) and self.isEnabled():
            self.edit_started.emit()
            self.remove_stop(self._selected)
            self.edit_finished.emit()
            event.accept()
            return
        if key in (Qt.Key_Left, Qt.Key_Right) and self.isEnabled():
            step = 10 if event.modifiers() & Qt.ControlModifier else 1
            self.edit_started.emit()
            self.nudge_stop(self._selected, step if key == Qt.Key_Right else -step)
            self.edit_finished.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def _draws_alpha(self) -> bool:
        return self._drawing.show_alpha and self.isEnabled() and any(
            _rgba(stop[1])[3] < 255 for stop in self._stops
        )

    def paintEvent(self, event) -> None:
        """The ramp as `drawn_ramp` resolves it, then a triangle per stop.

        **The bar is the core's own ramp, drawn as `RampDrawing` says the
        image will go through it**, for `CurveGraph`'s reason: a bar that drew
        its own interpolation would picture a ramp the image is not going
        through. Its alpha is drawn over a checkerboard only when the image
        takes it; under Keep the image never does, so the ramp is drawn opaque.
        """
        painter = QPainter(self)
        palette = self.palette()
        enabled = self.isEnabled()
        rect = self._bar_rect()
        ramp = self.drawn_ramp()
        draws_alpha = self._draws_alpha()
        if not enabled:
            grey = np.rint(ramp[:, :3].astype(np.float64) @ [0.299, 0.587, 0.114])
            ramp = np.repeat(grey.astype(np.uint8)[:, None], 4, axis=1)
            ramp[:, 3] = 255
        if draws_alpha:
            paint_checker(painter, rect)
        painter.drawImage(rect, ramp_strip(ramp, draws_alpha))
        ink = palette.text().color() if enabled else palette.mid().color()
        # Focused, the outline takes the highlight, so Tab landing here shows.
        focused = enabled and self.hasFocus()
        painter.setPen(QPen(palette.highlight().color(), 2) if focused else QPen(ink, 1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(rect)

        painter.setRenderHint(QPainter.Antialiasing, True)
        top = rect.bottom() + 1
        # Under the handles, which win a press where the two overlap.
        middle, radius = top + self.HANDLE / 2, self.DIAMOND
        for segment, x in self.diamonds():
            held = segment == self._dragging_midpoint and enabled
            fill = palette.highlight().color() if held else ink
            painter.setPen(QPen(fill, 1))
            painter.setBrush(fill)
            painter.drawPolygon(
                QPolygonF(
                    [
                        QPointF(x, middle - radius),
                        QPointF(x + radius, middle),
                        QPointF(x, middle + radius),
                        QPointF(x - radius, middle),
                    ]
                )
            )
        order = [i for i in range(len(self._stops)) if i != self._selected] + [self._selected]
        for index in order:
            position, colour = self._stops[index][:2]
            x = self.x_for(position)
            triangle = QPolygonF(
                [
                    QPointF(x, top),
                    QPointF(x - self.HANDLE, top + self.HANDLE),
                    QPointF(x + self.HANDLE, top + self.HANDLE),
                ]
            )
            fill = QColor(*colour[:3]) if enabled else palette.window().color()
            painter.setBrush(fill)
            selected = index == self._selected and enabled
            outline = palette.highlight().color() if selected else ink
            painter.setPen(QPen(outline, 2 if selected else 1))
            painter.drawPolygon(triangle)
        painter.end()


class LandingStrip(QWidget):
    """Where the image lands on the gradient, as bars above the stops bar,
    one column per position lined up with the bar's own. Plain counts: the
    stops bar already draws the colours."""

    HEIGHT = 14

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._counts: np.ndarray | None = None
        self.setFixedHeight(self.HEIGHT)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    @property
    def counts(self) -> np.ndarray | None:
        return self._counts

    def set_counts(self, counts) -> None:
        self._counts = None if counts is None else np.asarray(counts, dtype=np.float64)
        self.update()

    def paintEvent(self, event) -> None:
        if self._counts is None:
            return
        painter = QPainter(self)
        palette = self.palette()
        ink = palette.text().color() if self.isEnabled() else palette.mid().color()
        # The stops bar's horizontal geometry, so a column sits over its position.
        margin = GradientStopsBar.MARGIN
        rect = QRectF(margin, 0.0, max(1.0, self.width() - 2 * margin), self.height() - 1.0)
        column = rect.width() / 256.0
        lefts = rect.left() + np.arange(256) * column
        paint_bars(painter, self._counts, lefts, max(column, 1.0), rect, ink)
        painter.end()


class _StopColourButton(OptionColourButton):
    """The selected stop's colour. Its stylesheet fill drops to
    `palette(window)` while disabled: a stylesheet background overrides the
    disabled palette entirely, so without this a greyed field would still
    show a live-looking swatch."""

    def _restyle(self) -> None:
        if self.isEnabled():
            super()._restyle()
            return
        red, green, blue, _alpha = self._value
        self.setText(f"{red:02X}{green:02X}{blue:02X}")
        self.setStyleSheet(
            "QPushButton { background-color: palette(window); color: palette(mid); }"
        )


class OptionGradientField(QWidget):
    """A `GradientOption`'s whole editor.

    Exposes `show_value(value)` and `gradient_changed(tuple)`, plus the
    curve field's `show_value_undoably` and `set_undo_keys`, which the dialog
    finds by `hasattr`.
    """

    gradient_changed = pyqtSignal(tuple)

    def __init__(self, parent=None, *, alpha: bool = False, midpoints: bool = False) -> None:
        super().__init__(parent)
        self._bar = GradientStopsBar(alpha=alpha, midpoints=midpoints)
        self._colour = _StopColourButton()
        self._colour.setToolTip("The selected stop's colour")
        # Unlabelled on screen for the dialog's width, so named for assistive tools.
        self._colour.setAccessibleName("Stop colour")
        self._stops_button = QToolButton()
        self._stops_button.setText("Stops")
        self._stops_button.setToolTip(
            "Spread, reset or replace the stops, or pick the selected stop's colour from the image"
        )
        self._stops_button.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(self._stops_button)
        # A greyed source's reason is its tooltip.
        menu.setToolTipsVisible(True)
        self._stops_menu = menu
        self._sources: tuple = ()
        #: One action per `StopsSource`, then a separator, above the verbs.
        self._source_actions: list[QAction] = []
        self._sources_separator: QAction | None = None
        self._spread_action = menu.addAction("Spread Evenly")
        self._reset_action = menu.addAction("Reset to Black and White")
        self._reset_midpoints_action = None
        if midpoints:
            self._reset_midpoints_action = menu.addAction("Reset Midpoints")
            self._reset_midpoints_action.triggered.connect(self.reset_midpoints)
            menu.aboutToShow.connect(self._sync_stops_menu)
        self._stops_button.setMenu(menu)
        #: Pick Colour from Image and the separator above it, while offered.
        self._pick_actions: list[QAction] = []
        self._pick_grab = modal_pick.ModalColourPick(self, self._colour_picked)
        self._readout = QLabel("")
        self._position_box = OptionDoubleSpinBox()
        self._position_box.setDecimals(POSITION_DECIMALS)
        self._position_box.setSingleStep(1)
        self._position_box.setKeyboardTracking(False)
        self._position_box.setToolTip(
            "The selected stop's position, 0 to 255, between its neighbours"
        )
        self._opacity_box = None
        if alpha:
            self._opacity_box = OptionSpinBox()
            self._opacity_box.setRange(0, 255)
            self._opacity_box.setKeyboardTracking(False)
            self._opacity_box.setToolTip("The selected stop's opacity, 0 clear to 255 solid")
        self._midpoint_box = self._midpoint_label = self._midpoint_unit = None
        if midpoints:
            self._midpoint_box = OptionSpinBox()
            low, high = MIDPOINT_RANGE
            self._midpoint_box.setRange(round(low * 100), round(high * 100))
            self._midpoint_box.setKeyboardTracking(False)
            self._midpoint_label = QLabel("Midpoint")
            # Beside the box rather than its suffix, like every dialog's units.
            self._midpoint_unit = UnitLabel("%")
            self._midpoint_unit.follow(self._midpoint_box)
        self._undo: list[tuple[tuple, int]] = []
        self._redo: list[tuple[tuple, int]] = []
        self._pending = False
        self._undo_button = QToolButton()
        self._undo_button.setText("Undo")
        self._undo_button.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self._redo_button = QToolButton()
        self._redo_button.setText("Redo")
        self._redo_button.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self._undo_action = QAction("Undo", self)
        self._redo_action = QAction("Redo", self)
        self.addAction(self._undo_action)
        self.addAction(self._redo_action)
        self.set_undo_keys((), ())

        # Sized for the longest message up front, for the curve readout's
        # reason: a label that grew with its text would widen the dialog.
        self._readout.setText(FLOOR_REASON)
        self._readout.setMinimumWidth(self._readout.sizeHint().width())
        self._readout.setText("")

        colour_row = QHBoxLayout()
        colour_row.setContentsMargins(0, 0, 0, 0)
        colour_row.addWidget(self._colour)
        if self._opacity_box is not None:
            colour_row.addWidget(QLabel("Opacity"))
            colour_row.addWidget(self._opacity_box)
        for box, name in (
            (self._position_box, "Position"),
            (self._opacity_box, "Opacity"),
            (self._midpoint_box, "Midpoint"),
        ):
            if box is not None:
                box.setAccessibleName(name)
                # Return lands the typed value here rather than accepting the dialog.
                box.installEventFilter(self)
        colour_row.addStretch(1)
        colour_row.addWidget(self._undo_button)
        colour_row.addWidget(self._redo_button)

        place_row = QHBoxLayout()
        place_row.setContentsMargins(0, 0, 0, 0)
        place_row.addWidget(QLabel("Position"))
        place_row.addWidget(self._position_box)
        if self._midpoint_box is not None:
            place_row.addWidget(self._midpoint_label)
            place_row.addWidget(self._midpoint_box)
            place_row.addWidget(self._midpoint_unit)
        place_row.addStretch(1)
        place_row.addWidget(self._stops_button)

        # Hidden until a histogram is set, so a field with none keeps its height.
        self._strip = LandingStrip()
        self._strip.setVisible(False)
        ramp = QVBoxLayout()
        ramp.setContentsMargins(0, 0, 0, 0)
        ramp.setSpacing(0)
        ramp.addWidget(self._strip)
        ramp.addWidget(self._bar)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(ramp)
        layout.addLayout(colour_row)
        layout.addLayout(place_row)
        # A row of its own, so its longest message does not set the dialog's width.
        layout.addWidget(self._readout)

        self._bar.stops_changed.connect(self._stops_edited)
        self._bar.selection_changed.connect(self._selection_moved)
        self._bar.refused.connect(self._readout.setText)
        self._bar.edit_started.connect(self._record)
        self._bar.edit_finished.connect(self._settle)
        self._bar.colour_requested.connect(self._colour.click)
        self._bar.menu_requested.connect(menu.popup)
        self._colour.colour_changed.connect(self._colour_picked)
        self._position_box.valueChanged.connect(self._position_typed)
        if self._opacity_box is not None:
            self._opacity_box.valueChanged.connect(self._opacity_typed)
        if self._midpoint_box is not None:
            self._midpoint_box.valueChanged.connect(self._midpoint_typed)
        self._undo_button.clicked.connect(self.undo)
        self._redo_button.clicked.connect(self.redo)
        self._undo_action.triggered.connect(self.undo)
        self._redo_action.triggered.connect(self.redo)
        self._spread_action.triggered.connect(self.spread_evenly)
        self._reset_action.triggered.connect(self.reset_to_black_and_white)

        self._show_selected()
        self._sync_undo_buttons()

    def set_stop_limits(self, minimum: int, maximum: int) -> None:
        self._bar.min_stops = minimum
        self._bar.max_stops = maximum

    def set_drawing(self, drawing: RampDrawing) -> None:
        """Draw the bar as `drawing` says the image goes through the gradient."""
        self._bar.set_drawing(drawing)

    def set_histogram(self, counts) -> None:
        """Draw `counts`, where the image lands on each of the 256 positions,
        in a strip above the bar, or no strip for None."""
        self._strip.set_counts(counts)
        self._strip.setVisible(counts is not None)

    def set_sources(self, sources) -> None:
        """List `sources` (`StopsSource`s) first in the Stops menu, each
        replacing the stops as one undo step when chosen, or greyed with its
        reason as the tooltip when it has no stops for this image."""
        sources = tuple(sources)
        if sources == self._sources:
            return
        self._sources = sources
        old = [*self._source_actions, *filter(None, [self._sources_separator])]
        for action in old:
            self._stops_menu.removeAction(action)
            action.deleteLater()
        self._source_actions, self._sources_separator = [], None
        if not sources:
            return
        first_verb = self._spread_action
        for source in sources:
            action = QAction(source.label, self._stops_menu)
            if source.stops is None:
                action.setEnabled(False)
                action.setToolTip(source.reason)
                action.setStatusTip(source.reason)
            else:
                action.triggered.connect(
                    lambda _checked=False, stops=source.stops: self.take_stops(stops)
                )
            self._stops_menu.insertAction(first_verb, action)
            self._source_actions.append(action)
        self._sources_separator = self._stops_menu.insertSeparator(first_verb)

    def set_pick(self, pick) -> None:
        """Offer Pick Colour from Image last in the Stops menu, reading the
        colour through `pick(global_point) -> rgba | None`, or offer no such
        item for None or where `picking_supported` says no."""
        self._pick_grab.set_pick(pick)
        offered = not self._pick_grab.unavailable_reason
        if offered == bool(self._pick_actions):
            return
        if offered:
            separator = self._stops_menu.addSeparator()
            action = self._stops_menu.addAction(PICK_LABEL)
            action.triggered.connect(self.start_pick)
            self._pick_actions = [separator, action]
            return
        for action in self._pick_actions:
            self._stops_menu.removeAction(action)
            action.deleteLater()
        self._pick_actions = []

    @property
    def picking(self) -> bool:
        return self._pick_grab.active

    def start_pick(self) -> None:
        """Grab the mouse and keyboard until a press picks or cancels."""
        if not self._pick_grab.unavailable_reason:
            self._readout.setText("" if self._pick_grab.start() else modal_pick.GRAB_FAILED)

    def eventFilter(self, watched, event) -> bool:
        """Return or Enter in a stop box lands the typed value and stops
        there, as Enter on the bar does, rather than reaching the dialog's
        default button and applying the operation mid-edit."""
        if event.type() == QEvent.KeyPress and event.key() in (Qt.Key_Return, Qt.Key_Enter):
            watched.interpretText()
            watched.selectAll()
            return True
        return super().eventFilter(watched, event)

    def take_stops(self, stops) -> None:
        """Replace every stop with `stops`, one undo step, or refuse with the
        ceiling's reason when there are more than the bar holds."""
        if len(stops) > self._bar.max_stops:
            self._readout.setText(CEILING_REASON.format(count=self._bar.max_stops))
            return
        self._replace(stops, 0)

    # ------------------------------------------------------------------
    # Stops menu verbs, each one undo step
    # ------------------------------------------------------------------

    def _replace(self, stops, selected: int) -> None:
        self._record()
        self._bar.replace_stops(stops, selected)
        self._settle()

    def spread_evenly(self) -> None:
        """Every stop at `k * 255 / (n - 1)`, keeping their order, colours and
        midpoints."""
        stops = self._bar.stops
        last = len(stops) - 1
        spread = tuple((k * 255 / last, *stop[1:]) for k, stop in enumerate(stops))
        self._replace(spread, self._bar.selected)

    def reset_to_black_and_white(self) -> None:
        self._replace(BLACK_TO_WHITE, 0)

    def reset_midpoints(self) -> None:
        """Every midpoint back to half and half, keeping the stops."""
        self._replace(tuple(stop[:2] for stop in self._bar.stops), self._bar.selected)

    def _sync_stops_menu(self) -> None:
        """Offer Reset Midpoints only when some midpoint is moved: canonical
        stops are triples exactly then."""
        moved = any(len(stop) > 2 for stop in self._bar.stops)
        self._reset_midpoints_action.setEnabled(moved)

    # ------------------------------------------------------------------
    # Value
    # ------------------------------------------------------------------

    def show_value(self, value) -> None:
        """Display `value` without reporting it back as an edit."""
        self._bar.set_stops(value)
        self._show_selected()

    def value(self) -> tuple:
        return self._bar.stops

    def show_value_undoably(self, value) -> None:
        """`show_value` as one undoable step, for Restore Defaults and for a
        value another option's edit moves (Metallize's Material)."""
        self._record()
        self.show_value(value)
        self._settle()

    # ------------------------------------------------------------------
    # In-dialog undo
    # ------------------------------------------------------------------

    def set_undo_keys(self, undo: tuple[str, ...], redo: tuple[str, ...]) -> None:
        """Bind Undo and Redo, an empty tuple meaning unbound; the caller
        passes the user's own keys, as for `OptionCurveField`."""
        for action, button, sequence, text in (
            (self._undo_action, self._undo_button, undo, "Undo the last gradient edit"),
            (self._redo_action, self._redo_button, redo, "Redo the gradient edit just undone"),
        ):
            keys = [QKeySequence(key) for key in sequence]
            action.setShortcuts(keys)
            shown = keys[0].toString(QKeySequence.NativeText) if keys else ""
            button.setToolTip(f"{text} ({shown})" if shown else text)

    def undo(self) -> None:
        self._step(self._undo, self._redo)

    def redo(self) -> None:
        self._step(self._redo, self._undo)

    def _state(self) -> tuple[tuple, int]:
        return (self.value(), self._bar.selected)

    def _record(self) -> None:
        if self._pending:
            self._settle()
        self._undo.append(self._state())
        self._pending = True
        self._readout.setText("")

    def _settle(self) -> None:
        """Keep the step `_record` pushed only if the stops moved."""
        if not self._pending:
            return
        self._pending = False
        if self._undo and self._undo[-1][0] == self.value():
            self._undo.pop()
        else:
            self._redo.clear()
        self._sync_undo_buttons()

    def _step(self, source: list, target: list) -> None:
        """Show the popped state, reported through `gradient_changed` since
        from the dialog's side an undo is an edit."""
        if self._pending:
            self._settle()
        if not source:
            return
        stops, selected = source.pop()
        target.append(self._state())
        self._bar.set_stops(stops, selected)
        self._show_selected()
        self._sync_undo_buttons()
        self.gradient_changed.emit(self.value())

    def _sync_undo_buttons(self) -> None:
        self._undo_button.setEnabled(bool(self._undo))
        self._redo_button.setEnabled(bool(self._redo))

    # ------------------------------------------------------------------
    # Wiring
    # ------------------------------------------------------------------

    def _show_selected(self) -> None:
        """The colour button and every box, showing the selected stop."""
        stops, index = self._bar.stops, self._bar.selected
        stop = stops[index]
        self._colour.show_value(_rgba(stop[1]))
        low, high = self._bar._limits(index)
        # Blocked, or the rounded value shown would be reported and written back.
        blocked = self._position_box.blockSignals(True)
        self._position_box.setRange(low, high)
        self._position_box.setValue(stop[0])
        self._position_box.blockSignals(blocked)
        if self._opacity_box is not None:
            self._opacity_box.show_value(_rgba(stop[1])[3])
        if self._midpoint_box is not None:
            self._show_midpoint(stops, index)

    def _show_midpoint(self, stops, index: int) -> None:
        """Greyed with a reason where the selected stop has no gap after it."""
        reason = ""
        if index == len(stops) - 1:
            reason = MIDPOINT_LAST_REASON
        elif stops[index + 1][0] == stops[index][0]:
            reason = MIDPOINT_HARD_STEP_REASON
        midpoint = DEFAULT_MIDPOINT if reason else _midpoint(stops[index])
        self._midpoint_box.show_value(round(midpoint * 100))
        self._midpoint_box.setEnabled(not reason)
        self._midpoint_label.setEnabled(not reason)
        self._midpoint_box.setToolTip(reason or MIDPOINT_TIP)

    def _selection_moved(self, _index: int) -> None:
        self._show_selected()

    def _stops_edited(self, stops) -> None:
        self._show_selected()
        self.gradient_changed.emit(tuple(stops))

    def _position_typed(self, value: float) -> None:
        self._record()
        self._bar.place_stop(self._bar.selected, value)
        self._settle()
        self._show_selected()

    def _opacity_typed(self, value: int) -> None:
        self._record()
        index = self._bar.selected
        self._bar.set_stop_colour(index, (*_rgba(self._bar.stops[index][1])[:3], value))
        self._settle()

    def _midpoint_typed(self, value: int) -> None:
        self._record()
        self._bar.set_midpoint(self._bar.selected, value / 100)
        self._settle()
        self._show_selected()

    def _colour_picked(self, rgba) -> None:
        self._record()
        self._bar.set_stop_colour(self._bar.selected, rgba)
        self._settle()
        # Restated even when the stop did not change: the picker may have
        # set an alpha the stop does not keep.
        self._show_selected()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.EnabledChange:
            self._bar.update()

    def setToolTip(self, text: str) -> None:
        """Forwarded to the bar, for `OptionCurveField.setToolTip`'s reason.
        The colour button keeps its own tip."""
        super().setToolTip(text)
        self._bar.setToolTip(text)

    def setStatusTip(self, text: str) -> None:
        super().setStatusTip(text)
        self._bar.setStatusTip(text)


__all__ = [
    "CEILING_REASON",
    "FLOOR_REASON",
    "GradientStopsBar",
    "LandingStrip",
    "OptionGradientField",
    "PICK_LABEL",
]
