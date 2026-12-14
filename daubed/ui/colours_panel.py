"""The Colours panel: the colour a truecolour document is drawn with.

**Separate from the Palette panel, and that is a real distinction rather than a
layout preference.** A palette is *document state* - 256 entries that came out
of a file and go back into it. A drawing colour is not in the document at all
until a pixel is written. Putting them in one panel would suggest picking a
colour edits the palette, which is precisely the confusion an indexed-first
editor cannot afford. They share a dock (see `ui/colour_dock.py`), which shows
whichever one page the document's pixel kind can actually use.

**On an indexed document every control here is disabled, with the reason on
it.** The pencil takes its colour from the palette grid there, so a colour
chosen here would have nothing downstream of it. Disabled rather than hidden,
the treatment the Layers panel already gives opacity and blend mode: a control
that vanishes reads as a different program rather than as an inapplicable one.

**The secondary colour is what the right mouse button paints with**, and the
swap button exchanges the two. The painting half arrived after the panel did:
it needed the canvas to hand a tool a second value, which is protocol work
rather than chrome, so the panel shipped holding a colour that only the swap
button could reach. The indexed counterpart of the pair is a second selected
entry in the Palette panel, which is why the window's Swap Colours command
works on both document kinds while this button is disabled on one of them.

**Sliders and exact entry here, the wheel in its own dock.** A wheel is an
approximate gesture and the numbers are what sprite work actually needs, so
this page keeps compact slider rows (the user's call after using a wheel in
it). `ColourWheel` below lives in the Colour Wheel dock
(`ui/colour_wheel_dock.py`), which edits the same active slot live and is
shown by this page's Wheel button or a swatch double-click, and in the picker
dialog the value-returning callers still open.
Its pixel-sampling functions are also what any future eyedropper readout
would reuse.

**RGB and HSV both, over one colour.** They are two views of the same value, so
moving a green slider moves the hue slider and vice versa. Hue is remembered
across a trip through grey: a colour with zero saturation has no hue to
recover, so recomputing it from the pixels would snap the slider to red the
moment someone dragged saturation down and back up.

**A swatch shows its colour only while it is enabled.** A stylesheet background
overrides the disabled palette entirely, so a greyed swatch painted with its
colour looks exactly as live as an enabled one - which is what an indexed
document looked like before this was fixed.

**Painted in `paintEvent`, composited over `checker_pixmap()` like the status
bar's own `ColourSwatch`.** A stylesheet fill paints the stored RGB flat, so a
half-transparent colour and a fully opaque one of the same RGB looked
identical - the same gap `ColourSwatch`'s own docstring names as the reason it
composites rather than fills. `paintEvent` reads `self.palette()` fresh every
call, so no `changeEvent`-driven restyle (and none of the `setStyleSheet`
reentrancy trap that came with it) is needed to follow a live theme switch:
`update()` alone is enough to schedule the next paint.
"""

from __future__ import annotations

import colorsys
from functools import lru_cache

import numpy as np
from PyQt5.QtCore import QEvent, QPointF, QRegExp, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QImage, QPainter, QPen, QRegExpValidator
from PyQt5.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from daubed.ui.canvas_widget import checker_pixmap
from daubed.ui.gradient_bars import slider_gradient_css
from daubed.ui.option_fields import OptionSpinBox
from daubed.ui.return_claim import claim_return

#: The two colours before anything sets them. Black and white, which is what
#: every editor of this kind starts with.
DEFAULT_PRIMARY = (0, 0, 0, 255)
DEFAULT_SECONDARY = (255, 255, 255, 255)

#: Smallest useful wheel, in pixels. Below this the hue ring is too thin to
#: aim at and the widget is better left at a fixed floor than shrunk further.
MIN_WHEEL = 96

INDEXED_REASON = (
    "This is an indexed image: the pencil paints the palette entry selected "
    "in the Palette panel, so there is no separate drawing colour to pick."
)

#: The two swatches' tips on a truecolour image, in slot order.
SWATCH_TIPS = (
    "The colour the left mouse button paints with. Click to edit it below; "
    "double-click to show the colour wheel.",
    "The colour the right mouse button paints with. Click to edit it below; "
    "double-click to show the colour wheel.",
)


@lru_cache(maxsize=4)
def wheel_rgba(size: int, value: int) -> np.ndarray:
    """An `(size, size, 4)` BGRA array of the hue/saturation disc at `value`.

    Hue is the angle and saturation is the radius, which is the arrangement
    every editor of this kind uses, so the gesture transfers. Pixels outside
    the disc are fully transparent rather than a background colour, so the
    widget sits on whatever the desktop theme paints behind it.

    BGRA because that is `QImage.Format_ARGB32`'s byte order on a
    little-endian machine, and this array is written straight into one.
    """
    axis = (np.arange(size) - (size - 1) / 2.0) / max(1.0, (size - 1) / 2.0)
    dx, dy = np.meshgrid(axis, axis)
    radius = np.hypot(dx, dy)
    angle = np.arctan2(-dy, dx)

    hue = (angle / (2 * np.pi)) % 1.0
    saturation = np.clip(radius, 0.0, 1.0)
    brightness = np.full_like(hue, value / 255.0)

    # HSV to RGB, vectorised. The scalar formula in a loop is the same
    # arithmetic and about a thousand times slower at these sizes.
    sector = np.floor(hue * 6.0)
    offset = hue * 6.0 - sector
    p = brightness * (1.0 - saturation)
    q = brightness * (1.0 - saturation * offset)
    t = brightness * (1.0 - saturation * (1.0 - offset))
    sector = sector.astype(int) % 6
    red = np.select(
        [sector == 0, sector == 1, sector == 2, sector == 3, sector == 4],
        [brightness, q, p, p, t],
        default=brightness,
    )
    green = np.select(
        [sector == 0, sector == 1, sector == 2, sector == 3, sector == 4],
        [t, brightness, brightness, q, p],
        default=p,
    )
    blue = np.select(
        [sector == 0, sector == 1, sector == 2, sector == 3, sector == 4],
        [p, p, t, brightness, brightness],
        default=q,
    )

    out = np.zeros((size, size, 4), dtype=np.uint8)
    inside = radius <= 1.0
    out[..., 0] = np.round(blue * 255).astype(np.uint8)
    out[..., 1] = np.round(green * 255).astype(np.uint8)
    out[..., 2] = np.round(red * 255).astype(np.uint8)
    out[..., 3] = np.where(inside, 255, 0).astype(np.uint8)
    # Frozen, because the cache hands the same array to every caller and the
    # sampling path below reads it to answer "what colour is under the
    # cursor". A mutation would make the answer disagree with the picture.
    out.flags.writeable = False
    return out


def colour_at(size: int, value: int, x: int, y: int):
    """The `(r, g, b)` the wheel shows at a widget position, or None if the
    position is outside the disc."""
    half = max(1.0, (size - 1) / 2.0)
    dx = (x - (size - 1) / 2.0) / half
    dy = (y - (size - 1) / 2.0) / half
    radius = float(np.hypot(dx, dy))
    if radius > 1.0:
        return None
    pixel = wheel_rgba(size, value)[y, x]
    return int(pixel[2]), int(pixel[1]), int(pixel[0])


def hs_at(size: int, x: float, y: float) -> tuple[int, int]:
    """`(hue 0-359, saturation 0-255)` at a widget position, analytically.

    The inverse of `wheel_rgba`'s angle and radius mapping, so a pick sets
    hue and saturation directly rather than recovering them from a rendered
    8-bit pixel, which loses hue entirely near the centre. A position past
    the rim reads as the rim at that angle: callers decide whether that is a
    pick (a drag that overshoots) or not (a press outside the disc).
    """
    half = max(1.0, (size - 1) / 2.0)
    dx = (x - (size - 1) / 2.0) / half
    dy = (y - (size - 1) / 2.0) / half
    hue = (np.degrees(np.arctan2(-dy, dx)) % 360.0) if (dx or dy) else 0.0
    saturation = min(1.0, float(np.hypot(dx, dy)))
    return int(round(hue)) % 360, int(round(saturation * 255))


def wheel_point(size: int, hue: int, saturation: int) -> tuple[float, float]:
    """The widget position `hs_at` maps back to `(hue, saturation)`."""
    half = max(1.0, (size - 1) / 2.0)
    radius = saturation / 255.0 * half
    angle = np.radians(hue)
    centre = (size - 1) / 2.0
    return centre + radius * float(np.cos(angle)), centre - radius * float(np.sin(angle))


#: The marker ring's radius, in logical pixels.
MARKER_RADIUS = 5


class ColourWheel(QWidget):
    """Hue by angle, saturation by radius, at a brightness set from outside.

    **Not focusable**, by design: every value it sets has a spin box in the
    picker dialog and on the Colours page, so a keyboard user loses nothing,
    a focus stop that only takes the mouse would be a dead Tab press, and in
    the dock a click must leave the keyboard with the canvas.

    The disc is `min(width, height)` across, centred in the widget, so a
    wheel given a non-square rect (the dock's) still paints and picks a disc.
    """

    #: `(r, g, b)` sampled from the rendered pixel under the cursor. Kept for
    #: any future eyedropper readout, which wants what is shown, not the model.
    picked = pyqtSignal(tuple)

    #: `(hue 0-359, saturation 0-255)` from `hs_at`. What the picker and the
    #: dock use, so a pick sets HSV and RGB is derived, never the reverse.
    picked_hs = pyqtSignal(int, int)

    #: A press that picked was released: the end of one wheel gesture.
    pick_finished = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._value = 255
        self._image: QImage | None = None
        self._image_key = None
        self._marker: tuple[int, int] | None = None
        self._tracking = False
        self.setMinimumSize(MIN_WHEEL, MIN_WHEEL)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self.setFocusPolicy(Qt.NoFocus)
        self.setAccessibleName("Colour wheel")

    def sizeHint(self) -> QSize:
        return QSize(MIN_WHEEL, MIN_WHEEL)

    @property
    def value(self) -> int:
        return self._value

    def set_value(self, value: int) -> None:
        if value == self._value:
            return
        self._value = int(value)
        self._image = None
        self.update()

    @property
    def marker(self) -> tuple[int, int] | None:
        return self._marker

    def set_marker(self, hue: int, saturation: int) -> None:
        """Ring the current colour's `(hue, saturation)` on the disc."""
        marker = (int(hue) % 360, int(saturation))
        if marker != self._marker:
            self._marker = marker
            self.update()

    def marker_position(self) -> tuple[float, float] | None:
        if self._marker is None:
            return None
        x, y = wheel_point(self._edge(), *self._marker)
        left, top = self._offset()
        return x + left, y + top

    @property
    def is_tracking(self) -> bool:
        """A press inside the disc is held: a drag is in progress."""
        return self._tracking

    def _edge(self) -> int:
        return max(MIN_WHEEL, min(self.width(), self.height()))

    def _offset(self) -> tuple[int, int]:
        """Where the square disc starts, centred in a non-square widget."""
        edge = self._edge()
        return max(0, (self.width() - edge) // 2), max(0, (self.height() - edge) // 2)

    def _ratio(self) -> float:
        """The device pixel ratio the image is rendered at; a test seam,
        since the offscreen session is fixed at 1."""
        return self.devicePixelRatioF()

    def _ensure_image(self) -> QImage:
        """Regenerate only when the size, the pixel ratio or the brightness
        moved.

        **Qt allocates, numpy fills, nothing writes again.** The buffer is
        wrapped exactly once: a QImage built over a numpy array is safe only
        while Qt reads it, and Qt copies on its first write, after which the
        two views disagree without saying so. Rendered at device pixels and
        tagged with the ratio, so the disc's edge stays sharp at ratio 2.
        """
        edge = self._edge()
        ratio = self._ratio()
        key = (edge, ratio)
        if self._image is not None and self._image_key == key:
            return self._image

        pixels = max(1, int(round(edge * ratio)))
        image = QImage(pixels, pixels, QImage.Format_ARGB32)
        # Before `bits()`: the ratio is metadata, set while nothing wraps it.
        image.setDevicePixelRatio(ratio)
        buffer = image.bits()
        buffer.setsize(image.byteCount())
        view = np.frombuffer(buffer, dtype=np.uint8).reshape(
            pixels, image.bytesPerLine() // 4, 4
        )
        view[:, :pixels] = wheel_rgba(pixels, self._value)
        self._image = image
        self._image_key = key
        return image

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.drawImage(*self._offset(), self._ensure_image())
        position = self.marker_position()
        if position is not None:
            # Twice, dark over light, so the ring reads over any hue and
            # against either theme's window colour.
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setBrush(Qt.NoBrush)
            x, y = position
            for colour, width in ((QColor(255, 255, 255), 3), (QColor(0, 0, 0), 1)):
                painter.setPen(QPen(colour, width))
                painter.drawEllipse(QPointF(x, y), MARKER_RADIUS, MARKER_RADIUS)
        painter.end()

    def mousePressEvent(self, event) -> None:
        self._tracking = self._inside(event.pos().x(), event.pos().y())
        if self._tracking:
            self._pick(event.pos().x(), event.pos().y())
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._tracking and event.buttons():
            self._pick(event.pos().x(), event.pos().y())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._end_drag()
        super().mouseReleaseEvent(event)

    def _end_drag(self) -> None:
        tracked = self._tracking
        self._tracking = False
        if tracked:
            self.pick_finished.emit()

    def hideEvent(self, event) -> None:
        # A wheel hidden mid-drag never gets its release; end the drag here so
        # a listener waiting for the gesture's end is not left waiting.
        self._end_drag()
        super().hideEvent(event)

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.EnabledChange and not self.isEnabled():
            self._end_drag()
        super().changeEvent(event)

    def _inside(self, x: float, y: float) -> bool:
        left, top = self._offset()
        x, y = x - left, y - top
        edge = self._edge()
        half = max(1.0, (edge - 1) / 2.0)
        centre = (edge - 1) / 2.0
        return float(np.hypot(x - centre, y - centre)) <= half

    def _pick(self, x: int, y: int) -> None:
        """Emit the colour at `(x, y)`, clamped to the rim.

        A drag that overshoots the disc keeps tracking the rim at the
        cursor's angle rather than freezing at the last point inside it; a
        press outside never gets here (see `mousePressEvent`).
        """
        inside = self._inside(x, y)
        left, top = self._offset()
        x, y = x - left, y - top
        edge = self._edge()
        hue, saturation = hs_at(edge, x, y)
        self.picked_hs.emit(hue, saturation)
        if not inside:
            rim_x, rim_y = wheel_point(edge, hue, saturation)
            x = min(edge - 1, max(0, int(round(rim_x))))
            y = min(edge - 1, max(0, int(round(rim_y))))
        rgb = colour_at(edge, self._value, x, y)
        if rgb is not None:
            self.picked.emit(rgb)


class Swatch(QToolButton):
    """One colour, as a button. Clicking it makes it the active slot."""

    #: The swatch was double-clicked: the gesture that means "edit this
    #: colour exactly", the same shape as the Palette panel's own swatches.
    activated = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._color = DEFAULT_PRIMARY
        self._active = False
        self.setAutoRaise(False)
        # No background here: the fill is painted, not styled, so it can
        # composite over the checkerboard. Only the minimum size stays a
        # stylesheet concern, since it never varies with state.
        self.setStyleSheet("QToolButton { border: none; min-width: 28px; min-height: 20px; }")

    @property
    def color(self) -> tuple[int, int, int, int]:
        return self._color

    def set_color(self, rgba) -> None:
        self._color = tuple(int(v) for v in rgba)
        self.update()

    def set_active(self, active: bool) -> None:
        self._active = bool(active)
        self.update()

    def mouseDoubleClickEvent(self, event) -> None:
        self.activated.emit()
        super().mouseDoubleClickEvent(event)

    def changeEvent(self, event) -> None:
        """Repaint when Qt enables or disables this button, or the palette
        changes underneath it.

        Both halves matter because `paintEvent` reads `isEnabled()` and
        `self.palette()` directly rather than through a stored stylesheet:
        Qt does not repaint a custom-painted widget on its own for either
        change, so without this the fill would keep showing the colour after
        going disabled, and the border would keep its old theme's colour
        after a live theme switch.
        """
        if event.type() in (QEvent.EnabledChange, QEvent.PaletteChange):
            self.update()
        super().changeEvent(event)

    def paintEvent(self, event) -> None:
        """Checkerboard, then the colour over it, then a border.

        Composites over `checker_pixmap()` exactly like the status bar's
        `ColourSwatch`, so a half-transparent held colour reads as a tint
        over checks rather than as an opaque block indistinguishable from a
        fully solid one. Disabled paints flat `palette(window)` instead,
        same as the swatch always has, since a greyed swatch is not meant to
        keep showing the colour it holds.
        """
        # A thick border rather than a painted notch: the active slot has to
        # be obvious against every possible fill colour, and a border reads
        # the same over black as over white.
        border_width = 2 if (self._active and self.isEnabled()) else 1
        fill_rect = self.rect().adjusted(
            border_width, border_width, -border_width - 1, -border_width - 1
        )
        painter = QPainter(self)
        if self.isEnabled():
            painter.fillRect(fill_rect, QBrush(checker_pixmap()))
            painter.fillRect(fill_rect, QColor(*self._color))
        else:
            painter.fillRect(fill_rect, self.palette().window())
        pen_colour = (
            self.palette().highlight().color()
            if (self._active and self.isEnabled())
            else self.palette().mid().color()
        )
        painter.setPen(QPen(pen_colour, border_width))
        half = border_width // 2
        painter.drawRect(self.rect().adjusted(half, half, -1 - half, -1 - half))
        painter.end()


#: The sliders, as `(key, label, maximum, status tip)`. RGB first because it
#: is what a hex value and a palette entry are written in; HSV second because
#: it is what "a bit darker" and "less garish" mean. Alpha last, alone,
#: because it belongs to neither triple.
SLIDER_ROWS = (
    ("r", "R", 255, "Red."),
    ("g", "G", 255, "Green."),
    ("b", "B", 255, "Blue."),
    ("h", "H", 359, "Hue, in degrees."),
    ("s", "S", 100, "Saturation, in percent."),
    ("v", "V", 100, "Value, or brightness, in percent."),
    ("a", "A", 255, "Opacity of the selected swatch's colour."),
)

RGB_KEYS = ("r", "g", "b")
HSV_KEYS = ("h", "s", "v")

#: S and V are stored at the same 0-255 precision RGB and `hsv_to_rgb` use,
#: so a colour arriving from RGB or hex keeps full precision. Only the
#: slider and its readout show a 0-100 percentage, matching the convention
#: most editors display HSB in; the conversion happens at that boundary
#: alone, not in storage.
PERCENT_KEYS = ("s", "v")


def to_percent(amount: int) -> int:
    return round(amount * 100 / 255)


def from_percent(percent: int) -> int:
    return round(percent * 255 / 100)


#: Sliders that get a colour-bar gradient rather than a plain groove. Alpha
#: does not: a meaningful gradient for it needs a checkerboard backdrop
#: showing through, which is a bigger control than a slider bar.
GRADIENT_KEYS = ("r", "g", "b", "h", "s", "v")


def rgb_to_hsv(rgba) -> tuple[int, int, int]:
    """`(h 0-359, s 0-255, v 0-255)` from an RGBA tuple.

    `colorsys` rather than the arithmetic written out again: it is in the
    standard library, it is the same formula, and the vectorised copy in
    `wheel_rgba` above exists only because it runs over a whole image.
    """
    red, green, blue = (value / 255.0 for value in rgba[:3])
    hue, saturation, value = colorsys.rgb_to_hsv(red, green, blue)
    # Degrees, wrapped: 360 and 0 are the same hue, and a slider that could
    # reach 360 would have two positions meaning red at opposite ends.
    return (
        int(round(hue * 360)) % 360,
        int(round(saturation * 255)),
        int(round(value * 255)),
    )


def hsv_to_rgb(hue: int, saturation: int, value: int) -> tuple[int, int, int]:
    red, green, blue = colorsys.hsv_to_rgb(
        (hue % 360) / 360.0, saturation / 255.0, value / 255.0
    )
    return (
        int(round(red * 255)),
        int(round(green * 255)),
        int(round(blue * 255)),
    )


class TrackedColour:
    """One RGBA colour plus the HSV it is being edited through.

    **HSV is remembered, not recomputed, wherever the pixels cannot answer.**
    A colour with zero saturation has no hue, so a hue recomputed from a grey
    snaps to red: drag saturation down and back up and the colour comes back
    wrong. So a grey arriving as RGB keeps the hue it had, an HSV edit keeps
    all three components exactly as set, and alpha touches neither triple.

    Qt-free and shared, because the Colours panel and the colour picker
    dialog need exactly the same rule, and two copies of it would drift.
    """

    def __init__(self, rgba, hsv=None) -> None:
        self._rgba = tuple(int(v) for v in rgba)
        self._hsv = tuple(int(v) for v in hsv) if hsv is not None else rgb_to_hsv(self._rgba)

    @property
    def rgba(self) -> tuple[int, int, int, int]:
        return self._rgba

    @property
    def hsv(self) -> tuple[int, int, int]:
        """`(h 0-359, s 0-255, v 0-255)`."""
        return self._hsv

    def set_rgba(self, rgba) -> None:
        """RGB is authoritative; HSV follows, except a grey keeps its hue."""
        self._rgba = tuple(int(v) for v in rgba)
        hue, saturation, value = rgb_to_hsv(self._rgba)
        if saturation == 0:
            hue = self._hsv[0]
        self._hsv = (hue, saturation, value)

    def set_rgb_channel(self, channel: int, amount: int) -> None:
        rgba = list(self._rgba)
        rgba[channel] = int(amount)
        self.set_rgba(rgba)

    def set_hsv_component(self, component: int, amount: int) -> None:
        """HSV is authoritative; RGB is derived and HSV is kept exactly."""
        hsv = list(self._hsv)
        hsv[component] = int(amount)
        self._hsv = tuple(hsv)
        self._rgba = (*hsv_to_rgb(*self._hsv), self._rgba[3])

    def set_alpha(self, alpha: int) -> None:
        self._rgba = (*self._rgba[:3], int(alpha))

    def set_rgba_hsv(self, rgba, hsv) -> None:
        """Adopt a value whose HSV is already known, such as a dialog's
        result: recomputing it from rounded RGB would move a low-saturation
        hue by a degree or more."""
        self._rgba = tuple(int(v) for v in rgba)
        self._hsv = tuple(int(v) for v in hsv)


#: What an untyped hex digit defaults to. Ending in `FF` rather than `00` is
#: load-bearing: it is what makes a plain 6-digit `RRGGBB` value, the
#: common case since most people typing a hex colour do not think in alpha
#: at all, come in fully opaque instead of fully invisible.
HEX_DEFAULT_TAIL = "000000FF"


def parse_hex_input(text: str) -> tuple[int, int, int, int]:
    """RRGGBBAA from up to 8 hex digits, typed or pasted in any case.

    Anything past the digits actually typed defaults to `HEX_DEFAULT_TAIL`'s
    own digit at that position, so `""` is opaque black, `"FF"` is opaque red
    (`FF` then `HEX_DEFAULT_TAIL`'s `0000FF`), and a plain 6-digit `RRGGBB`
    is opaque. Never partial, and never a parse failure a box like this
    would otherwise have to reject or ignore.
    """
    digits = "".join(ch for ch in text.upper() if ch in "0123456789ABCDEF")[:8]
    padded = digits + HEX_DEFAULT_TAIL[len(digits) :]
    return (
        int(padded[0:2], 16),
        int(padded[2:4], 16),
        int(padded[4:6], 16),
        int(padded[6:8], 16),
    )


HEX_TIP = (
    "Type a hex colour (RRGGBBAA). Digits you do not type default to "
    f"{HEX_DEFAULT_TAIL}, so a plain 6-digit RRGGBB value comes in "
    "fully opaque."
)


def hex_entry() -> QLineEdit:
    """The RRGGBBAA field, as the dock and the picker dialog both show it.

    Commits through `editingFinished` and `parse_hex_input`, which the caller
    connects. Claims Return, so Enter applies the value rather than firing a
    window shortcut bound to the same key.
    """
    edit = claim_return(QLineEdit())
    edit.setMaxLength(8)
    edit.setValidator(QRegExpValidator(QRegExp("[0-9A-Fa-f]{0,8}"), edit))
    # Eight digits is the whole vocabulary this box ever holds, so a width
    # sized to that (plus the field's own margins) is never too narrow to
    # show a value and never wider than it needs to be.
    edit.setMaximumWidth(edit.fontMetrics().horizontalAdvance("00000000") + 16)
    edit.setStatusTip(HEX_TIP)
    edit.setToolTip(HEX_TIP)
    return edit


def slider_gradient_stops(key: str, hue: int) -> list[tuple[int, int, int]]:
    """The colours a `key` slider's bar sweeps through.

    Fixed rather than reflecting the colour being edited, deliberately: a bar
    whose shape changed with every other slider would have to be re-read each
    time, where a bar that always looks the same only ever needs reading
    once. R/G/B always run black to their own pure channel; S always runs
    white to the current hue at full brightness; V always runs black to the
    current hue at full saturation. Hue is the one thing that has to follow
    the colour, since "the current hue" is what S and V are sliding through.
    """
    if key == "r":
        return [(0, 0, 0), (255, 0, 0)]
    if key == "g":
        return [(0, 0, 0), (0, 255, 0)]
    if key == "b":
        return [(0, 0, 0), (0, 0, 255)]
    if key == "s":
        return [(255, 255, 255), hsv_to_rgb(hue, 255, 255)]
    if key == "v":
        return [(0, 0, 0), hsv_to_rgb(hue, 255, 255)]
    # "h": a two-stop gradient could not show that the slider's ends are the
    # same colour, so this sweeps the full wheel in 60-degree steps instead,
    # always at full saturation and value.
    return [hsv_to_rgb(step, 255, 255) for step in range(0, 361, 60)]


class ColoursPanel(QWidget):
    """Primary and secondary colours, and the sliders that set them."""

    #: The drawing colour changed. The window's tool context reads the
    #: property rather than this payload; the signal is what tells it to
    #: refresh anything that displays the colour.
    primary_changed = pyqtSignal(tuple)

    #: The secondary alone changed. `swap` and `reset_to_defaults` move both and
    #: emit only `primary_changed`, so a live tool recomputes once, not twice.
    secondary_changed = pyqtSignal(tuple)

    #: The active slot moved (0 primary, 1 secondary). `swap` keeps the index.
    active_slot_changed = pyqtSignal(int)

    #: Declared so the window can wire every panel the same way, and left
    #: unemitted: a drawing colour is not document state.
    document_changed = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)

        self._document = None
        # One `TrackedColour` per slot, so each remembers its own hue through
        # a grey (see that class) and a swap carries H/S/V with the colour.
        self._slots = [TrackedColour(DEFAULT_PRIMARY), TrackedColour(DEFAULT_SECONDARY)]
        self._active = 0

        #: What `reset_to_defaults` resets to. Black and white until the
        #: window pushes in a stored preference through `set_default_primary`
        #: / `set_default_secondary`; see those for why this is two calls
        #: rather than one.
        self._default_primary = DEFAULT_PRIMARY
        self._default_secondary = DEFAULT_SECONDARY

        self.primary = Swatch()
        self.primary.setToolTip(SWATCH_TIPS[0])
        self.primary.clicked.connect(lambda: self.set_active_slot(0))
        self.secondary = Swatch()
        self.secondary.setToolTip(SWATCH_TIPS[1])
        self.secondary.clicked.connect(lambda: self.set_active_slot(1))

        self.swap_button = QToolButton()
        self.swap_button.setText("Swap")
        self.swap_button.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.swap_button.setStatusTip("Exchange the primary and secondary colours.")
        self.swap_button.clicked.connect(self.swap)

        self.reset_button = QToolButton()
        self.reset_button.setText("Reset")
        self.reset_button.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.reset_button.setStatusTip(
            "Put the primary and secondary colours back to the defaults set in Preferences."
        )
        self.reset_button.clicked.connect(self.reset_to_defaults)
        for button in (self.swap_button, self.reset_button):
            button.setToolTip(button.statusTip())

        self.hex_edit = hex_entry()
        #: The enabled-state tip, kept so `set_document` can restore it after
        #: showing `INDEXED_REASON`. The same two-state pattern the swatches
        #: use, just with this box's own explanation rather than theirs.
        self._hex_tip = HEX_TIP
        self.hex_edit.editingFinished.connect(self._on_hex_edited)

        #: Shows the Colour Wheel dock. The window makes the `palette-primary`
        #: action its default action, so its label, tooltip and enabled state
        #: all come from that action; nothing here sets them.
        self.picker_button = QToolButton()
        self.picker_button.setToolButtonStyle(Qt.ToolButtonTextOnly)

        #: Sliders and exact-entry fields share the model's edit path. Refresh
        #: blocks both, so one intentional edit is announced only once.
        self.sliders: dict[str, QSlider] = {}
        self.slider_values: dict[str, OptionSpinBox] = {}
        for key, _label, maximum, tip in SLIDER_ROWS:
            slider = QSlider(Qt.Horizontal)
            slider.setRange(0, maximum)
            slider.setStatusTip(tip)
            slider.setToolTip(tip)
            slider.valueChanged.connect(
                lambda value, moved=key: self._on_slider_moved(moved, value)
            )
            readout = OptionSpinBox()
            readout.setRange(0, maximum)
            readout.setKeyboardTracking(False)
            readout.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            readout.setAccessibleName(tip.rstrip("."))
            readout.valueChanged.connect(
                lambda value, moved=key: self._on_slider_moved(moved, value)
            )
            self.sliders[key] = slider
            self.slider_values[key] = readout

        # The two names the rest of the program used before the sliders
        # existed. Same objects, so nothing outside had to learn a new shape.
        self.value = self.sliders["v"]
        self.alpha = self.sliders["a"]

        self.readout = QLabel()
        self.readout.setTextInteractionFlags(Qt.TextSelectableByMouse)
        # Ignored horizontally so its text cannot widen the dock: a label
        # contributes its text width to the layout minimum, and this one gains
        # a dozen characters the moment a colour is picked.
        self.readout.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)

        self.note = QLabel()
        self.note.setWordWrap(True)

        swatch_row = QHBoxLayout()
        swatch_row.addWidget(QLabel("Colour"))
        swatch_row.addWidget(self.primary)
        swatch_row.addWidget(self.secondary)
        swatch_row.addWidget(self.swap_button)
        swatch_row.addWidget(self.reset_button)
        swatch_row.addStretch(1)

        hex_row = QHBoxLayout()
        hex_row.addWidget(QLabel("Hex"))
        hex_row.addWidget(self.hex_edit)
        hex_row.addWidget(self.picker_button)
        hex_row.addStretch(1)

        sliders = QGridLayout()
        sliders.setVerticalSpacing(2)
        for row, (key, label, _maximum, _tip) in enumerate(SLIDER_ROWS):
            sliders.addWidget(QLabel(label), row, 0)
            sliders.addWidget(self.sliders[key], row, 1)
            sliders.addWidget(self.slider_values[key], row, 2)

        body = QVBoxLayout()
        # Native spin boxes keep their full height; tighter gaps fit the dock.
        body.setContentsMargins(4, 4, 4, 4)
        body.setSpacing(2)
        body.addLayout(swatch_row)
        body.addLayout(hex_row)
        body.addLayout(sliders)
        body.addWidget(self.readout)
        body.addWidget(self.note)
        body.addStretch(1)

        self.setLayout(body)

        self._sync_swatches()
        self.set_document(None)

    # ------------------------------------------------------------------
    # Colours
    # ------------------------------------------------------------------

    @property
    def primary_color(self) -> tuple[int, int, int, int]:
        return self._slots[0].rgba

    @property
    def secondary_color(self) -> tuple[int, int, int, int]:
        return self._slots[1].rgba

    @property
    def active_slot(self) -> int:
        return self._active

    @property
    def active_hsv(self) -> tuple[int, int, int]:
        """The active slot's remembered `(h, s 0-255, v 0-255)`."""
        return self._slots[self._active].hsv

    @property
    def active_tracked(self) -> TrackedColour:
        """The active slot's `TrackedColour`, for the Colour Wheel dock to edit
        in place; it calls `announce_active` after each edit."""
        return self._slots[self._active]

    def announce_active(self) -> None:
        """Tell every view the active colour was edited in place, exactly as
        a slider move here does."""
        self._announce(self._active)

    def set_active_slot(self, slot: int) -> None:
        slot = 0 if slot == 0 else 1
        moved = slot != self._active
        self._active = slot
        self._sync_swatches()
        if moved:
            self.active_slot_changed.emit(slot)

    def set_primary(self, rgba) -> None:
        self._set_slot(0, rgba)

    def set_secondary(self, rgba) -> None:
        self._set_slot(1, rgba)

    def set_active_colour(self, rgba) -> None:
        """Set whichever slot the swatch row says is active."""
        self._set_slot(self._active, rgba)

    def swap(self) -> None:
        """Exchange the two tracked colours whole, so H/S/V follow the swap."""
        self._slots.reverse()
        self._sync_swatches()
        self.primary_changed.emit(self.primary_color)

    def set_default_primary(self, rgba) -> None:
        """Change what `reset_to_defaults` puts the primary slot back to.

        Two calls rather than one `set_default_colours(primary, secondary)`:
        the window's two settings (`default_primary_colour`,
        `default_secondary_colour`) are independent preferences, and a
        combined setter would need the *other* one's current value threaded
        through every call site just to leave it alone.
        """
        self._default_primary = tuple(int(v) for v in rgba)

    def set_default_secondary(self, rgba) -> None:
        self._default_secondary = tuple(int(v) for v in rgba)

    def reset_to_defaults(self) -> None:
        """Both slots back to their defaults, in one step.

        Builds fresh tracked colours and syncs once, the same shape `swap`
        uses. Two independent `set_primary`/`set_secondary` calls would each
        fire their own sync and their own `primary_changed`. Fresh rather
        than `set_rgba` on the old ones, so a grey default shows hue 0 instead
        of inheriting whatever hue the slot last had.
        """
        self._slots = [
            TrackedColour(self._default_primary),
            TrackedColour(self._default_secondary),
        ]
        self._sync_swatches()
        self.primary_changed.emit(self.primary_color)

    def _set_slot(self, slot: int, rgba) -> None:
        """Store a colour as RGB; the slot's `TrackedColour` keeps HSV in step."""
        self._slots[slot].set_rgba(rgba)
        self._announce(slot)

    def _announce(self, slot: int) -> None:
        self._sync_swatches()
        if slot == 0:
            self.primary_changed.emit(self.primary_color)
        else:
            self.secondary_changed.emit(self.secondary_color)

    def _sync_swatches(self) -> None:
        """Push the active colour out to every view of it.

        One direction only, and from one place: the sliders, the swatches and
        the readout are all views, so there is no path where two of them
        disagree about what the colour is.
        """
        self.primary.set_color(self._slots[0].rgba)
        self.secondary.set_color(self._slots[1].rgba)
        self.primary.set_active(self._active == 0)
        self.secondary.set_active(self._active == 1)

        red, green, blue, alpha = self._slots[self._active].rgba
        hue, saturation, value = self._slots[self._active].hsv
        self.readout.setText(
            f"#{red:02X}{green:02X}{blue:02X}  rgba({red}, {green}, {blue}, {alpha})"
        )
        blocked = self.hex_edit.blockSignals(True)
        self.hex_edit.setText(f"{red:02X}{green:02X}{blue:02X}{alpha:02X}")
        self.hex_edit.blockSignals(blocked)
        for key, amount in zip(
            ("r", "g", "b", "h", "s", "v", "a"),
            (red, green, blue, hue, saturation, value, alpha),
        ):
            slider = self.sliders[key]
            shown = to_percent(amount) if key in PERCENT_KEYS else int(amount)
            blocked = slider.blockSignals(True)
            slider.setValue(shown)
            slider.blockSignals(blocked)
            self.slider_values[key].show_value(shown)
        self._style_gradients()

    def _style_gradients(self) -> None:
        """Groove gradients on the enabled sliders, none on disabled ones.

        A stylesheet groove is drawn by the stylesheet style, so it never
        reaches the disabled-slider dimming and would keep its full colour;
        with the sheet cleared the native groove dims like any other slider.
        """
        hue = self._slots[self._active].hsv[0]
        for key in GRADIENT_KEYS:
            slider = self.sliders[key]
            slider.setStyleSheet(
                slider_gradient_css(slider_gradient_stops(key, hue))
                if slider.isEnabled()
                else ""
            )

    def _on_slider_moved(self, key: str, amount: int) -> None:
        """One handler for all seven, because they are one colour.

        Which triple moved decides only what has to be recomputed: an RGB
        slider makes RGB authoritative and HSV derived, an HSV slider the
        reverse, and alpha touches neither. `TrackedColour` holds that rule.
        """
        tracked = self._slots[self._active]
        if key in RGB_KEYS:
            tracked.set_rgb_channel(RGB_KEYS.index(key), amount)
        elif key in HSV_KEYS:
            tracked.set_hsv_component(
                HSV_KEYS.index(key),
                from_percent(amount) if key in PERCENT_KEYS else amount,
            )
        else:
            tracked.set_alpha(amount)
        self._announce(self._active)

    def _on_hex_edited(self) -> None:
        """Commit on Enter or focus-out, not per keystroke. A colour applied
        mid-digit would flicker through every intermediate value on the way
        to the one actually meant. An unchanged value is not re-applied:
        that would recompute HSV from RGB and lose an exact hue."""
        rgba = parse_hex_input(self.hex_edit.text())
        if rgba == self._slots[self._active].rgba:
            self._sync_swatches()
            return
        self.set_active_colour(rgba)

    # ------------------------------------------------------------------
    # Document
    # ------------------------------------------------------------------

    @property
    def document(self):
        return self._document

    def set_document(self, document) -> None:
        """Gate the whole panel on the document having colours to pick.

        The colours themselves are kept across the change: an indexed document
        opened between two truecolour ones should not silently reset the
        colour you were drawing with.
        """
        from daubed.core.layer import PixelKind

        self._document = document
        indexed = document is not None and document.kind is PixelKind.INDEX8
        enabled = document is not None and not indexed
        for widget in (
            self.primary,
            self.secondary,
            self.swap_button,
            self.reset_button,
            self.hex_edit,
            *self.sliders.values(),
            *self.slider_values.values(),
        ):
            widget.setEnabled(enabled)
        self._style_gradients()

        if document is None:
            self._set_note("No image open.")
        elif indexed:
            self._set_note(INDEXED_REASON)
        else:
            self._set_note("")
        for key, _label, _maximum, tip in SLIDER_ROWS:
            for widget in (self.sliders[key], self.slider_values[key]):
                shown_tip = tip if enabled else self.note.text()
                widget.setToolTip(shown_tip)
                widget.setStatusTip(shown_tip)
        for widget, tip in zip((self.primary, self.secondary), SWATCH_TIPS):
            widget.setToolTip(INDEXED_REASON if indexed else tip)
        self.hex_edit.setToolTip(INDEXED_REASON if indexed else self._hex_tip)

    def _set_note(self, text: str) -> None:
        # An empty note still costs its line, which the favourites strip below needs.
        self.note.setText(text)
        self.note.setVisible(bool(text))
