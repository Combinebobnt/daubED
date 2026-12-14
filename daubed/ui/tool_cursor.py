"""The pointer over the canvas: a small crosshair with the tool's icon beside it.

**The crosshair is the hotspot and the icon is a badge**: the crosshair marks
the exact pixel a click lands on and the badge sits to its upper right, its
bottom-left corner meeting the crosshair. Most tool icons (the brush and the
pencil first among them) draw their working tip at the bottom left, so placed
there the tip reads as landing on the click point, where a lower-right badge
pointed away from it. Uniform for every tool, so no tool needs its own hotspot
worked out against its artwork, and a new icon needs no entry here.

**Fixed ink plus a light halo, not the theme's ink.** The pointer sits over the
image rather than over the window's chrome, so the theme says nothing about
what is behind it: a sprite can be black, white or both within a few pixels.
Dark art inside a one-pixel light outline reads over any of them, and because
nothing here follows the palette, a theme switch has no cursor to re-issue.

The icon's accent colours stay as they are; only its `Role.INK` parts are
drawn dark. The artwork comes from `icon_art.paint_icon`, the same painter the
tool buttons use, so the badge and the button can never disagree.
"""

from __future__ import annotations

from PyQt5.QtCore import QRectF, Qt
from PyQt5.QtGui import QColor, QCursor, QPainter, QPixmap

from daubed.ui import icon_art

#: The cursor's side, in logical pixels, at any devicePixelRatio: the common
#: desktop cursor size, and room for a crosshair plus a legible 20px badge.
CURSOR_SIZE = 32

#: Where the click lands, in logical pixels from the top-left: the lower left,
#: with the crosshair's arms and halo just inside the square's edges.
HOTSPOT = (5, 26)

#: How far each crosshair arm reaches from the hotspot pixel, in logical pixels.
CROSSHAIR_ARM = 4

#: The badge's side and top-left corner, in logical pixels. Placed up and right
#: of the crosshair and its halo, inside `CURSOR_SIZE` with room for its own halo.
BADGE_SIZE = 20
BADGE_OFFSET = (11, 1)

#: The halo's width, in logical pixels, so it keeps its weight at any ratio.
HALO_PX = 1

#: The marching ants' pair (`canvas_widget.SELECTION_ANT_DARK` and `_LIGHT`),
#: restated because that module imports this one.
CURSOR_INK = QColor(0x00, 0x00, 0x00)
CURSOR_HALO = QColor(0xFF, 0xFF, 0xFF)

_cache: dict[tuple[str, float], QCursor] = {}


def tool_cursor(icon_name: str, dpr: float = 1.0) -> QCursor:
    """The badge cursor for `icon_name` at `dpr`, built once per pair.

    **Keyed by value and never cleared**, the arrangement
    `icons.DrawnIconProvider` uses: nothing here depends on the theme, so the
    pair is the whole of what can change the result.
    """
    key = (icon_name, float(dpr))
    built = _cache.get(key)
    if built is None:
        built = _cache[key] = build_tool_cursor(icon_name, dpr)
    return built


def build_tool_cursor(icon_name: str, dpr: float = 1.0) -> QCursor:
    """Build the cursor fresh, bypassing the cache. Raises on an unknown icon."""
    art = _art(icon_name, dpr)

    halo = QPixmap(art)
    painter = QPainter(halo)
    painter.setCompositionMode(QPainter.CompositionMode_SourceIn)
    painter.fillRect(QRectF(0, 0, CURSOR_SIZE, CURSOR_SIZE), CURSOR_HALO)
    painter.end()

    composed = _blank(dpr)
    painter = QPainter(composed)
    for dx in (-HALO_PX, 0, HALO_PX):
        for dy in (-HALO_PX, 0, HALO_PX):
            if dx or dy:
                _place(painter, halo, dx, dy, CURSOR_SIZE)
    _place(painter, art, 0, 0, CURSOR_SIZE)
    painter.end()

    # Measured under this PyQt5 build: `hotSpot()` reads back in logical pixels
    # at devicePixelRatio 2, and the default hotspot is the logical centre.
    return QCursor(composed, *HOTSPOT)


def _blank(dpr: float) -> QPixmap:
    pixmap = QPixmap(round(CURSOR_SIZE * dpr), round(CURSOR_SIZE * dpr))
    pixmap.setDevicePixelRatio(dpr)
    pixmap.fill(Qt.transparent)
    return pixmap


def _art(icon_name: str, dpr: float) -> QPixmap:
    """The crosshair and the badge, in ink, without their halo."""
    badge = icon_art.paint_icon(icon_name, BADGE_SIZE, CURSOR_INK, dpr, cursor=True)
    pixmap = _blank(dpr)
    painter = QPainter(pixmap)
    # Hard edges for the crosshair: it marks one pixel, and smoothing would
    # smear the mark across its neighbours.
    painter.setRenderHint(QPainter.Antialiasing, False)
    hx, hy = HOTSPOT
    span = 2 * CROSSHAIR_ARM + 1
    painter.fillRect(QRectF(hx - CROSSHAIR_ARM, hy, span, 1), CURSOR_INK)
    painter.fillRect(QRectF(hx, hy - CROSSHAIR_ARM, 1, span), CURSOR_INK)
    _place(painter, badge, *BADGE_OFFSET, BADGE_SIZE)
    painter.end()
    return pixmap


def _place(painter: QPainter, pixmap: QPixmap, x: float, y: float, side: int) -> None:
    # An explicit target rect: a bare point draws a ratio-2 pixmap at twice its
    # logical size unless the application has set AA_UseHighDpiPixmaps.
    painter.drawPixmap(QRectF(x, y, side, side), pixmap, QRectF(pixmap.rect()))
