"""A grip texture on each dock's title bar, so the docks read as draggable.

Qt's default dock title under Fusion is a bold label on flat window colour:
measured, every pixel of the row is exactly the window colour, so there is no
affordance there at all and nothing says the panel can be torn out and
re-docked. This paints the classic corrugated grip into the space between the
label and the float/close buttons.

**A `QProxyStyle` override, not a stylesheet.** `QDockWidget::title {
background-image: url(...) }` would work and loses on four counts. A
stylesheet colour overrides a `QPalette` per widget and defeats a theme
switch, which `tests/test_theme.py` pins by asserting the app stylesheet
carries no colour at all; a stylesheet `background:` also makes a widget stop
participating in enabled/disabled appearance entirely; `url()` needs a file on
disk or a `.qrc`, and this program deliberately ships neither, so a 2px
texture would drag a packaged asset and its verification in behind it; and
styling `::title` detaches the float/close button placement, so the position
rules for those have to be restated too. The proxy has none of those costs.

**Colours come from the palette's `Light` and `Dark` roles**, never hex, so
Light, Dark and a live System desktop change are all correct with no second
code path. That pair is the standard engraved-bevel one and it was chosen over
`Light`/`Mid` by measurement: `Light`/`Mid` separates by 71 levels under this
program's Light theme but only 25 under Dark, which reads as a washed-out
ridge, where `Light`/`Dark` gives 96 and 39, a much closer ratio between the
two themes.

**A test must assert on painted pixels, never on the style's class.** After
`app.setStyle(proxy)`, `app.style().__class__.__name__` reports
`QCommonStyle` rather than the subclass on this build, so an identity check
would fail on a correctly installed grip.
"""

from __future__ import annotations

from PyQt5.QtCore import QRect, QRectF, Qt
from PyQt5.QtGui import QBrush, QColor, QPainter, QPalette, QPixmap
from PyQt5.QtWidgets import QProxyStyle, QStyle, QStyleOptionDockWidget

#: The tile is this many device-independent pixels tall: one light row over
#: one dark row. Finer than the 2px/2px banding an early probe used, which
#: read as heavy stripes rather than as a machined surface.
TILE_HEIGHT = 2

#: The tile's width. Ridges run horizontally, so one column repeats fine, but
#: a wider tile means fewer `drawTiledPixmap` iterations for no extra memory
#: worth counting.
TILE_WIDTH = 8

#: Gap between the title text and the grip, and between the grip and the
#: buttons, in device-independent pixels. Enough that the ridges read as a
#: separate surface rather than as an underline on the label.
GRIP_GAP = 8

#: The grip is skipped entirely below this width. A dock dragged narrow, or
#: one with a long title, degrades to no ridges rather than to three stray
#: pixels that read as a rendering fault.
MIN_GRIP_WIDTH = 12

#: The band's height as a fraction of the title rect's. A fraction rather
#: than a pixel constant so a font-size change cannot leave it off centre:
#: the title rect is 20px tall at this program's font delta, not the 24
#: `PM_TitleBarHeight` reports.
GRIP_HEIGHT_FRACTION = 0.45

#: Keyed by value, `(light, dark, device pixel ratio)`, and never cleared, as
#: `canvas_widget.checker_pixmap` is. **Not keyed on the theme name**: under
#: System the desktop palette can change while the name stays `"system"`.
_TILE_CACHE: dict[tuple[int, int, float], QPixmap] = {}


def grip_tile(light: QColor, dark: QColor, dpr: float = 1.0) -> QPixmap:
    """The tiled ridge texture: alternating light and dark single-pixel rows.

    Built at `dpr` and tagged with it, so a 1px ridge stays one physical pixel
    on a 2x display instead of blurring across two.
    """
    key = (light.rgb(), dark.rgb(), dpr)
    tile = _TILE_CACHE.get(key)
    if tile is not None:
        return tile

    tile = QPixmap(round(TILE_WIDTH * dpr), round(TILE_HEIGHT * dpr))
    tile.setDevicePixelRatio(dpr)
    tile.fill(Qt.transparent)
    painter = QPainter(tile)
    try:
        # **Logical coordinates, not the pixmap's own pixel count.** Setting
        # `devicePixelRatio` on the pixmap puts the painter into
        # device-independent space, so a rect written in physical pixels
        # covers dpr times too much and at 2x fills the whole tile with the
        # light colour: a flat band that still passes any "is it not the
        # window colour" check.
        painter.fillRect(QRectF(0, 0, TILE_WIDTH, 1), light)
        painter.fillRect(QRectF(0, 1, TILE_WIDTH, 1), dark)
    finally:
        painter.end()

    _TILE_CACHE[key] = tile
    return tile


def grip_rect(style: QStyle, option, widget) -> QRect:
    """Where the ridges go: past the title text, short of the buttons.

    Returns an empty rect when there is no room, which is what callers check
    rather than clamping to a sliver.
    """
    text_rect = style.subElementRect(QStyle.SE_DockWidgetTitleBarText, option, widget)
    advance = option.fontMetrics.horizontalAdvance(option.title)
    left = text_rect.left() + advance + GRIP_GAP

    right = option.rect.right()
    for element in (
        QStyle.SE_DockWidgetFloatButton,
        QStyle.SE_DockWidgetCloseButton,
    ):
        button = style.subElementRect(element, option, widget)
        # An empty rect is how Qt reports a button this dock does not have,
        # so a dock that is neither floatable nor closable keeps the full
        # width rather than collapsing against a zero at the origin.
        if not button.isNull() and not button.isEmpty():
            right = min(right, button.left() - GRIP_GAP)

    if right - left < MIN_GRIP_WIDTH:
        return QRect()

    height = max(TILE_HEIGHT, round(option.rect.height() * GRIP_HEIGHT_FRACTION))
    # Snapped to the tile so the ridges start on a light row whatever the
    # rounding did, rather than inverting between one dock and the next.
    height -= height % TILE_HEIGHT
    top = option.rect.top() + (option.rect.height() - height) // 2
    return QRect(left, top, right - left, height)


class DockGripStyle(QProxyStyle):
    """Fills the grip rect before letting the real style draw the title.

    Fusion paints nothing behind a horizontal dock title (measured: the whole
    row is flat window colour), so filling first and delegating afterwards
    overdraws nothing and leaves the label and buttons entirely to Qt.

    **A dock title can arrive with an option of the wrong Python type**, so the
    type is checked rather than assumed. Reading a member such as `option.rect`
    in a Python style override makes sip cache the member's wrapper on the
    option's wrapper and vice versa, a reference cycle, so the option's wrapper
    outlives the paint until the cyclic collector runs, while its C++ object
    was on the caller's stack and is long gone. sip reuses a wrapper it still
    holds for an address rather than building one of the object's real type,
    so a later dock title whose option lands at the same stack address is
    handed that leftover wrapper:
    measured on PyQt5 5.15.9 and 5.15.11 as a `QStyleOptionSlider` (every
    slider paint reads `option.state` in `disabled_slider`) with no
    `verticalTitleBar`, which raised into the crash dialog. Such a paint skips
    the grip and leaves the title to the base style, which reads the real C++
    option and draws it correctly.
    """

    def drawControl(self, element, option, painter, widget=None) -> None:
        if (
            element == QStyle.CE_DockWidgetTitle
            and isinstance(option, QStyleOptionDockWidget)
            and not option.verticalTitleBar
        ):
            self._draw_grip(option, painter, widget)
        super().drawControl(element, option, painter, widget)

    def _draw_grip(self, option, painter, widget) -> None:
        rect = grip_rect(self, option, widget)
        if rect.isEmpty():
            return
        device = painter.device()
        dpr = device.devicePixelRatioF() if device is not None else 1.0
        tile = grip_tile(
            option.palette.color(QPalette.Light),
            option.palette.color(QPalette.Dark),
            dpr,
        )
        painter.fillRect(rect, QBrush(tile))


def wrap(style: QStyle) -> DockGripStyle:
    """Put `style` behind the grip proxy.

    `QProxyStyle` takes ownership of what it is handed, and the application
    then takes ownership of the proxy; the pair survives a `gc.collect()`,
    verified, so there is nothing for a caller to keep a reference to.
    """
    proxy = DockGripStyle(style)
    return proxy
