"""The dock title grip: the tile, the geometry, and the painted result.

Split the way the feature is: the tile builder and the rect arithmetic need
no window at all, so they are driven from a synthetic `QStyleOptionDockWidget`
and stay fast. Only the last group builds a themed window, because only it is
asking "did this actually land on the screen".

**Nothing here asserts on the style's class.** After `app.setStyle(proxy)`,
`app.style().__class__.__name__` reports `QCommonStyle` on this build rather
than the subclass, so an identity check would fail on a correctly installed
grip and pass on nothing useful.
"""

import sys

import pytest
from PyQt5 import sip
from PyQt5.QtCore import QRect, Qt
from PyQt5.QtGui import QColor, QFont, QFontMetrics, QPainter, QPalette, QPixmap
from PyQt5.QtWidgets import (
    QMainWindow,
    QProxyStyle,
    QStyleFactory,
    QStyleOption,
    QStyleOptionDockWidget,
    QStyleOptionSlider,
)

from daubed.ui import dock_grip, themes
from daubed.ui.dock_grip import (
    GRIP_GAP,
    MIN_GRIP_WIDTH,
    TILE_HEIGHT,
    DockGripStyle,
    grip_rect,
    grip_tile,
)

LIGHT = QColor("#ffffff")
DARK = QColor("#9f9f9f")


def same(one: QColor, other: QColor) -> bool:
    """Whether two colours are the same *colour*.

    **Not `==`, which is spec-sensitive and silently false here.** `QColor`
    compares its colour spec as well as its channels, and a palette role
    Fusion *derives* rather than one a theme sets from a hex string does not
    come back in `Rgb` spec. Measured: under the Light theme,
    `palette.color(QPalette.Dark)` and the `#9f9f9f` pixel it painted have
    identical `name()` output and compare unequal, so a ridge assertion
    written with `==` passes under Dark (whose palette *is* set from hex) and
    fails under Light, which reads as the grip not painting at all rather
    than as a comparison fault.
    """
    return one.rgb() == other.rgb()


def _option(title="Tools", width=200, height=20, vertical=False):
    option = QStyleOptionDockWidget()
    option.rect = QRect(0, 0, width, height)
    option.title = title
    option.verticalTitleBar = vertical
    option.floatable = True
    option.closable = True
    option.palette = QPalette()
    option.fontMetrics = QFontMetrics(QFont())
    return option


@pytest.fixture
def style(qapp):
    """A proxy over a real Fusion, since the geometry comes from the style
    underneath rather than from anything this module computes."""
    return DockGripStyle(QStyleFactory.create("Fusion"))


# ----------------------------------------------------------------------
# The tile
# ----------------------------------------------------------------------


def test_the_tile_is_two_rows_tall(qapp):
    tile = grip_tile(LIGHT, DARK)
    assert tile.height() == TILE_HEIGHT


def test_the_two_rows_are_the_colours_they_were_given(qapp):
    """A ridge is the *pair*, so both halves matter; a tile built from one
    colour twice renders as a flat fill and would pass a "is it not the
    window colour" check."""
    image = grip_tile(LIGHT, DARK).toImage()
    assert image.pixelColor(0, 0) == LIGHT
    assert image.pixelColor(0, 1) == DARK
    assert image.pixelColor(0, 0) != image.pixelColor(0, 1)


def test_the_cache_returns_the_same_tile_for_the_same_colours(qapp):
    assert grip_tile(LIGHT, DARK) is grip_tile(LIGHT, DARK)


def test_the_cache_is_keyed_by_value_not_by_theme_name(qapp):
    """Under System the desktop palette can change while the theme name does
    not, so a name-keyed cache would go stale exactly there. Different
    colours must therefore produce different tiles."""
    assert grip_tile(LIGHT, DARK) is not grip_tile(LIGHT, QColor("#1e1e1e"))
    assert grip_tile(LIGHT, DARK) is not grip_tile(QColor("#454545"), DARK)


def test_the_tile_is_built_at_the_device_pixel_ratio(qapp):
    """Without this a 1px ridge is a blurred 2px band on a 2x display."""
    tile = grip_tile(LIGHT, DARK, 2.0)
    assert tile.devicePixelRatio() == 2.0
    assert tile.height() == TILE_HEIGHT * 2
    image = tile.toImage()
    assert image.pixelColor(0, 0) == LIGHT
    assert image.pixelColor(0, 1) == LIGHT
    assert image.pixelColor(0, 2) == DARK


# ----------------------------------------------------------------------
# The geometry
# ----------------------------------------------------------------------


def test_the_grip_starts_past_the_end_of_the_title_text(style):
    option = _option(title="Tools")
    rect = grip_rect(style, option, None)
    advance = option.fontMetrics.horizontalAdvance("Tools")
    assert rect.left() >= advance + GRIP_GAP


def test_a_longer_title_pushes_the_grip_further_right(style):
    short = grip_rect(style, _option(title="Tools"), None)
    long = grip_rect(style, _option(title="Palette"), None)
    assert long.left() > short.left()


def test_the_grip_stops_short_of_the_buttons(style):
    option = _option()
    rect = grip_rect(style, option, None)
    for element in (
        dock_grip.QStyle.SE_DockWidgetFloatButton,
        dock_grip.QStyle.SE_DockWidgetCloseButton,
    ):
        button = style.subElementRect(element, option, None)
        if not button.isNull() and not button.isEmpty():
            assert rect.right() <= button.left() - GRIP_GAP


def test_a_dock_with_no_buttons_uses_the_full_width(style):
    """An absent button reports an empty rect, and reading `left()` off that
    would collapse the grip against the origin rather than extending it."""
    option = _option()
    option.floatable = False
    option.closable = False
    rect = grip_rect(style, option, None)
    assert rect.right() >= option.rect.right() - GRIP_GAP


def test_a_title_too_long_for_the_bar_leaves_no_grip(style):
    """Degrades to nothing rather than to three stray pixels, which would
    read as a rendering fault instead of as a band that did not fit."""
    rect = grip_rect(style, _option(title="An Unreasonably Long Dock Title", width=120), None)
    assert rect.isEmpty()


def test_a_narrow_dock_leaves_no_grip(style):
    assert grip_rect(style, _option(width=MIN_GRIP_WIDTH + 10), None).isEmpty()


def _buttonless_span(style, width):
    """The room `grip_rect` sees between the title's end and the bar's right
    edge, read from the same style metrics it reads, so it holds at any font."""
    option = _option(width=width)
    option.floatable = False
    option.closable = False
    text = style.subElementRect(dock_grip.QStyle.SE_DockWidgetTitleBarText, option, None)
    left = text.left() + option.fontMetrics.horizontalAdvance(option.title) + GRIP_GAP
    return option, option.rect.right() - left


def test_a_sliver_of_room_leaves_no_grip_and_the_minimum_itself_does(style):
    """The two narrow tests above both reach a negative span, which an empty
    `QRect` reports anyway; only a small positive span shows the guard works."""
    _, span_at_200 = _buttonless_span(style, 200)
    sliver_width = 200 - span_at_200 + MIN_GRIP_WIDTH // 2
    sliver, span = _buttonless_span(style, sliver_width)
    assert 0 < span < MIN_GRIP_WIDTH
    assert grip_rect(style, sliver, None).isEmpty()

    enough, span = _buttonless_span(style, 200 - span_at_200 + MIN_GRIP_WIDTH)
    assert span == MIN_GRIP_WIDTH
    assert grip_rect(style, enough, None).width() == MIN_GRIP_WIDTH


def test_the_band_is_centred_and_a_whole_number_of_tiles(style):
    option = _option(height=20)
    rect = grip_rect(style, option, None)
    assert rect.height() % TILE_HEIGHT == 0
    above = rect.top() - option.rect.top()
    below = option.rect.bottom() - rect.bottom()
    assert abs(above - below) <= 1


def test_the_band_scales_with_the_title_height(style):
    """A pixel constant would sit off centre the moment the font changed, and
    the title rect is 20px at this program's font delta rather than the 24
    `PM_TitleBarHeight` reports."""
    short = grip_rect(style, _option(height=20), None)
    tall = grip_rect(style, _option(height=40), None)
    assert tall.height() > short.height()


# ----------------------------------------------------------------------
# Painting
# ----------------------------------------------------------------------


def _painted(option, style):
    pixmap = QPixmap(option.rect.width(), option.rect.height())
    pixmap.fill(QColor("#efefef"))
    painter = QPainter(pixmap)
    try:
        style.drawControl(dock_grip.QStyle.CE_DockWidgetTitle, option, painter, None)
    finally:
        painter.end()
    return pixmap.toImage()


def test_a_horizontal_title_gets_ridges(style):
    option = _option()
    option.palette.setColor(QPalette.Light, LIGHT)
    option.palette.setColor(QPalette.Dark, DARK)
    rect = grip_rect(style, option, None)
    image = _painted(option, style)

    column = rect.left() + rect.width() // 2
    rows = [image.pixelColor(column, y) for y in range(rect.top(), rect.bottom() + 1)]
    assert LIGHT in rows
    assert DARK in rows
    assert any(one != other for one, other in zip(rows, rows[1:]))


@pytest.mark.parametrize("theme", themes.NAMES[1:])
def test_the_grip_lands_on_a_real_dock_title(qapp, theme):
    """The one test here that answers "did this reach the screen".

    **`apply_theme` before the window is built, and both halves of that
    matter.** It is the grip's only install site, so an unthemed window has
    no grip at all. And `test_theme.py`'s
    `test_setstyle_does_not_clobber_an_explicit_palette` calls
    `qapp.setStyle(Fusion)` directly on the session-wide application while
    `reset_theme` deliberately does not restore the style, so once that test
    has run the proxy is gone until the next `apply_theme`. With
    `pytest-randomly` in play that ordering is not hypothetical, which is why
    this builds its own window rather than reusing a shared fixture.
    """
    from daubed.ui.theme import apply_theme
    from daubed.ui.tools_panel import ToolsPanel

    apply_theme(qapp, theme)
    window = QMainWindow()
    dock = ToolsPanel(window)
    window.addDockWidget(Qt.LeftDockWidgetArea, dock)
    window.resize(600, 400)
    window.show()
    qapp.processEvents()
    try:
        image = dock.grab().toImage()
        palette = qapp.palette()
        light = palette.color(QPalette.Light)
        dark = palette.color(QPalette.Dark)

        ridges = [
            (x, y)
            for y in range(min(image.height() - 1, 40))
            for x in range(image.width())
            if same(image.pixelColor(x, y), light)
            and same(image.pixelColor(x, y + 1), dark)
        ]
        assert ridges, f"no light-over-dark ridge row under {theme}"

        # The label keeps a flat background, so the ridges genuinely stop
        # before the text rather than running underneath it. Checked at the
        # left edge, which is where the title starts.
        window_colour = palette.color(QPalette.Window)
        left_edge = [
            image.pixelColor(x, y)
            for y in range(min(image.height(), 20))
            for x in range(0, 6)
        ]
        # `Dark`, not `Light`: a palette's derived `Light` can equal its `Window`.
        assert not any(same(pixel, dark) for pixel in left_edge)
        assert any(same(pixel, window_colour) for pixel in left_edge)
    finally:
        window.close()
        window.deleteLater()


def _has_ridge(image, light=LIGHT, dark=DARK):
    return any(
        same(image.pixelColor(x, y), light) and same(image.pixelColor(x, y + 1), dark)
        for y in range(image.height() - 1)
        for x in range(image.width())
    )


def test_a_dock_title_with_a_non_dock_option_skips_the_grip(style):
    """The call the crash dialog reported: `CE_DockWidgetTitle` with a
    `QStyleOptionSlider`, which has no `verticalTitleBar` or `title`."""
    option = QStyleOptionSlider()
    option.rect = QRect(0, 0, 200, 20)
    option.palette = QPalette()
    option.palette.setColor(QPalette.Light, LIGHT)
    option.palette.setColor(QPalette.Dark, DARK)
    assert not _has_ridge(_painted(option, style))


def test_a_leftover_slider_wrapper_on_a_real_dock_option(qapp, monkeypatch):
    """The production path, with Qt rather than Python calling the override.

    A slider paint that reads `option.state` leaves its wrapper alive in a
    sip reference cycle after the stack option it wrapped is gone, and sip
    hands that wrapper to the next call whose option sits at the same
    address. Built here deterministically: a real dock option, wrapped once
    while its type field said slider, then restored. Its C++ object leaks,
    since `setdeleted` is what keeps the dock wrapper out of sip's map.
    """
    raised = []
    monkeypatch.setattr(sys, "excepthook", lambda *exc: raised.append(exc))
    grip = DockGripStyle(QStyleFactory.create("Fusion"))
    outer = QProxyStyle(grip)

    dock = _option()
    dock.palette.setColor(QPalette.Light, LIGHT)
    dock.palette.setColor(QPalette.Dark, DARK)
    address = sip.unwrapinstance(dock)
    dock.type = QStyleOption.SO_Slider
    sip.setdeleted(dock)
    leftover = sip.wrapinstance(address, QStyleOption)
    leftover.type = QStyleOption.SO_DockWidget
    assert type(leftover) is QStyleOptionSlider

    seen = []
    real = DockGripStyle.drawControl

    def spy(self, element, option, *rest):
        seen.append(type(option))
        real(self, element, option, *rest)

    monkeypatch.setattr(DockGripStyle, "drawControl", spy)
    pixmap = QPixmap(200, 20)
    pixmap.fill(QColor("#efefef"))
    painter = QPainter(pixmap)
    try:
        outer.drawControl(dock_grip.QStyle.CE_DockWidgetTitle, leftover, painter, None)
    finally:
        painter.end()

    assert seen == [QStyleOptionSlider]
    assert raised == []
    image = pixmap.toImage()
    assert not _has_ridge(image)
    # The base style reads the real C++ option, so the title text still lands.
    assert any(
        image.pixelColor(x, y).rgb() != QColor("#efefef").rgb()
        for y in range(20)
        for x in range(200)
    )


def test_a_vertical_title_bar_falls_straight_through(style):
    """No dock here sets `DockWidgetVerticalTitleBar` today, so this pins the
    fall-through before something does: the rect arithmetic is written for a
    horizontal bar and would place a band across the wrong axis."""
    option = _option(vertical=True)
    option.palette.setColor(QPalette.Light, LIGHT)
    option.palette.setColor(QPalette.Dark, DARK)
    image = _painted(option, style)
    assert LIGHT not in [
        image.pixelColor(x, y)
        for y in range(option.rect.height())
        for x in range(option.rect.width())
    ]
