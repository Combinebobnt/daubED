"""The badge cursor: a crosshair at the hotspot with the tool's icon above right.

What a pointer looks like over a real window cannot be captured offscreen, so
these check the pixmap itself: its size at each ratio, where the hotspot is,
that the hotspot pixel is ink with a light halo around the crosshair, that the
badge is there and differs per tool, and that nothing about it follows the
theme.
"""

import pytest
from PyQt5.QtCore import QPoint, Qt

from daubed.ui import tool_cursor as module
from daubed.ui.theme import apply_theme
from daubed.ui.tool_cursor import (
    BADGE_OFFSET,
    CURSOR_HALO,
    CURSOR_INK,
    CURSOR_SIZE,
    HOTSPOT,
    build_tool_cursor,
    tool_cursor,
)
from daubed.ui.tools_panel import TOOL_ROWS

TOOL_ICONS = [icon for _name, icon, _label, _tip in TOOL_ROWS]
RATIOS = (1.0, 2.0)


def _device(logical_x, logical_y, dpr):
    """The top-left device pixel of logical pixel (x, y)."""
    return round(logical_x * dpr), round(logical_y * dpr)


@pytest.mark.parametrize("dpr", RATIOS)
@pytest.mark.parametrize("icon", TOOL_ICONS)
def test_every_tool_cursor_is_the_decided_size_with_the_hotspot_on_the_crosshair(
    qapp, icon, dpr
):
    cursor = build_tool_cursor(icon, dpr)
    pixmap = cursor.pixmap()

    assert cursor.shape() == Qt.BitmapCursor
    assert not pixmap.isNull()
    assert (pixmap.width(), pixmap.height()) == (CURSOR_SIZE * dpr,) * 2
    assert pixmap.devicePixelRatio() == dpr
    # Logical at every ratio: measured, `QCursor` hands the hotspot back
    # unscaled for a ratio-2 pixmap, and centres its default in logical units.
    assert cursor.hotSpot() == QPoint(*HOTSPOT)

    image = pixmap.toImage()
    hx, hy = _device(*HOTSPOT, dpr)
    assert image.pixelColor(hx, hy).rgba() == CURSOR_INK.rgba()


@pytest.mark.parametrize("dpr", RATIOS)
@pytest.mark.parametrize("icon", TOOL_ICONS)
def test_the_crosshair_has_a_light_halo(qapp, icon, dpr):
    """Diagonal to the hotspot is outside both arms, so only the halo can put
    anything there. Without it, a dark crosshair vanishes over dark art."""
    image = build_tool_cursor(icon, dpr).pixmap().toImage()
    hx, hy = HOTSPOT
    for dx in (-1, 1):
        for dy in (-1, 1):
            x, y = _device(hx + dx, hy + dy, dpr)
            assert image.pixelColor(x, y).rgba() == CURSOR_HALO.rgba(), (dx, dy)


@pytest.mark.parametrize("dpr", RATIOS)
@pytest.mark.parametrize("icon", TOOL_ICONS)
def test_the_badge_sits_to_the_upper_right_of_the_crosshair(qapp, icon, dpr):
    """Ink in the badge's square, and the crosshair's own square (arms plus
    halo) pixel-identical to a plain crosshair's, so no badge covers the
    pixel aimed at or crowds the arms."""
    image = build_tool_cursor(icon, dpr).pixmap().toImage()
    bx, by = _device(*BADGE_OFFSET, dpr)
    side = round(module.BADGE_SIZE * dpr)
    inked = sum(
        1
        for y in range(by, by + side)
        for x in range(bx, bx + side)
        if image.pixelColor(x, y).alpha() > 0
    )
    assert inked > 0
    assert bx > HOTSPOT[0] * dpr and by + side <= HOTSPOT[1] * dpr

    reach = module.CROSSHAIR_ARM + module.HALO_PX
    lo_x, lo_y = _device(HOTSPOT[0] - reach, HOTSPOT[1] - reach, dpr)
    hi_x, hi_y = _device(HOTSPOT[0] + reach + 1, HOTSPOT[1] + reach + 1, dpr)
    for y in range(lo_y, hi_y):
        for x in range(lo_x, hi_x):
            lx, ly = int(x // dpr), int(y // dpr)
            on_arm = (
                abs(lx - HOTSPOT[0]) <= module.HALO_PX
                and abs(ly - HOTSPOT[1]) <= module.CROSSHAIR_ARM + module.HALO_PX
            ) or (
                abs(ly - HOTSPOT[1]) <= module.HALO_PX
                and abs(lx - HOTSPOT[0]) <= module.CROSSHAIR_ARM + module.HALO_PX
            )
            if not on_arm:
                assert image.pixelColor(x, y).alpha() == 0, (icon, x, y)


def test_every_tool_has_a_cursor_of_its_own(qapp):
    """The badge is the only thing telling the tools apart, so two identical
    cursors would be two tools the pointer cannot distinguish."""
    images = {}
    for icon in TOOL_ICONS:
        image = build_tool_cursor(icon, 1.0).pixmap().toImage()
        for other, seen in images.items():
            assert image != seen, f"{icon} and {other} render alike"
        images[icon] = image


@pytest.mark.parametrize("dpr", RATIOS)
def test_the_cursor_is_the_same_under_either_theme(qapp, dpr):
    """Fixed ink rather than the palette's: the pointer sits over the image,
    which the theme says nothing about. Built uncached under each theme, since
    a cached answer would pass whatever the builder did."""
    for icon in TOOL_ICONS:
        apply_theme(qapp, "light")
        light = build_tool_cursor(icon, dpr).pixmap().toImage()
        apply_theme(qapp, "dark")
        dark = build_tool_cursor(icon, dpr).pixmap().toImage()
        assert light == dark, icon


def test_the_cache_hands_back_one_cursor_per_icon_and_ratio(qapp):
    first = tool_cursor("tool-pencil", 1.0)
    assert tool_cursor("tool-pencil", 1.0) is first
    assert tool_cursor("tool-pencil", 2.0) is not first
    assert tool_cursor("tool-brush", 1.0) is not first


def test_an_unknown_icon_is_refused(qapp):
    with pytest.raises(KeyError):
        build_tool_cursor("no-such-icon", 1.0)
