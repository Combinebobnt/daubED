"""The theme registry: named colour sets for the window chrome and the canvas
surround, picked from Preferences > Theme.

**A named-theme registry, not a boolean.** A new preset is one more `Theme`
literal, or one more `_HUES` row for a whole family, plus its names in
`settings.WINDOW_THEMES`.

**Imported themes are a second registry beside it.** They come from files, so
they cannot be literals, and `THEMES`, `NAMES` and `BY_NAME` stay built-in only:
that is what `settings.WINDOW_THEMES` is pinned against. `all_themes`,
`is_known` and `by_name` see both. An imported theme's name carries
`USER_PREFIX`, so a file called `dark.json` cannot shadow Dark.

**A QPalette, not a stylesheet.** `tests/test_theme.py` asserts
`"color:" not in sheet`: `theme.py`'s stylesheet carries metrics only, and a
stylesheet colour would override a QPalette per-widget and defeat a theme
switch. `setPalette()` is the only mechanism that reaches every widget
consistently, chrome and canvas alike.

**Chrome and canvas together, document pixels never.** The theme covers the
Qt widget chrome *and* the canvas furniture: the backdrop around the image,
the transparency checkerboard, the pixel grid, the image-extent outline.
Marching ants, the transform-frame chrome and the offset crosshair stay a
fixed black-on-white two-pen outline regardless of theme, because they have
to read against arbitrary image content, not against the theme.

**Defaulting to System.** "System" means *do not set a
palette, let the desktop's stand*, exactly what this program did before a
theme registry existed, so nobody's appearance changes on upgrade. Naming it
`"system"` rather than `"auto"` is deliberate: `"auto"` elsewhere in this
program (`TOOLBAR_LABEL_MODES`, `HIDPI_MODES`) means daubED derives the value
itself, whereas here it means daubED declines to set one and something
outside the program decides.

Import arrow is one-way: `canvas_widget -> themes`, `main_window -> themes`,
`settings_dialog -> themes`, and `themes -> theme_store`, which reads the files
and knows no colour but its own hex. `settings.py` never imports this
module: it has no business knowing what a colour is, the same reason
`DEFAULT_SELECTION_SHADE_COLOUR` is a plain hex string there rather than a
`QColor`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import partial
from typing import Callable

from PyQt5.QtGui import QColor, QPalette

from daubed import theme_store

#: Alpha for the pixel-grid pen and the selection wash. Shared across themes
#: because the ink-coverage arithmetic behind both (see `canvas_widget.py`) is
#: sign-independent: a theme picks the contrast *direction* (dark grid lines
#: on a light backdrop, light ones on a dark backdrop), never the alpha.
PIXEL_GRID_ALPHA = 64
SELECTION_SHADE_ALPHA = 32
#: The same for the image-extent outline.
EXTENT_OUTLINE_ALPHA = 0x60

#: Under this, a core text pair earns a note in the import summary: a theme
#: with `text` equal to `window` can hide the dialog needed to undo it.
LOW_CONTRAST_NOTE = 3.0

#: The session log's header is never evicted, and a file can hold thousands of
#: bad keys.
MAX_LOGGED_PROBLEMS = 10


@dataclass(frozen=True)
class CanvasColours:
    """The canvas furniture a theme controls. Never a document pixel."""

    backdrop: QColor
    checker_light: QColor
    checker_dark: QColor
    pixel_grid: QColor
    extent_outline: QColor
    selection_wash: QColor


@dataclass(frozen=True)
class Theme:
    """One named entry in the picker.

    `palette` is a **factory, not a value**: a `QPalette` cannot be built
    before a `QApplication` exists, the same reason `canvas_widget.py`'s
    `checker_pixmap` is already lazy. `None` means "the desktop's own",
    System's whole contract.
    """

    name: str  # stored in QSettings
    label: str  # shown in the dialog
    canvas: CanvasColours
    palette: Callable[[], QPalette] | None


# ----------------------------------------------------------------------
# Canvas furniture
# ----------------------------------------------------------------------

#: Mid-grey 0x60 is the correct image-work backdrop regardless of chrome
#: (neutral, so it does not bias colour perception), so System and Light
#: carry **identical** canvas colours: "Light" lightens the chrome, not the
#: canvas. These are today's values, moved here verbatim.
LIGHT_CANVAS = CanvasColours(
    backdrop=QColor(0x60, 0x60, 0x60),
    checker_light=QColor(0xFF, 0xFF, 0xFF),
    checker_dark=QColor(0xE4, 0xE4, 0xE4),
    pixel_grid=QColor(0x00, 0x00, 0x00, PIXEL_GRID_ALPHA),
    extent_outline=QColor(0x00, 0x00, 0x00, EXTENT_OUTLINE_ALPHA),
    selection_wash=QColor(0xFF, 0xFF, 0xFF, SELECTION_SHADE_ALPHA),
)

#: `backdrop` is deliberately darker than the dark chrome's Window colour
#: (`#353535`), so the canvas reads as recessed the way `QPalette.Base` is
#: recessed from `QPalette.Window`. `checker_light`/`checker_dark` are
#: lightness 80 vs 64, difference 16, inside this program's existing
#: `0 < d <= 32` checker-contrast bound. `pixel_grid` and `extent_outline`
#: flip to white at the same alphas as Light: the alpha is sign-independent,
#: only the contrast direction changes.
DARK_CANVAS = CanvasColours(
    backdrop=QColor(0x26, 0x26, 0x26),
    checker_light=QColor(0x50, 0x50, 0x50),
    checker_dark=QColor(0x40, 0x40, 0x40),
    pixel_grid=QColor(0xFF, 0xFF, 0xFF, PIXEL_GRID_ALPHA),
    extent_outline=QColor(0xFF, 0xFF, 0xFF, EXTENT_OUTLINE_ALPHA),
    selection_wash=QColor(0xFF, 0xFF, 0xFF, SELECTION_SHADE_ALPHA),
)

#: Dark's furniture on a black surround, matching the window of the theme it
#: serves. Every built-in surround stays neutral, a tinted theme's above all:
#: that is where a tinted one would bias the colours being judged most.
HIGH_CONTRAST_DARK_CANVAS = replace(DARK_CANVAS, backdrop=QColor(0x00, 0x00, 0x00))

#: Light's black furniture, recessed below Ash's `#a8a8a8` window, neutral.
ASH_CANVAS = replace(
    LIGHT_CANVAS,
    backdrop=QColor(0x6E, 0x6E, 0x6E),
    checker_light=QColor(0xD0, 0xD0, 0xD0),
    checker_dark=QColor(0xBC, 0xBC, 0xBC),
)

#: Dark's white furniture, recessed below Graphite's `#555555` window, neutral.
GRAPHITE_CANVAS = replace(
    DARK_CANVAS,
    backdrop=QColor(0x3A, 0x3A, 0x3A),
    checker_light=QColor(0x70, 0x70, 0x70),
    checker_dark=QColor(0x60, 0x60, 0x60),
)

#: Dark's white furniture, recessed below Charcoal's `#262626` window, neutral.
CHARCOAL_CANVAS = replace(
    DARK_CANVAS,
    backdrop=QColor(0x14, 0x14, 0x14),
    checker_light=QColor(0x3A, 0x3A, 0x3A),
    checker_dark=QColor(0x2C, 0x2C, 0x2C),
)


# ----------------------------------------------------------------------
# QPalette factories
# ----------------------------------------------------------------------


def _light_palette() -> QPalette:
    """Fusion's own `standardPalette()` (deterministic on every platform,
    the same argument `theme.py` already makes for choosing Fusion as the
    style) with `LinkVisited` overridden away from Fusion's `#ff00ff`.
    That exact magenta is the sentinel `tests/test_canvas_widget.py` relies
    on appearing in no fixture and no chrome; `render_to_image` renders only
    the canvas, so this is defensive rather than a live collision, and it is
    what lets that sentinel test stay honestly true. `#800080` is the
    conventional visited-link purple (CSS's `purple`), picked because Qt's
    own default carries no other opinion here.
    """
    from PyQt5.QtWidgets import QStyleFactory

    style = QStyleFactory.create("Fusion")
    palette = style.standardPalette() if style is not None else QPalette()
    palette.setColor(QPalette.LinkVisited, QColor("#800080"))
    return palette


def _dark_palette() -> QPalette:
    """Every role Fusion draws with, by hand.

    **The ordering trap**: `setColor(role, colour)` writes Active, Inactive
    *and* Disabled at once, so every `QPalette.Disabled` override below must
    come after the all-group sets or it is silently erased by them.

    Disabled contrast is deliberate, not incidental: `#e8e8e8` on `#353535`
    is about 9.5:1, `#6e6e6e` on `#353535` is about 2.1:1, dim enough to
    read as disabled, present enough to read at all.
    """
    palette = QPalette()

    for role, colour in (
        (QPalette.Window, "#353535"),
        (QPalette.WindowText, "#e8e8e8"),
        (QPalette.Base, "#2b2b2b"),
        (QPalette.AlternateBase, "#313131"),
        (QPalette.ToolTipBase, "#2b2b2b"),
        (QPalette.ToolTipText, "#e8e8e8"),
        (QPalette.Text, "#e8e8e8"),
        (QPalette.Button, "#353535"),
        (QPalette.ButtonText, "#e8e8e8"),
        (QPalette.BrightText, "#ff6e6e"),
        (QPalette.Link, "#4fa3e3"),
        (QPalette.LinkVisited, "#b08cd9"),
        (QPalette.Highlight, "#2a6ea6"),
        (QPalette.HighlightedText, "#ffffff"),
        (QPalette.Light, "#454545"),
        (QPalette.Midlight, "#3e3e3e"),
        (QPalette.Mid, "#2c2c2c"),
        (QPalette.Dark, "#1e1e1e"),
        (QPalette.Shadow, "#141414"),
    ):
        palette.setColor(role, QColor(colour))

    # Qt 5.12+; requirements.txt pins a bare PyQt5, so this role may not
    # exist on an older build actually installed.
    placeholder_role = getattr(QPalette, "PlaceholderText", None)
    if placeholder_role is not None:
        palette.setColor(placeholder_role, QColor("#9a9a9a"))

    for role, colour in (
        (QPalette.Text, "#6e6e6e"),
        (QPalette.WindowText, "#6e6e6e"),
        (QPalette.ButtonText, "#6e6e6e"),
        (QPalette.HighlightedText, "#8a8a8a"),
        (QPalette.Highlight, "#3a3a3a"),
        (QPalette.Base, "#303030"),
        (QPalette.Button, "#303030"),
        (QPalette.Link, "#4a4a4a"),
        (QPalette.LinkVisited, "#4a4a4a"),
    ):
        palette.setColor(QPalette.Disabled, role, QColor(colour))

    return palette


#: The 13 roles a theme's author sets, each by the key its colours go under.
#: Everything else a palette holds is derived from these.
_AUTHORED_ROLES = (
    ("window", QPalette.Window),
    ("window_text", QPalette.WindowText),
    ("base", QPalette.Base),
    ("alternate_base", QPalette.AlternateBase),
    ("text", QPalette.Text),
    ("button", QPalette.Button),
    ("button_text", QPalette.ButtonText),
    ("highlight", QPalette.Highlight),
    ("highlighted_text", QPalette.HighlightedText),
    ("tooltip_base", QPalette.ToolTipBase),
    ("tooltip_text", QPalette.ToolTipText),
    ("link", QPalette.Link),
    ("link_visited", QPalette.LinkVisited),
)


def blend(start: QColor, end: QColor, amount: float) -> QColor:
    """The opaque colour `amount` of the way from `start` to `end`."""
    return QColor(
        round(start.red() + (end.red() - start.red()) * amount),
        round(start.green() + (end.green() - start.green()) * amount),
        round(start.blue() + (end.blue() - start.blue()) * amount),
    )


def palette_from_colours(colours: dict[str, str]) -> QPalette:
    """A whole palette from the 13 authored colours.

    **`QPalette(QColor(button))`, never `QPalette()`**, which starts from the
    live application palette, so a theme built after another would inherit
    its leftovers. The constructor also derives the bevels from `button`.
    Disabled comes last, for the ordering trap `_dark_palette` records.
    """
    palette = QPalette(QColor(colours["button"]))
    for key, role in _AUTHORED_ROLES:
        palette.setColor(role, QColor(colours[key]))

    def mixed(start: str, end: str, amount: float) -> QColor:
        return blend(QColor(colours[start]), QColor(colours[end]), amount)

    disabled_text = mixed("text", "base", 0.5)
    # Qt 5.12+, as in `_dark_palette`.
    placeholder_role = getattr(QPalette, "PlaceholderText", None)
    if placeholder_role is not None:
        palette.setColor(placeholder_role, disabled_text)

    window_text = mixed("window_text", "window", 0.5)
    button_text = mixed("button_text", "button", 0.5)
    highlight = mixed("highlight", "window", 0.6)
    for role, colour in (
        (QPalette.WindowText, window_text),
        (QPalette.Text, disabled_text),
        (QPalette.ButtonText, button_text),
        (QPalette.Highlight, highlight),
        (QPalette.HighlightedText, disabled_text),
    ):
        palette.setColor(QPalette.Disabled, role, colour)
    return palette


_DIM_COLOURS = {
    "window": "#45484d",
    "window_text": "#e8e8e8",
    "base": "#37393d",
    "alternate_base": "#3f4246",
    "text": "#f0f0f0",
    "button": "#484c51",
    "button_text": "#f0f0f0",
    "highlight": "#4f86c6",
    "highlighted_text": "#ffffff",
    "tooltip_base": "#2b2d30",
    "tooltip_text": "#f0f0f0",
    "link": "#8ab4f8",
    "link_visited": "#c9a6f0",
}

_SILVER_COLOURS = {
    "window": "#d0d0d0",
    "window_text": "#101010",
    "base": "#e8e8e8",
    "alternate_base": "#dedede",
    "text": "#101010",
    "button": "#d8d8d8",
    "button_text": "#101010",
    "highlight": "#3b6ea5",
    "highlighted_text": "#ffffff",
    "tooltip_base": "#f0f0f0",
    "tooltip_text": "#101010",
    "link": "#0b4ea2",
    "link_visited": "#6a2a90",
}

_ASH_COLOURS = {
    "window": "#a8a8a8",
    "window_text": "#0a0a0a",
    "base": "#bdbdbd",
    "alternate_base": "#b3b3b3",
    "text": "#0a0a0a",
    "button": "#b0b0b0",
    "button_text": "#0a0a0a",
    "highlight": "#3d6a99",
    "highlighted_text": "#ffffff",
    "tooltip_base": "#d0d0d0",
    "tooltip_text": "#0a0a0a",
    "link": "#0b3d91",
    "link_visited": "#5a1f80",
}

# `button` sits below `window` because Fusion lightens a dark button when it
# paints one: `#5c5c5c` came out `#727272`, under 4.5:1 behind this text.
_GRAPHITE_COLOURS = {
    "window": "#555555",
    "window_text": "#f2f2f2",
    "base": "#474747",
    "alternate_base": "#4d4d4d",
    "text": "#f2f2f2",
    "button": "#4c4c4c",
    "button_text": "#f2f2f2",
    "highlight": "#4f7fae",
    "highlighted_text": "#ffffff",
    "tooltip_base": "#3a3a3a",
    "tooltip_text": "#f2f2f2",
    "link": "#a8c8f0",
    "link_visited": "#d0b8f0",
}

_CHARCOAL_COLOURS = {
    "window": "#262626",
    "window_text": "#e0e0e0",
    "base": "#1c1c1c",
    "alternate_base": "#222222",
    "text": "#e6e6e6",
    "button": "#2e2e2e",
    "button_text": "#e6e6e6",
    "highlight": "#3d6a99",
    "highlighted_text": "#ffffff",
    "tooltip_base": "#1c1c1c",
    "tooltip_text": "#e6e6e6",
    "link": "#6fa8dc",
    "link_visited": "#b39ddb",
}

# The blue family: Light, Silver, Ash and Graphite's lightness, the chrome
# tinted slightly toward blue. Each reuses its grey's neutral canvas.
_FROST_COLOURS = {
    "window": "#edf1f6",
    "window_text": "#101418",
    "base": "#fafcfe",
    "alternate_base": "#e9eef4",
    "text": "#101418",
    "button": "#e4eaf1",
    "button_text": "#101418",
    "highlight": "#3a72b0",
    "highlighted_text": "#ffffff",
    "tooltip_base": "#f6f8fb",
    "tooltip_text": "#101418",
    "link": "#0b4ea2",
    "link_visited": "#6a2a90",
}

_MIST_COLOURS = {
    "window": "#cfd7e1",
    "window_text": "#0e1218",
    "base": "#e7ecf2",
    "alternate_base": "#dbe2ea",
    "text": "#0e1218",
    "button": "#d6dde6",
    "button_text": "#0e1218",
    "highlight": "#3567a0",
    "highlighted_text": "#ffffff",
    "tooltip_base": "#eef2f7",
    "tooltip_text": "#0e1218",
    "link": "#0b4ea2",
    "link_visited": "#6a2a90",
}

# Every colour the midpoint of Silver's and Mist's: their lightness, half
# Mist's blue tint.
_HAZE_COLOURS = {
    "window": "#d0d4d9",
    "window_text": "#0f1114",
    "base": "#e8eaed",
    "alternate_base": "#dde0e4",
    "text": "#0f1114",
    "button": "#d7dbdf",
    "button_text": "#0f1114",
    "highlight": "#386ba3",
    "highlighted_text": "#ffffff",
    "tooltip_base": "#eff1f4",
    "tooltip_text": "#0f1114",
    "link": "#0b4ea2",
    "link_visited": "#6a2a90",
}

_SLATE_COLOURS = {
    "window": "#a4aebb",
    "window_text": "#080b10",
    "base": "#bac3ce",
    "alternate_base": "#afb9c5",
    "text": "#080b10",
    "button": "#acb6c2",
    "button_text": "#080b10",
    "highlight": "#345f8f",
    "highlighted_text": "#ffffff",
    "tooltip_base": "#cdd4dd",
    "tooltip_text": "#080b10",
    "link": "#0b3d91",
    "link_visited": "#5a1f80",
}

# `button` below `window` for the reason Graphite's is.
_STEEL_COLOURS = {
    "window": "#4f5864",
    "window_text": "#f2f4f7",
    "base": "#424a55",
    "alternate_base": "#48505b",
    "text": "#f2f4f7",
    "button": "#47505b",
    "button_text": "#f2f4f7",
    "highlight": "#4f7fae",
    "highlighted_text": "#ffffff",
    "tooltip_base": "#363d46",
    "tooltip_text": "#f2f4f7",
    "link": "#a8c8f0",
    "link_visited": "#d0b8f0",
}

_HIGH_CONTRAST_DARK_COLOURS = {
    "window": "#000000",
    "window_text": "#ffffff",
    "base": "#1c1c1c",
    "alternate_base": "#2a2a2a",
    "text": "#ffffff",
    "button": "#262626",
    "button_text": "#ffffff",
    "highlight": "#1aebff",
    "highlighted_text": "#000000",
    "tooltip_base": "#000000",
    "tooltip_text": "#ffff00",
    "link": "#ffff00",
    "link_visited": "#ffb3ff",
}

_HIGH_CONTRAST_LIGHT_COLOURS = {
    "window": "#ffffff",
    "window_text": "#000000",
    "base": "#ffffff",
    "alternate_base": "#ebebeb",
    "text": "#000000",
    "button": "#e6e6e6",
    "button_text": "#000000",
    "highlight": "#37006e",
    "highlighted_text": "#ffffff",
    "tooltip_base": "#ffffff",
    "tooltip_text": "#000000",
    "link": "#00009f",
    "link_visited": "#5a0080",
}

# Solarized colours: Ethan Schoonover's palette, ethanschoonover.com/solarized.
# Its blue and violet are nudged in lightness for links, which Help reads on Base.
# Solarized is MIT-licensed and carries this notice:
#
# Copyright (c) 2011 Ethan Schoonover
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the
# "Software"), to deal in the Software without restriction, including
# without limitation the rights to use, copy, modify, merge, publish,
# distribute, sublicense, and/or sell copies of the Software, and to permit
# persons to whom the Software is furnished to do so, subject to the
# following conditions:
#
# The above copyright notice and this permission notice shall be included
# in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
# OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN
# NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
# DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
# OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE
# USE OR OTHER DEALINGS IN THE SOFTWARE.
_SOLARIZED_LIGHT_COLOURS = {
    "window": "#eee8d5",
    "window_text": "#073642",
    "base": "#fdf6e3",
    "alternate_base": "#eee8d5",
    "text": "#073642",
    "button": "#eee8d5",
    "button_text": "#073642",
    "highlight": "#268bd2",
    "highlighted_text": "#fdf6e3",
    "tooltip_base": "#073642",
    "tooltip_text": "#eee8d5",
    "link": "#2074af",
    "link_visited": "#6166c0",
}

_SOLARIZED_DARK_COLOURS = {
    "window": "#073642",
    "window_text": "#93a1a1",
    "base": "#002b36",
    "alternate_base": "#073642",
    "text": "#93a1a1",
    "button": "#002b36",
    "button_text": "#eee8d5",
    "highlight": "#268bd2",
    "highlighted_text": "#fdf6e3",
    "tooltip_base": "#002b36",
    "tooltip_text": "#93a1a1",
    "link": "#2aa198",
    "link_visited": "#858ace",
}

# The program's own theme, picked by eye from Dark orange: surfaces near
# Charcoal's lightness with Dark orange's tint, warm cream text, warm links.
# The app icon takes its background, paint and letter colours from this theme.
_DAUBED_COLOURS = {
    "window": "#2c1e1b",
    "window_text": "#f8e4cf",
    "base": "#221612",
    "alternate_base": "#271b18",
    "text": "#f8e4cf",
    "button": "#332622",
    "button_text": "#f8e4cf",
    "highlight": "#ce5c3d",
    "highlighted_text": "#ffffff",
    "tooltip_base": "#201613",
    "tooltip_text": "#f8e4cf",
    "link": "#eabb79",
    "link_visited": "#f0a6b6",
}


# ----------------------------------------------------------------------
# Hue families: the blue ladder with its hue swapped, in OKLCH
# ----------------------------------------------------------------------
#
# Each blue colour is the neutral twin's OKLab lightness plus a small chroma
# at one hue, so a family in another hue keeps every colour's L and C and sets
# h. Links and the selected text stay as authored: Help reads links on Base,
# and a hue-matched link would sit near the selection colour. The numerics
# (matrices, the 1e-6 gamut tolerance, 30 bisection steps on chroma, the
# 8-bit rounding) are fixed: the tests pin every generated colour to the byte
# against an independent implementation of the same maths.


def _to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _from_linear(c: float) -> float:
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def hex_to_oklch(colour: str) -> tuple[float, float, float]:
    """`#rrggbb` as OKLCH: lightness, chroma, hue in degrees."""
    r, g, b = (_to_linear(int(colour[i : i + 2], 16) / 255) for i in (1, 3, 5))
    lc = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    mc = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    sc = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    lightness = 0.2104542553 * lc + 0.7936177850 * mc - 0.0040720468 * sc
    a = 1.9779984951 * lc - 2.4285922050 * mc + 0.4505937099 * sc
    bb = 0.0259040371 * lc + 0.7827717662 * mc - 0.8086757660 * sc
    return lightness, math.hypot(a, bb), math.degrees(math.atan2(bb, a)) % 360


def _oklch_to_linear_rgb(lightness: float, chroma: float, hue: float):
    a = chroma * math.cos(math.radians(hue))
    b = chroma * math.sin(math.radians(hue))
    lc = (lightness + 0.3963377774 * a + 0.2158037573 * b) ** 3
    mc = (lightness - 0.1055613458 * a - 0.0638541728 * b) ** 3
    sc = (lightness - 0.0894841775 * a - 1.2914855480 * b) ** 3
    return (
        4.0767416621 * lc - 3.3077115913 * mc + 0.2309699292 * sc,
        -1.2684380046 * lc + 2.6097574011 * mc - 0.3413193965 * sc,
        -0.0041960863 * lc - 0.7034186147 * mc + 1.7076147010 * sc,
    )


def oklch_to_hex(lightness: float, chroma: float, hue: float) -> str:
    """OKLCH as `#rrggbb`, out-of-gamut colours clipped by chroma alone so
    lightness and hue survive."""
    rgb = _oklch_to_linear_rgb(lightness, chroma, hue)
    if not all(-1e-6 <= v <= 1 + 1e-6 for v in rgb):
        low, high = 0.0, chroma
        for _ in range(30):
            middle = (low + high) / 2
            if all(0 <= v <= 1 for v in _oklch_to_linear_rgb(lightness, middle, hue)):
                low = middle
            else:
                high = middle
        rgb = _oklch_to_linear_rgb(lightness, low, hue)
    return "#" + "".join(f"{round(max(0, min(1, _from_linear(v))) * 255):02x}" for v in rgb)


_UNROTATED = frozenset({"link", "link_visited", "highlighted_text"})


def _rotated(colours: dict[str, str], hue: float) -> dict[str, str]:
    """`colours` at `hue`, every rotated key keeping its L and C."""
    out = {}
    for key, value in colours.items():
        if key in _UNROTATED:
            out[key] = value
        else:
            lightness, chroma, _ = hex_to_oklch(value)
            out[key] = oklch_to_hex(lightness, chroma, hue)
    return out


#: The neutral Dark theme's surfaces, the lightness the Dark step takes. A
#: literal because `_dark_palette()` needs a `QApplication`; a test pins it.
_DARK_SURFACES = {
    "window": "#353535",
    "base": "#2b2b2b",
    "alternate_base": "#313131",
    "button": "#353535",
    "tooltip_base": "#2b2b2b",
}


def _darkened(colours: dict[str, str]) -> dict[str, str]:
    """`colours` with each surface at the neutral Dark theme's lightness for
    that role, its own chroma and hue kept. Text, highlight and links stay."""
    out = dict(colours)
    for key, target in _DARK_SURFACES.items():
        _, chroma, hue = hex_to_oklch(colours[key])
        out[key] = oklch_to_hex(hex_to_oklch(target)[0], chroma, hue)
    return out


#: Historical app icon colour. The Dark family's selection keeps its lightness
#: and chroma; the current app icon uses the daubED theme's highlight instead.
_ICON_BLOB = "#ce5c3c"
_ICON_L, _ICON_C, _ = hex_to_oklch(_ICON_BLOB)


def _vivid(colours: dict[str, str]) -> dict[str, str]:
    """`colours` with the highlight at the icon's L and C, at the hue the
    (already rotated, 8-bit) highlight has."""
    hue = hex_to_oklch(colours["highlight"])[2]
    return {**colours, "highlight": oklch_to_hex(_ICON_L, _ICON_C, hue)}


#: The hue families beside blue: key, label, OKLCH hue in degrees. Orange is
#: the app icon's hue. One more row is one more family.
_HUES = (
    ("green", "green", 145.0),
    ("teal", "teal", 195.0),
    ("orange", "orange", 36.5),
    ("rose", "rose", 10.0),
    ("violet", "violet", 300.0),
)


@dataclass(frozen=True)
class _Step:
    key: str
    label: str
    template: dict[str, str]
    canvas: CanvasColours
    vivid: bool
    #: Colours replaced in a copy of the template before rotation: where a
    #: step-wide adjustment goes, never one hue by hand or a blue literal.
    overrides: dict[str, str]


#: Lightest first. The first four are the blue themes as authored.
_STEPS = (
    _Step("pale", "Pale", _FROST_COLOURS, LIGHT_CANVAS, False, {}),
    _Step("light", "Light", _MIST_COLOURS, LIGHT_CANVAS, False, {}),
    _Step("mid", "Mid", _SLATE_COLOURS, ASH_CANVAS, False, {}),
    _Step("dim", "Dim", _STEEL_COLOURS, GRAPHITE_CANVAS, False, {}),
    _Step("dark", "Dark", _darkened(_STEEL_COLOURS), DARK_CANVAS, True, {}),
)


def _step_colours(step: _Step, hue: float | None) -> dict[str, str]:
    """One step's colours at `hue`, `None` for blue as authored."""
    colours = {**step.template, **step.overrides}
    if hue is not None:
        colours = _rotated(colours, hue)
    return _vivid(colours) if step.vivid else colours


def _generated(step: _Step, hue_key: str, hue_label: str, hue: float | None) -> Theme:
    return Theme(
        name=f"{step.key}_{hue_key}",
        label=f"{step.label} {hue_label}",
        canvas=step.canvas,
        palette=partial(palette_from_colours, _step_colours(step, hue)),
    )


# ----------------------------------------------------------------------
# The registry
# ----------------------------------------------------------------------

SYSTEM = Theme(name="system", label="System", canvas=LIGHT_CANVAS, palette=None)
LIGHT = Theme(name="light", label="Light", canvas=LIGHT_CANVAS, palette=_light_palette)
DARK = Theme(name="dark", label="Dark", canvas=DARK_CANVAS, palette=_dark_palette)
DIM = Theme(
    name="dim",
    label="Dim",
    canvas=DARK_CANVAS,
    palette=partial(palette_from_colours, _DIM_COLOURS),
)
SILVER = Theme(
    name="silver",
    label="Silver",
    canvas=LIGHT_CANVAS,
    palette=partial(palette_from_colours, _SILVER_COLOURS),
)
ASH = Theme(
    name="ash",
    label="Ash",
    canvas=ASH_CANVAS,
    palette=partial(palette_from_colours, _ASH_COLOURS),
)
GRAPHITE = Theme(
    name="graphite",
    label="Graphite",
    canvas=GRAPHITE_CANVAS,
    palette=partial(palette_from_colours, _GRAPHITE_COLOURS),
)
CHARCOAL = Theme(
    name="charcoal",
    label="Charcoal",
    canvas=CHARCOAL_CANVAS,
    palette=partial(palette_from_colours, _CHARCOAL_COLOURS),
)
FROST = Theme(
    name="frost",
    label="Pale blue",
    canvas=LIGHT_CANVAS,
    palette=partial(palette_from_colours, _FROST_COLOURS),
)
MIST = Theme(
    name="mist",
    label="Light blue",
    canvas=LIGHT_CANVAS,
    palette=partial(palette_from_colours, _MIST_COLOURS),
)
HAZE = Theme(
    name="haze",
    label="Haze",
    canvas=LIGHT_CANVAS,
    palette=partial(palette_from_colours, _HAZE_COLOURS),
)
SLATE = Theme(
    name="slate",
    label="Mid blue",
    canvas=ASH_CANVAS,
    palette=partial(palette_from_colours, _SLATE_COLOURS),
)
STEEL = Theme(
    name="steel",
    label="Dim blue",
    canvas=GRAPHITE_CANVAS,
    palette=partial(palette_from_colours, _STEEL_COLOURS),
)
HIGH_CONTRAST_DARK = Theme(
    name="high_contrast_dark",
    label="High contrast dark",
    canvas=HIGH_CONTRAST_DARK_CANVAS,
    palette=partial(palette_from_colours, _HIGH_CONTRAST_DARK_COLOURS),
)
HIGH_CONTRAST_LIGHT = Theme(
    name="high_contrast_light",
    label="High contrast light",
    canvas=LIGHT_CANVAS,
    palette=partial(palette_from_colours, _HIGH_CONTRAST_LIGHT_COLOURS),
)
SOLARIZED_LIGHT = Theme(
    name="solarized_light",
    label="Solarized light",
    canvas=LIGHT_CANVAS,
    palette=partial(palette_from_colours, _SOLARIZED_LIGHT_COLOURS),
)
SOLARIZED_DARK = Theme(
    name="solarized_dark",
    label="Solarized dark",
    canvas=DARK_CANVAS,
    palette=partial(palette_from_colours, _SOLARIZED_DARK_COLOURS),
)
DAUBED = Theme(
    name="daubed",
    label="daubED",
    canvas=CHARCOAL_CANVAS,
    palette=partial(palette_from_colours, _DAUBED_COLOURS),
)

#: The Dark step on Steel, unrotated: the blue family's fifth step.
DARK_BLUE = _generated(_STEPS[4], "blue", "blue", None)


@dataclass(frozen=True)
class Family:
    """One row of the picker: `members` pairs each theme with the short text
    its cell shows, the full label living on the tooltip."""

    key: str
    label: str
    members: tuple[tuple[Theme, str], ...]


def _hue_family(key: str, label: str, themes: tuple[Theme, ...]) -> Family:
    return Family(key, label.capitalize(), tuple(zip(themes, (s.label for s in _STEPS))))


#: The picker's rows, top to bottom, each lightest first.
FAMILIES = (
    Family(
        "neutral",
        "Neutral",
        tuple(
            (theme, theme.label)
            for theme in (LIGHT, SILVER, ASH, GRAPHITE, DIM, DARK, CHARCOAL)
        ),
    ),
    _hue_family("blue", "blue", (FROST, MIST, SLATE, STEEL, DARK_BLUE)),
    *(
        _hue_family(key, label, tuple(_generated(step, key, label, hue) for step in _STEPS))
        for key, label, hue in _HUES
    ),
    Family(
        "special",
        "Special",
        (
            (SYSTEM, "System"),
            (HAZE, "Haze"),
            (HIGH_CONTRAST_DARK, "Contrast\ndark"),
            (HIGH_CONTRAST_LIGHT, "Contrast\nlight"),
            (SOLARIZED_LIGHT, "Solarized\nlight"),
            (SOLARIZED_DARK, "Solarized\ndark"),
            (DAUBED, "daubED"),
        ),
    ),
)

#: System first, as `DEFAULT`, then every row in picker order. Settings store
#: a name, never an index, so reordering is safe.
THEMES = (SYSTEM,) + tuple(
    theme for family in FAMILIES for theme, _ in family.members if theme is not SYSTEM
)
DEFAULT = SYSTEM
NAMES = tuple(theme.name for theme in THEMES)
BY_NAME = {theme.name: theme for theme in THEMES}

#: Marks an imported theme's name, stored in QSettings as `user:<file stem>`.
#: `settings.USER_WINDOW_THEME_PREFIX` repeats it, pinned by a test.
USER_PREFIX = "user:"

#: The imported themes by name, in list order, replaced whole by
#: `set_user_themes`.
_user_themes: dict[str, Theme] = {}

#: Holds the active theme's name on the `QApplication`, the same "state that
#: cannot outlive the object it describes" reasoning as `theme.py`'s
#: `_FONT_APPLIED_PROPERTY`.
_ACTIVE_NAME_PROPERTY = "daubedActiveTheme"


def set_user_themes(entries) -> None:
    """Replace the imported themes with `entries`, sorted case-folded by
    label. They list after the built-ins."""
    ordered = sorted(entries, key=lambda theme: (theme.label.casefold(), theme.name))
    _user_themes.clear()
    _user_themes.update((theme.name, theme) for theme in ordered)


def user_themes() -> tuple[Theme, ...]:
    """The imported themes, in list order."""
    return tuple(_user_themes.values())


def all_themes() -> tuple[Theme, ...]:
    """Every theme the picker offers: the built-ins, then the imported."""
    return THEMES + user_themes()


def is_known(name: str) -> bool:
    """Whether `name` is a built-in or a currently imported theme."""
    return name in BY_NAME or name in _user_themes


def by_name(name: str) -> Theme:
    """`name` resolved to a `Theme`, falling back to `DEFAULT` rather than
    raising: a hand-edited or future-version config naming an unknown theme,
    or a stored imported theme whose file has gone, must not stop the window
    building."""
    return BY_NAME.get(name) or _user_themes.get(name, DEFAULT)


def active_name() -> str:
    """The active theme's name, `DEFAULT.name` before anything has set one."""
    from PyQt5.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        return DEFAULT.name
    return app.property(_ACTIVE_NAME_PROPERTY) or DEFAULT.name


def active() -> Theme:
    """The active `Theme`, `DEFAULT` before anything has set one."""
    return by_name(active_name())


# ----------------------------------------------------------------------
# Theme files
# ----------------------------------------------------------------------


def contrast_ratio(one: QColor, other: QColor) -> float:
    """The WCAG 2 contrast ratio between two colours, 1.0 to 21.0."""

    def luminance(colour: QColor) -> float:
        def channel(value: int) -> float:
            c = value / 255
            return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

        return (
            0.2126 * channel(colour.red())
            + 0.7152 * channel(colour.green())
            + 0.0722 * channel(colour.blue())
        )

    lighter, darker = sorted((luminance(one), luminance(other)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


def colours_of(palette: QPalette) -> dict[str, str]:
    """The 13 authored colours of `palette`, as a theme file holds them."""
    return {
        key: palette.color(QPalette.Active, role).name() for key, role in _AUTHORED_ROLES
    }


def canvas_colours_of(canvas: CanvasColours) -> dict[str, str]:
    """The canvas colours a theme file holds. No alpha: that is a constant."""
    return {key: getattr(canvas, key).name() for key in theme_store.CANVAS_KEYS}


def fallback_theme(window: str) -> Theme:
    """Which built-in fills the gaps in a file: Dark if white reads better on
    `window` than black does, else Light. By contrast, not lightness: `#00e000`
    has HSL lightness 112 and would get Dark's pale text."""
    behind = QColor(window)
    white = contrast_ratio(QColor("#ffffff"), behind)
    black = contrast_ratio(QColor("#000000"), behind)
    return DARK if white > black else LIGHT


def canvas_from(colours: dict[str, str], fallback: CanvasColours) -> CanvasColours:
    """`fallback` with `colours` over it, each at the alpha its slot keeps."""
    alphas = {"pixel_grid": PIXEL_GRID_ALPHA, "extent_outline": EXTENT_OUTLINE_ALPHA}
    changes = {}
    for key, value in colours.items():
        colour = QColor(value)
        colour.setAlpha(alphas.get(key, 255))
        changes[key] = colour
    return replace(fallback, **changes)


def theme_from_file(file: theme_store.ThemeFile) -> Theme:
    """The `Theme` a file describes, its gaps filled. Needs a `QApplication`:
    filling reads Light's palette, which comes from a style."""
    fallback = fallback_theme(file.colours[theme_store.REQUIRED_COLOUR])
    colours = {**colours_of(fallback.palette()), **file.colours}
    return Theme(
        name=f"{USER_PREFIX}{file.stem}",
        label=display_name(file.name),
        canvas=canvas_from(file.canvas, fallback.canvas),
        palette=partial(palette_from_colours, colours),
    )


def filled_keys(file: theme_store.ThemeFile) -> tuple[str, ...]:
    """What a file left out, and `theme_from_file` therefore filled."""
    return tuple(key for key in theme_store.COLOUR_KEYS if key not in file.colours) + tuple(
        key for key in theme_store.CANVAS_KEYS if key not in file.canvas
    )


def display_name(name: str) -> str:
    """What a file's theme is listed as: `name`, unless a built-in already
    goes by that label, so a Custom cell never reads exactly as a built-in
    theme's full name.

    Applied on every load and before looking a name up, because the folder is
    documented: a copied Dark export must get the same name as an imported
    one, and re-importing one must replace it rather than add a second."""
    if name.casefold() in {theme.label.casefold() for theme in THEMES}:
        return f"{name} (imported)"
    return name


def read_folder() -> tuple[list[theme_store.ThemeFile], list[theme_store.ThemeLoadFailure]]:
    """The themes folder's files, each under its `display_name`, and what did
    not load. Touches no registry."""
    files, failures = theme_store.load_all(theme_store.theme_root())
    return [replace(file, name=display_name(file.name)) for file in files], failures


def load_user_themes() -> list[str]:
    """Rebuild the imported themes from the folder, returning one line for
    the session log per file that did not load and per thing skipped, capped
    per file: a folder file gets no import summary to say so.

    Keeps the active entry if its file has gone: dropping it leaves no cell
    in the theme grid checked and `active()` on `LIGHT_CANVAS` under that theme's palette."""
    files, failures = read_folder()
    loaded = [theme_from_file(file) for file in files]
    kept = _user_themes.get(active_name())
    if kept is not None and all(theme.name != kept.name for theme in loaded):
        loaded.append(kept)
    set_user_themes(loaded)
    lines = [f"Theme file {item.path} not loaded: {item.reason}" for item in failures]
    for file in files:
        lines += [
            f"Theme file {file.path}: {problem}"
            for problem in file.problems[:MAX_LOGGED_PROBLEMS]
        ]
    return lines


def low_contrast_notes(theme: Theme) -> list[str]:
    """One line per core text pair of `theme` under `LOW_CONTRAST_NOTE`."""
    palette = theme.palette()
    notes = []
    for label, text, behind in (
        ("Window text", QPalette.WindowText, QPalette.Window),
        ("Text", QPalette.Text, QPalette.Base),
        ("Button text", QPalette.ButtonText, QPalette.Button),
        ("Selected text", QPalette.HighlightedText, QPalette.Highlight),
        ("Tooltip text", QPalette.ToolTipText, QPalette.ToolTipBase),
    ):
        ratio = contrast_ratio(palette.color(text), palette.color(behind))
        if ratio < LOW_CONTRAST_NOTE:
            notes.append(f"{label}: {ratio:.2f}:1")
    return notes
