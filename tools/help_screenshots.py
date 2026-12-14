#!/usr/bin/env python3
"""Help screenshots: every image under `daubed/help/images/`, generated.

No help image is made by hand. Each one is a recipe below: an output name,
the page and section that show it, and a setup function that builds the
state to picture (a window, a dock, a dialog) and returns what to grab. A UI
change to something pictured is followed by regenerating that image, so a
picture never drifts from the program it describes.

Runs in-process under the real `xcb` platform against a throwaway Xvfb (the
same TCP display arrangement as `tools/xvfb_screenshot.py`, whose helper it
shares), because `offscreen` lays out and paints differently from a real
display. The look is pinned rather than inherited: the Light theme by name,
not the System default whose colours depend on the generating machine, with
`QT_QPA_PLATFORMTHEME` set to `generic` (unset, Qt picks one from the desktop
session), `QT_STYLE_OVERRIDE` and `QT_SCALE_FACTOR` cleared and a temporary
`XDG_CONFIG_HOME` and `XDG_DATA_HOME`, so no desktop setting, saved layout or
preset leaks in and nothing is written back. All of that is set in `main()`,
never at import: the test suite imports this module and runs every setup offscreen.

Every pictured document is drawn here (shapes, ramps and a generated
palette), so no shipped image carries a corpus file, a game palette or
anyone else's art.

Two kinds of picture go beyond a plain grab. An effect gallery (`GALLERIES`)
runs one test card through each operation a help section describes; its cell
pixels come from Qt-free functions, so the suite recomputes them and fails
when a gallery no longer matches its operations. A `Shot` with callouts gets a
numbered circle on each named control, which the help text lists in order.

Usage:
    .venv/bin/python tools/help_screenshots.py            # every image
    .venv/bin/python tools/help_screenshots.py --only 02-tools-mirror.png
    .venv/bin/python tools/help_screenshots.py --list
"""

from __future__ import annotations

import argparse
import colorsys
import os
import sys
import tempfile
from functools import partial
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Mapping, NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from daubed.core.document import Document  # noqa: E402
from daubed.core.geometry import Rect, Size  # noqa: E402
from daubed.core.layer import BlendMode, Layer, PixelKind  # noqa: E402
from daubed.core.palette import Palette  # noqa: E402

#: Where the help pages look for their images.
IMAGES_DIR = ROOT / "daubed" / "help" / "images"

#: Pinned by name: `themes.DEFAULT` is System, which looks like the desktop.
THEME = "light"

XVFB_DISPLAY_NUM = 96
#: Larger than the window, so a dialog opened beside it is on the screen too.
XVFB_GEOMETRY = "1600x1200x24"

#: How long the generator lets queued paints, layouts and thumbnail ticks run
#: before a grab. The offscreen tests pass 0 and only drain the queue.
SETTLE_MS = 150

#: Space kept around an image in a canvas crop, in screen pixels, so the
#: mirror line handles just outside the image stay in the picture.
CANVAS_MARGIN = 24
#: The mirror crop's margin, room for the line handles past each edge.
MIRROR_MARGIN = 40

#: The window width the options strip picture is taken at, so it wraps.
STRIP_WIDTH = 440

#: The Sprite Check dock's width in its picture, wide enough for a finding's whole row.
SPRITE_CHECK_DOCK_WIDTH = 380
#: ...and the window's size, small enough that the list has no empty tail
#: and the sprite sits close beside it.
SPRITE_CHECK_WINDOW_SIZE = (820, 600)
#: ...and its sprite's zoom, large enough that the marks read at a glance.
SPRITE_CHECK_ZOOM = 14.0


class Shot(NamedTuple):
    """What a recipe hands back: a widget (or a finished `QPixmap`), optionally
    the part of it (in its own coordinates) the picture is cropped to, and
    `(widget, number)` callouts painted over the grab."""

    widget: object
    rect: object = None
    callouts: tuple = ()

    def grab(self):
        from PyQt5.QtGui import QPixmap

        if isinstance(self.widget, QPixmap):
            if self.rect is not None or self.callouts:
                raise ValueError("a finished picture takes no crop and no callouts")
            return self.widget
        if self.rect is None:
            pixmap = self.widget.grab()
        # An empty rect would grab the whole widget, an uncropped picture with no error.
        elif self.rect.isEmpty():
            raise ValueError(f"crop missed the widget: {self.rect}")
        else:
            pixmap = self.widget.grab(self.rect)
        if self.callouts:
            paint_callouts(pixmap, self)
        return pixmap

    def grabbed_rect(self):
        """The grabbed area, in `widget`'s coordinates."""
        return self.widget.rect() if self.rect is None else self.rect

    def callout_rect(self, target):
        """`target`'s rect in `widget`'s coordinates."""
        from PyQt5.QtCore import QPoint, QRect

        return QRect(target.mapTo(self.widget, QPoint(0, 0)), target.size())


#: A callout's circle, in logical pixels.
CALLOUT_DIAMETER = 18


def paint_callouts(pixmap, shot: Shot) -> None:
    """Number each callout's widget on `pixmap`: a filled circle in the
    theme's highlight colour centred on the widget's top-left corner, kept
    inside the picture."""
    from PyQt5.QtCore import QRectF, Qt
    from PyQt5.QtGui import QFont, QPainter, QPalette, QPen
    from PyQt5.QtWidgets import QApplication

    palette = QApplication.palette()
    origin = shot.grabbed_rect().topLeft()
    radius = CALLOUT_DIAMETER / 2
    width = pixmap.width() / pixmap.devicePixelRatio()
    height = pixmap.height() / pixmap.devicePixelRatio()
    painter = QPainter(pixmap)
    try:
        painter.setRenderHint(QPainter.Antialiasing)
        font = QFont(QApplication.font())
        font.setBold(True)
        font.setPixelSize(11)
        painter.setFont(font)
        for target, number in shot.callouts:
            corner = shot.callout_rect(target).topLeft() - origin
            x = min(max(corner.x(), radius + 1), width - radius - 1)
            y = min(max(corner.y(), radius + 1), height - radius - 1)
            circle = QRectF(x - radius, y - radius, CALLOUT_DIAMETER, CALLOUT_DIAMETER)
            painter.setPen(QPen(palette.color(QPalette.Base), 2))
            painter.setBrush(palette.color(QPalette.Highlight))
            painter.drawEllipse(circle)
            painter.setPen(palette.color(QPalette.HighlightedText))
            painter.drawText(circle, Qt.AlignCenter, str(number))
    finally:
        painter.end()


class Recipe(NamedTuple):
    """One image: its file name under `IMAGES_DIR`, the page slug and `## `
    section slug that show it (`""` for the page's intro), and the setup."""

    name: str
    page: str
    section: str
    setup: Callable[["Studio"], Shot]


# ----------------------------------------------------------------------
# Synthetic content
# ----------------------------------------------------------------------

TRANSPARENT = 0
#: Ramps of 16 shades, dark to light: one hue per row of the 16x16 palette.
RAMP_LENGTH = 16
HUES = (0.0, 0.06, 0.11, 0.16, 0.25, 0.33, 0.42, 0.5, 0.56, 0.62, 0.7, 0.78, 0.86, 0.93)


def generated_palette() -> Palette:
    """A 256-entry palette of hue ramps, two grey ramps and a transparent 0.

    Built rather than borrowed: the light and cycle previews need exactly 256
    entries, and a game's palette is someone else's work.
    """
    entries = np.zeros((256, 4), dtype=np.uint8)
    entries[:, 3] = 255
    for row, hue in enumerate(HUES):
        for shade in range(RAMP_LENGTH):
            lightness = 0.08 + 0.84 * shade / (RAMP_LENGTH - 1)
            saturation = 0.85 - 0.35 * abs(lightness - 0.5)
            rgb = colorsys.hls_to_rgb(hue, lightness, saturation)
            entries[row * RAMP_LENGTH + shade, :3] = [round(c * 255) for c in rgb]
    for shade in range(2 * RAMP_LENGTH):
        grey = round(255 * shade / (2 * RAMP_LENGTH - 1))
        entries[len(HUES) * RAMP_LENGTH + shade, :3] = grey
    entries[TRANSPARENT] = (0, 0, 0, 0)
    return Palette(entries=entries, trns_length=1)


def ramp(row: int, shade: int) -> int:
    """The palette index of `shade` (0 darkest, 15 lightest) in hue row `row`."""
    return row * RAMP_LENGTH + max(0, min(RAMP_LENGTH - 1, shade))


def grey(shade: int) -> int:
    """The palette index of grey `shade`, 0 black to 31 white."""
    return len(HUES) * RAMP_LENGTH + max(0, min(2 * RAMP_LENGTH - 1, shade))


def _shaded_disc(pixels, cx, cy, radius, row, outline=None) -> None:
    """A lit sphere on hue ramp `row`, light from the upper left, with an
    optional outline index one pixel outside it."""
    height, width = pixels.shape
    ys, xs = np.mgrid[0:height, 0:width]
    dx, dy = xs + 0.5 - cx, ys + 0.5 - cy
    distance = np.hypot(dx, dy)
    inside = distance <= radius
    if outline is not None:
        pixels[(distance <= radius + 1) & ~inside] = outline
    depth = np.sqrt(np.clip(1 - (distance / radius) ** 2, 0, 1))
    light = (-dx * 0.55 - dy * 0.65) / radius + depth * 0.55
    shades = np.clip(np.round(3 + light * 9), 1, RAMP_LENGTH - 2).astype(int)
    pixels[inside] = row * RAMP_LENGTH + shades[inside]


def sprite_pixels(size: int = 64) -> np.ndarray:
    """A small sprite: a green orb on a stone plinth, with a highlight."""
    pixels = np.full((size, size), TRANSPARENT, dtype=np.uint8)
    unit = size / 64
    top, bottom = round(44 * unit), round(58 * unit)
    left, right = round(14 * unit), round(50 * unit)
    for y in range(top, bottom):
        shade = 20 - (y - top) * 12 // max(1, bottom - top)
        pixels[y, left:right] = grey(shade)
        pixels[y, left] = pixels[y, right - 1] = grey(4)
    pixels[top, left:right] = grey(26)
    pixels[bottom - 1, left:right] = grey(3)
    _shaded_disc(pixels, 32 * unit, 26 * unit, 18 * unit, row=5, outline=ramp(5, 0))
    highlight = round(18 * unit), round(17 * unit)
    pixels[highlight[1] : highlight[1] + 2, highlight[0] : highlight[0] + 3] = ramp(5, 15)
    return pixels


def indexed_document(pixels: np.ndarray, *, name: str = "Background") -> Document:
    height, width = pixels.shape
    return Document(
        size=Size(width, height),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name=name)],
        palette=generated_palette(),
    )


def sprite_document(size: int = 64) -> Document:
    return indexed_document(sprite_pixels(size))


def blank_document(width: int, height: int, fill: int) -> Document:
    return indexed_document(np.full((height, width), fill, dtype=np.uint8))


def brick_pixels(width: int = 32, height: int = 32) -> np.ndarray:
    """A brick wall that tiles seamlessly at its own size: rows of bricks
    offset by half a brick, mortar lines on the tile's edges wrapping."""
    pixels = np.empty((height, width), dtype=np.uint8)
    brick_w, brick_h = width // 2, height // 4
    for y in range(height):
        course = y // brick_h
        offset = (brick_w // 2) * (course % 2)
        for x in range(width):
            local_x, local_y = (x + offset) % brick_w, y % brick_h
            if local_y == brick_h - 1 or local_x == brick_w - 1:
                pixels[y, x] = grey(9)
            else:
                shade = 6 + ((x * 7 + y * 13 + course * 5) % 5)
                if local_y == 0:
                    shade += 3
                pixels[y, x] = ramp(1, shade)
    return pixels


def layered_document() -> Document:
    """Three truecolour layers: a sky gradient, hills and a sun."""
    width, height = 96, 64
    ys, xs = np.mgrid[0:height, 0:width]
    sky = np.zeros((height, width, 4), dtype=np.uint8)
    t = ys / (height - 1)
    sky[..., 0] = np.round(90 + 120 * t)
    sky[..., 1] = np.round(150 + 70 * t)
    sky[..., 2] = np.round(235 - 20 * t)
    sky[..., 3] = 255
    hills = np.zeros_like(sky)
    ridge = 44 + 6 * np.sin(xs / 9.0) + 3 * np.sin(xs / 4.0 + 1.0)
    ground = ys >= ridge
    hills[ground] = (70, 140, 60, 255)
    hills[ground & (ys < ridge + 2)] = (120, 190, 90, 255)
    sun = np.zeros_like(sky)
    disc = np.hypot(xs - 70, ys - 18) <= 9
    sun[disc] = (255, 214, 90, 255)
    return Document(
        size=Size(width, height),
        kind=PixelKind.RGBA8,
        layers=[
            Layer(pixels=sky, name="Sky", locked=True),
            Layer(pixels=hills, name="Hills"),
            Layer(pixels=sun, name="Sun", opacity=0.85, blend_mode=BlendMode.SCREEN),
        ],
        active_index=2,
    )


def colourful_rgba_document() -> Document:
    """A truecolour hue wheel, for the dialogs that work on colour."""
    size = 64
    ys, xs = np.mgrid[0:size, 0:size]
    dx, dy = xs + 0.5 - size / 2, ys + 0.5 - size / 2
    hue = (np.arctan2(dy, dx) / (2 * np.pi)) % 1.0
    value = np.clip(np.hypot(dx, dy) / (size / 2), 0, 1)
    pixels = np.zeros((size, size, 4), dtype=np.uint8)
    for y in range(size):
        for x in range(size):
            r, g, b = colorsys.hsv_to_rgb(hue[y, x], value[y, x], 0.95)
            pixels[y, x] = (round(r * 255), round(g * 255), round(b * 255), 255)
    return Document(
        size=Size(size, size),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="Background")],
    )


# ----------------------------------------------------------------------
# Effect galleries: one test card through each operation of a section
# ----------------------------------------------------------------------

#: The test card's side, in image pixels.
CARD_SIZE = 48
#: Each card pixel is drawn this many screen pixels wide, nearest-neighbour.
CELL_SCALE = 2
CELL_SIZE = CARD_SIZE * CELL_SCALE
GALLERY_GUTTER = 4
#: Room under each cell for its label: two lines of the theme's font one
#: point smaller, the size at which "Auto Level and Midtones" takes two.
#: A label that still needs three shrinks the gallery's labels, down to a floor.
LABEL_HEIGHT = 34
LABEL_POINT_STEP = -1
MIN_LABEL_POINTS = 7
MAX_COLUMNS = 4
MAX_CELLS = 16
#: The two greys transparency is shown over, in cell pixels per square.
CHECKER = ((204, 204, 204), (160, 160, 160))
CHECKER_SQUARE = 8
#: A cell's op name for the untouched card.
ORIGINAL = ""

#: Card kinds: the plain card, a dull one (squeezed tones and a warm cast,
#: which the automatic tone commands have something to correct), a noisy one
#: (grain and specks for the noise filters), one with partial alpha (a hue
#: band fading in, half-clear blue blocks) and an indexed twin.
CARD_KINDS = ("colour", "dull", "noisy", "alpha", "indexed")


def _card_layout() -> tuple[np.ndarray, np.ndarray]:
    """The card's regions as `(region, t)`: region 0 transparent, 1 hue band,
    2 grey ramp, 3 the orb sprite, 4 and 5 the two colours of a block pattern
    with 6 its diagonal stroke; `t` runs 0..1 along a band or ramp."""
    size = CARD_SIZE
    region = np.zeros((size, size), dtype=np.uint8)
    t = np.zeros((size, size))
    xs = np.arange(size) / (size - 1)
    region[0:12] = 1
    t[0:12] = xs
    region[12:18] = 2
    t[12:18] = xs
    sprite = sprite_pixels(30)
    region[18:48, 0:30][sprite != TRANSPARENT] = 3
    ys, bx = np.mgrid[18:48, 30:48]
    blocks = np.where(((ys // 5) + (bx // 6)) % 2 == 0, 4, 5).astype(np.uint8)
    blocks[np.abs((ys - 18) - (bx - 30) * 30 / 18) < 1.2] = 6
    region[18:48, 30:48] = blocks
    return region, t


def _hash01(shape, salt: int) -> np.ndarray:
    """A fixed pseudo-random value in [0, 1) per pixel. Hashed by hand rather
    than drawn from numpy's generators, whose streams may change between releases."""
    ys, xs = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.uint64)
    h = ys * np.uint64(374761393) + xs * np.uint64(668265263) + np.uint64(salt * 2246822519)
    h &= np.uint64(0xFFFFFFFF)
    h = ((h ^ (h >> np.uint64(13))) * np.uint64(1274126177)) & np.uint64(0xFFFFFFFF)
    h ^= h >> np.uint64(16)
    return h.astype(np.float64) / 2**32


def card_indices() -> np.ndarray:
    """The indexed card on `generated_palette()`."""
    region, t = _card_layout()
    pixels = np.full(region.shape, TRANSPARENT, dtype=np.uint8)
    band = region == 1
    pixels[band] = [ramp(round(v * (len(HUES) - 1)), 8) for v in t[band]]
    ramp_area = region == 2
    pixels[ramp_area] = [grey(round(v * (2 * RAMP_LENGTH - 1))) for v in t[ramp_area]]
    sprite = sprite_pixels(30)
    pixels[18:48, 0:30] = np.where(sprite != TRANSPARENT, sprite, pixels[18:48, 0:30])
    pixels[region == 4] = ramp(0, 7)
    pixels[region == 5] = ramp(9, 5)
    pixels[region == 6] = grey(31)
    return pixels


def card_rgba(kind: str = "colour") -> np.ndarray:
    """The truecolour card of `kind` (any of `CARD_KINDS` but indexed) as
    (h, w, 4) uint8: a smooth hue band and grey ramp where the indexed card
    steps, the same sprite and blocks."""
    if kind not in CARD_KINDS or kind == "indexed":
        raise ValueError(f"no truecolour card {kind!r}")
    region, t = _card_layout()
    rgba = np.zeros(region.shape + (4,), dtype=np.float64)
    band = region == 1
    rgba[band, :3] = [colorsys.hsv_to_rgb(v * 0.92, 0.85, 0.95) for v in t[band]]
    rgba[region == 2, :3] = t[region == 2][:, None]
    entries = generated_palette().entries.astype(np.float64) / 255
    sprite = sprite_pixels(30)
    rgba[18:48, 0:30][sprite != TRANSPARENT] = entries[sprite[sprite != TRANSPARENT]]
    rgba[region == 4, :3] = (0.86, 0.22, 0.18)
    rgba[region == 5, :3] = (0.2, 0.42, 0.85)
    rgba[region == 6, :3] = 1.0
    rgba[region != 0, 3] = 1.0
    rgba[..., :3] *= 255
    opaque = region != 0
    if kind == "dull":
        rgba[..., :3] = 70 + rgba[..., :3] * 0.5 + np.array([16, 4, -14])
    elif kind == "noisy":
        # Grain on the smooth parts, clean single-pixel specks on the flat blocks:
        # Despeckle only takes islands of one exact colour, which grain never leaves.
        grain = np.isin(region, (1, 2, 3))
        for channel in range(3):
            offsets = np.floor(_hash01(region.shape, channel) * 45) - 22
            rgba[..., channel] += np.where(grain, offsets, 0)
        # Only where all eight neighbours share the block's colour, off seams
        # and the stroke, so Despeckle's boundary vote can take every speck.
        padded = np.pad(region, 1, mode="edge")
        interior = np.ones(region.shape, dtype=bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                shifted = padded[1 + dy : 1 + dy + CARD_SIZE, 1 + dx : 1 + dx + CARD_SIZE]
                interior &= shifted == region
        specks = np.isin(region, (4, 5)) & interior & (_hash01(region.shape, 3) < 0.2)
        rgba[specks, :3] = np.where(_hash01(region.shape, 4)[specks] < 0.5, 0.0, 255.0)[:, None]
    elif kind == "alpha":
        rgba[band, 3] = 0.15 + 0.85 * t[band]
        rgba[region == 5, 3] = 0.5
    rgba[..., 3] *= 255
    rgba[~opaque] = 0
    return np.clip(np.round(rgba), 0, 255).astype(np.uint8)


def card_document(kind: str) -> Document:
    if kind == "indexed":
        return indexed_document(card_indices())
    return Document(
        size=Size(CARD_SIZE, CARD_SIZE),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=card_rgba(kind), name="Background")],
    )


def _flat_rgba(document: Document) -> np.ndarray:
    from daubed.core.document import save_flatten

    flat = save_flatten(document)
    if document.kind is PixelKind.INDEX8:
        return document.palette.entries[flat]
    return flat


def gallery_cell(op_name: str, values, card: str) -> np.ndarray:
    """One cell's pixels, (CELL_SIZE, CELL_SIZE, 3) uint8: the `card`
    through operation `op_name` (`ORIGINAL` for none) run as a macro step
    holding `values` would run it, flattened over the checker and scaled up.
    Qt-free, so a test can recompute what a shipped gallery should show. An
    operation that changes nothing raises: its cell would only repeat Original."""
    from daubed.core.progress import NULL_PROGRESS
    from daubed.ops import OPERATIONS
    from daubed.ops.macro import Macro, MacroStep, prepare
    from daubed.ops.provenance import apply_tagged

    document = card_document(card)
    if op_name != ORIGINAL:
        step = MacroStep(operation=op_name, values=dict(values))
        prepared, _index, reason = prepare(
            Macro(name="gallery", title=op_name, steps=(step,)), OPERATIONS
        )
        if prepared is None:
            raise ValueError(f"{op_name}: {reason}")
        operation, resolved = prepared[0]
        availability = operation.can_run(document, resolved)
        if not availability.enabled:
            raise ValueError(f"{op_name} cannot run on the {card} card: {availability.reason}")
        if not apply_tagged(operation, document, dict(resolved), NULL_PROGRESS):
            raise ValueError(f"{op_name} changes nothing on the {card} card at {dict(values)}")
    rgba = _flat_rgba(document).astype(np.float64)
    rgba = rgba.repeat(CELL_SCALE, axis=0).repeat(CELL_SCALE, axis=1)
    ys, xs = np.mgrid[0:CELL_SIZE, 0:CELL_SIZE]
    squares = ((ys // CHECKER_SQUARE) + (xs // CHECKER_SQUARE)) % 2
    backing = np.array(CHECKER, dtype=np.float64)[squares]
    alpha = rgba[..., 3:] / 255
    out = rgba[..., :3] * alpha + backing * (1 - alpha)
    return np.round(out).astype(np.uint8)


def gallery_columns(count: int, columns: int = MAX_COLUMNS) -> int:
    return max(1, min(columns, count))


def gallery_cells(count: int, columns: int = MAX_COLUMNS) -> list[tuple[int, int]]:
    """The top-left corner of each of `count` cells, row by row."""
    columns = gallery_columns(count, columns)
    pitch_x = CELL_SIZE + GALLERY_GUTTER
    pitch_y = CELL_SIZE + LABEL_HEIGHT + GALLERY_GUTTER
    return [
        (GALLERY_GUTTER + (i % columns) * pitch_x, GALLERY_GUTTER + (i // columns) * pitch_y)
        for i in range(count)
    ]


def gallery_size(count: int, columns: int = MAX_COLUMNS) -> tuple[int, int]:
    columns = gallery_columns(count, columns)
    rows = -(-count // columns)
    return (
        GALLERY_GUTTER + columns * (CELL_SIZE + GALLERY_GUTTER),
        GALLERY_GUTTER + rows * (CELL_SIZE + LABEL_HEIGHT + GALLERY_GUTTER),
    )


class Cell(NamedTuple):
    """One gallery cell: an operation and its showcase values, run as a
    macro step holding them (a seeded operation names its `seed`)."""

    op: str
    values: Mapping = MappingProxyType({})


class Gallery(NamedTuple):
    """An effect gallery: `cells` are the section's entries in the order it
    describes them; an "Original" cell goes first."""

    name: str
    page: str
    section: str
    card: str
    cells: tuple[Cell, ...]
    columns: int = MAX_COLUMNS

    def all_cells(self) -> tuple[Cell, ...]:
        return (Cell(ORIGINAL),) + self.cells


def cell_label(op_name: str) -> str:
    from daubed.ops import OPERATIONS

    if op_name == ORIGINAL:
        return "Original"
    return OPERATIONS[op_name].title.rstrip(".").strip()


def gallery_shot(gallery: Gallery, studio: "Studio") -> Shot:
    """Paint `gallery`'s cells and labels on the theme's window colour."""
    from PyQt5.QtCore import QRect, Qt
    from PyQt5.QtGui import QFont, QFontMetrics, QImage, QPainter, QPalette, QPixmap
    from PyQt5.QtWidgets import QApplication

    cells = gallery.all_cells()
    width, height = gallery_size(len(cells), gallery.columns)
    canvas = QImage(width, height, QImage.Format_RGB32)
    palette = QApplication.palette()
    canvas.fill(palette.color(QPalette.Window))
    flags = Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap
    corners = gallery_cells(len(cells), gallery.columns)
    rects = [
        QRect(
            x - GALLERY_GUTTER // 2, y + CELL_SIZE + 1, CELL_SIZE + GALLERY_GUTTER, LABEL_HEIGHT - 1
        )
        for x, y in corners
    ]
    labels = [cell_label(cell.op) for cell in cells]
    font = QFont(QApplication.font())
    size = font.pointSizeF() + LABEL_POINT_STEP

    def fits(rect, text) -> bool:
        needed = QFontMetrics(font).boundingRect(rect, flags, text)
        return needed.height() <= rect.height() and needed.width() <= rect.width()

    # One size for every label, the largest at which each takes two lines at most.
    while True:
        font.setPointSizeF(size)
        if all(fits(rect, text) for rect, text in zip(rects, labels)):
            break
        size -= 0.5
        if size < MIN_LABEL_POINTS:
            raise ValueError(f"{gallery.name}: a label does not fit its cell")
    painter = QPainter(canvas)
    try:
        painter.setFont(font)
        painter.setPen(palette.color(QPalette.WindowText))
        for cell, (x, y), rect, text in zip(cells, corners, rects, labels):
            pixels = np.ascontiguousarray(gallery_cell(cell.op, cell.values, gallery.card))
            image = QImage(pixels.data, CELL_SIZE, CELL_SIZE, 3 * CELL_SIZE, QImage.Format_RGB888)
            painter.drawImage(x, y, image.copy())
            painter.drawText(rect, flags, text)
    finally:
        painter.end()
    return Shot(QPixmap.fromImage(canvas))


#: Operations no gallery pictures, each with the reason.
GALLERY_EXCLUDED: dict[str, str] = {
    "apply_colormap": "remaps palette indices, so the truecolour card refuses it, and a "
    "light level of the generated palette is not what its entry shows",
    "apply_translation": "remaps palette indices and needs a translation typed in",
    "frame_gradient_map": "an animation operation: frames, not a still",
    "frame_hue_shift": "an animation operation: frames, not a still",
    "frame_jitter": "an animation operation: frames, not a still",
    "smart_fill": "fills a selection, and a gallery cell has none",
    "quantize": "needs the palette a converted image used to have; the card never had one",
    "match_colours": "needs a second image or layer as its source",
    "antialias": "its entry is about a tool default, on the tools page",
    "bleed_edges": "changes only the colour under fully transparent pixels, which a "
    "flattened cell cannot show",
    # Each "Colour, continued" section holds only two operation entries,
    # under the three a gallery needs.
    "shift_to_target": "its section has too few entries for a gallery",
    "metallize": "its section has too few entries for a gallery",
    "hue_saturation": "its section has too few entries for a gallery",
    "invert": "its section has too few entries for a gallery",
}

GALLERIES: tuple[Gallery, ...] = (
    Gallery(
        "09-whole-image-tone.png",
        "09-changing-the-whole-image",
        "tone",
        "dull",
        (
            Cell("brightness_contrast", {"brightness": 15, "contrast": 45}),
            Cell("curves", {"curve": {"mode": "rgb", "style": "spline", "channels": {
                "red": ((0, 0), (64, 30), (192, 225), (255, 255)),
                "green": ((0, 0), (64, 30), (192, 225), (255, 255)),
                "blue": ((0, 0), (64, 30), (192, 225), (255, 255)),
            }}}),
            Cell("levels", {"rgb_in_black": 70, "rgb_in_white": 200}),
            Cell("exposure", {"exposure": 1.0}),
            Cell("shadows_highlights", {"shadows": 100, "highlights": -100}),
            Cell("auto_level"),
            Cell("auto_level_midtones"),
            Cell("auto_contrast"),
            Cell("posterize", {"red": 3, "green": 3, "blue": 3}),
            Cell("threshold", {"cutoff": 150}),
        ),
    ),
    Gallery(
        "09-whole-image-noise.png",
        "09-changing-the-whole-image",
        "noise",
        "noisy",
        (
            Cell("despeckle", {"max_area": 3}),
            Cell("median", {"radius": 1}),
            Cell("simplify_regions", {"levels": 6, "min_area": 8}),
            Cell("reduce_noise", {"strength": 90, "colour_noise": 90}),
        ),
        columns=3,
    ),
    Gallery(
        "09-whole-image-alpha.png",
        "09-changing-the-whole-image",
        "alpha",
        "alpha",
        (
            Cell("luma_alpha"),
            Cell("set_alpha_max"),
            Cell("alpha_threshold", {"threshold": 160}),
            Cell("colour_key", {"key_colour": (219, 56, 46, 255), "tolerance": 10}),
            Cell("colour_to_alpha", {"key_colour": (255, 255, 255, 255)}),
            Cell("remove_background"),
        ),
    ),
    Gallery(
        "09-whole-image-colour.png",
        "09-changing-the-whole-image",
        "colour",
        "dull",
        (
            Cell("channel_mixer", {"red_red": 0, "red_blue": 100, "blue_red": 100, "blue_blue": 0}),
            Cell("vibrance", {"amount": 100}),
            Cell("white_balance", {"temperature": -60}),
            Cell("color_balance", {"cyan_red": -60, "yellow_blue": 60}),
            Cell("gradient_map", {"gradient": (
                (0, (20, 10, 60)), (128, (200, 60, 40)), (255, (255, 240, 160)),
            )}),
        ),
        columns=3,
    ),
    Gallery(
        "09-whole-image-blur.png",
        "09-changing-the-whole-image",
        "blur-and-sharpen",
        "noisy",
        (
            Cell("blur", {"radius": 2}),
            Cell("box_blur", {"radius": 2}),
            Cell("local_contrast", {"amount": 100, "radius": 8}),
            Cell("motion_blur", {"distance": 10, "angle": 0}),
            Cell("radial_blur", {"angle": 30}),
            Cell("sharpen", {"radius": 2, "amount": 300}),
            Cell("surface_blur", {"radius": 3, "threshold": 30}),
            Cell("zoom_blur", {"amount": 20}),
        ),
        columns=3,
    ),
    Gallery(
        "09-whole-image-distort.png",
        "09-changing-the-whole-image",
        "distort",
        "colour",
        (
            Cell("perspective_3d", {"tilt_x": 55}),
            Cell("dents", {"scale": 16, "strength": 6, "seed": 1}),
            Cell("frosted_glass", {"radius": 2, "seed": 1}),
            Cell("jitter", {"amount": 3, "seed": 1}),
            Cell("kaleidoscope", {"segments": 6}),
            Cell("polar_coordinates"),
            Cell("sine_wave", {"amplitude_x": 4, "wavelength_x": 24}),
            Cell("skew", {"angle_x": 20}),
            Cell("swirl", {"angle": 180}),
            Cell("twist", {"angle": 90}),
        ),
    ),
    Gallery(
        "09-whole-image-distort-continued.png",
        "09-changing-the-whole-image",
        "distort-continued",
        "colour",
        (
            Cell("vanishing_point"),
            Cell("wobble", {"amplitude": 3, "wavelength": 12}),
            Cell("panel_shift", {"mode": "slices", "max_thickness": 8, "max_shift": 6, "seed": 1}),
            Cell("rgb_split", {"red_shift": 3, "blue_shift": -3}),
        ),
    ),
    Gallery(
        "09-whole-image-edges.png",
        "09-changing-the-whole-image",
        "edges",
        "colour",
        (
            Cell("drop_shadow", {"distance": 4, "shadow_radius": 2}),
            Cell("edge_detection"),
            Cell("feather", {"radius": 4}),
            Cell("glow", {"radius": 4, "brightness": 40}),
            Cell("morphology", {"mode": "erode", "width": 3, "height": 3}),
            Cell("outline", {"thickness": 2, "outline_colour": (230, 40, 200, 255)}),
        ),
        columns=3,
    ),
    Gallery(
        "09-whole-image-render.png",
        "09-changing-the-whole-image",
        "render",
        "colour",
        (
            Cell("grid", {"cell_width": 12, "cell_height": 12}),
            Cell("checkerboard"),
            Cell("stripes", {
                "angle": 45, "colour_a": (40, 60, 160, 255), "colour_b": (240, 200, 60, 255),
            }),
            Cell("maze", {"cell_size": 6, "seed": 1}),
        ),
        columns=3,
    ),
    Gallery(
        "09-whole-image-stylize.png",
        "09-changing-the-whole-image",
        "stylize",
        "colour",
        (
            Cell("crystallize", {"cell_size": 6, "seed": 1}),
            Cell("dither", {"levels": 2}),
            Cell("emboss"),
            Cell("bevel", {"width": 4}),
            Cell("extremes_gradient"),
            Cell("oil_paint", {"radius": 3}),
            Cell("pastel", {"seed": 1}),
            Cell("pixelate", {"cell_size": 4}),
            Cell("vignette", {"amount": -100}),
        ),
    ),
    Gallery(
        "09-whole-image-texture.png",
        "09-changing-the-whole-image",
        "texture",
        "colour",
        (
            Cell("seamless", {"band": 12}),
            Cell("normal_map"),
            Cell("relight", {"old_angle": 225, "new_angle": 45, "strength": 200, "width": 8}),
        ),
    ),
    Gallery(
        "03-indexed-recolouring.png",
        "03-indexed-images-and-palettes",
        "the-four-recolouring-adjustments",
        "colour",
        (
            Cell("colorize", {"hue": 200, "saturation": 60}),
            Cell("tint", {"colour": (255, 160, 64, 255), "amount": 50}),
            Cell("black_and_white"),
            Cell("black_and_white_mix", {"reds": 80, "blues": -60}),
            Cell("sepia"),
        ),
        columns=3,
    ),
    Gallery(
        "03-indexed-index-effects.png",
        "03-indexed-images-and-palettes",
        "effects-that-write-indices-directly",
        "indexed",
        (
            Cell("clouds", {"seed": 1}),
            Cell("noise", {"intensity": 60, "seed": 1}),
            Cell("scatter", {"density": 20, "seed": 1}),
        ),
    ),
)


# ----------------------------------------------------------------------
# The studio: building and tearing down what a recipe pictures
# ----------------------------------------------------------------------


class Studio:
    """Builds the windows a recipe pictures, themed and settled, and
    destroys them afterwards. One per recipe."""

    def __init__(self, app, *, settle_ms: int = SETTLE_MS) -> None:
        self.app = app
        self.settle_ms = settle_ms
        self._owned: list = []
        self._cleanups: list[Callable[[], None]] = []

    def own(self, widget):
        """Destroy `widget` with the studio; returns it."""
        self._owned.append(widget)
        return widget

    def on_dispose(self, cleanup: Callable[[], None]) -> None:
        """Run `cleanup` after the widgets go, as a registered addon's removal."""
        self._cleanups.append(cleanup)

    def settle(self) -> None:
        from PyQt5.QtTest import QTest

        for _ in range(3):
            self.app.processEvents()
        if self.settle_ms:
            QTest.qWait(self.settle_ms)

    def window(self, document: Document | None = None):
        """A shown `MainWindow` at its default size, on the pinned theme,
        holding `document` if one is given."""
        from daubed.ui.main_window import MainWindow

        window = self.own(MainWindow())
        window.show()
        # After building: a window with no settings applies System as it builds.
        # The window's own switch also re-inks its icons, which a bare palette change does not.
        window._apply_window_theme(THEME)
        if document is not None:
            window._adopt_document(document, None, append=True)
        self.settle()
        return window

    def dispose(self) -> None:
        """Destroy every owned widget without closing it: a close would ask
        about the edited documents, and nothing here is worth saving."""
        from PyQt5.QtCore import QEvent

        for widget in reversed(self._owned):
            widget.hide()
            widget.deleteLater()
        self._owned.clear()
        self.app.sendPostedEvents(None, QEvent.DeferredDelete)
        while self._cleanups:
            self._cleanups.pop()()


# ----------------------------------------------------------------------
# Driving the canvas
# ----------------------------------------------------------------------


def _set_zoom(canvas, scale: float) -> None:
    from daubed.render.viewport import ZOOM_STEPS

    canvas.set_zoom_index(ZOOM_STEPS.index(scale))


def _view_point(canvas, x: float, y: float):
    """The viewport point over image pixel `(x, y)`'s centre."""
    from PyQt5.QtCore import QPointF

    return canvas.mapFromScene(QPointF(x + 0.5, y + 0.5))


def _mouse(canvas, kind, point, button, buttons, modifiers=None) -> None:
    """Hand the canvas a synthetic mouse event directly. Never `QTest`:
    nothing here can leave a button or a modifier held for whatever runs next."""
    from PyQt5.QtCore import QEvent, QPointF, Qt
    from PyQt5.QtGui import QMouseEvent

    modifiers = Qt.NoModifier if modifiers is None else modifiers
    event = QMouseEvent(kind, QPointF(point), button, buttons, modifiers)
    handler = {
        QEvent.MouseButtonPress: canvas.mousePressEvent,
        QEvent.MouseMove: canvas.mouseMoveEvent,
        QEvent.MouseButtonRelease: canvas.mouseReleaseEvent,
    }[kind]
    handler(event)


def drag(canvas, points, *, steps: int = 6) -> None:
    """Press at the first image point, move through the rest in `steps`
    increments per leg, release at the last."""
    from PyQt5.QtCore import QEvent, Qt

    left = Qt.LeftButton
    _mouse(canvas, QEvent.MouseButtonPress, _view_point(canvas, *points[0]), left, left)
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        for step in range(1, steps + 1):
            t = step / steps
            point = _view_point(canvas, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
            _mouse(canvas, QEvent.MouseMove, point, Qt.NoButton, left)
    _mouse(canvas, QEvent.MouseButtonRelease, _view_point(canvas, *points[-1]), left, Qt.NoButton)


def click(canvas, x: float, y: float, modifiers=None) -> None:
    from PyQt5.QtCore import QEvent, Qt

    left = Qt.LeftButton
    point = _view_point(canvas, x, y)
    _mouse(canvas, QEvent.MouseButtonPress, point, left, left, modifiers)
    _mouse(canvas, QEvent.MouseButtonRelease, point, left, Qt.NoButton, modifiers)


def hover(canvas, x: float, y: float) -> None:
    from PyQt5.QtCore import QEvent, Qt

    _mouse(canvas, QEvent.MouseMove, _view_point(canvas, x, y), Qt.NoButton, Qt.NoButton)


def hover_away(canvas) -> None:
    """Park the pointer outside the viewport, so no brush outline is drawn."""
    from PyQt5.QtCore import QEvent, QPoint, Qt

    _mouse(canvas, QEvent.MouseMove, QPoint(-50, -50), Qt.NoButton, Qt.NoButton)
    canvas.leaveEvent(QEvent(QEvent.Leave))


def image_crop(window, *, margin: int = CANVAS_MARGIN, extent=None) -> Shot:
    """The canvas viewport cropped to the image (or `extent`, an image-space
    `(x, y, w, h)`) plus `margin` screen pixels all round."""
    from PyQt5.QtCore import QRectF

    canvas = window.canvas
    doc = window.document
    x, y, w, h = extent if extent is not None else (0, 0, doc.size.w, doc.size.h)
    rect = canvas.mapFromScene(QRectF(x, y, w, h)).boundingRect()
    rect = rect.adjusted(-margin, -margin, margin, margin)
    return Shot(canvas.viewport(), rect.intersected(canvas.viewport().rect()))


# ----------------------------------------------------------------------
# Recipes
# ----------------------------------------------------------------------


def window_overview(studio: Studio) -> Shot:
    window = studio.window(sprite_document())
    window.select_tool("brush")
    window.palette_panel.strip.set_selected(ramp(5, 9))
    # Stated, not fitted: Fit's 900% fills the viewport edge to edge, no margin.
    _set_zoom(window.canvas, 8.0)
    hover_away(window.canvas)
    studio.settle()
    return Shot(window)


def brush_options(studio: Studio) -> Shot:
    window = studio.window(colourful_rgba_document())
    window.select_tool("brush")
    # The docks and the status bar's readouts set the window's minimum width;
    # without them it narrows until the strip wraps to fit the help unscaled.
    for panel in window.panels:
        panel.hide()
    window.statusBar().hide()
    studio.settle()
    window.resize(STRIP_WIDTH, window.height())
    studio.settle()
    strip = window.options_strip
    return Shot(strip, strip.childrenRect().adjusted(-4, -2, 4, 2).intersected(strip.rect()))


def mirror_painting(studio: Studio) -> Shot:
    window = studio.window(blank_document(48, 48, grey(28)))
    window._actions["view-mirror-h"].trigger()
    window._actions["view-mirror-v"].trigger()
    window.select_tool("brush")
    window.palette_panel.strip.set_selected(ramp(9, 6))
    _set_zoom(window.canvas, 6.0)
    studio.settle()
    drag(window.canvas, [(6, 20), (10, 9), (17, 5), (21, 13), (14, 18)], steps=8)
    hover_away(window.canvas)
    studio.settle()
    # Wider than the default: each line's drag triangles sit outside the image.
    return image_crop(window, margin=MIRROR_MARGIN)


def tiling_preview(studio: Studio) -> Shot:
    window = studio.window(indexed_document(brick_pixels()))
    window._actions["view-tile-both"].trigger()
    window.select_tool("brush")
    window.palette_panel.strip.set_selected(ramp(5, 7))
    _set_zoom(window.canvas, 4.0)
    studio.settle()
    # Across the right-hand seam, so the stroke shows wrapping onto the copies.
    drag(window.canvas, [(24, 12), (31, 16), (38, 20)], steps=10)
    hover_away(window.canvas)
    studio.settle()
    return image_crop(window, margin=4, extent=(-32, -32, 96, 96))


def live_line(studio: Studio) -> Shot:
    window = studio.window(blank_document(64, 40, grey(28)))
    window.select_tool("line")
    window.palette_panel.strip.set_selected(ramp(0, 6))
    _set_zoom(window.canvas, 6.0)
    studio.settle()
    drag(window.canvas, [(6, 32), (57, 32)])
    # Bend it by its first interior handle, a third of the way along.
    drag(window.canvas, [(23, 32), (23, 6)])
    hover_away(window.canvas)
    studio.settle()
    return image_crop(window)


def floated(studio: Studio, dock, width: int, height: int | None = None):
    """`dock` floated at `width` and `height` (its own height hint if None),
    so it is pictured whole rather than at the share of a column it docks to."""
    dock.setFloating(True)
    studio.settle()
    dock.resize(width, height if height is not None else dock.sizeHint().height())
    studio.settle()
    return dock


def palette_dock(studio: Studio) -> Shot:
    window = studio.window(sprite_document())
    strip = window.palette_panel.strip
    strip.set_selected(ramp(5, 3))
    # A Shift-click's run, from the selected swatch to this one.
    strip._extend_marked_run(ramp(5, 12))
    return Shot(floated(studio, window.colour_dock, 300, 480))


def palette_preview_dock(studio: Studio) -> Shot:
    window = studio.window(sprite_document())
    dock = window.palette_preview_dock
    # Floated first: hiding the dock, which floating does, turns its modes off.
    dock.show()
    floated(studio, dock, 280)
    window._light_preview_action.trigger()
    dock.set_fade((96, 112, 136))
    dock.set_light_row(12)
    studio.settle()
    return Shot(dock)


def colour_wheel_dock(studio: Studio) -> Shot:
    window = studio.window(colourful_rgba_document())
    panel = window.colours_panel
    panel.set_secondary((240, 220, 160, 255))
    panel.set_primary((64, 150, 200, 255))
    window.remember_colour((200, 60, 40, 255))
    window.remember_colour((90, 170, 70, 255))
    window.remember_colour((64, 150, 200, 255))
    dock = window.colour_wheel_dock
    dock.show()
    return Shot(floated(studio, dock, 280, 400))


def reference_dock(studio: Studio) -> Shot:
    from daubed.io import png_doc

    holder = tempfile.TemporaryDirectory(prefix="daubed_help_reference_")
    studio.on_dispose(holder.cleanup)
    path = Path(holder.name) / "hue wheel.png"
    png_doc.save(colourful_rgba_document(), path)
    window = studio.window(sprite_document())
    dock = window.reference_dock
    dock.show()
    dock.add_paths([path])
    dock.placement_combo.setCurrentIndex(1)
    floated(studio, dock, 280, 400)
    # A pick, so the ring shows where the colour came from.
    dock.view._last_pick = (44, 20)
    dock.view.update()
    studio.settle()
    return Shot(dock)


def keybind_preferences(studio: Studio) -> Shot:
    window = studio.window(sprite_document())
    window.show_preferences()
    dialog = studio.own(window._settings_dialog)
    dialog.tabs.setCurrentIndex(dialog.tabs.indexOf(dialog._keybinds_tab))
    dialog.keybind_filter_edit.setText("zoom")
    # Narrower than its default, but no narrower: at 460 the rows scroll sideways.
    dialog.resize(520, 440)
    # Twice: the filter's clear button fades in, and one settle can catch it mid-fade.
    studio.settle()
    studio.settle()
    return Shot(dialog)


def command_palette(studio: Studio) -> Shot:
    window = studio.window(sprite_document())
    window.show_command_palette()
    palette = window._command_palette
    palette.edit.setText("glow")
    # Twice: the query's clear button fades in, and one settle can catch it mid-fade.
    studio.settle()
    studio.settle()
    picture = palette.grab()
    palette.hide()
    return Shot(picture)


def move_selection(studio: Studio) -> Shot:
    window = studio.window(sprite_document(48))
    _set_zoom(window.canvas, 6.0)
    window.select_tool("select")
    studio.settle()
    drag(window.canvas, [(9, 6), (38, 33)])
    window.select_tool("move")
    studio.settle()
    drag(window.canvas, [(24, 20), (28, 17)])
    hover_away(window.canvas)
    studio.settle()
    return image_crop(window, margin=36)


def layers_dock(studio: Studio) -> Shot:
    window = studio.window(layered_document())
    return Shot(floated(studio, window.layers_panel, 260, 250))


def _shown(studio: Studio, dialog) -> Shot:
    dialog.show()
    studio.settle()
    return Shot(dialog)


def hue_saturation_dialog(studio: Studio) -> Shot:
    from daubed.ops.hue_saturation import HueSaturationOperation
    from daubed.ui.aim_row import AimRow

    window = studio.window(colourful_rgba_document())
    AimRow.expanded = True
    try:
        dialog = studio.own(
            window.operation_dialog(
                HueSaturationOperation(), window.document, window, preview=None
            )
        )
    finally:
        AimRow.expanded = False
    dialog.range_combo.setCurrentIndex(dialog.range_combo.findData("reds"))
    dialog._edit("hue", 40)
    dialog._edit("saturation", 25)
    dialog._edit("midtones", 30)
    dialog._on_band_dragged("lightness", 0, 45, 0, 15)
    dialog.aim_row.ticks["hue"].setChecked(True)
    dialog.aim_row.spins["hue"].setValue(30)
    dialog.aim_row.aim_now()
    return _shown(studio, dialog)


def levels_dialog(studio: Studio) -> Shot:
    from daubed.ops.levels import LevelsOperation

    window = studio.window(card_document("dull"))
    dialog = studio.own(
        window.operation_dialog(LevelsOperation(), window.document, window, preview=None)
    )
    dialog._edit("in_black", 70)
    dialog._edit("in_white", 200)
    dialog.show()
    studio.settle()
    return Shot(
        dialog,
        callouts=(
            (dialog.preset_row, 1),
            (dialog.channel_combo, 2),
            (dialog.mode_box, 3),
            (dialog.input_view, 4),
            (dialog.pick_buttons["black"], 5),
            (dialog.output_view, 6),
            (dialog.auto_button, 7),
        ),
    )


def _operation_dialog(studio: Studio, operation, document: Document, values: dict):
    window = studio.window(document)
    dialog = studio.own(
        window.operation_dialog(operation, window.document, window, preview=None)
    )
    dialog._apply_preset(values)
    return dialog


def curves_dialog(studio: Studio) -> Shot:
    from daubed.ops.curves import CurvesOperation

    operation = CurvesOperation()
    curve = operation.options_schema()[0].default
    s_curve = ((0, 0), (64, 40), (192, 220), (255, 255))
    channels = {**curve["channels"], **{name: s_curve for name in ("red", "green", "blue")}}
    dialog = _operation_dialog(
        studio, operation, card_document("dull"), {"curve": {**curve, "channels": channels}}
    )
    field = dialog._resettable["curve"][1]
    dialog.show()
    studio.settle()
    return Shot(
        dialog,
        callouts=(
            (field._mode, 1),
            (field._channel, 2),
            (field._style, 3),
            (field._undo_button, 4),
            (field._graph, 5),
            (field._reset, 6),
        ),
    )


def color_balance_dialog(studio: Studio) -> Shot:
    from daubed.ops.color_balance import ColorBalanceOperation

    dialog = _operation_dialog(
        studio, ColorBalanceOperation(), card_document("dull"),
        {"range": "shadows", "cyan_red": -30, "yellow_blue": 40},
    )
    return _shown(studio, dialog)


def shift_to_target_dialog(studio: Studio) -> Shot:
    from daubed.ops.shift_to_target import ShiftToTargetOperation

    dialog = _operation_dialog(
        studio, ShiftToTargetOperation(), card_document("dull"),
        {"match_hue": True, "hue": 200, "match_lightness": True, "lightness": 60},
    )
    field = dialog._resettable
    dialog.show()
    studio.settle()
    return Shot(
        dialog,
        callouts=(
            (field["measure"][1], 1),
            (field["match_hue"][1], 2),
            (field["lightness_by"][1], 3),
            (field["method"][1], 4),
            (dialog.readout, 5),
            (dialog.use_current_button, 6),
            (dialog.pick_button, 7),
        ),
    )


def channel_mixer_dialog(studio: Studio) -> Shot:
    from daubed.ops.channel_mixer import ChannelMixerOperation

    dialog = _operation_dialog(
        studio, ChannelMixerOperation(), colourful_rgba_document(),
        {"red_red": 60, "red_green": 40, "blue_blue": 80, "blue_red": 20},
    )
    return _shown(studio, dialog)


def threshold_dialog(studio: Studio) -> Shot:
    from daubed.ops.threshold import ThresholdOperation

    dialog = _operation_dialog(
        studio, ThresholdOperation(), card_document("colour"), {"cutoff": 110}
    )
    return _shown(studio, dialog)


def gradient_map_dialog(studio: Studio) -> Shot:
    from daubed.ops.gradient_map import GradientMapOperation

    stops = ((0, (24, 16, 56)), (110, (170, 40, 60)), (200, (240, 170, 60)), (255, (255, 250, 220)))
    dialog = _operation_dialog(
        studio, GradientMapOperation(), card_document("colour"), {"gradient": stops}
    )
    return _shown(studio, dialog)


def image_statistics(studio: Studio) -> Shot:
    window = studio.window(colourful_rgba_document())
    window.show_image_statistics()
    studio.settle()
    return Shot(studio.own(window._image_stats_dialog))


def sprite_check_pixels(size: int = 24) -> np.ndarray:
    """A flat-shaded orb with an outline, a fuse and a spark, and four planted
    mistakes for Sprite Check to find: a speck beside it, a see-through pixel
    in it, a lone light pixel in a darker band and a doubled outline corner."""
    pixels = np.full((size, size), TRANSPARENT, dtype=np.uint8)
    ys, xs = np.mgrid[0:size, 0:size]
    radius = 8.3
    dx, dy = (xs + 0.5 - 12) / radius, (ys + 0.5 - 14) / radius
    inside = dx * dx + dy * dy <= 1
    depth = np.sqrt(np.clip(1 - dx * dx - dy * dy, 0, 1))
    light = (-0.55 * dx - 0.60 * dy + 0.58 * depth) / np.sqrt(0.55**2 + 0.60**2 + 0.58**2)
    # Four bands, not a smooth ramp: flat enough for the orphan and corner rules to run.
    bands = np.array([ramp(5, 3), ramp(5, 6), ramp(5, 9), ramp(5, 12), ramp(5, 14)])
    pixels[inside] = bands[np.digitize(light, [0.05, 0.35, 0.62, 0.86])][inside]
    pad = np.pad(inside, 1)
    core = inside & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    outline = ramp(5, 0)
    pixels[inside & ~core] = outline
    # The fuse leaves the orb diagonally, then a spark.
    for x, y in ((13, 5), (14, 4), (15, 3)):
        pixels[y, x] = grey(14)
    for x, y in ((15, 2), (17, 2), (16, 1), (16, 3)):
        pixels[y, x] = ramp(1, 10)
    pixels[2, 16] = ramp(2, 15)
    # The orphan, the pinhole and the stray speck.
    pixels[16, 14] = bands[4]
    pixels[13, 10] = TRANSPARENT
    pixels[21, 21] = bands[2]
    # Thicken one diagonal step of the outline, upper right.
    for y in range(6, 14):
        row = [x for x in range(12, 22)
               if pixels[y, x] in bands and pixels[y - 1, x] == outline
               and pixels[y, x + 1] == outline]
        if row:
            pixels[y, row[0]] = outline
            break
    return pixels


def sprite_check_dock(studio: Studio) -> Shot:
    from PyQt5.QtCore import QPoint, QRect, QRectF, Qt

    document = indexed_document(sprite_check_pixels(), name="Orb")
    window = studio.window(document)
    window.show_sprite_check()
    dock = window.sprite_check_dock
    # The column to itself and its History tab, so every row shows without scrolling.
    for panel in window.panels:
        if panel not in (dock, window.history_panel):
            panel.hide()
    window.resize(*SPRITE_CHECK_WINDOW_SIZE)
    studio.settle()
    window.resizeDocks([dock], [SPRITE_CHECK_DOCK_WIDTH], Qt.Horizontal)
    canvas = window.canvas
    _set_zoom(canvas, SPRITE_CHECK_ZOOM)
    studio.settle()
    canvas.centre_on(Rect(0, 0, document.size.w, document.size.h))
    # The selected finding's mark is drawn in the highlight colour.
    dock.select_finding(dock.report.result("pinholes").findings[0])
    hover_away(canvas)
    studio.settle()
    image = canvas.mapFromScene(QRectF(0, 0, document.size.w, document.size.h)).boundingRect()
    image.moveTopLeft(canvas.viewport().mapTo(window, image.topLeft()))
    left = image.left() - CANVAS_MARGIN
    # Down to the status bar, so the column's History and Sprite Check tabs show.
    top = dock.mapTo(window, QPoint(0, 0)).y()
    bottom = window.statusBar().geometry().top()
    right = dock.mapTo(window, QPoint(dock.width(), 0)).x()
    return Shot(window, QRect(QPoint(left, top), QPoint(right - 1, bottom - 1)))


def recolour_wizard_dialog(studio: Studio) -> Shot:
    from daubed.core.recolour_regions import KIND_COLOUR
    from daubed.ui.recolour_wizard_dialog import RecolourWizardDialog

    window = studio.window(colourful_rgba_document())
    dialog = studio.own(RecolourWizardDialog(window, window.document, None))
    # The reds turned green, then posterized: one quick adjust and one step.
    dialog.add_region(KIND_COLOUR)
    dialog.region_panel._quick_edit("hue", 120)
    dialog.add_step("posterize", edit=False)
    return _shown(studio, dialog)


def resize_dialog(studio: Studio) -> Shot:
    from daubed.ui.geometry_dialog import GeometryDialog, Mode

    window = studio.window(colourful_rgba_document())
    doc = window.document
    dialog = studio.own(GeometryDialog(doc.size, Mode.RESIZE, window, kind=doc.kind))
    dialog.width_box.setValue(doc.size.w * 2)
    return _shown(studio, dialog)


def new_image_dialog(studio: Studio) -> Shot:
    from daubed.ui.new_image_dialog import NewImageDialog

    window = studio.window(sprite_document())
    dialog = studio.own(
        NewImageDialog(Size(64, 64), False, window._docset, window, indexed=True)
    )
    # The open sprite's palette, so the swatch preview has something to show.
    dialog._from_open_radio.setChecked(True)
    return _shown(studio, dialog)


def convert_to_indexed_dialog(studio: Studio) -> Shot:
    from daubed.ui.palette_dialogs import ConvertToIndexedDialog

    window = studio.window(card_document("colour"))
    dialog = studio.own(ConvertToIndexedDialog(window.document, window._docset, window))
    return _shown(studio, dialog)


def apply_translation_dialog(studio: Studio) -> Shot:
    from daubed.ops.apply_translation import ApplyTranslationOperation
    from daubed.ui.apply_translation_dialog import TranslationBox

    window = studio.window(sprite_document())
    dialog = studio.own(
        window.operation_dialog(
            ApplyTranslationOperation(), window.document, window, preview=None
        )
    )
    # The orb's green ramp onto an orange one, as a recolour of a monster would.
    # Not the red row: its darkest shade is the transparent index 0.
    dialog.findChild(TranslationBox).setPlainText(
        f'"{ramp(5, 0)}:{ramp(5, 15)}={ramp(1, 0)}:{ramp(1, 15)}"'
    )
    return _shown(studio, dialog)


def theme_editor_dialog(studio: Studio) -> Shot:
    from daubed.ui import themes
    from daubed.ui.theme_editor import ThemeEditorDialog

    window = studio.window()
    dialog = studio.own(
        ThemeEditorDialog(
            "Mine",
            themes.colours_of(themes.LIGHT.palette()),
            themes.canvas_colours_of(themes.LIGHT_CANVAS),
            window,
        )
    )
    return _shown(studio, dialog)


def sprite_sheet_document(columns: int = 4, rows: int = 2, cell: int = 24) -> Document:
    """A sheet of orbs, one hue per cell, on a transparent ground."""
    pixels = np.full((rows * cell, columns * cell), TRANSPARENT, dtype=np.uint8)
    for k in range(columns * rows):
        tile = np.full((cell, cell), TRANSPARENT, dtype=np.uint8)
        # No row 0: its darkest shade, the outline, is the transparent index.
        row = (5, 1, 9, 2, 11, 7, 3, 13)[k % 8]
        _shaded_disc(tile, cell / 2, cell / 2, cell * 0.36, row=row, outline=ramp(row, 0))
        y, x = divmod(k, columns)
        pixels[y * cell : (y + 1) * cell, x * cell : (x + 1) * cell] = tile
    return indexed_document(pixels, name="Sheet")


def slice_dialog(studio: Studio) -> Shot:
    from daubed.ui.sheet_dialog import SheetSliceDialog

    window = studio.window(sprite_sheet_document())
    dialog = studio.own(SheetSliceDialog(window.document, "Slice into Layers", window))
    dialog.by_count_radio.setChecked(True)
    dialog.columns.setValue(4)
    dialog.rows.setValue(2)
    return _shown(studio, dialog)


def frames_document(count: int = 4, size: int = 24) -> Document:
    """An animation: an orb rising and falling, one layer per frame."""
    layers = []
    for k in range(count):
        pixels = np.full((size, size), TRANSPARENT, dtype=np.uint8)
        lift = round(5 * np.sin(np.pi * k / (count - 1)))
        _shaded_disc(pixels, size / 2, size * 0.62 - lift, size * 0.3, row=5, outline=ramp(5, 0))
        layers.append(Layer(pixels=pixels, name=f"Frame {k + 1}"))
    return Document(
        size=Size(size, size),
        kind=PixelKind.INDEX8,
        layers=layers,
        palette=generated_palette(),
    )


def history_dock(studio: Studio) -> Shot:
    window = studio.window(blank_document(48, 48, grey(28)))
    window.select_tool("brush")
    _set_zoom(window.canvas, 6.0)
    studio.settle()
    for shade, points in (
        (6, [(6, 8), (40, 10)]),
        (9, [(8, 24), (38, 26)]),
        (12, [(10, 38), (36, 40)]),
    ):
        window.palette_panel.strip.set_selected(ramp(9, shade))
        drag(window.canvas, points)
    window._actions["edit-undo"].trigger()
    panel = window.history_panel
    panel.show()
    return Shot(floated(studio, panel, 220, 150))


def clone_stamp(studio: Studio) -> Shot:
    from PyQt5.QtCore import Qt

    pixels = np.full((48, 88), TRANSPARENT, dtype=np.uint8)
    pixels[:, :48] = sprite_pixels(48)
    window = studio.window(indexed_document(pixels))
    window.select_tool("clone")
    window.options_strip.set_option("size", 12)
    _set_zoom(window.canvas, 4.0)
    studio.settle()
    click(window.canvas, 24, 20, Qt.ControlModifier)
    # Down the empty right half, copying a strip of the orb there.
    drag(window.canvas, [(66, 10), (68, 22), (66, 30)], steps=8)
    hover(window.canvas, 66, 30)
    studio.settle()
    return image_crop(window)


def gradient_live(studio: Studio) -> Shot:
    pixels = np.full((40, 64, 4), 255, dtype=np.uint8)
    window = studio.window(
        Document(size=Size(64, 40), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)])
    )
    window.select_tool("gradient")
    _set_zoom(window.canvas, 6.0)
    studio.settle()
    drag(window.canvas, [(12, 30), (52, 10)])
    hover_away(window.canvas)
    studio.settle()
    return image_crop(window)


def text_mid_edit(studio: Studio) -> Shot:
    from PyQt5.QtTest import QTest

    window = studio.window(blank_document(64, 32, grey(28)))
    window.select_tool("text")
    window.palette_panel.strip.set_selected(ramp(0, 5))
    _set_zoom(window.canvas, 6.0)
    studio.settle()
    click(window.canvas, 6, 10)
    QTest.keyClicks(window.canvas, "Hello")
    hover_away(window.canvas)
    studio.settle()
    return image_crop(window)


def wand_selection(studio: Studio) -> Shot:
    window = studio.window(sprite_document(48))
    window.select_tool("wand")
    _set_zoom(window.canvas, 6.0)
    studio.settle()
    # The clear ground around the sprite, its outline traced by the ants.
    click(window.canvas, 2, 2)
    hover_away(window.canvas)
    studio.settle()
    return image_crop(window)


def frame_row(studio: Studio) -> Shot:
    document = frames_document()
    document.active_index = 2
    window = studio.window(document)
    window._actions["view-frames"].setChecked(True)
    studio.settle()
    return Shot(floated(studio, window.layers_panel, 300, 400))


#: A folder that is never read: the batch dialog asks `folder_facts` about it.
BATCH_FOLDER = "/projects/imp/sprites"


def batch_save_dialog(studio: Studio) -> Shot:
    from daubed.core.name_pattern import BatchSource, FolderListing
    from daubed.ui.batch_save_dialog import BatchRow, BatchSaveDialog
    from daubed.ui.settings import BatchSaveFields

    window = studio.window(sprite_document())
    stems = [f"imp_walk_{k}" for k in range(1, 9)]
    rows = [
        BatchRow(BatchSource(f"{stem}.png", stem, f"{BATCH_FOLDER}/{stem}.png"), ".png", k)
        for k, stem in enumerate(stems)
    ]
    names = frozenset(f"{stem}.png" for stem in stems)
    dialog = studio.own(
        BatchSaveDialog(
            rows,
            rows,
            fields=BatchSaveFields(pattern="TROO{A}1", format=".png"),
            folder=BATCH_FOLDER,
            folder_facts=lambda text: FolderListing(Path(text), names),
            other_entry_paths=set(),
            group_member_paths=set(),
            parent=window,
        )
    )
    return _shown(studio, dialog)


def sprite_offsets_dialog(studio: Studio) -> Shot:
    from pathlib import Path

    from daubed.core.geometry import Point
    from daubed.ui.offsets_dialog import REFERENCE_PREVIOUS

    # Frame A, then frame B drawn three pixels further right: the reference
    # ghost shows the step. Sprite-named paths, so Previous frame resolves.
    first = sprite_document(48)
    first.offsets = Point(24, 44)
    second = indexed_document(np.roll(sprite_pixels(48), 3, axis=1))
    # Bottom-centre lifted a little: a monster standing on its feet.
    second.offsets = Point(24, 44)
    window = studio.window()
    window._adopt_document(first, Path("TROOA1.png"), append=True)
    window._adopt_document(second, Path("TROOB1.png"), append=True)
    window.show_offsets_editor()
    dialog = studio.own(window._offsets_dialog)
    combo = dialog.reference_choice
    index = combo.findData(REFERENCE_PREVIOUS)
    combo.setCurrentIndex(index)
    combo.activated.emit(index)
    dialog.resize(560, 560)
    studio.settle()
    return Shot(dialog)


#: Index 255 is the Build engine's transparent one.
ART_TRANSPARENT = 255


def _grey_disc(width: int, height: int, light: float = 1.0) -> list[list[int]]:
    """A shaded ellipse filling the tile, as grey-valued indices (the tile
    picker draws an index as that grey)."""
    y, x = np.mgrid[0:height, 0:width].astype(float)
    cx, cy = (width - 1) / 2, (height - 1) / 2
    d = np.hypot((x - cx) / (width * 0.47), (y - cy) / (height * 0.47))
    shade = np.hypot((x - cx * 0.7) / width, (y - cy * 0.7) / height) * 1.4
    tile = np.where(d <= 1, np.clip(230 * light - shade * 170, 30, 240), ART_TRANSPARENT)
    return tile.astype(int).tolist()


def _grey_bricks(width: int, height: int) -> list[list[int]]:
    y, x = np.mgrid[0:height, 0:width]
    offset = np.where((y // 8) % 2 == 0, 0, 8)
    mortar = (y % 8 == 7) | ((x + offset) % 16 == 15)
    return np.where(mortar, 60, 140 + ((x * 7 + y * 13) % 5) * 8).astype(int).tolist()


def art_file_bytes(tiles, start: int = 0) -> bytes:
    """A Build `.art` file: header, widths, heights, picanm, then each tile
    column by column. `tiles` holds `(rows, (xoff, yoff))`, None for an empty tile.
    Its own copy of `tests/art_fixtures.py`'s builder: the generator does not import tests."""
    import struct

    sizes, anims, body = [], [], b""
    for tile in tiles:
        if tile is None:
            sizes.append((0, 0))
            anims.append(0)
            continue
        rows, (xoff, yoff) = tile
        height, width = len(rows), len(rows[0])
        sizes.append((width, height))
        anims.append(((xoff & 255) << 8) | ((yoff & 255) << 16))
        body += bytes(rows[y][x] for x in range(width) for y in range(height))
    out = struct.pack("<iiii", 1, len(tiles), start, start + len(tiles) - 1)
    out += b"".join(struct.pack("<h", w) for w, _h in sizes)
    out += b"".join(struct.pack("<h", h) for _w, h in sizes)
    out += b"".join(struct.pack("<I", a) for a in anims)
    return out + body


def art_tile_dialog(studio: Studio) -> Shot:
    from daubed.io.art_codec import decode_art
    from daubed.ui.art_tile_dialog import ArtTileDialog

    window = studio.window()
    data = art_file_bytes(
        [
            (_grey_bricks(64, 64), (0, 0)),
            (_grey_bricks(32, 64), (0, 0)),
            None,
            (_grey_disc(32, 32), (0, 12)),
            (_grey_disc(24, 24, 0.8), (0, 8)),
            (_grey_disc(16, 40, 0.9), (0, 16)),
            (_grey_disc(48, 24), (0, 4)),
            None,
            (_grey_disc(20, 20, 0.7), (2, 6)),
        ],
        start=40,
    )
    dialog = studio.own(ArtTileDialog("TILES000.ART", decode_art(data), data, window))
    dialog.tile_list.setCurrentRow(2)
    dialog.resize(480, 300)
    return _shown(studio, dialog)


def _saved_macros(studio: Studio, window):
    """Two macros on disk, the window's list reread; returns the first. Both
    are deleted with the studio, so no later recipe's window lists them."""
    from daubed import macro_store
    from daubed.ops.macro import Macro, MacroStep

    root = macro_store.macro_root()
    for name in ("sprite_pass", "night_tint"):
        studio.on_dispose(partial(macro_store.delete, name, root))
    # Steps with few options: Hue / Saturation's hundred would fill the steps pane.
    macro_store.save(
        Macro(
            "sprite_pass",
            "Sprite Pass",
            (
                MacroStep("brightness_contrast", {"brightness": 20, "contrast": 30}),
                MacroStep("posterize", {"red": 6, "green": 6, "blue": 6}),
                MacroStep("outline", {"thickness": 2}),
            ),
        ),
        root,
    )
    macro_store.save(
        Macro("night_tint", "Night Tint", (MacroStep("brightness_contrast", {"brightness": -40}),)),
        root,
    )
    window.reload_macros()
    return window._macro("sprite_pass")


def macros_dialog(studio: Studio) -> Shot:
    window = studio.window(colourful_rgba_document())
    _saved_macros(studio, window)
    dialog = studio.own(window.show_macro_manager())
    dialog.macro_list.setCurrentRow(
        next(
            row
            for row in range(dialog.macro_list.count())
            if dialog.macro_list.item(row).text() == "Sprite Pass"
        )
    )
    studio.settle()
    return Shot(dialog)


def macro_editor_dialog(studio: Studio) -> Shot:
    from daubed.ui.macro_editor_dialog import MacroEditorDialog

    window = studio.window(colourful_rgba_document())
    dialog = studio.own(MacroEditorDialog(window, _saved_macros(studio, window)))
    dialog.step_list.setCurrentRow(1)
    return _shown(studio, dialog)


def transfer_steps_dialog(studio: Studio) -> Shot:
    from daubed.core.history import commands
    from daubed.tools.brush import BrushTool

    window = studio.window(colourful_rgba_document())
    for _ in range(3):
        window._adopt_document(colourful_rgba_document(), None, append=True)
    window.activate_document(0)
    studio.settle()
    document = window.document
    window._apply_operation("brightness_contrast", {"brightness": 20, "contrast": 30})
    # A brush dab: painting stays with this image, so it lists greyed.
    layer = document.layers[0]
    before = layer.clone_content()
    layer.pixels[4:8, 4:8] = (250, 250, 250, 255)
    layer.touch()
    commands.record_snapshot(
        document, before, 0, description=BrushTool.history_description
    )
    window._apply_operation("posterize", {"red": 6, "green": 6, "blue": 6})
    dialog = studio.own(window.show_transfer_steps())
    studio.settle()
    return Shot(dialog)


ADDON_CATEGORY = "Retro"


def _addon_icon_png(path: Path) -> None:
    """A 16x16 CRT-ish screen, the addon's own icon file."""
    from PIL import Image

    icon = np.zeros((16, 16, 4), dtype=np.uint8)
    icon[2:13, 1:15] = (40, 44, 52, 255)
    icon[3:12, 2:14] = (60, 170, 110, 255)
    icon[3:12:2, 2:14] = (40, 120, 80, 255)
    icon[13:15, 5:11] = (40, 44, 52, 255)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(icon, "RGBA").save(path)


def addon_submenu(studio: Studio) -> Shot:
    import json

    from PyQt5.QtCore import QPoint
    from PyQt5.QtGui import QPainter, QPixmap

    from daubed.addons import clear_last_report, load_addons
    from daubed.ops import OPERATION_REGISTRY

    holder = tempfile.TemporaryDirectory(prefix="daubed_help_addon_")
    studio.on_dispose(holder.cleanup)
    studio.on_dispose(OPERATION_REGISTRY.reset_addons)
    # Diagnostics would otherwise report these two addons in every later window.
    studio.on_dispose(clear_last_report)
    folder = Path(holder.name)
    _addon_icon_png(folder / "icons" / "phosphor.png")
    addons = {
        "phosphor_green.json": {
            "name": "phosphor_green",
            "title": "Phosphor Green",
            "status_tip": "Tint the image like an old green monitor.",
            "kind": "expression",
            "expressions": {"r": "g * 0.3", "g": "(r + g + b) / 3", "b": "g * 0.4"},
            "menu": "effects",
            "category": ADDON_CATEGORY,
            "icon": "icons/phosphor.png",
        },
        "scanline_fade.json": {
            "name": "scanline_fade",
            "title": "Scanline Fade",
            "status_tip": "Lift the shadows, as a worn tube does.",
            "kind": "lut",
            "points": [[0, 40], [255, 230]],
            "menu": "effects",
            "category": ADDON_CATEGORY,
            "icon": "view-grid",
        },
    }
    for name, body in addons.items():
        (folder / name).write_text(json.dumps(body), encoding="utf-8")
    report = load_addons((), root=folder, operation_registry=OPERATION_REGISTRY)
    if report.failed:
        raise RuntimeError(f"the pictured addons did not load: {report.failed}")

    window = studio.window(colourful_rgba_document())
    effects = next(
        action.menu() for action in window.menuBar().actions() if action.text() == "Effe&cts"
    )
    row = next(action for action in effects.actions() if action.text() == ADDON_CATEGORY)
    submenu = row.menu()
    effects.popup(QPoint(0, 0))
    studio.settle()
    effects.setActiveAction(row)
    studio.settle()
    main, side = effects.grab(), submenu.grab()
    top = effects.actionGeometry(row).top()
    ratio = main.devicePixelRatio()
    width = main.width() / ratio + side.width() / ratio
    height = max(main.height() / ratio, top + side.height() / ratio)
    picture = QPixmap(round(width * ratio), round(height * ratio))
    picture.setDevicePixelRatio(ratio)
    picture.fill(window.palette().color(window.backgroundRole()))
    painter = QPainter(picture)
    painter.drawPixmap(0, 0, main)
    painter.drawPixmap(round(main.width() / ratio) - 2, top, side)
    painter.end()
    effects.hide()
    return Shot(picture)


def addon_consent_prompt(studio: Studio) -> Shot:
    from daubed.ui.prompts import addon_consent_box

    window = studio.window()
    box = studio.own(
        addon_consent_box(window, "~/.local/share/daubED/addons/pixel_tools.py")
    )
    return _shown(studio, box)


def python_console(studio: Studio) -> Shot:
    window = studio.window(sprite_document())
    console = studio.own(window.show_console())
    console.resize(560, 300)
    entry = ramp(5, 9)
    for statement in (
        "layer = daub.document.active_layer",
        f"int((layer.pixels == {entry}).sum())",
        f"with daub.edit_pixels() as pixels: pixels[pixels == {entry}] = {ramp(1, 9)}",
        f"int((layer.pixels == {entry}).sum())",
    ):
        console.submit(statement)
    console.input.setPlainText("daub.document.size")
    studio.settle()
    return Shot(console)


RECIPES: tuple[Recipe, ...] = (
    Recipe("01-getting-started-window.png", "01-getting-started", "", window_overview),
    Recipe(
        "01-getting-started-colour-wheel.png",
        "01-getting-started",
        "pick-a-colour",
        colour_wheel_dock,
    ),
    Recipe(
        "01-getting-started-reference.png",
        "01-getting-started",
        "draw-from-a-reference-image",
        reference_dock,
    ),
    Recipe("02-tools-options-brush.png", "02-tools", "painting-tools", brush_options),
    Recipe("02-tools-mirror.png", "02-tools", "mirror-painting", mirror_painting),
    Recipe("02-tools-tile-preview.png", "02-tools", "tile-painting", tiling_preview),
    Recipe("02-tools-line-live.png", "02-tools", "a-tool-that-stays-live", live_line),
    Recipe(
        "03-indexed-palette-dock.png",
        "03-indexed-images-and-palettes",
        "recolouring-palette-entries",
        palette_dock,
    ),
    Recipe(
        "03-indexed-preview-dock.png",
        "03-indexed-images-and-palettes",
        "previewing-light-fog-and-palette-cycles",
        palette_preview_dock,
    ),
    Recipe(
        "04-keyboard-preferences.png",
        "04-keyboard-and-preferences",
        "every-key-is-rebindable",
        keybind_preferences,
    ),
    Recipe(
        "04-keyboard-command-palette.png",
        "04-keyboard-and-preferences",
        "finding-a-command",
        command_palette,
    ),
    Recipe(
        "05-selections-move.png",
        "05-selections-and-moving",
        "moving-two-tools-two-different-things",
        move_selection,
    ),
    Recipe("06-layers-dock.png", "06-layers-and-history", "the-layer-stack", layers_dock),
    Recipe(
        "09-whole-image-hue-saturation.png",
        "09-changing-the-whole-image",
        "colour-continued-1",
        hue_saturation_dialog,
    ),
    Recipe(
        "09-whole-image-resize.png",
        "09-changing-the-whole-image",
        "size-and-shape",
        resize_dialog,
    ),
    Recipe("09-whole-image-levels.png", "09-changing-the-whole-image", "tone", levels_dialog),
    Recipe(
        "03-indexed-curves.png",
        "03-indexed-images-and-palettes",
        "curves-and-why-its-alpha-mode-is-greyed-here",
        curves_dialog,
    ),
    Recipe(
        "09-whole-image-color-balance.png", "09-changing-the-whole-image", "colour",
        color_balance_dialog,
    ),
    Recipe(
        "09-whole-image-shift-to-target.png", "09-changing-the-whole-image",
        "colour-continued", shift_to_target_dialog,
    ),
    Recipe(
        "09-whole-image-channel-mixer.png", "09-changing-the-whole-image", "colour",
        channel_mixer_dialog,
    ),
    Recipe(
        "09-whole-image-recolour-wizard.png", "09-changing-the-whole-image",
        "the-recolour-wizard", recolour_wizard_dialog,
    ),
    Recipe(
        "09-whole-image-statistics.png", "09-changing-the-whole-image", "image-statistics",
        image_statistics,
    ),
    Recipe(
        "09-whole-image-sprite-check.png", "09-changing-the-whole-image", "sprite-check",
        sprite_check_dock,
    ),
    Recipe(
        "09-whole-image-gradient-map.png", "09-changing-the-whole-image",
        "gradient-map-options", gradient_map_dialog,
    ),
    Recipe(
        "09-whole-image-threshold.png", "09-changing-the-whole-image", "tone", threshold_dialog,
    ),
    Recipe(
        "01-getting-started-new-image.png",
        "01-getting-started",
        "open-or-create-an-image",
        new_image_dialog,
    ),
    Recipe(
        "03-indexed-convert.png",
        "03-indexed-images-and-palettes",
        "converting-between-kinds",
        convert_to_indexed_dialog,
    ),
    Recipe(
        "03-indexed-apply-translation.png",
        "03-indexed-images-and-palettes",
        "baking-a-light-level-or-a-translation-into-the-pixels",
        apply_translation_dialog,
    ),
    Recipe(
        "04-keyboard-theme-editor.png",
        "04-keyboard-and-preferences",
        "theme-files",
        theme_editor_dialog,
    ),
    Recipe(
        "06-layers-slice-sheet.png",
        "06-layers-and-history",
        "slicing-a-sprite-sheet",
        slice_dialog,
    ),
    Recipe("06-layers-history.png", "06-layers-and-history", "undo-history", history_dock),
    Recipe(
        "02-tools-clone-stamp.png",
        "02-tools",
        "smudge-clone-stamp-effect-brush-and-smart-fill-brush",
        clone_stamp,
    ),
    Recipe("02-tools-gradient.png", "02-tools", "filling-and-recolouring", gradient_live),
    Recipe("02-tools-text.png", "02-tools", "shapes-lines-and-text", text_mid_edit),
    Recipe(
        "05-selections-wand.png",
        "05-selections-and-moving",
        "making-a-selection",
        wand_selection,
    ),
    Recipe(
        "06-layers-frame-row.png",
        "06-layers-and-history",
        "animation-frame-view-onion-skin-playback",
        frame_row,
    ),
    Recipe(
        "07-files-batch-save.png",
        "07-files-and-formats",
        "saving-several-images-at-once",
        batch_save_dialog,
    ),
    Recipe(
        "07-files-sprite-offsets.png",
        "07-files-and-formats",
        "sprite-offsets-grab",
        sprite_offsets_dialog,
    ),
    Recipe(
        "07-files-art-tiles.png", "07-files-and-formats", "build-engine-tiles-art", art_tile_dialog,
    ),
    Recipe("08-macros-dialog.png", "08-macros", "the-macros-dialog", macros_dialog),
    Recipe("08-macros-editor.png", "08-macros", "editing-a-macro", macro_editor_dialog),
    Recipe(
        "08-macros-transfer-steps.png",
        "08-macros",
        "transferring-steps-you-already-applied",
        transfer_steps_dialog,
    ),
    Recipe("10-addons-submenu.png", "10-addons", "submenus", addon_submenu),
    Recipe(
        "10-addons-run-prompt.png", "10-addons", "asking-before-running-code", addon_consent_prompt,
    ),
    Recipe("11-scripts-console.png", "11-scripts", "the-console", python_console),
) + tuple(
    Recipe(gallery.name, gallery.page, gallery.section, partial(gallery_shot, gallery))
    for gallery in GALLERIES
)

BY_NAME = {recipe.name: recipe for recipe in RECIPES}


# ----------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------


def pixmap_rgba(pixmap) -> np.ndarray:
    """`pixmap` as an (h, w, 4) uint8 RGBA array, copied out of Qt's buffer."""
    from PyQt5.QtGui import QImage

    image = pixmap.toImage().convertToFormat(QImage.Format_RGBA8888)
    width, height = image.width(), image.height()
    stride = image.bytesPerLine()
    buffer = image.bits()
    buffer.setsize(stride * height)
    flat = np.frombuffer(buffer, dtype=np.uint8).reshape(height, stride)
    return flat[:, : width * 4].reshape(height, width, 4).copy()


def write_png(pixmap, path: Path) -> tuple[int, int]:
    """Save `pixmap` as an opaque PNG through Pillow; returns its size."""
    from PIL import Image

    rgba = pixmap_rgba(pixmap)
    image = Image.fromarray(rgba[..., :3], "RGB")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, optimize=True)
    return image.size


def render(recipe: Recipe, app, out_dir: Path) -> Path:
    studio = Studio(app)
    try:
        shot = recipe.setup(studio)
        pixmap = shot.grab()
        if pixmap.isNull():
            raise RuntimeError(f"{recipe.name}: the grab came back empty")
        path = out_dir / recipe.name
        width, height = write_png(pixmap, path)
    finally:
        studio.dispose()
    print(f"{recipe.name}: {width}x{height}, {path.stat().st_size} bytes")
    return path


def _clean_environment(display: str, config_home: str) -> None:
    unpinned = ("QT_STYLE_OVERRIDE", "QT_SCALE_FACTOR")
    # Each store's own override would win over the temporary data directory.
    stores = (
        "DAUBED_PRESET_PATH",
        "DAUBED_MACRO_PATH",
        "DAUBED_THEME_PATH",
        "DAUBED_SCRIPT_PATH",
        "DAUBED_CRASH_DIR",
    )
    for name in unpinned + stores:
        os.environ.pop(name, None)
    # Pinned, not cleared: unset, Qt picks a theme (and its icons) from the desktop session.
    os.environ["QT_QPA_PLATFORMTHEME"] = "generic"
    os.environ["QT_QPA_PLATFORM"] = "xcb"
    os.environ["DISPLAY"] = display
    os.environ["XDG_CONFIG_HOME"] = config_home
    # Presets, macros, themes and scripts live under the data directory, and
    # a dialog's Preset row would otherwise list the generating user's own.
    os.environ["XDG_DATA_HOME"] = str(Path(config_home) / "data")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--only", action="append", metavar="NAME", help="regenerate one image")
    parser.add_argument("--list", action="store_true", help="list the recipes and exit")
    parser.add_argument("--out", type=Path, default=IMAGES_DIR, help="output directory")
    parser.add_argument("--display-num", type=int, default=XVFB_DISPLAY_NUM)
    args = parser.parse_args(argv)

    if args.list:
        for recipe in RECIPES:
            print(f"{recipe.name}  ({recipe.page}#{recipe.section})")
        return 0
    unknown = [name for name in args.only or () if name not in BY_NAME]
    if unknown:
        parser.error(f"no recipe named {', '.join(unknown)}; see --list")
    chosen = [BY_NAME[name] for name in args.only] if args.only else list(RECIPES)

    from tools.xvfb_screenshot import XvfbStartError, throwaway_xvfb

    try:
        with throwaway_xvfb(args.display_num, XVFB_GEOMETRY) as display:
            with tempfile.TemporaryDirectory(prefix="daubed_help_shots_") as config_home:
                _clean_environment(display, config_home)
                return _render_all(chosen, args.out)
    except XvfbStartError as error:
        print(error, file=sys.stderr)
        return 1


def _render_all(recipes, out_dir: Path) -> int:
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication

    from daubed.ui.theme import apply_theme

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(["daubED"])
    app.setApplicationName("daubED")
    app.setOrganizationName("daubED")
    apply_theme(app, THEME)
    for recipe in recipes:
        render(recipe, app, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
