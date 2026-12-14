"""The artwork behind the icon seam: geometry data plus one painter.

**Icons are data, not one painter function each.** Every icon is a tuple of
primitives on a 24x24 design grid, and `paint_icon` scales that grid to
whatever size is asked for. Adding an icon is adding a dict entry, and the
whole set can be re-read at a glance instead of dozens of small painters
drifting apart in style.

Kept out of `icons.py` for the reason that module already gives about
`theme.py`: the seam and the artwork are different jobs on different
schedules, and folding them together means an artwork edit touches
vocabulary-policy code.

**Accent hues are fixed; outlines and greys follow the palette.** Shaded faces
run from an upper-left highlight through the accent to a darker foot. A shape
painted with `Role.INK` uses the supplied ink, normally `ButtonText` for tool
buttons, with a contrasting fallback when the face is too close in colour.
Fusion can set `WindowText` differently. A Shapes row or menu icon instead
resolves its ink against the popup's face. Accent colours are literal, and each
clears 3:1 contrast against the Light and Dark tool-button backdrops
(`#efefef` and `#353535`), which is a narrow band
(relative luminance between about 0.21 and 0.25) and is why they are all
mid-tones rather than the brighter hues a single-backdrop set could use. Dim's
mid-tone window cannot clear that against mid-tones: its worst accent is 2.43:1,
readable because each icon's ink outline carries its shape. Silver, Ash and
Graphite fall short the same way (2.42:1, 1.57:1 and 1.97:1), as do their
tinted counterparts, the Light, Mid and Dim step of every hue family
(about 2.56:1, 1.65:1 and 1.88:1 to 1.94:1), and Haze between Silver and
Light blue (2.51:1), and read for the same reason. Black
is the one literal colour outside that band, and it is drawn only over an ink edge
(`EDGED`, below).
An accent mark may sit on a wider ink rim to read at small sizes, the same
arrangement `EDGED` uses for black.

**Antialiasing is on here, and this is the only place in the program where it
is.** Every other `setRenderHint` passes `False`, which is right for a
pixel-art canvas: a document's pixels are the artefact and smoothing them is a
defect. An icon is chrome, not document content, and a 24px glyph drawn with
hard edges reads as broken rather than as crisp, so the house rule is departed
from locally and deliberately.
"""

from __future__ import annotations

import colorsys
import math
from enum import Enum, auto
from functools import lru_cache

from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import (
    QBrush,
    QColor,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPalette,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
)
from PyQt5.QtWidgets import QApplication

from daubed.core.geometry import Rect
from daubed.core.icon_names import ICON_NAMES
from daubed.core.shape_outlines import SHAPE_UNIT_POLYGONS, shape_points

#: The design grid every shape below is expressed on. Scaled at paint time.
GRID = 24.0

#: Alpha applied to the ink colour for `Role.INK_SOFT`, out of 255.
SOFT_ALPHA = 102

#: The ink edge that lifts an accent mark off the button face.
RIM = 1.6

# Only solid colour silhouettes take this lip; the cursor supplies its own halo.
TOOLBAR_AND_LAYERS = frozenset({
    "file-new", "file-open", "file-close", "view-zoom-in", "view-zoom-out",
    "view-zoom-actual", "view-zoom-fit", "view-grid", "layer-add", "layer-remove",
    "layer-duplicate", "layer-raise", "layer-lower", "layer-merge-down",
    "layer-lock", "layer-unlock", "frame-prev", "frame-next", "frame-onion", "frame-play",
})
_DOCK_TOOLS = frozenset({
    "tool-brush", "tool-eraser", "tool-recolour", "tool-shapes", "tool-line", "tool-text",
    "tool-eyedropper", "tool-clone", "tool-smudge", "tool-effect-brush", "tool-smart-fill-brush",
    "tool-liquify", "tool-ellipse", "tool-lasso", "tool-move", "tool-bounds", "tool-spray",
    "tool-pan", "tool-zoom",
})
COMMAND_MENU_ART = frozenset({
    "file-save", "file-save-as", "file-save-all",
    "edit-undo", "edit-redo", "edit-cut", "edit-copy", "edit-paste",
    "selection-copy", "selection-paste", "selection-erase", "select-all",
    "select-none", "select-feather", "edit-commit", "edit-preferences",
    "view-tiling", "view-mirror-h", "view-mirror-v", "view-frames",
    "view-light-preview", "view-palette-cycle",
    "image-crop", "image-trim", "image-resize", "image-canvas-size", "image-offset",
    "image-flip-h", "image-flip-v", "image-rotate-cw", "image-rotate-ccw",
    "image-rotate-180", "image-sprite-offsets", "image-animation",
    "palette-to-rgba", "palette-to-indexed", "palette-load", "palette-save",
    "palette-sort", "layer-visibility", "layer-rename", "layer-import",
    "help-contents", "help-shortcuts",
})
PILOT_EFFECTS = frozenset({"effect-blur", "effect-glow", "effect-maze"})
OPERATION_MENU_ART = frozenset(
    name for name in ICON_NAMES if name.startswith(("adjust-", "effect-"))
) - PILOT_EFFECTS
_LIPPED = TOOLBAR_AND_LAYERS | COMMAND_MENU_ART | OPERATION_MENU_ART | (
    _DOCK_TOOLS - {"tool-ellipse"}) | {
    "tool-pencil", "tool-fill", "tool-wand", "tool-gradient", "effect-glow", "effect-maze",
}


class Role(Enum):
    """A paint that is resolved from the palette rather than written down."""

    INK = auto()
    INK_SOFT = auto()


#: The accent palette. Fixed colours, not theme-derived: an icon's *identity*
#: is partly its colour (the fill bucket is green in every theme), so these
#: stay put while the neutrals invert around them. Each was picked by
#: searching its hue for the value that maximises the *lower* of its two
#: contrast ratios, which lands every one of them at about 3.25:1 against
#: Light's and Dark's backdrops; `tests/test_icon_art.py` pins every theme.
TAN = QColor("#a97b4c")
BLUE = QColor("#4687c8")
GREEN = QColor("#3c954a")
RED = QColor("#dc594d")
VIOLET = QColor("#a669d2")
TEAL = QColor("#3c8f97")
AMBER = QColor("#9e8028")
GREY = QColor("#848484")
PINK = QColor("#c66394")

#: Every literal colour the artwork may use. The contrast test walks this, so
#: a new accent has to be named here to be checked.
ACCENTS = (TAN, BLUE, GREEN, RED, VIOLET, TEAL, AMBER, GREY, PINK)


def _tool_accent(colour: QColor) -> QColor:
    hue, light, saturation = colorsys.rgb_to_hls(*colour.getRgbF()[:3])
    return QColor.fromRgbF(*colorsys.hls_to_rgb(hue, light, saturation + .6 * (1 - saturation)))


_TOOL_ACCENTS = {c.rgb(): _tool_accent(c) for c in ACCENTS if c != GREY}

#: A literal colour too dark to clear the accent floor against a dark backdrop
#: (black on Dark's `#353535` is about 1.7:1). It is only ever drawn as a line
#: over a wider `Role.INK` line along the same path, so the theme's own ink
#: carries its edge: invisible against the black on a light theme, a light
#: rim around it on a dark one. `tests/test_icon_art.py` holds every use to that.
BLACK = QColor("#000000")

#: Every colour that needs that ink edge. Kept apart from `ACCENTS`, whose
#: contrast floor these do not meet on their own.
EDGED = (BLACK,)

#: The document strip's badges sit over image content rather than a theme
#: backdrop, so they keep one look in every theme and are exempt from the
#: backdrop floor. `tests/test_icon_art.py` holds them to `strip-*` artwork.
BADGE_WHITE = QColor("#ffffff")
BADGE_AMBER = QColor("#ffc21a")
BADGE_AMBER_RIM = QColor("#b36b00")
BADGE_COLOURS = (BADGE_WHITE, BADGE_AMBER, BADGE_AMBER_RIM)

#: `(kind, paint, points)`, where `kind` is one of the shapes below and `paint`
#: is a `Role` or a literal `QColor`.
#:
#: - `"poly"`: a filled polygon, `(x1, y1, x2, y2, ...)`.
#: - `"rect"`: a filled rectangle, `(x, y, w, h)`.
#: - `"ellipse"`: a filled ellipse in its bounding box, `(x, y, w, h)`.
#: - `"ring"`: an unfilled ellipse, `(x, y, w, h, width)`.
#: - `"line"`: a round-capped stroke, `(x1, y1, x2, y2, width)`.
#:
#: A `lit-` prefix shades a face across its actual width in the lighting
#: direction. `mist` is an ellipse whose opacity falls away from its centre.
#: `"ring"` earns its place because a filled ellipse cannot make a hole: a
#: magnifier lens and a selection ellipse both need the shape outlined, and
#: painting a smaller translucent ellipse over a solid one darkens it rather
#: than clearing it.
Shape = tuple[str, "Role | QColor", tuple[float, ...]]


def ink_colour() -> QColor:
    """The palette colour `Role.INK` resolves to.

    `ButtonText`, not `WindowText`: see the module docstring.
    """
    app = QApplication.instance()
    if app is None:
        return QColor(Qt.black)
    return QColor(app.palette().color(QPalette.ButtonText))


def _resolve(paint: Role | QColor, ink: QColor) -> QColor:
    if paint is Role.INK:
        return QColor(ink)
    if paint is Role.INK_SOFT:
        soft = QColor(ink)
        soft.setAlpha(SOFT_ALPHA)
        return soft
    return QColor(paint)


def _lit_brush(colour: QColor, kind: str, points: tuple[float, ...]) -> QBrush:
    # Project onto the light axis: a diagonal pencil is much thinner across its facets than its
    # bounding box.
    if kind == "poly":
        stops = [x + y for x, y in zip(points[::2], points[1::2])]
        start, end = min(stops), max(stops)
    elif kind == "line":
        x1, y1, x2, y2, width = points
        ends = (x1 + y1, x2 + y2)
        cap = width / math.sqrt(2)
        start, end = min(ends) - cap, max(ends) + cap
    else:
        x, y, w, h = points
        centre = x + y + (w + h) / 2
        span = math.hypot(w, h) if kind == "ellipse" else w + h
        start, end = centre - span / 2, centre + span / 2
    light = QColor(*(round(c + (255 - c) * 0.68) for c in colour.getRgb()[:3]), colour.alpha())
    gradient = QLinearGradient(start / 2, start / 2, end / 2, end / 2)
    gradient.setColorAt(0, colour)
    gradient.setColorAt(0.23, light)
    gradient.setColorAt(0.52, colour)
    gradient.setColorAt(1, colour.darker(185))
    return QBrush(gradient)


def _colour_silhouette(shapes: tuple[Shape, ...]) -> QPainterPath:
    """Merge solid accents before stroking so touching faces have no internal seam."""
    outline = QPainterPath()
    for kind, paint, points in shapes:
        if isinstance(paint, Role) or paint in EDGED:
            continue
        path = QPainterPath()
        kind = kind.removeprefix("lit-")
        if kind == "poly":
            path.addPolygon(QPolygonF([QPointF(x, y) for x, y in zip(points[::2], points[1::2])]))
            path.closeSubpath()
        elif kind == "ellipse":
            path.addEllipse(QRectF(*points))
        elif kind in ("line", "ring"):
            *geometry, width = points
            if kind == "ring":
                path.addEllipse(QRectF(*geometry))
            else:
                x1, y1, x2, y2 = geometry
                path.moveTo(x1, y1)
                path.lineTo(x2, y2)
            stroker = QPainterPathStroker()
            stroker.setWidth(width)
            stroker.setCapStyle(Qt.RoundCap)
            path = stroker.createStroke(path)
        elif kind == "rect":
            path.addRect(QRectF(*points))
        outline = outline.united(path)
    return outline


@lru_cache(maxsize=len(ICON_NAMES))
def _named_silhouette(name: str) -> QPainterPath:
    # The same design-grid path serves every colour, state and physical size.
    return _colour_silhouette(ICON_SHAPES[name])


def _draw(
    painter: QPainter, shapes: tuple[Shape, ...], ink: QColor, tool_accents: bool = False
) -> None:
    for kind, paint, points in shapes:
        colour = _resolve(paint, ink)
        if tool_accents and isinstance(paint, QColor):
            colour = _TOOL_ACCENTS.get(paint.rgb(), colour)
        geometry_kind = kind.removeprefix("lit-")
        if geometry_kind in ("line", "ring"):
            *geometry, width = points
            if kind == "lit-line":
                colour = _lit_brush(colour, "line", points)
            elif kind == "lit-ring":
                colour = _lit_brush(colour, "ellipse", tuple(geometry))
            pen = QPen(colour, width)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            if geometry_kind == "line":
                x1, y1, x2, y2 = geometry
                painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))
            else:
                painter.drawEllipse(QRectF(*geometry))
            continue

        painter.setPen(Qt.NoPen)
        if kind.startswith("lit-"):
            kind = kind[4:]
            painter.setBrush(_lit_brush(colour, kind, points))
        elif kind == "mist":
            x, y, w, h = points
            gradient = QRadialGradient(x + w / 2, y + h / 2, w / 2, x + w * 0.42, y + h * 0.42)
            gradient.setColorAt(0, colour)
            gradient.setColorAt(0.46, QColor(colour.red(), colour.green(), colour.blue(),
                                             round(colour.alpha() * 0.69)))
            gradient.setColorAt(1, QColor(colour.red(), colour.green(), colour.blue(), 0))
            painter.setBrush(QBrush(gradient))
            kind = "ellipse"
        else:
            painter.setBrush(QBrush(colour))
        if kind == "rect":
            painter.drawRect(QRectF(*points))
        elif kind == "ellipse":
            painter.drawEllipse(QRectF(*points))
        elif kind == "poly":
            corners = [
                QPointF(points[i], points[i + 1]) for i in range(0, len(points), 2)
            ]
            painter.drawPolygon(QPolygonF(corners))
        else:
            raise ValueError(
                f"{kind!r} is not a known icon primitive; use one of "
                "'poly', 'rect', 'ellipse', 'ring' or 'line'"
            )


def paint_shapes(
    shapes: tuple[Shape, ...], size: int, ink: QColor, dpr: float = 1.0, *, lip: bool = False,
    pad: int = 0, rim_ink: QColor | None = None, solid_lip: bool = False,
    tool_accents: bool = False, menu: bool = False, outline: QPainterPath | None = None,
) -> QPixmap:
    """Render `shapes` from the 24x24 design grid onto a transparent pixmap.

    `pad` leaves a transparent inspection margin outside the scaled grid.
    The pixmap is Qt-allocated and never wrapped by numpy, so the project's
    rule about a QImage over a numpy buffer does not come into it.
    """
    extent = round((size + 2 * pad) * dpr)
    pixmap = QPixmap(extent, extent)
    pixmap.setDevicePixelRatio(dpr)
    pixmap.fill(Qt.transparent)

    painter = QPainter(pixmap)
    # Chrome, not document pixels: see the module docstring for why this is
    # the one place in the program that smooths anything.
    painter.setRenderHint(QPainter.Antialiasing, True)
    # Qt already scales a painter by its pixmap's devicePixelRatio; scaling by
    # it again drew every 2x icon at double size, clipped to one corner.
    painter.translate(pad, pad)
    painter.scale(size / GRID, size / GRID)
    try:
        if lip:
            # At menu size a subpixel lip can disappear between pixel centres.
            width = max(1.8, (2.3 if menu else 1.8) * GRID / round(size * dpr))
            rim = QColor(ink if rim_ink is None else rim_ink)
            if outline is None:
                outline = _colour_silhouette(shapes)
            if solid_lip or menu:
                bounds = outline.boundingRect()
                margin = min(bounds.left(), GRID - bounds.right(),
                             bounds.top(), GRID - bounds.bottom())
                width = min(width, 2 * margin)
            else:
                rim.setAlphaF(rim.alphaF() * 0.76)
                width *= 0.72
            pen = QPen(rim, width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            painter.strokePath(outline, pen)
        _draw(painter, shapes, ink, tool_accents)
    finally:
        painter.end()
    return pixmap


def paint_icon(name: str, size: int, ink: QColor, dpr: float = 1.0, *, cursor: bool = False,
               rim_ink: QColor | None = None, menu: bool = False) -> QPixmap:
    """Render the named icon. Raises on a name with no artwork behind it."""
    try:
        shapes = ICON_SHAPES[name]
    except KeyError:
        raise KeyError(
            f"{name!r} has no artwork in ICON_SHAPES; every name in "
            "daubed.core.icon_names.ICON_NAMES needs an entry here"
        ) from None
    picker = name.startswith("shape-")
    # These drawings use solid ink for the perimeter on their destination surface.
    if rim_ink is not None and (picker or name in (
        "layer-lock", "layer-raise", "layer-lower", "layer-add", "layer-remove",
        "frame-play", "file-open", "file-close",
    )):
        ink = rim_ink
    lip = name in _LIPPED and not cursor
    return paint_shapes(shapes, size, ink, dpr, lip=lip,
                        rim_ink=rim_ink, solid_lip=name in _SOLID_LIP,
                        tool_accents=picker or name.startswith("tool-"),
                        menu=menu and name not in PILOT_EFFECTS,
                        outline=_named_silhouette(name) if lip else None)


_SOLID_LIP = frozenset((
    "view-zoom-actual", "view-zoom-in", "view-zoom-out", "view-zoom-fit",
    "layer-add", "layer-remove", "layer-duplicate", "layer-merge-down",
    "frame-prev", "frame-onion",
)) | (_DOCK_TOOLS - {"tool-pan", "tool-ellipse"})


# Centre the opaque dashes on native 16 px rows and leave room between their round caps.
_MENU_MARQUEE = (
    ("line", Role.INK, (3.75, 3.75, 6.5, 3.75, 2)),
    ("line", Role.INK, (10.25, 3.75, 13.75, 3.75, 2)),
    ("line", Role.INK, (17.5, 3.75, 20.25, 3.75, 2)),
    ("line", Role.INK, (3.75, 20.25, 6.5, 20.25, 2)),
    ("line", Role.INK, (10.25, 20.25, 13.75, 20.25, 2)),
    ("line", Role.INK, (17.5, 20.25, 20.25, 20.25, 2)),
    ("line", Role.INK, (3.75, 3.75, 3.75, 6.5, 2)),
    ("line", Role.INK, (3.75, 10.25, 3.75, 13.75, 2)),
    ("line", Role.INK, (3.75, 17.5, 3.75, 20.25, 2)),
    ("line", Role.INK, (20.25, 3.75, 20.25, 6.5, 2)),
    ("line", Role.INK, (20.25, 10.25, 20.25, 13.75, 2)),
    ("line", Role.INK, (20.25, 17.5, 20.25, 20.25, 2)),
)
# Integer edges for 24 px, with room for a full 16 px texel in each dash.
_MENU_PARTIAL_MARQUEE = tuple(
    ("rect", Role.INK, rect) for rect in (
        (3, 3, 3, 3), (9, 3, 3, 3), (15, 3, 3, 3),
        (3, 15, 3, 3),
        (3, 9, 3, 3), (15, 9, 3, 3),
    )
)


#: The Canvas Size anchor arrow, as `(along, across)` offsets from the grid's
#: middle with the tip at +along: the head's three corners, then the shaft's
#: two ends. One drawing turned eight ways by `_anchor_arrow`, so the
#: diagonals cannot drift from the straight ones.
_ANCHOR_HEAD = ((8.5, 0.0), (1.0, 6.5), (1.0, -6.5))
_ANCHOR_SHAFT = ((2.0, 0.0), (-8.0, 0.0))
_ANCHOR_SHAFT_WIDTH = 3.0


def _anchor_arrow(dx: int, dy: int) -> tuple[Shape, ...]:
    """The anchor arrow pointing along `(dx, dy)`, each -1, 0 or 1, y down."""
    length = math.hypot(dx, dy)
    along_x, along_y = dx / length, dy / length
    across_x, across_y = -along_y, along_x

    def at(along: float, across: float) -> tuple[float, float]:
        return (
            round(GRID / 2 + along * along_x + across * across_x, 2),
            round(GRID / 2 + along * along_y + across * across_y, 2),
        )

    # Keep the small arrowheads as solid ink; an inset weakens their sloping edges.
    head = tuple(value for corner in _ANCHOR_HEAD for value in at(*corner))
    (x1, y1), (x2, y2) = (at(*end) for end in _ANCHOR_SHAFT)
    return (
        ("line", Role.INK, (x1, y1, x2, y2, _ANCHOR_SHAFT_WIDTH)),
        ("poly", Role.INK, head),
    )


def _rimmed_line(
    colour: QColor, x1: float, y1: float, x2: float, y2: float, width: float
) -> tuple[Shape, ...]:
    return (
        ("line", Role.INK, (x1, y1, x2, y2, width + RIM)),
        ("line", colour, (x1, y1, x2, y2, width)),
    )


# The top sheet sits on ink so its sloped edges survive a mid-tone menu highlight.
_LAYER_STACK: tuple[Shape, ...] = (
    ("poly", Role.INK_SOFT, (8, 14.5, 15, 17.5, 8, 20.5, 1, 17.5)),
    ("poly", Role.INK, (8, 9, 15, 12.75, 15, 14.25, 8, 18, 1.5, 14.25, 1.5, 12.75)),
    ("poly", BLUE, (8, 10.5, 12.5, 13.5, 8, 16.5, 3.5, 13.5)),
)


def _auto_arrows(shaft: float) -> tuple[Shape, ...]:
    # Blunt heads and shafts on the shared pixel grid keep their tips and slopes.
    return (
        ("rect", Role.INK, (6, 19, shaft, 2)),
        ("poly", Role.INK, (1, 19, 4, 18, 6, 18, 6, 23, 4, 23, 1, 21)),
        ("rect", Role.INK, (18 - shaft, 19, shaft, 2)),
        ("poly", Role.INK, (23, 19, 20, 18, 18, 18, 18, 23, 20, 23, 23, 21)),
    )


_AUTO_ARROWS = _auto_arrows(4.5)

_PICKER_EDGE = 2.2


def _shape_lines(points, width: float = _PICKER_EDGE) -> tuple[Shape, ...]:
    return tuple(
        ("line", Role.INK, (*start, *end, width))
        for start, end in zip(points, points[1:] + points[:1])
    )


def _picker_shape(name: str) -> tuple[Shape, ...]:
    points = shape_points(name, Rect(3, 3, 18, 18))
    if name == "heart":
        # Keep the notch and tip exactly on axis while simplifying each half.
        middle = len(points) // 2
        steps = list(range(10, middle, 10))
        points = points[[0, *steps, middle, *(len(points) - i for i in reversed(steps))]]
    corners = [tuple(point) for point in points.tolist()]
    # Keep the long diagonals and arrow tips readable on mid-tone highlighted rows.
    width = 2.45 if name in ("star_4", "star_6") or name.startswith("arrow_") else _PICKER_EDGE
    return (("lit-poly", TEAL, tuple(value for point in corners for value in point)),
            *_shape_lines(corners, width))


#: Every icon's geometry, keyed by the semantic names in `icons.ICON_NAMES`.
#: The two lists are kept equal by a test, not by care.
#:
#: **Grouped the way the vocabulary is**, tools first: they are the block the
#: Tools dock shows icon-only, so they are the ones that have to be legible
#: and mutually distinguishable at a glance, and the rest of the set only ever
#: appears beside its own text label.
#:
#: **Every icon carries at least one `Role.INK` or `Role.INK_SOFT` part**, so
#: that every one of them visibly changes with the theme. An icon drawn purely
#: in accents would look identical in Dark and read as unthemed next to the
#: rest; a test pins it rather than leaving it to review.
ICON_SHAPES: dict[str, tuple[Shape, ...]] = {
    "shape-rectangle": (
        ("lit-rect", TEAL, (3, 3, 18, 18)),
        *_shape_lines([(3, 3), (21, 3), (21, 21), (3, 21)]),
    ),
    "shape-ellipse": (
        ("lit-ellipse", TEAL, (3, 3, 18, 18)),
        # Keep a full-coverage pixel near the ellipse's diagonal edge at both 16 and 24 px.
        ("ring", Role.INK, (3, 3, 18, 18, 2.8)),
    ),
    **{
        f"shape-{name}": _picker_shape(name)
        for name in ("rounded_rectangle", *SHAPE_UNIT_POLYGONS)
    },
    # --- tools ----------------------------------------------------------
    "tool-pencil": (
        ("lit-poly", TAN, (9.8, 18, 21.3, 6.5, 17.5, 2.7, 6, 14.2)),
        ("lit-poly", GREY, (19, 8.8, 21.3, 6.5, 17.5, 2.7, 15.2, 5)),
        ("poly", Role.INK, (9.8, 18, 6, 14.2, 4.3, 19.7)),
    ),
    "tool-brush": (
        ("line", TAN, (20, 4, 12.5, 11.5, 3.4)),
        ("line", GREY, (12, 12, 9.8, 14.2, 4.6)),
        ("poly", BLUE, (10.8, 13.2, 12.8, 15.2, 5, 20)),
        ("line", Role.INK_SOFT, (3, 21.5, 9, 21.5, 1.6)),
    ),
    "tool-eraser": (
        ("poly", PINK, (19.47, 8.47, 10.47, 17.47, 5.53, 12.53, 14.53, 3.53)),
        ("poly", GREY, (14.97, 12.97, 10.47, 17.47, 5.53, 12.53, 10.03, 8.03)),
        ("line", Role.INK_SOFT, (4, 21, 14, 21, 1.6)),
    ),
    # Painted back to front: puddle, the run down the outside of the right
    # wall, then the handle, rim and body over the top of it. Order is what
    # makes this read as paint leaving the bucket rather than as a green
    # shape standing beside a blue one.
    "tool-fill": (
        ("lit-ellipse", GREEN, (3, 18.3, 18, 4.4)),
        ("lit-poly", GREEN, (15, 5.5, 17.5, 5.5, 18.6, 12.5, 16.1, 12.5)),
        ("ellipse", GREEN, (15.6, 11, 3.6, 4.6)),
        ("line", Role.INK, (4.5, 5.5, 10, 1.2, 1.5)),
        ("line", Role.INK, (10, 1.2, 15.5, 5.5, 1.5)),
        ("ellipse", GREY, (3.6, 2.8, 12.8, 3.2)),
        ("lit-poly", BLUE, (4, 4.4, 16, 4.4, 14, 17.5, 6, 17.5)),
        ("ellipse", GREEN, (5, 3.4, 10, 2.0)),
    ),
    "tool-recolour": (
        ("rect", AMBER, (2, 2, 8, 8)),
        ("rect", VIOLET, (14, 14, 8, 8)),
        ("line", Role.INK, (10, 10, 12.5, 12.5, 2.2)),
        ("poly", Role.INK, (14.6, 14.6, 9.6, 13.4, 13.4, 9.6)),
    ),
    "tool-shapes": (
        ("poly", RED, (12, 1.5, 19, 8, 5, 8)),
        ("rect", TEAL, (3, 14, 9, 8)),
        ("ellipse", AMBER, (11, 14, 10, 8)),
        ("ring", Role.INK_SOFT, (3, 14, 9, 8, 1.2)),
    ),
    "tool-line": (
        ("line", Role.INK, (4.5, 19, 11, 6, 1.8)),
        ("line", Role.INK, (11, 6, 19.5, 12.5, 1.8)),
        ("ellipse", BLUE, (2, 16.5, 5, 5)),
        ("ellipse", BLUE, (17, 10, 5, 5)),
        ("ellipse", RED, (8.5, 3.5, 5, 5)),
    ),
    "tool-text": (
        ("line", Role.INK, (5, 20, 11.5, 4, 2.4)),
        ("line", Role.INK, (11.5, 4, 18, 20, 2.4)),
        ("line", Role.INK, (8, 14.5, 15, 14.5, 2.4)),
        ("line", BLUE, (21.5, 3, 21.5, 21, 1.8)),
    ),
    # A ramp in five stops, solid ink to nothing (soft ink stacked 3x, 2x, 1x),
    # framed so the empty end keeps its edge; the drag that lays it underneath.
    "tool-gradient": (
        ("rect", Role.INK, (3, 3, 3.6, 12)),
        ("rect", Role.INK_SOFT, (6.6, 3, 10.8, 12)),
        ("rect", Role.INK_SOFT, (6.6, 3, 7.2, 12)),
        ("rect", Role.INK_SOFT, (6.6, 3, 3.6, 12)),
        ("line", Role.INK, (3, 3, 21, 3, 2)),
        ("line", Role.INK, (21, 3, 21, 15, 2)),
        ("line", Role.INK, (21, 15, 3, 15, 2)),
        ("line", Role.INK, (3, 15, 3, 3, 2)),
        ("line", BLUE, (5, 19.5, 16, 19.5, 2.2)),
        ("lit-poly", BLUE, (21.5, 19.5, 15.5, 16.5, 15.5, 22.5)),
        ("lit-ellipse", BLUE, (2.5, 17.25, 4.5, 4.5)),
    ),
    "tool-eyedropper": (
        ("poly", GREY, (19.27, 7.27, 10.27, 16.27, 7.73, 13.73, 16.73, 4.73)),
        ("ellipse", BLUE, (16, 2, 6.5, 6.5)),
        ("poly", Role.INK, (10.27, 16.27, 7.73, 13.73, 6, 18)),
        ("ellipse", RED, (2, 17, 5, 5)),
    ),
    "tool-clone": (
        ("rect", GREY, (4, 16, 16, 5)),
        ("poly", TAN, (10, 8, 14, 8, 15, 16.5, 9, 16.5)),
        ("ellipse", TAN, (8.5, 3, 7, 6)),
        ("line", RED, (19, 2, 19, 8, 1.4)),
        ("line", RED, (16, 5, 22, 5, 1.4)),
        ("line", Role.INK_SOFT, (4, 22.2, 20, 22.2, 1.6)),
    ),
    # A fingertip dragging a streak that thins from left to right: full
    # colour, then narrower, then a faint ink tail where the colour ran out.
    "tool-smudge": (
        ("line", BLUE, (4, 18.5, 9, 18.5, 5.0)),
        ("line", BLUE, (9, 18.5, 14, 18.5, 3.0)),
        ("line", Role.INK_SOFT, (14, 18.5, 21, 18.5, 1.6)),
        ("line", TAN, (19.5, 4, 12, 12.5, 5.5)),
        ("line", GREY, (18.4, 5.6, 16, 8.4, 2.2)),
    ),
    # The Brush, its paint swapped for violet, and the Wand's
    # four-point sparkle where the Brush has plain canvas.
    "tool-effect-brush": (
        ("line", TAN, (20, 4, 12.5, 11.5, 3.4)),
        ("line", GREY, (12, 12, 9.8, 14.2, 4.6)),
        ("poly", VIOLET, (10.8, 13.2, 12.8, 15.2, 5, 20)),
        ("poly", AMBER, (6, 1.5, 7.2, 4.8, 10.5, 6, 7.2, 7.2, 6, 10.5, 4.8, 7.2, 1.5, 6, 4.8, 4.8)),
        ("line", Role.INK_SOFT, (3, 21.5, 9, 21.5, 1.6)),
    ),
    # The Brush with the Smart Fill effect's patch, a strip with a pad,
    # where the Effect Brush has its sparkle.
    "tool-smart-fill-brush": (
        ("line", TAN, (20, 4, 12.5, 11.5, 3.4)),
        ("line", GREY, (12, 12, 9.8, 14.2, 4.6)),
        ("poly", BLUE, (10.8, 13.2, 12.8, 15.2, 5, 20)),
        ("line", TAN, (3.5, 10.5, 10.5, 3.5, 4.4)),
        ("poly", Role.INK_SOFT, (7, 4.8, 9.2, 7, 7, 9.2, 4.8, 7)),
        ("line", Role.INK_SOFT, (3, 21.5, 9, 21.5, 1.6)),
    ),
    # Four rules of a grid: the outer two straight, the middle two bowed
    # upward where the arrow has pushed them.
    "tool-liquify": (
        ("line", Role.INK_SOFT, (3, 4.5, 21, 4.5, 1.5)),
        ("line", Role.INK, (3, 11, 7.5, 7.85, 1.8)),
        ("line", Role.INK, (7.5, 7.85, 12, 6.5, 1.8)),
        ("line", Role.INK, (12, 6.5, 16.5, 7.85, 1.8)),
        ("line", Role.INK, (16.5, 7.85, 21, 11, 1.8)),
        ("line", Role.INK, (3, 17.5, 7.5, 14.35, 1.8)),
        ("line", Role.INK, (7.5, 14.35, 12, 13, 1.8)),
        ("line", Role.INK, (12, 13, 16.5, 14.35, 1.8)),
        ("line", Role.INK, (16.5, 14.35, 21, 17.5, 1.8)),
        ("line", Role.INK_SOFT, (3, 21.5, 21, 21.5, 1.5)),
        ("poly", PINK, (12, 9.5, 15.5, 15, 13.2, 15, 13.2, 19.5, 10.8, 19.5, 10.8, 15, 8.5, 15)),
    ),
    "tool-select": (
        # Keep the wash off the dashes: they mark a selection, not a bevel.
        ("lit-rect", Role.INK_SOFT, (5.5, 6.5, 13, 11)),
        ("line", Role.INK, (4, 5, 8, 5, 2)),
        ("line", Role.INK, (11, 5, 15, 5, 2)),
        ("line", Role.INK, (18, 5, 20, 5, 2)),
        ("line", Role.INK, (4, 19, 6, 19, 2)),
        ("line", Role.INK, (9, 19, 13, 19, 2)),
        ("line", Role.INK, (16, 19, 20, 19, 2)),
        ("line", Role.INK, (4, 5, 4, 8, 2)),
        ("line", Role.INK, (4, 11, 4, 15, 2)),
        ("line", Role.INK, (20, 5, 20, 9, 2)),
        ("line", Role.INK, (20, 12, 20, 16, 2)),
    ),
    "tool-ellipse": (
        ("lit-ellipse", Role.INK_SOFT, (4, 6, 16, 12)),
        ("ring", Role.INK, (4, 6, 16, 12, 2.6)),
    ),
    "tool-lasso": (
        ("line", Role.INK, (6, 6.5, 11.5, 4.5, 2.5)),
        ("line", Role.INK, (15, 4.5, 19, 9, 2.4)),
        ("line", Role.INK, (19.5, 12.5, 16, 17, 2.4)),
        ("line", Role.INK, (12.5, 18, 8, 17, 2.4)),
        ("line", Role.INK, (4.25, 13.5, 3.75, 10, 2.4)),
        ("line", Role.INK, (7.5, 16.5, 4.5, 20.5, 2.4)),
        ("ellipse", AMBER, (2, 17.5, 5, 5)),
    ),
    "tool-wand": (
        ("line", Role.INK, (4, 20, 14, 10, 4.0)),
        ("line", BLACK, (4, 20, 14, 10, 2.4)),
        ("lit-poly", AMBER, (17, 1.5, 18.8, 5.2, 22.5, 7, 18.8, 8.8,
                             17, 12.5, 15.2, 8.8, 11.5, 7, 15.2, 5.2)),
        ("poly", Role.INK, (7, 3.5, 8.2, 5.8, 10.5, 7, 8.2, 8.2,
                            7, 10.5, 5.8, 8.2, 3.5, 7, 5.8, 5.8)),
    ),
    "tool-move": (
        (
            "poly",
            Role.INK,
            (
                11, 2, 13, 2, 16.5, 6, 13.5, 6, 13.5, 10.5, 18, 10.5, 18, 7.5, 22, 11,
                22, 13, 18, 16.5, 18, 13.5, 13.5, 13.5, 13.5, 18, 16.5, 18, 13, 22, 11, 22,
                7.5, 18, 10.5, 18, 10.5, 13.5, 6, 13.5, 6, 16.5, 2, 13, 2, 11,
                6, 7.5, 6, 10.5, 10.5, 10.5, 10.5, 6, 7.5, 6,
            ),
        ),
        ("rect", BLUE, (10.5, 10.5, 3, 3)),
    ),
    "tool-bounds": (
        ("ring", Role.INK_SOFT, (3.5, 3.5, 17, 17, 1.8)),
        ("line", RED, (12, 2.5, 12, 21.5, 1.8)),
        ("line", RED, (2.5, 12, 21.5, 12, 1.8)),
    ),
    "tool-spray": (
        ("rect", TEAL, (5, 8, 8, 13)),
        ("rect", GREY, (7, 4.5, 4, 3.5)),
        ("rect", Role.INK, (15, 3, 3, 3)),
        ("rect", Role.INK, (20, 6, 3, 3)),
        ("rect", Role.INK, (15, 9, 3, 3)),
        ("rect", Role.INK, (20, 12, 3, 3)),
        ("rect", Role.INK, (15, 15, 3, 3)),
        ("rect", Role.INK, (20, 18, 3, 3)),
    ),
    "tool-pan": (
        ("poly", TAN, (6, 12, 18, 12, 18, 17, 15, 21.5, 9, 21.5, 6, 17)),
        ("line", Role.INK, (8, 13, 8, 6.5, 2.4)),
        ("line", Role.INK, (11, 12, 11, 3.5, 2.4)),
        ("line", Role.INK, (14, 12, 14, 4, 2.4)),
        ("line", Role.INK, (17, 13, 17, 6.5, 2.4)),
        ("line", Role.INK, (6.5, 16, 3, 11.5, 2.4)),
    ),
    "tool-zoom": (
        ("ring", Role.INK, (3, 3, 14, 14, 2.2)),
        ("line", Role.INK, (15, 15, 21, 21, 2.6)),
        ("ellipse", BLUE, (7.5, 7.5, 5, 5)),
    ),
    # --- files ----------------------------------------------------------
    "file-new": (
        ("poly", Role.INK_SOFT, (5, 1.5, 13.5, 1.5, 19.5, 7.5, 19.5, 22, 5, 22)),
        ("poly", Role.INK, (13.5, 1.5, 19.5, 7.5, 13.5, 7.5)),
        ("line", GREEN, (12, 11, 12, 19, 2.2)),
        ("line", GREEN, (8, 15, 16, 15, 2.2)),
    ),
    "file-open": (
        ("poly", Role.INK, (1.5, 4.5, 9, 4.5, 12, 7.5, 22.5, 7.5, 22.5, 10.5,
                            23.5, 10.5, 20, 19.5, 1.5, 19.5)),
        ("poly", AMBER, (3, 6, 8.5, 6, 11.5, 9, 19.5, 9, 19.5, 19.5, 3, 19.5)),
        ("poly", TAN, (3.5, 20, 6, 12, 21.5, 12, 19, 20)),
        ("line", Role.INK_SOFT, (2, 20.8, 20, 20.8, 1.6)),
    ),
    "file-save": (
        ("rect", BLUE, (3, 3, 18, 18)),
        ("rect", GREY, (8, 3, 8, 6)),
        ("rect", Role.INK_SOFT, (6, 13, 12, 8)),
    ),
    "file-save-as": (
        ("rect", BLUE, (2, 3, 15, 15)),
        ("rect", GREY, (6, 3, 7, 5)),
        ("rect", Role.INK_SOFT, (4, 11, 11, 7)),
        ("poly", Role.INK, (14.25, 15.75, 19.5, 10.5, 22.5, 13.5, 17.25, 18.75, 12.75, 20.25)),
        ("poly", AMBER, (15.75, 16.5, 19.5, 12.75, 20.25, 13.5, 16.5, 17.25)),
    ),
    "file-save-all": (
        ("rect", Role.INK_SOFT, (2, 2, 14, 14)),
        ("rect", BLUE, (8, 8, 14, 14)),
        ("rect", GREY, (12, 8, 6, 4.5)),
        ("rect", Role.INK_SOFT, (10.5, 15.5, 9, 6.5)),
    ),
    "file-close": (
        ("poly", Role.INK_SOFT, (5, 1.5, 13.5, 1.5, 19.5, 7.5, 19.5, 22, 5, 22)),
        ("poly", Role.INK, (13.5, 1.5, 19.5, 7.5, 13.5, 7.5)),
        ("line", Role.INK, (8.5, 11.5, 15.5, 18.5, 3.6)),
        ("line", Role.INK, (15.5, 11.5, 8.5, 18.5, 3.6)),
        ("line", RED, (8.5, 11.5, 15.5, 18.5, 1.8)),
        ("line", RED, (15.5, 11.5, 8.5, 18.5, 1.8)),
    ),
    # --- edit -----------------------------------------------------------
    # A half-annulus: the outer semicircle left to right over the top, then
    # the inner one back again. One polygon draws a smooth thick arc where a
    # chain of straight segments reads as a blobby "n" at 16px, which is what
    # the first attempt at these two did.
    "edit-undo": (
        (
            "poly",
            Role.INK,
            (
                3.5, 13.5, 4.64, 9.25, 7.75, 6.14, 12, 5, 16.25, 6.14,
                19.36, 9.25, 20.5, 13.5, 17.5, 13.5, 16.76, 10.75,
                14.75, 8.74, 12, 8, 9.25, 8.74, 7.24, 10.75, 6.5, 13.5,
            ),
        ),
        ("poly", BLUE, (5, 19.5, 1.5, 13.5, 8.5, 13.5)),
    ),
    "edit-redo": (
        (
            "poly",
            Role.INK,
            (
                3.5, 13.5, 4.64, 9.25, 7.75, 6.14, 12, 5, 16.25, 6.14,
                19.36, 9.25, 20.5, 13.5, 17.5, 13.5, 16.76, 10.75,
                14.75, 8.74, 12, 8, 9.25, 8.74, 7.24, 10.75, 6.5, 13.5,
            ),
        ),
        ("poly", GREEN, (19, 19.5, 15.5, 13.5, 22.5, 13.5)),
    ),
    # The same annulus construction taken most of the way round, anticlockwise
    # from the top left, with its head at the top right pointing back across
    # the gap: a value going back to where it started, not a step undone.
    "value-reset": (
        (
            "poly",
            Role.INK,
            (
                6.54, 5.99, 4.35, 8.8, 3.5, 12.25, 4.15, 15.75, 6.17, 18.68,
                9.21, 20.53, 12.74, 20.97, 16.14, 19.92, 18.82, 17.58,
                21, 14.34, 21, 10.78, 18.89, 7.52, 16.25, 5.14,
                14.75, 7.74, 16.46, 9.28, 17.39, 11.39, 17.37, 13.69,
                16.41, 15.78, 14.68, 17.3, 12.48, 17.98, 10.19, 17.7,
                8.23, 16.5, 6.92, 14.6, 6.5, 12.34, 7.05, 10.1, 8.46, 8.29,
            ),
        ),
        ("poly", Role.INK, (17.25, 3.41, 11.17, 3.94, 13.75, 9.47)),
        ("lit-poly", AMBER, (15.75, 4.65, 12.9, 4.9, 14.1, 7.5)),
    ),
    "edit-cut": (
        ("line", Role.INK, (8.5, 15, 16, 2.5, 2.0)),
        ("line", Role.INK, (15.5, 15, 8, 2.5, 2.0)),
        ("ring", Role.INK, (2.625, 13.125, 8.25, 8.25, 3.6)),
        ("ring", Role.INK, (13.125, 13.125, 8.25, 8.25, 3.6)),
        ("lit-ring", RED, (2.625, 13.125, 8.25, 8.25, 1.6)),
        ("lit-ring", RED, (13.125, 13.125, 8.25, 8.25, 1.6)),
    ),
    "edit-copy": (
        ("rect", Role.INK_SOFT, (3, 2, 12, 15)),
        ("poly", BLUE, (9, 7, 17, 7, 21, 11, 21, 22, 9, 22)),
        ("poly", Role.INK, (17, 7, 21, 11, 17, 11)),
    ),
    "edit-paste": (
        ("rect", Role.INK, (4.5, 4.5, 15, 18)),
        ("rect", TAN, (6, 6, 12, 15)),
        ("rect", Role.INK, (7.5, 1.5, 9, 6)),
        ("rect", GREY, (9, 3, 6, 3)),
        ("rect", Role.INK_SOFT, (7.5, 9, 9, 10.5)),
    ),
    # The selection commands share `tool-select`'s dash rhythm, at a size that
    # leaves room for what each one does to it.
    "selection-copy": _MENU_PARTIAL_MARQUEE + (
        ("poly", BLUE, (12, 13.5, 18, 13.5, 22.5, 18, 22.5, 22.5, 12, 22.5)),
        ("poly", Role.INK, (18, 13.5, 22.5, 18, 18, 18)),
    ),
    "selection-paste": _MENU_PARTIAL_MARQUEE + (
        ("rect", Role.INK, (12, 14, 10, 8)),
        ("rect", TAN, (13.5, 15, 7, 5.5)),
        ("rect", GREY, (15, 14, 4, 2.5)),
        ("rect", Role.INK_SOFT, (15, 16.5, 4, 3)),
    ),
    "selection-erase": _MENU_MARQUEE + (
        ("poly", PINK, (16.88, 10.58, 10.58, 16.88, 7.12, 13.42, 13.42, 7.12)),
        ("poly", GREY, (13.73, 13.73, 10.58, 16.88, 7.12, 13.42, 10.27, 10.27)),
    ),
    "select-all": (
        ("line", Role.INK, (8, 3.75, 9.75, 3.75, 2)),
        ("line", Role.INK, (14.25, 3.75, 16, 3.75, 2)),
        ("line", Role.INK, (8, 20.25, 9.75, 20.25, 2)),
        ("line", Role.INK, (14.25, 20.25, 16, 20.25, 2)),
        ("line", Role.INK, (3.75, 8, 3.75, 9.75, 2)),
        ("line", Role.INK, (3.75, 14.25, 3.75, 16, 2)),
        ("line", Role.INK, (20.25, 8, 20.25, 9.75, 2)),
        ("line", Role.INK, (20.25, 14.25, 20.25, 16, 2)),
        ("rect", BLUE, (1.5, 1.5, 3.75, 3.75)),
        ("rect", BLUE, (18.75, 1.5, 3.75, 3.75)),
        ("rect", BLUE, (1.5, 18.75, 3.75, 3.75)),
        ("rect", BLUE, (18.75, 18.75, 3.75, 3.75)),
    ),
    "select-none": (
        ("line", Role.INK_SOFT, (3, 4, 6.5, 4, 1.6)),
        ("line", Role.INK_SOFT, (9.5, 4, 14.5, 4, 1.6)),
        ("line", Role.INK_SOFT, (17.5, 4, 21, 4, 1.6)),
        ("line", Role.INK_SOFT, (3, 20, 6.5, 20, 1.6)),
        ("line", Role.INK_SOFT, (9.5, 20, 14.5, 20, 1.6)),
        ("line", Role.INK_SOFT, (17.5, 20, 21, 20, 1.6)),
        ("line", Role.INK_SOFT, (3, 5.6, 3, 7, 1.6)),
        ("line", Role.INK_SOFT, (3, 10, 3, 14, 1.6)),
        ("line", Role.INK_SOFT, (3, 17, 3, 18.4, 1.6)),
        ("line", Role.INK_SOFT, (21, 5.6, 21, 7, 1.6)),
        ("line", Role.INK_SOFT, (21, 10, 21, 14, 1.6)),
        ("line", Role.INK_SOFT, (21, 17, 21, 18.4, 1.6)),
        ("line", RED, (4, 20.5, 20, 3.5, 2.4)),
    ),
    # The selection frame with `effect-feather`'s quill inside it, smaller.
    "select-feather": _MENU_MARQUEE + (
        ("poly", Role.INK, (17.5, 6.5, 16.5, 11.5, 13, 15, 8.5, 16, 7.5, 15, 8.5, 10.5, 12, 7.5)),
        (
            "poly",
            TEAL,
            (15.5, 8.5, 15, 11, 12.5, 13.5, 9.5, 14.5, 10, 11, 12.5, 9),
        ),
        ("line", Role.INK, (7, 17, 15, 9, 2.4)),
    ),
    "edit-commit": (
        ("line", Role.INK_SOFT, (3, 4, 6.5, 4, 1.6)),
        ("line", Role.INK_SOFT, (9.5, 4, 14.5, 4, 1.6)),
        ("line", Role.INK_SOFT, (17.5, 4, 21, 4, 1.6)),
        ("line", Role.INK_SOFT, (3, 20, 6.5, 20, 1.6)),
        ("line", Role.INK_SOFT, (9.5, 20, 14.5, 20, 1.6)),
        ("line", Role.INK_SOFT, (17.5, 20, 21, 20, 1.6)),
        ("line", Role.INK_SOFT, (3, 5.6, 3, 7, 1.6)),
        ("line", Role.INK_SOFT, (3, 10, 3, 14, 1.6)),
        ("line", Role.INK_SOFT, (3, 17, 3, 18.4, 1.6)),
        ("line", Role.INK_SOFT, (21, 5.6, 21, 7, 1.6)),
        ("line", Role.INK_SOFT, (21, 10, 21, 14, 1.6)),
        ("line", Role.INK_SOFT, (21, 17, 21, 18.4, 1.6)),
        ("line", GREEN, (6, 12.5, 10.5, 17, 3.0)),
        ("line", GREEN, (10.5, 17, 19, 7, 3.0)),
    ),
    "edit-preferences": (
        ("line", Role.INK, (3, 6.75, 21, 6.75, 2)),
        ("line", Role.INK, (3, 12.75, 21, 12.75, 2)),
        ("line", Role.INK, (3, 18.75, 21, 18.75, 2)),
        ("ellipse", BLUE, (13, 3.75, 6, 6)),
        ("ellipse", AMBER, (4.5, 9.75, 6, 6)),
        ("ellipse", GREEN, (10, 15.75, 6, 6)),
    ),
    # --- view -----------------------------------------------------------
    "view-zoom-in": (
        ("ring", Role.INK, (3, 3, 14, 14, 2.2)),
        ("line", Role.INK, (15, 15, 21, 21, 2.6)),
        ("line", GREEN, (10, 6, 10, 14, 2.0)),
        ("line", GREEN, (6, 10, 14, 10, 2.0)),
    ),
    "view-zoom-out": (
        ("ring", Role.INK, (3, 3, 14, 14, 2.2)),
        ("line", Role.INK, (15, 15, 21, 21, 2.6)),
        ("line", RED, (6, 10, 14, 10, 2.0)),
    ),
    "view-zoom-fit": (
        ("ring", Role.INK_SOFT, (7, 7, 10, 10, 1.8)),
        ("poly", BLUE, (2, 2, 9.5, 3, 3, 9.5)),
        ("poly", BLUE, (22, 2, 21, 9.5, 14.5, 3)),
        ("poly", BLUE, (2, 22, 3, 14.5, 9.5, 21)),
        ("poly", BLUE, (22, 22, 14.5, 21, 21, 14.5)),
    ),
    "view-zoom-actual": (
        ("line", Role.INK, (7, 6, 7, 18, 2.2)),
        ("line", Role.INK, (5, 8, 7, 6, 2.2)),
        ("line", Role.INK, (17, 6, 17, 18, 2.2)),
        ("line", Role.INK, (15, 8, 17, 6, 2.2)),
        ("ellipse", BLUE, (10.8, 7, 2.6, 2.6)),
        ("ellipse", BLUE, (10.8, 15, 2.6, 2.6)),
    ),
    "view-grid": (
        ("rect", TEAL, (9, 9, 6, 6)),
        ("line", Role.INK_SOFT, (9, 4.5, 9, 19.5, 1.6)),
        ("line", Role.INK_SOFT, (15, 4.5, 15, 19.5, 1.6)),
        ("line", Role.INK_SOFT, (4.5, 9, 19.5, 9, 1.6)),
        ("line", Role.INK_SOFT, (4.5, 15, 19.5, 15, 1.6)),
        # Straight, aligned edges keep the frame distinct on the checked face.
        ("rect", Role.INK, (1.5, 1.5, 21, 3)),
        ("rect", Role.INK, (1.5, 19.5, 21, 3)),
        ("rect", Role.INK, (1.5, 4.5, 3, 15)),
        ("rect", Role.INK, (19.5, 4.5, 3, 15)),
    ),
    "view-tiling": (
        ("rect", Role.INK_SOFT, (2, 2, 5.5, 5.5)),
        ("rect", Role.INK_SOFT, (9.25, 2, 5.5, 5.5)),
        ("rect", Role.INK_SOFT, (16.5, 2, 5.5, 5.5)),
        ("rect", Role.INK_SOFT, (2, 9.25, 5.5, 5.5)),
        ("rect", TEAL, (9.25, 9.25, 5.5, 5.5)),
        ("rect", Role.INK_SOFT, (16.5, 9.25, 5.5, 5.5)),
        ("rect", Role.INK_SOFT, (2, 16.5, 5.5, 5.5)),
        ("rect", Role.INK_SOFT, (9.25, 16.5, 5.5, 5.5)),
        ("rect", Role.INK_SOFT, (16.5, 16.5, 5.5, 5.5)),
    ),
    # A stroke and its reflection across the axis. An S rather than anything
    # symmetric, so the teal copy reads as mirrored rather than repeated.
    "view-mirror-h": (
        ("line", Role.INK_SOFT, (12, 2, 12, 4.5, 1.6)),
        ("line", Role.INK_SOFT, (12, 8, 12, 10, 1.6)),
        ("line", Role.INK_SOFT, (12, 14, 12, 16, 1.6)),
        ("line", Role.INK_SOFT, (12, 19.5, 12, 22, 1.6)),
        ("line", Role.INK, (9.5, 4.5, 6, 3.5, 2.2)),
        ("line", Role.INK, (6, 3.5, 3.8, 6.5, 2.2)),
        ("line", Role.INK, (3.8, 6.5, 5, 10.5, 2.2)),
        ("line", Role.INK, (5, 10.5, 8, 13.5, 2.2)),
        ("line", Role.INK, (8, 13.5, 9, 17.5, 2.2)),
        ("line", Role.INK, (9, 17.5, 6.5, 20.5, 2.2)),
        ("line", Role.INK, (6.5, 20.5, 3.5, 19.5, 2.2)),
        ("line", TEAL, (14.5, 4.5, 18, 3.5, 2.2)),
        ("line", TEAL, (18, 3.5, 20.2, 6.5, 2.2)),
        ("line", TEAL, (20.2, 6.5, 19, 10.5, 2.2)),
        ("line", TEAL, (19, 10.5, 16, 13.5, 2.2)),
        ("line", TEAL, (16, 13.5, 15, 17.5, 2.2)),
        ("line", TEAL, (15, 17.5, 17.5, 20.5, 2.2)),
        ("line", TEAL, (17.5, 20.5, 20.5, 19.5, 2.2)),
    ),
    "view-mirror-v": (
        ("line", Role.INK_SOFT, (2, 12, 4.5, 12, 1.6)),
        ("line", Role.INK_SOFT, (8, 12, 10, 12, 1.6)),
        ("line", Role.INK_SOFT, (14, 12, 16, 12, 1.6)),
        ("line", Role.INK_SOFT, (19.5, 12, 22, 12, 1.6)),
        ("line", Role.INK, (4.5, 9.5, 3.5, 6, 2.2)),
        ("line", Role.INK, (3.5, 6, 6.5, 3.8, 2.2)),
        ("line", Role.INK, (6.5, 3.8, 10.5, 5, 2.2)),
        ("line", Role.INK, (10.5, 5, 13.5, 8, 2.2)),
        ("line", Role.INK, (13.5, 8, 17.5, 9, 2.2)),
        ("line", Role.INK, (17.5, 9, 20.5, 6.5, 2.2)),
        ("line", Role.INK, (20.5, 6.5, 19.5, 3.5, 2.2)),
        ("line", TEAL, (4.5, 14.5, 3.5, 18, 2.2)),
        ("line", TEAL, (3.5, 18, 6.5, 20.2, 2.2)),
        ("line", TEAL, (6.5, 20.2, 10.5, 19, 2.2)),
        ("line", TEAL, (10.5, 19, 13.5, 16, 2.2)),
        ("line", TEAL, (13.5, 16, 17.5, 15, 2.2)),
        ("line", TEAL, (17.5, 15, 20.5, 17.5, 2.2)),
        ("line", TEAL, (20.5, 17.5, 19.5, 20.5, 2.2)),
    ),
    # The mirror icons' S and seam, with the teal copy repeated beside it in
    # the same orientation rather than reflected: a stroke that wraps.
    "view-tile-h": (
        ("line", Role.INK_SOFT, (12, 2, 12, 4.5, 1.6)),
        ("line", Role.INK_SOFT, (12, 8, 12, 10, 1.6)),
        ("line", Role.INK_SOFT, (12, 14, 12, 16, 1.6)),
        ("line", Role.INK_SOFT, (12, 19.5, 12, 22, 1.6)),
        ("line", Role.INK, (9.5, 4.5, 6, 3.5, 2.2)),
        ("line", Role.INK, (6, 3.5, 3.8, 6.5, 2.2)),
        ("line", Role.INK, (3.8, 6.5, 5, 10.5, 2.2)),
        ("line", Role.INK, (5, 10.5, 8, 13.5, 2.2)),
        ("line", Role.INK, (8, 13.5, 9, 17.5, 2.2)),
        ("line", Role.INK, (9, 17.5, 6.5, 20.5, 2.2)),
        ("line", Role.INK, (6.5, 20.5, 3.5, 19.5, 2.2)),
        ("line", TEAL, (20.5, 4.5, 17, 3.5, 2.2)),
        ("line", TEAL, (17, 3.5, 14.8, 6.5, 2.2)),
        ("line", TEAL, (14.8, 6.5, 16, 10.5, 2.2)),
        ("line", TEAL, (16, 10.5, 19, 13.5, 2.2)),
        ("line", TEAL, (19, 13.5, 20, 17.5, 2.2)),
        ("line", TEAL, (20, 17.5, 17.5, 20.5, 2.2)),
        ("line", TEAL, (17.5, 20.5, 14.5, 19.5, 2.2)),
    ),
    "view-tile-v": (
        ("line", Role.INK_SOFT, (2, 12, 4.5, 12, 1.6)),
        ("line", Role.INK_SOFT, (8, 12, 10, 12, 1.6)),
        ("line", Role.INK_SOFT, (14, 12, 16, 12, 1.6)),
        ("line", Role.INK_SOFT, (19.5, 12, 22, 12, 1.6)),
        ("line", Role.INK, (4.5, 9.5, 3.5, 6, 2.2)),
        ("line", Role.INK, (3.5, 6, 6.5, 3.8, 2.2)),
        ("line", Role.INK, (6.5, 3.8, 10.5, 5, 2.2)),
        ("line", Role.INK, (10.5, 5, 13.5, 8, 2.2)),
        ("line", Role.INK, (13.5, 8, 17.5, 9, 2.2)),
        ("line", Role.INK, (17.5, 9, 20.5, 6.5, 2.2)),
        ("line", Role.INK, (20.5, 6.5, 19.5, 3.5, 2.2)),
        ("line", TEAL, (4.5, 20.5, 3.5, 17, 2.2)),
        ("line", TEAL, (3.5, 17, 6.5, 14.8, 2.2)),
        ("line", TEAL, (6.5, 14.8, 10.5, 16, 2.2)),
        ("line", TEAL, (10.5, 16, 13.5, 19, 2.2)),
        ("line", TEAL, (13.5, 19, 17.5, 20, 2.2)),
        ("line", TEAL, (17.5, 20, 20.5, 17.5, 2.2)),
        ("line", TEAL, (20.5, 17.5, 19.5, 14.5, 2.2)),
    ),
    # A filmstrip with its middle frame lit: one frame of several, shown alone.
    # The sprocket holes keep it apart from Frame Hue Shift's row of frames.
    "view-frames": (
        # Align the perforations at both menu sizes and leave room for the rims.
        *(("rect", Role.INK, (x, y, width, 3))
          for y in (3, 18) for x, width in ((3, 3), (9, 6), (18, 3))),
        ("rect", Role.INK_SOFT, (1.5, 7.5, 5, 9)),
        ("rect", Role.INK, (7, 7, 10, 10)),
        ("rect", TEAL, (9, 9, 6, 6)),
        ("rect", Role.INK_SOFT, (17.5, 7.5, 5, 9)),
    ),
    # A lamp shining on the floor. Not a bulb, which is Glow's, nor a sun.
    "view-light-preview": (
        ("poly", Role.INK, (8, 2, 16, 2, 18, 7, 6, 7)),
        ("poly", AMBER, (7, 8.5, 17, 8.5, 22, 20, 2, 20)),
        ("line", Role.INK_SOFT, (1.5, 22, 22.5, 22, 1.6)),
    ),
    # A run of swatches, the last wrapping back round to the first. The arrow is
    # squared off, not curved, so it does not read as Rotate or Undo.
    "view-palette-cycle": (
        ("rect", Role.INK, (1.5, 1.5, 21, 9)),
        ("rect", RED, (3, 3, 4.5, 6)),
        ("rect", AMBER, (7.5, 3, 4.5, 6)),
        ("rect", GREEN, (12, 3, 4.5, 6)),
        ("rect", BLUE, (16.5, 3, 4.5, 6)),
        ("line", Role.INK, (19.85, 13, 19.85, 20.5, 2.0)),
        ("line", Role.INK, (19.85, 20.5, 4.25, 20.5, 2.0)),
        ("line", Role.INK, (4.25, 20.5, 4.25, 16.5, 2.0)),
        ("poly", Role.INK, (4.25, 12, 1.2, 16.5, 7.3, 16.5)),
    ),
    # --- frames (the Layers panel's frame row) ---------------------------
    "frame-prev": (
        ("rect", Role.INK, (4, 5, 2.6, 14)),
        ("poly", TEAL, (20, 5, 8.5, 12, 20, 19)),
    ),
    "frame-next": (
        ("rect", Role.INK, (17.4, 5, 2.6, 14)),
        ("poly", TEAL, (4, 5, 15.5, 12, 4, 19)),
    ),
    "frame-onion": (
        ("rect", Role.INK_SOFT, (2, 2, 11, 11)),
        ("rect", Role.INK_SOFT, (6.5, 6.5, 11, 11)),
        ("rect", BLUE, (11, 11, 11, 11)),
    ),
    "frame-play": (
        ("poly", Role.INK, (4.5, 3, 6.5, 3, 21, 10.5, 21, 13.5, 6.5, 21, 4.5, 21)),
        ("poly", TEAL, (7.4, 7.2, 16.4, 12, 7.4, 16.8)),
    ),
    # --- image ----------------------------------------------------------
    "image-crop": (
        ("line", Role.INK, (6, 2, 6, 18, 2.2)),
        ("line", Role.INK, (6, 18, 22, 18, 2.2)),
        ("line", Role.INK, (2, 6, 18, 6, 2.2)),
        ("line", Role.INK, (18, 6, 18, 22, 2.2)),
        ("rect", BLUE, (8.2, 8.2, 7.6, 7.6)),
    ),
    "image-trim": (
        ("ellipse", BLUE, (6.5, 6.5, 11, 11)),
        ("line", Role.INK, (4, 4, 4, 8.5, 1.8)),
        ("line", Role.INK, (4, 4, 8.5, 4, 1.8)),
        ("line", Role.INK, (20, 4, 15.5, 4, 1.8)),
        ("line", Role.INK, (20, 4, 20, 8.5, 1.8)),
        ("line", Role.INK, (4, 20, 4, 15.5, 1.8)),
        ("line", Role.INK, (4, 20, 8.5, 20, 1.8)),
        ("line", Role.INK, (20, 20, 15.5, 20, 1.8)),
        ("line", Role.INK, (20, 20, 20, 15.5, 1.8)),
    ),
    # The faint frames below are four thin rects rather than four lines: round
    # caps overlapping at the corners would double the soft ink there.
    "image-resize": (
        ("rect", Role.INK_SOFT, (2, 2, 20, 1.6)),
        ("rect", Role.INK_SOFT, (2, 20.4, 20, 1.6)),
        ("rect", Role.INK_SOFT, (2, 3.6, 1.6, 16.8)),
        ("rect", Role.INK_SOFT, (20.4, 3.6, 1.6, 16.8)),
        ("rect", BLUE, (5, 11, 8, 8)),
        ("line", Role.INK, (11.5, 12.5, 16.5, 7.5, 2.0)),
        ("poly", Role.INK, (19.5, 4.5, 18.3, 9.66, 14.34, 5.7)),
    ),
    "image-canvas-size": (
        ("rect", Role.INK_SOFT, (2, 2, 20, 1.6)),
        ("rect", Role.INK_SOFT, (2, 20.4, 20, 1.6)),
        ("rect", Role.INK_SOFT, (2, 3.6, 1.6, 16.8)),
        ("rect", Role.INK_SOFT, (20.4, 3.6, 1.6, 16.8)),
        ("rect", Role.INK, (7.5, 7.5, 9, 9)),
        ("rect", BLUE, (9, 9, 6, 6)),
        ("poly", Role.INK, (12, 2.25, 15, 6, 9, 6)),
        ("poly", Role.INK, (12, 21.75, 9, 18, 15, 18)),
        ("poly", Role.INK, (2.25, 12, 6, 9, 6, 15)),
        ("poly", Role.INK, (21.75, 12, 18, 15, 18, 9)),
    ),
    "image-offset": (
        ("rect", Role.INK_SOFT, (2, 2, 20, 1.6)),
        ("rect", Role.INK_SOFT, (2, 14.4, 20, 1.6)),
        ("rect", Role.INK_SOFT, (2, 3.6, 1.6, 10.8)),
        ("rect", Role.INK_SOFT, (20.4, 3.6, 1.6, 10.8)),
        ("rect", Role.INK, (15, 6, 6, 6)),
        ("rect", BLUE, (16.5, 7.5, 3, 3)),
        ("rect", Role.INK, (3, 6, 4.5, 6)),
        ("rect", BLUE, (4.5, 7.5, 1.5, 3)),
        ("line", Role.INK, (4, 20, 16, 20, 2.0)),
        ("poly", Role.INK, (21, 20, 16, 17.3, 16, 22.7)),
    ),
    "image-flip-h": (
        ("line", Role.INK_SOFT, (12, 2, 12, 4.5, 1.6)),
        ("line", Role.INK_SOFT, (12, 8, 12, 10, 1.6)),
        ("line", Role.INK_SOFT, (12, 14, 12, 16, 1.6)),
        ("line", Role.INK_SOFT, (12, 19.5, 12, 22, 1.6)),
        ("poly", Role.INK, (3, 4.5, 4.5, 4.5, 10.5, 10.5, 10.5, 13.5, 4.5, 19.5, 3, 19.5)),
        ("poly", Role.INK, (21, 4.5, 19.5, 4.5, 13.5, 10.5, 13.5, 13.5, 19.5, 19.5, 21, 19.5)),
        ("poly", BLUE, (19.5, 8.5, 15.5, 12, 19.5, 15.5)),
    ),
    "image-flip-v": (
        ("line", Role.INK_SOFT, (2, 12, 4.5, 12, 1.6)),
        ("line", Role.INK_SOFT, (8, 12, 10, 12, 1.6)),
        ("line", Role.INK_SOFT, (14, 12, 16, 12, 1.6)),
        ("line", Role.INK_SOFT, (19.5, 12, 22, 12, 1.6)),
        ("poly", Role.INK, (4.5, 3, 19.5, 3, 19.5, 4.5, 13.5, 10.5, 10.5, 10.5, 4.5, 4.5)),
        ("poly", Role.INK, (4.5, 21, 4.5, 19.5, 10.5, 13.5, 13.5, 13.5, 19.5, 19.5, 19.5, 21)),
        ("poly", BLUE, (8.5, 19.5, 12, 15.5, 15.5, 19.5)),
    ),
    # The rotate arcs are `edit-undo`'s annulus construction, but set apart
    # from undo and redo by the object under them and by an ink head.
    "image-rotate-cw": (
        (
            "poly",
            Role.INK,
            (
                3.14, 14.56, 3.31, 10.67, 5.11, 7.21, 8.2, 4.84, 12, 4,
                15.8, 4.84, 18.89, 7.21, 20.69, 10.67, 17.8, 11.45,
                16.6, 9.14, 14.54, 7.56, 12, 7, 9.46, 7.56, 7.4, 9.14,
                6.2, 11.45, 6.09, 14.04,
            ),
        ),
        ("poly", Role.INK, (20.41, 15.41, 22.72, 10.13, 15.77, 11.99)),
        ("rect", BLUE, (9, 10, 6, 6)),
    ),
    "image-rotate-ccw": (
        (
            "poly",
            Role.INK,
            (
                20.86, 14.56, 20.69, 10.67, 18.89, 7.21, 15.8, 4.84, 12, 4,
                8.2, 4.84, 5.11, 7.21, 3.31, 10.67, 6.2, 11.45,
                7.4, 9.14, 9.46, 7.56, 12, 7, 14.54, 7.56, 16.6, 9.14,
                17.8, 11.45, 17.91, 14.04,
            ),
        ),
        ("poly", Role.INK, (3.59, 15.41, 1.28, 10.13, 8.23, 11.99)),
        ("rect", BLUE, (9, 10, 6, 6)),
    ),
    "image-rotate-180": (
        (
            "poly",
            Role.INK,
            (
                7.5, 19.79, 4.54, 17.03, 3.09, 13.25, 3.44, 9.22, 5.53, 5.75,
                8.92, 3.54, 12.94, 3.05, 16.77, 4.37, 19.63, 7.23,
                20.95, 11.06, 20.46, 15.08, 17.64, 14.05, 17.97, 11.37,
                17.09, 8.82, 15.18, 6.91, 12.63, 6.03, 9.95, 6.36,
                7.68, 7.83, 6.29, 10.15, 6.06, 12.84, 7.03, 15.36, 9, 17.2,
            ),
        ),
        ("poly", Role.INK, (17.51, 18.79, 22.43, 15.8, 15.66, 13.33)),
        ("rect", BLUE, (9, 9, 6, 6)),
    ),
    # A figure standing on its origin. Not `tool-bounds`, which is the Move
    # group's tool: a menu command wearing it would suggest it picks the tool.
    "image-sprite-offsets": (
        ("line", Role.INK_SOFT, (3, 18.75, 21, 18.75, 1.6)),
        ("ellipse", Role.INK, (7.5, 1.5, 9, 7.5)),
        ("ellipse", TAN, (9, 3, 6, 4.5)),
        ("poly", Role.INK, (6, 9, 18, 9, 15, 16.5, 9, 16.5)),
        ("poly", TAN, (7.5, 10.5, 16.5, 10.5, 14.25, 15, 9.75, 15)),
        ("rect", Role.INK, (10.5, 15, 3, 7.5)),
        ("rect", Role.INK, (6, 18, 12, 3)),
        ("rect", RED, (7.5, 18, 9, 1.5)),
    ),
    # A play mark inside a loop: the animation's settings, not playback itself.
    "image-animation": (
        ("ring", Role.INK, (3, 3.5, 18, 18, 1.8)),
        ("poly", Role.INK, (10.5, 0.8, 15.5, 3.5, 10.5, 6.2)),
        ("poly", TEAL, (9.5, 8, 16.5, 12.5, 9.5, 17)),
    ),
    # A stepped band of stacked soft ink stands for smooth colour: each
    # translucent layer darkens the ones under it, with no new primitive.
    "palette-to-rgba": (
        ("rect", AMBER, (2, 2, 4.5, 4.5)),
        ("rect", VIOLET, (7.5, 2, 4.5, 4.5)),
        ("rect", TEAL, (2, 7.5, 4.5, 4.5)),
        ("rect", RED, (7.5, 7.5, 4.5, 4.5)),
        ("line", Role.INK, (14, 4.25, 19, 4.25, 1.8)),
        ("line", Role.INK, (19, 4.25, 19, 9.5, 1.8)),
        ("poly", Role.INK, (19, 13, 16.3, 9.5, 21.7, 9.5)),
        ("rect", Role.INK_SOFT, (2, 15, 20, 7)),
        ("rect", Role.INK_SOFT, (2, 15, 15, 7)),
        ("rect", Role.INK_SOFT, (2, 15, 10, 7)),
        ("rect", Role.INK, (2, 15, 5, 7)),
    ),
    "palette-to-indexed": (
        ("rect", Role.INK_SOFT, (2, 2, 20, 7)),
        ("rect", Role.INK_SOFT, (2, 2, 15, 7)),
        ("rect", Role.INK_SOFT, (2, 2, 10, 7)),
        ("rect", Role.INK, (2, 2, 5, 7)),
        ("line", Role.INK, (4.75, 11, 4.75, 19.75, 1.8)),
        ("line", Role.INK, (4.75, 19.75, 7.5, 19.75, 1.8)),
        ("poly", Role.INK, (11, 19.75, 7.5, 17.05, 7.5, 22.45)),
        ("rect", Role.INK, (12, 12, 10.5, 10.5)),
        ("rect", AMBER, (13.5, 13.5, 3.75, 3.75)),
        ("rect", VIOLET, (17.25, 13.5, 3.75, 3.75)),
        ("rect", TEAL, (13.5, 17.25, 3.75, 3.75)),
        ("rect", RED, (17.25, 17.25, 3.75, 3.75)),
    ),
    # --- palette --------------------------------------------------------
    "palette-load": (
        ("rect", Role.INK, (11, 2, 11, 11)),
        ("rect", RED, (12, 3, 4.5, 4.5)),
        ("rect", GREEN, (16.5, 3, 4.5, 4.5)),
        ("rect", BLUE, (12, 7.5, 4.5, 4.5)),
        ("rect", VIOLET, (16.5, 7.5, 4.5, 4.5)),
        ("poly", Role.INK, (1.5, 10.5, 6, 10.5, 7.5, 12, 13.5, 12, 13.5, 13.5,
                            15, 13.5, 15, 15, 13.5, 21, 1.5, 21)),
        ("poly", AMBER, (3, 12, 5.5, 12, 7, 13.5, 12, 13.5, 12, 19.5, 3, 19.5)),
        ("poly", TAN, (3.5, 19.5, 5, 15, 13.5, 15, 12, 19.5)),
        ("line", Role.INK_SOFT, (2, 21.2, 13.4, 21.2, 1.6)),
    ),
    "palette-save": (
        ("rect", RED, (2, 2, 4.5, 4.5)),
        ("rect", GREEN, (7.5, 2, 4.5, 4.5)),
        ("rect", BLUE, (2, 7.5, 4.5, 4.5)),
        ("rect", VIOLET, (7.5, 7.5, 4.5, 4.5)),
        ("rect", BLUE, (11, 11, 11, 11)),
        ("rect", GREY, (14, 11, 5, 3.5)),
        ("rect", Role.INK_SOFT, (13, 16.5, 7, 5.5)),
    ),
    "palette-sort": (
        ("rect", RED, (9, 3, 4.5, 3)),
        ("rect", AMBER, (9, 7.5, 7.5, 3)),
        ("rect", GREEN, (9, 12, 10.5, 3)),
        ("rect", BLUE, (9, 16.5, 13.5, 3)),
        ("rect", Role.INK, (3, 3, 3, 13.5)),
        ("poly", Role.INK, (4.5, 21, 1.5, 15, 7.5, 15)),
    ),
    # --- layers ---------------------------------------------------------
    # Marks fill the upper-right box, rimmed in ink, because the dock paints these at 16px.
    "layer-add": (
        *_LAYER_STACK,
        ("rect", Role.INK, (10, 4, 13, 7)),
        ("rect", Role.INK, (13, 1, 7, 13)),
        ("rect", GREEN, (12, 6, 9, 3)),
        ("rect", GREEN, (15, 3, 3, 9)),
    ),
    "layer-remove": (
        *_LAYER_STACK,
        ("rect", Role.INK, (10, 4, 12, 6)),
        ("rect", RED, (12, 6, 9, 3)),
    ),
    "layer-duplicate": (
        ("poly", BLUE, (14, 4, 22, 7.5, 14, 11, 6, 7.5)),
        ("poly", Role.INK, (10, 9.6, 19.4, 14.5, 10, 19.4, 0.6, 14.5)),
        ("poly", BLUE, (10, 11, 18, 14.5, 10, 18, 2, 14.5)),
    ),
    "layer-merge-down": (
        ("poly", Role.INK, (8, 3, 15, 7.5, 8, 12, 1, 7.5)),
        ("poly", BLUE, (8, 4.5, 12.5, 7.5, 8, 10.5, 3.5, 7.5)),
        ("poly", Role.INK_SOFT, (8, 14.5, 15, 17.5, 8, 20.5, 1, 17.5)),
        ("rect", Role.INK, (16.5, 1.5, 4.5, 9)),
        ("poly", Role.INK, (13.5, 9, 23.5, 9, 19.5, 17.5, 18, 17.5)),
        ("rect", VIOLET, (18, 3, 1.5, 7.5)),
        ("poly", VIOLET, (15.75, 10.5, 21.75, 10.5, 18.75, 15.5)),
    ),
    "layer-raise": (
        ("poly", Role.INK_SOFT, (12, 15, 20, 18.5, 12, 22, 4, 18.5)),
        ("poly", Role.INK, (12, 1.5, 5.5, 9, 9.75, 9, 9.75, 13.5,
                             14.25, 13.5, 14.25, 9, 18.5, 9)),
        ("poly", VIOLET, (12, 3.75, 8.75, 7.5, 11.25, 7.5, 11.25, 12,
                          12.75, 12, 12.75, 7.5, 15.25, 7.5)),
    ),
    "layer-lower": (
        ("poly", Role.INK_SOFT, (12, 2, 20, 5.5, 12, 9, 4, 5.5)),
        ("poly", Role.INK, (12, 22.5, 5.5, 15, 9.75, 15, 9.75, 10.5,
                             14.25, 10.5, 14.25, 15, 18.5, 15)),
        ("poly", VIOLET, (12, 20.25, 8.75, 16.5, 11.25, 16.5, 11.25, 12,
                          12.75, 12, 12.75, 16.5, 15.25, 16.5)),
    ),
    "layer-visibility": (
        (
            "poly",
            Role.INK_SOFT,
            (
                2, 12, 5, 8.3, 8.5, 6.5, 12, 6, 15.5, 6.5, 19, 8.3, 22, 12,
                19, 15.7, 15.5, 17.5, 12, 18, 8.5, 17.5, 5, 15.7,
            ),
        ),
        ("ellipse", BLUE, (7.5, 7.5, 9, 9)),
        ("ellipse", Role.INK, (10, 10, 4, 4)),
    ),
    # The shackle is a chain of round-capped strokes: there is no arc
    # primitive, and a `ring` cannot be half-hidden behind the body.
    "layer-lock": (
        ("line", Role.INK, (7.5, 11.5, 7.5, 6, 3)),
        ("line", Role.INK, (7.5, 6, 9, 3, 3)),
        ("line", Role.INK, (9, 3, 15, 3, 3)),
        ("line", Role.INK, (15, 3, 16.5, 6, 3)),
        ("line", Role.INK, (16.5, 6, 16.5, 11.5, 3)),
        ("rect", Role.INK, (4.5, 10.5, 15, 12)),
        ("rect", AMBER, (6, 12, 12, 9)),
        ("ellipse", Role.INK, (10.5, 13.5, 3, 3)),
        ("line", Role.INK, (12, 15.5, 12, 18.5, 1.6)),
    ),
    # The same padlock with its shackle lifted clear of the body on one side.
    "layer-unlock": (
        ("line", Role.INK, (8, 11.5, 8, 5.5, 2.0)),
        ("line", Role.INK, (8, 5.5, 9.2, 2.4, 2.0)),
        ("line", Role.INK, (9.2, 2.4, 12, 1.2, 2.0)),
        ("line", Role.INK, (12, 1.2, 14.8, 2.4, 2.0)),
        ("line", Role.INK, (14.8, 2.4, 16, 5.5, 2.0)),
        ("line", Role.INK, (16, 5.5, 16, 7, 2.0)),
        ("rect", AMBER, (5, 10.5, 14, 11)),
        ("ellipse", Role.INK, (10.5, 13.5, 3, 3)),
        ("line", Role.INK, (12, 15.5, 12, 18.5, 1.6)),
    ),
    "layer-rename": (
        *_LAYER_STACK,
        ("rect", Role.INK, (16.5, 1.5, 3, 10.5)),
        ("rect", Role.INK, (13.5, 1.5, 9, 3)),
        ("rect", Role.INK, (13.5, 9, 9, 3)),
    ),
    "layer-import": (
        *_LAYER_STACK,
        ("line", Role.INK, (21.5, 2.5, 16.5, 7.5, 3.2)),
        # A square-cornered head lands its tip on whole 16 px texels.
        ("poly", Role.INK, (13.5, 10.5, 13.5, 4.5, 15, 4.5, 21, 9, 21, 10.5)),
        ("line", GREEN, (21.5, 2.5, 16.1, 7.9, 1.8)),
        ("poly", GREEN, (14.7, 9.3, 14.7, 6.5, 15.2, 6.5, 18.5, 9.3)),
    ),
    # --- document strip -------------------------------------------------
    # Badges over a thumbnail, drawn at 12px and 8px, so each is one solid
    # shape: whatever the image shows behind it, the accent is what reads.
    # Fixed badge colours, no theme ink: a black x or ring read as dark.
    # Close is square, matching a window's close button rather than the dot.
    "strip-close": (
        ("rect", RED, (1, 1, 22, 22)),
        ("line", BADGE_WHITE, (8, 8, 16, 16, 3.0)),
        ("line", BADGE_WHITE, (16, 8, 8, 16, 3.0)),
    ),
    "strip-modified": (
        ("ellipse", BADGE_AMBER, (2, 2, 20, 20)),
        ("ring", BADGE_AMBER_RIM, (2, 2, 20, 20, 2.0)),
    ),
    # --- Canvas Size anchor grid ----------------------------------------
    # The chosen button wears the marker, the image staying put; each of its
    # neighbours wears an arrow pointing away from it, the way the canvas
    # grows past that edge.
    "anchor-marker": (
        ("rect", Role.INK, (4.5, 4.5, 15, 15)),
        ("lit-rect", BLUE, (7.5, 7.5, 9, 9)),
    ),
    "anchor-arrow-up": _anchor_arrow(0, -1),
    "anchor-arrow-up-right": _anchor_arrow(1, -1),
    "anchor-arrow-right": _anchor_arrow(1, 0),
    "anchor-arrow-down-right": _anchor_arrow(1, 1),
    "anchor-arrow-down": _anchor_arrow(0, 1),
    "anchor-arrow-down-left": _anchor_arrow(-1, 1),
    "anchor-arrow-left": _anchor_arrow(-1, 0),
    "anchor-arrow-up-left": _anchor_arrow(-1, -1),
    # --- help -----------------------------------------------------------
    "help-contents": (
        ("poly", BLUE, (2, 6, 11.2, 7.5, 11.2, 20.5, 2, 19)),
        ("poly", TEAL, (12.8, 7.5, 22, 6, 22, 19, 12.8, 20.5)),
        ("line", Role.INK, (12, 6.5, 12, 21.5, 1.6)),
    ),
    "help-shortcuts": (
        ("rect", Role.INK_SOFT, (1.5, 6, 21, 13)),
        ("rect", Role.INK, (3.5, 8, 3.2, 2.6)),
        ("rect", Role.INK, (8.3, 8, 3.2, 2.6)),
        ("rect", Role.INK, (13.1, 8, 3.2, 2.6)),
        ("rect", Role.INK, (17.9, 8, 3.2, 2.6)),
        ("rect", Role.INK, (3.5, 12.2, 3.2, 2.6)),
        ("rect", AMBER, (8.3, 12.2, 3.2, 2.6)),
        ("rect", Role.INK, (13.1, 12.2, 3.2, 2.6)),
        ("rect", Role.INK, (17.9, 12.2, 3.2, 2.6)),
    ),
    # --- adjustments ----------------------------------------------------
    # Soft checks are transparency, as in any editor: threshold splits them
    # from solid ink, set-alpha-max covers them.
    "adjust-alpha-threshold": (
        ("rect", Role.INK_SOFT, (3, 3, 4.5, 4.5)),
        ("rect", Role.INK_SOFT, (7.5, 7.5, 4.5, 4.5)),
        ("rect", Role.INK_SOFT, (3, 12, 4.5, 4.5)),
        ("rect", Role.INK_SOFT, (7.5, 16.5, 4.5, 4.5)),
        ("rect", Role.INK, (13.5, 3, 7.5, 18)),
        ("rect", Role.INK, (10.5, 1.5, 4.5, 21)),
        ("rect", RED, (12, 3, 1.5, 18)),
    ),
    "adjust-threshold": (
        ("line", Role.INK_SOFT, (12, 2, 12, 22, 1.5)),
        ("line", Role.INK, (2.5, 17.5, 12, 17.5, 2.5)),
        ("line", Role.INK, (12, 17.5, 12, 6.5, 2.5)),
        ("line", Role.INK, (12, 6.5, 21.5, 6.5, 2.5)),
    ),
    # Three light rows of one colour, each shorter: a colormap baked in.
    "adjust-apply-colormap": (
        ("rect", AMBER, (2, 2, 20, 5)),
        ("rect", AMBER, (2, 9.5, 14, 5)),
        ("rect", AMBER, (2, 17, 8, 5)),
        ("rect", Role.INK_SOFT, (16, 9.5, 6, 5)),
        ("rect", Role.INK, (10, 17, 12, 5)),
    ),
    # A ramp of one colour sent across onto a ramp of another: a translation.
    "adjust-apply-translation": (
        ("rect", GREEN, (2, 2, 6, 5)),
        ("rect", GREEN, (2, 9.5, 6, 5)),
        ("rect", GREEN, (2, 17, 6, 5)),
        ("rect", RED, (16, 2, 6, 5)),
        ("rect", RED, (16, 9.5, 6, 5)),
        ("rect", RED, (16, 17, 6, 5)),
        ("line", Role.INK, (9.5, 12, 12.5, 12, 2)),
        ("poly", Role.INK, (12, 8.5, 15, 12, 12, 15.5)),
    ),
    # Levels' histogram with its range pushed out to both ends, and a spark:
    # Levels, done automatically.
    "adjust-auto-level": (
        ("poly", Role.INK_SOFT, (1.5, 15, 4, 12, 7, 8, 10, 11, 13, 7.5, 16, 12, 22.5, 15)),
        ("rect", Role.INK, (1.5, 15, 21, 1.5)),
        *_AUTO_ARROWS,
        (
            "poly",
            AMBER,
            (19, 1, 20.2, 3.3, 22.5, 4.5, 20.2, 5.7, 19, 8, 17.8, 5.7, 15.5, 4.5, 17.8, 3.3),
        ),
    ),
    # Auto Level's icon with a mid-grey midpoint marker between its arrows:
    # the stretch, then the midtones moved to grey.
    "adjust-auto-level-midtones": (
        ("poly", Role.INK_SOFT, (1.5, 15, 4, 12, 7, 8, 10, 11, 13, 7.5, 16, 12, 22.5, 15)),
        ("rect", Role.INK, (1.5, 15, 21, 1.5)),
        *_auto_arrows(1.5),
        ("poly", Role.INK, (11, 18, 13, 18, 15, 22, 15, 23, 9, 23, 9, 22)),
        ("rect", GREY, (10.5, 21, 3, 1.5)),
        (
            "poly",
            AMBER,
            (19, 1, 20.2, 3.3, 22.5, 4.5, 20.2, 5.7, 19, 8, 17.8, 5.7, 15.5, 4.5, 17.8, 3.3),
        ),
    ),
    # A dark and a light block pushed apart by Auto Level's arrows, and its
    # spark: contrast, stretched automatically, with no colour.
    "adjust-auto-contrast": (
        ("rect", Role.INK, (1.5, 9, 9, 7.5)),
        ("rect", Role.INK_SOFT, (13.5, 9, 9, 7.5)),
        *_AUTO_ARROWS,
        (
            "poly",
            AMBER,
            (19, 1, 20.2, 3.3, 22.5, 4.5, 20.2, 5.7, 19, 8, 17.8, 5.7, 15.5, 4.5, 17.8, 3.3),
        ),
    ),
    "adjust-set-alpha-max": (
        ("rect", Role.INK_SOFT, (1.5, 7.5, 4.5, 4.5)),
        ("rect", Role.INK_SOFT, (6, 12, 4.5, 4.5)),
        ("rect", Role.INK_SOFT, (1.5, 16.5, 4.5, 4.5)),
        ("rect", BLUE, (7.5, 7.5, 7.5, 13.5)),
        ("rect", Role.INK, (1.5, 3, 21, 1.5)),
        ("rect", Role.INK, (18, 10, 3, 11)),
        ("poly", Role.INK, (19.5, 5.5, 16, 10.5, 23, 10.5)),
    ),
    "adjust-black-and-white": (
        ("rect", RED, (2, 3, 10, 4.5)),
        ("rect", GREEN, (2, 9, 10, 6)),
        ("rect", BLUE, (2, 16.5, 10, 4.5)),
        ("rect", Role.INK_SOFT, (12, 3, 10, 4.5)),
        ("rect", GREY, (12, 9, 10, 6)),
        ("rect", Role.INK, (12, 16.5, 10, 4.5)),
    ),
    # Greyscale's bars with the greys reordered: each hue weighted anew.
    "adjust-black-and-white-mix": (
        ("rect", RED, (2, 3, 10, 4.5)),
        ("rect", GREEN, (2, 9, 10, 6)),
        ("rect", BLUE, (2, 16.5, 10, 4.5)),
        ("rect", Role.INK, (12, 3, 10, 4.5)),
        ("rect", Role.INK_SOFT, (12, 9, 10, 6)),
        ("rect", GREY, (12, 16.5, 10, 4.5)),
    ),
    # A sun whose disc is half ink: brightness and contrast in one mark.
    "adjust-brightness-contrast": (
        ("ellipse", AMBER, (7, 7, 10, 10)),
        (
            "poly",
            Role.INK,
            (12, 7, 9.5, 7.67, 7.67, 9.5, 7, 12, 7.67, 14.5, 9.5, 16.33, 12, 17),
        ),
        # Full texels on the four axes at 16 and 24 px; round tips on the diagonals.
        ("rect", Role.INK, (9, 1, 6, 5)),
        ("rect", Role.INK, (9, 18, 6, 5)),
        ("rect", Role.INK, (1, 9, 5, 6)),
        ("rect", Role.INK, (18, 9, 5, 6)),
        ("line", Role.INK, (4.7, 4.7, 6, 6, 3)),
        ("line", Role.INK, (19.3, 4.7, 18, 6, 3)),
        ("line", Role.INK, (4.7, 19.3, 6, 18, 3)),
        ("line", Role.INK, (19.3, 19.3, 18, 18, 3)),
    ),
    # Three sliders, cyan to red, magenta to green and yellow to blue, each
    # knob set somewhere different.
    "adjust-color-balance": (
        ("rect", TEAL, (2, 3.5, 10, 3)),
        ("rect", RED, (12, 3.5, 10, 3)),
        ("rect", PINK, (2, 10.5, 10, 3)),
        ("rect", GREEN, (12, 10.5, 10, 3)),
        ("rect", AMBER, (2, 17.5, 10, 3)),
        ("rect", BLUE, (12, 17.5, 10, 3)),
        ("ellipse", Role.INK, (14, 2.5, 5, 5)),
        ("ellipse", Role.INK, (4.5, 9.5, 5, 5)),
        ("ellipse", Role.INK, (11.5, 16.5, 5, 5)),
    ),
    # A drop of one colour over a grey ramp.
    "adjust-colorize": (
        ("rect", Role.INK_SOFT, (2, 3, 11, 18)),
        ("rect", Role.INK_SOFT, (2, 3, 7.3, 18)),
        ("rect", Role.INK, (2, 3, 3.6, 18)),
        ("poly", VIOLET, (16, 2, 11.6, 12.5, 20.4, 12.5)),
        ("ellipse", VIOLET, (11, 9.5, 10, 10)),
    ),
    # A magic-pink square beside transparency checks: the key and what it becomes.
    "adjust-colour-key": (
        ("rect", PINK, (2, 2, 11, 11)),
        ("rect", Role.INK, (2, 12, 11, 1.6)),
        ("rect", Role.INK, (11.4, 2, 1.6, 11)),
        ("rect", Role.INK_SOFT, (13, 13, 4.5, 4.5)),
        ("rect", Role.INK_SOFT, (17.5, 17.5, 4.5, 4.5)),
        ("rect", Role.INK_SOFT, (8.5, 17.5, 4.5, 4.5)),
        ("rect", Role.INK_SOFT, (17.5, 8.5, 4.5, 4.5)),
    ),
    # A black square fading through softer cells to transparency checks.
    "adjust-colour-to-alpha": (
        ("rect", Role.INK, (2, 2, 9, 9)),
        ("rect", Role.INK_SOFT, (11, 2, 5, 9)),
        ("rect", AMBER, (5, 5, 3, 3)),
        ("rect", Role.INK_SOFT, (13, 13, 4.5, 4.5)),
        ("rect", Role.INK_SOFT, (17.5, 17.5, 4.5, 4.5)),
        ("rect", Role.INK_SOFT, (8.5, 17.5, 4.5, 4.5)),
        ("rect", Role.INK_SOFT, (17.5, 8.5, 4.5, 4.5)),
    ),
    # A figure kept whole, the backdrop around it turned to transparency checks.
    "adjust-remove-background": (
        ("rect", Role.INK_SOFT, (1.5, 3, 4.5, 4.5)),
        ("rect", Role.INK_SOFT, (1.5, 12, 4.5, 4.5)),
        ("rect", Role.INK_SOFT, (18, 7.5, 4.5, 4.5)),
        ("rect", Role.INK_SOFT, (18, 16.5, 4.5, 4.5)),
        ("ellipse", Role.INK, (9, 2.5, 6, 6)),
        ("poly", BLUE, (7, 21.5, 8.5, 10.5, 15.5, 10.5, 17, 21.5)),
    ),
    "adjust-curves": (
        ("rect", Role.INK_SOFT, (2, 2, 20, 1.6)),
        ("rect", Role.INK_SOFT, (2, 20.4, 20, 1.6)),
        ("rect", Role.INK_SOFT, (2, 3.6, 1.6, 16.8)),
        ("rect", Role.INK_SOFT, (20.4, 3.6, 1.6, 16.8)),
        ("line", BLUE, (4, 20, 8, 18.5, 2.2)),
        ("line", BLUE, (8, 18.5, 11, 14.5, 2.2)),
        ("line", BLUE, (11, 14.5, 13, 9.5, 2.2)),
        ("line", BLUE, (13, 9.5, 16, 5.5, 2.2)),
        ("line", BLUE, (16, 5.5, 20, 4, 2.2)),
        ("ellipse", Role.INK, (9.5, 13, 3, 3)),
        ("ellipse", Role.INK, (11.5, 8, 3, 3)),
    ),
    # A grey ramp above the colour ramp it maps onto, an arrow between.
    "adjust-gradient-map": (
        ("rect", Role.INK, (2, 2, 6.7, 6)),
        ("rect", GREY, (8.7, 2, 6.6, 6)),
        ("rect", Role.INK_SOFT, (15.3, 2, 6.7, 6)),
        ("poly", Role.INK, (9, 10, 15, 10, 12, 14)),
        ("rect", Role.INK, (1.5, 16.5, 21, 6)),
        ("rect", BLUE, (3, 18, 4.5, 3)),
        ("rect", VIOLET, (7.5, 18, 4.5, 3)),
        ("rect", RED, (12, 18, 4.5, 3)),
        ("rect", AMBER, (16.5, 18, 4.5, 3)),
    ),
    # A colour wheel, ink at its hub.
    "adjust-hue-saturation": (
        ("poly", RED, (12, 12, 12, 1.5, 15.59, 2.13, 18.75, 3.96, 21.09, 6.75)),
        ("poly", AMBER, (12, 12, 21.09, 6.75, 22.34, 10.18, 22.34, 13.82, 21.09, 17.25)),
        ("poly", GREEN, (12, 12, 21.09, 17.25, 18.75, 20.04, 15.59, 21.87, 12, 22.5)),
        ("poly", TEAL, (12, 12, 12, 22.5, 8.41, 21.87, 5.25, 20.04, 2.91, 17.25)),
        ("poly", BLUE, (12, 12, 2.91, 17.25, 1.66, 13.82, 1.66, 10.18, 2.91, 6.75)),
        ("poly", VIOLET, (12, 12, 2.91, 6.75, 5.25, 3.96, 8.41, 2.13, 12, 1.5)),
        ("ellipse", Role.INK, (8, 8, 8, 8)),
    ),
    "adjust-invert": (
        ("poly", Role.INK, (3, 3, 21, 3, 3, 21)),
        ("poly", BLUE, (21, 3, 21, 21, 3, 21)),
    ),
    # A histogram over the black, grey and white point handles.
    "adjust-levels": (
        (
            "poly",
            Role.INK_SOFT,
            (1.5, 13.5, 5, 10, 8, 5, 11, 8, 14, 2.5, 17, 8.5, 20, 11, 22.5, 13.5),
        ),
        ("rect", Role.INK, (1.5, 13.5, 21, 1.5)),
        ("poly", Role.INK, (3, 16.5, 6, 16.5, 8, 22.5, 1, 22.5)),
        ("poly", AMBER, (12, 16.5, 8.5, 22.5, 15.5, 22.5)),
        ("poly", Role.INK_SOFT, (19.5, 16.5, 16, 22.5, 23, 22.5)),
    ),
    # A gold ingot: bright and dark bands across its face, ink outline.
    "adjust-metallize": (
        ("poly", AMBER, (6, 6, 18, 6, 22, 19, 2, 19)),
        ("poly", Role.INK_SOFT, (5.1, 9, 18.9, 9, 19.7, 11.5, 4.3, 11.5)),
        ("poly", Role.INK, (3.6, 14, 20.4, 14, 21.1, 16.5, 2.9, 16.5)),
        ("line", Role.INK, (6, 6, 18, 6, 1.6)),
        ("line", Role.INK, (18, 6, 22, 19, 1.6)),
        ("line", Role.INK, (22, 19, 2, 19, 1.6)),
        ("line", Role.INK, (2, 19, 6, 6, 1.6)),
    ),
    # A smooth ramp cut into a staircase of flat bands.
    "adjust-posterize": (
        ("rect", Role.INK_SOFT, (2, 2, 20, 20)),
        ("rect", BLUE, (2, 17, 5, 5)),
        ("rect", BLUE, (7, 12, 5, 10)),
        ("rect", BLUE, (12, 7, 5, 15)),
        ("rect", BLUE, (17, 2, 5, 20)),
        ("rect", Role.INK, (2, 20.4, 20, 1.6)),
    ),
    # An old photograph: a landscape on warm brown.
    "adjust-sepia": (
        ("rect", TAN, (3, 4, 18, 16)),
        ("ellipse", Role.INK_SOFT, (13.5, 6.5, 4.5, 4.5)),
        ("poly", Role.INK_SOFT, (3, 20, 9, 11, 13, 16, 16, 13, 21, 20)),
        ("rect", Role.INK, (2, 3, 20, 1.6)),
        ("rect", Role.INK, (2, 19.4, 20, 1.6)),
        ("rect", Role.INK, (2, 4.6, 1.6, 14.8)),
        ("rect", Role.INK, (20.4, 4.6, 1.6, 14.8)),
    ),
    # A colour and how much of it: Tint's two options.
    "adjust-tint": (
        ("rect", TEAL, (3, 3, 18, 11)),
        ("line", Role.INK_SOFT, (3, 19, 21, 19, 1.8)),
        ("line", Role.INK, (3, 19, 12, 19, 1.8)),
        ("ellipse", Role.INK, (10, 16.5, 5, 5)),
    ),
    # Three channel faders, one per primary, each set to its own level.
    "adjust-channel-mixer": (
        ("line", Role.INK_SOFT, (6, 3, 6, 21, 1.5)),
        ("line", Role.INK_SOFT, (12, 3, 12, 21, 1.5)),
        ("line", Role.INK_SOFT, (18, 3, 18, 21, 1.5)),
        ("rect", Role.INK, (2.5, 12.5, 7, 4.5)),
        ("rect", RED, (3.5, 13.5, 5, 2.5)),
        ("rect", Role.INK, (8.5, 5.5, 7, 4.5)),
        ("rect", GREEN, (9.5, 6.5, 5, 2.5)),
        ("rect", Role.INK, (14.5, 9.5, 7, 4.5)),
        ("rect", BLUE, (15.5, 10.5, 5, 2.5)),
    ),
    # The camera's plus/minus square: a stop brighter or darker.
    "adjust-exposure": (
        ("poly", Role.INK_SOFT, (2, 2, 22, 2, 2, 22)),
        ("poly", Role.INK, (22, 2, 22, 22, 2, 22)),
        ("line", AMBER, (4.5, 8, 11.5, 8, 2.2)),
        ("line", AMBER, (8, 4.5, 8, 11.5, 2.2)),
        ("line", AMBER, (12.5, 16, 19.5, 16, 2.2)),
    ),
    # Brightness becomes opacity: a solid, a translucent and an empty cell.
    "adjust-luma-alpha": (
        ("rect", Role.INK, (1.5, 4.5, 6, 15)),
        ("rect", Role.INK_SOFT, (9, 4.5, 6, 15)),
        ("rect", Role.INK, (16.5, 4.5, 6, 1.5)),
        ("rect", Role.INK, (16.5, 18, 6, 1.5)),
        ("rect", Role.INK, (16.5, 6, 1.5, 12)),
        ("rect", Role.INK, (21, 6, 1.5, 12)),
    ),
    # One pair of swatches carried across to another.
    "adjust-match-colours": (
        ("rect", RED, (2, 3, 6, 8)),
        ("rect", BLUE, (2, 13, 6, 8)),
        ("line", Role.INK, (9.5, 12, 14, 12, 2)),
        ("poly", Role.INK, (13, 8.5, 17, 12, 13, 15.5)),
        ("rect", RED, (16, 3, 6, 8)),
        ("rect", BLUE, (16, 13, 6, 8)),
    ),
    # Shadows lifted from below, highlights pulled down from above.
    "adjust-shadows-highlights": (
        ("rect", Role.INK_SOFT, (2, 2, 20, 9.5)),
        ("rect", Role.INK, (1.5, 13.5, 21, 9)),
        ("poly", TEAL, (7.5, 4, 16.5, 4, 12, 9.5)),
        ("poly", AMBER, (12, 14.5, 16.5, 20, 7.5, 20)),
    ),
    # A swatch moved onto a marked target.
    "adjust-shift-to-target": (
        ("rect", BLUE, (2, 8, 8, 8)),
        ("line", Role.INK, (11, 12, 15, 12, 2)),
        ("poly", Role.INK, (14, 8.5, 17.5, 12, 14, 15.5)),
        ("ellipse", Role.INK, (14.5, 4.5, 8, 15)),
        ("ellipse", AMBER, (16, 6, 5, 12)),
    ),
    # Three colours with a plus: more colour, gently.
    "adjust-vibrance": (
        ("ellipse", VIOLET, (7.5, 1.5, 9, 9)),
        ("ellipse", RED, (2, 7.5, 9, 9)),
        ("ellipse", GREEN, (13, 7.5, 9, 9)),
        ("line", Role.INK, (12, 14, 12, 22, 2.2)),
        ("line", Role.INK, (8, 18, 16, 18, 2.2)),
    ),
    # A cool-to-warm scale with the neutral point marked.
    "adjust-white-balance": (
        ("rect", BLUE, (2, 8, 10, 8)),
        ("rect", AMBER, (12, 8, 10, 8)),
        ("rect", Role.INK, (11, 3, 2, 18)),
        ("poly", Role.INK, (8.5, 2, 15.5, 2, 12, 5.5)),
    ),
    # --- effects --------------------------------------------------------
    # Vary neighbouring symbols within each submenu; keep familiar cues such as blue clouds and RGB
    # bars.
    # A stair-stepped pixel line with soft pixels filling in beside each step.
    "effect-antialias": (
        ("rect", GREEN, (3, 16.5, 4.5, 4.5)),
        ("rect", GREEN, (7.5, 12, 4.5, 4.5)),
        ("rect", GREEN, (12, 7.5, 4.5, 4.5)),
        ("rect", GREEN, (16.5, 3, 4.5, 4.5)),
        ("rect", Role.INK_SOFT, (3, 12, 4.5, 4.5)),
        ("rect", Role.INK_SOFT, (7.5, 7.5, 4.5, 4.5)),
        ("rect", Role.INK_SOFT, (12, 3, 4.5, 4.5)),
        ("rect", Role.INK_SOFT, (7.5, 16.5, 4.5, 4.5)),
        ("rect", Role.INK_SOFT, (12, 12, 4.5, 4.5)),
        ("rect", Role.INK_SOFT, (16.5, 7.5, 4.5, 4.5)),
    ),
    # A solid square whose colour runs on, invisibly, to a dashed margin.
    "effect-bleed-edges": (
        # Two grid units leave a fully inked texel at both menu sizes.
        *(("rect", Role.INK, rect) for rect in (
            (1, 1, 5, 2), (9, 1, 6, 2), (18, 1, 5, 2),
            (1, 21, 5, 2), (9, 21, 6, 2), (18, 21, 5, 2),
            (1, 3, 2, 3), (1, 9, 2, 6), (1, 18, 2, 3),
            (21, 3, 2, 3), (21, 9, 2, 6), (21, 18, 2, 3),
        )),
        ("rect", Role.INK, (6, 6, 12, 12)),
        ("rect", PINK, (7.5, 7.5, 9, 9)),
    ),
    # A soft focus spot without a hard perimeter or concentric steps.
    "effect-blur": (
        ("mist", Role.INK, (1, 1, 22, 22)),
    ),
    "effect-clouds": (
        ("rect", BLUE, (1.5, 3, 21, 18)),
        ("ellipse", Role.INK, (3, 10.5, 7.5, 7.5)),
        ("ellipse", Role.INK, (7.5, 6, 9, 9)),
        ("ellipse", Role.INK, (13.5, 9, 7.5, 7.5)),
        ("rect", Role.INK, (6, 13.5, 12, 4.5)),
    ),
    # A mosaic with off-grid junctions, unlike Pixelate's square blocks.
    "effect-crystallize": (
        ("rect", Role.INK, (2, 2, 20, 20)),
        ("poly", BLUE, (3.5, 3.5, 10, 3.5, 8, 10, 3.5, 13)),
        ("poly", TEAL, (11.5, 3.5, 20.5, 3.5, 20.5, 6, 15, 10, 9.5, 9.5)),
        ("poly", BLUE, (20.5, 8, 20.5, 20.5, 17, 20.5, 15.5, 11.5)),
        ("poly", Role.INK_SOFT, (9, 11, 14, 11.5, 15.5, 20.5, 10, 20.5, 6, 13)),
        ("poly", TEAL, (3.5, 15, 5, 14, 8.5, 20.5, 3.5, 20.5)),
    ),
    "effect-drop-shadow": (
        ("ellipse", Role.INK_SOFT, (7.5, 7.5, 15, 15)),
        ("ellipse", VIOLET, (1.5, 1.5, 15, 15)),
    ),
    # A light/dark boundary with a narrow trace where the two fields meet.
    "effect-edge-detection": (
        ("poly", Role.INK_SOFT, (2, 4, 9, 4, 15, 20, 2, 20)),
        ("poly", Role.INK, (11, 4, 22, 4, 22, 20, 17, 20)),
        ("line", RED, (10, 4, 16, 20, 2)),
    ),
    # A raised tile, one bevel face soft and the opposite one full ink.
    "effect-emboss": (
        ("poly", Role.INK_SOFT, (1.5, 1.5, 22.5, 1.5, 18, 6, 6, 6, 6, 18, 1.5, 22.5)),
        ("poly", Role.INK, (22.5, 1.5, 22.5, 22.5, 1.5, 22.5, 6, 18, 18, 18, 18, 6)),
        ("rect", GREY, (6, 6, 12, 12)),
    ),
    # Raised panel with a light upper rim and a dark lower rim.
    "effect-bevel": (
        ("poly", Role.INK_SOFT, (2, 5, 22, 5, 18, 9, 6, 9, 6, 15, 2, 19)),
        ("poly", Role.INK, (22, 5, 22, 19, 2, 19, 6, 15, 18, 15, 18, 9)),
        ("rect", TAN, (6, 9, 12, 6)),
    ),
    # A ramp around a corner between a dark square and a light disc.
    "effect-extremes-gradient": (
        ("line", Role.INK, (5, 18, 13, 18, 5.5)),
        ("line", Role.INK, (13, 18, 13, 6, 5.5)),
        ("line", Role.INK, (13, 6, 18.5, 6, 5.5)),
        ("ellipse", Role.INK, (14.5, 1.5, 8, 9)),
        ("line", BLUE, (5, 18, 13, 18, 3)),
        ("line", TEAL, (13, 18, 13, 6, 3)),
        ("line", AMBER, (13, 6, 18.5, 6, 3)),
        ("rect", Role.INK, (1.5, 15, 6, 6)),
        ("ellipse", AMBER, (16, 3, 5, 6)),
    ),
    # A quill: soft alpha at the edge, and the usual name for it.
    "effect-feather": (
        ("poly", Role.INK, (21, 3, 21, 6, 20, 10.5, 13.5, 17, 7.5, 18.5,
                            5.5, 16.5, 7, 10.5, 13.5, 4, 18, 3)),
        ("poly", TEAL, (19.25, 4.75, 17.75, 10.25, 12.75, 15.25, 8.5, 16.25,
                        7.75, 15.5, 8.5, 11.5, 13.5, 6.5)),
        ("line", Role.INK, (4.5, 19.5, 17.25, 6.75, 2.6)),
    ),
    # Three frames along a timeline, each a ramp slid one band further.
    "effect-frame-gradient-map": (
        *(("rect", Role.INK, (x, 3, 6, 15)) for x in (1.5, 9, 16.5)),
        ("rect", AMBER, (3, 4.5, 3, 7.5)),
        ("rect", RED, (3, 12, 3, 4.5)),
        ("rect", RED, (10.5, 4.5, 3, 4.5)),
        ("rect", AMBER, (10.5, 9, 3, 7.5)),
        ("rect", AMBER, (18, 4.5, 3, 4.5)),
        ("rect", RED, (18, 9, 3, 4.5)),
        ("rect", AMBER, (18, 13.5, 3, 3)),
        ("rect", Role.INK, (3, 19.5, 18, 1.5)),
    ),
    # Three frames along a timeline, each a hue further round.
    "effect-frame-hue-shift": (
        *(("rect", Role.INK, (x, 3, 6, 15)) for x in (1.5, 9, 16.5)),
        ("rect", RED, (3, 4.5, 3, 12)),
        ("rect", GREEN, (10.5, 4.5, 3, 12)),
        ("rect", BLUE, (18, 4.5, 3, 12)),
        ("rect", Role.INK, (3, 19.5, 18, 1.5)),
    ),
    # Two frames, the second nudged down: an idle bob.
    "effect-frame-jitter": (
        ("rect", Role.INK_SOFT, (2, 5, 9, 12)),
        ("rect", Role.INK, (13.5, 9, 9, 12)),
        ("rect", TEAL, (15, 10.5, 6, 9)),
        ("poly", Role.INK, (14.5, 2, 20.5, 2, 17.5, 6.5)),
    ),
    # A lit bulb; not a sun, which is Brightness / Contrast's.
    "effect-glow": (
        ("lit-ellipse", AMBER, (5, 1.5, 14, 13)),
        ("poly", AMBER, (8.5, 12.5, 15.5, 12.5, 14, 15.5, 10, 15.5)),
        ("rect", Role.INK, (8.5, 16.5, 7, 2)),
        ("rect", Role.INK, (10, 19.5, 4, 2)),
    ),
    # One pixel grown by its four neighbours: the structuring element.
    "effect-morphology": (
        ("rect", BLUE, (9, 3, 6, 6)),
        ("rect", BLUE, (3, 9, 6, 6)),
        ("rect", BLUE, (15, 9, 6, 6)),
        ("rect", BLUE, (9, 15, 6, 6)),
        ("rect", Role.INK, (9, 9, 6, 6)),
    ),
    # Grain on a flat colour, the specks off any regular grid.
    "effect-noise": (
        ("rect", GREY, (3, 3, 18, 18)),
        ("rect", Role.INK, (4.5, 4.5, 3, 3)),
        ("rect", Role.INK, (12, 6, 3, 3)),
        ("rect", Role.INK, (16.5, 3, 3, 3)),
        ("rect", Role.INK, (7.5, 10.5, 3, 3)),
        ("rect", Role.INK, (15, 12, 3, 3)),
        ("rect", Role.INK, (4.5, 16.5, 3, 3)),
        ("rect", Role.INK, (10.5, 16.5, 3, 3)),
        ("rect", Role.INK, (18, 18, 3, 3)),
    ),
    # A blue surface with an arrow along its tilted normal.
    "effect-normal-map": (
        ("poly", BLUE, (2, 18, 16, 13, 22, 17, 8, 22)),
        ("line", Role.INK, (12, 17, 10, 4, 2.5)),
        ("poly", TEAL, (5.5, 8, 9.5, 2, 15, 6.5)),
    ),
    # Broad overlapping daubs with a brush laid over them.
    "effect-oil-paint": (
        ("ellipse", RED, (2, 9, 15, 12)),
        ("ellipse", TEAL, (5, 4, 14, 11)),
        ("line", Role.INK, (12, 13, 21, 4, 2.8)),
        ("poly", AMBER, (13, 11, 15, 13, 10, 18, 6, 19, 7, 15)),
    ),
    "effect-outline": (
        ("poly", Role.INK, (12, 1.5, 22.5, 21, 1.5, 21)),
        ("poly", GREEN, (12, 6.5, 18.5, 18, 5.5, 18)),
    ),
    # Broken diagonal chalk marks on a sheet of paper.
    "effect-pastel": (
        ("rect", Role.INK, (2, 3, 20, 18)),
        ("rect", GREY, (3.5, 4.5, 17, 15)),
        ("line", PINK, (6, 13, 12, 7, 2)),
        ("line", TEAL, (7, 17, 12, 12, 2)),
        ("line", TEAL, (14, 10, 17, 7, 2)),
        ("line", AMBER, (13, 16, 18, 11, 2)),
    ),
    # A smooth diagonal blend at a coarse block size.
    "effect-pixelate": (
        ("rect", VIOLET, (3, 3, 9, 4.5)),
        ("rect", GREEN, (12, 3, 9, 4.5)),
        ("rect", VIOLET, (3, 7.5, 4.5, 4.5)),
        ("rect", GREEN, (7.5, 7.5, 9, 4.5)),
        ("rect", Role.INK_SOFT, (16.5, 7.5, 4.5, 4.5)),
        ("rect", GREEN, (3, 12, 9, 4.5)),
        ("rect", Role.INK_SOFT, (12, 12, 4.5, 4.5)),
        ("rect", Role.INK, (16.5, 12, 4.5, 4.5)),
        ("rect", GREEN, (3, 16.5, 4.5, 4.5)),
        ("rect", Role.INK_SOFT, (7.5, 16.5, 4.5, 4.5)),
        ("rect", Role.INK, (12, 16.5, 9, 4.5)),
    ),
    # A magnet: every colour snaps to the nearest one the palette has.
    "effect-quantize": (
        ("rect", RED, (4.5, 3, 4.5, 10.5)),
        ("rect", RED, (15, 3, 4.5, 10.5)),
        (
            "poly",
            RED,
            (
                4.5, 13.5, 5.5, 17.25, 8.25, 19.99, 12, 21, 15.75, 19.99,
                18.5, 17.25, 19.5, 13.5, 15, 13.5, 14.6, 15, 13.5, 16.1,
                12, 16.5, 10.5, 16.1, 9.4, 15, 9, 13.5,
            ),
        ),
        ("rect", Role.INK, (4.5, 3, 4.5, 3)),
        ("rect", Role.INK, (15, 3, 4.5, 3)),
    ),
    # Specks in three colours picked from a pool, on a flat ground.
    "effect-scatter": (
        ("rect", GREY, (3, 3, 18, 18)),
        ("rect", RED, (4.5, 4.5, 3, 3)),
        ("rect", Role.INK, (12, 6, 3, 3)),
        ("rect", BLUE, (16.5, 3, 3, 3)),
        ("rect", BLUE, (7.5, 10.5, 3, 3)),
        ("rect", RED, (15, 12, 3, 3)),
        ("rect", Role.INK, (4.5, 16.5, 3, 3)),
        ("rect", RED, (10.5, 16.5, 3, 3)),
        ("rect", BLUE, (18, 18, 3, 3)),
    ),
    # One motif across the seams of four tiles, which is what tiling needs.
    "effect-seamless": (
        ("rect", Role.INK_SOFT, (3, 3, 18, 18)),
        ("ellipse", GREEN, (6, 6, 12, 12)),
        ("line", Role.INK, (12, 3, 12, 21, 1.5)),
        ("line", Role.INK, (3, 12, 21, 12, 1.5)),
    ),
    "effect-sharpen": (
        ("poly", Role.INK, (12, 1.5, 19.5, 22.5, 4.5, 22.5)),
        ("poly", RED, (12, 1.5, 19.5, 22.5, 12, 22.5)),
    ),
    # A plaster: patched from the layer's own pixels.
    "effect-smart-fill": (
        ("line", TAN, (6, 18, 18, 6, 7.5)),
        ("poly", Role.INK_SOFT, (12, 7.5, 16.5, 12, 12, 16.5, 7.5, 12)),
        ("rect", Role.INK, (10.5, 10.5, 1.5, 1.5)),
        ("rect", Role.INK, (12, 12, 1.5, 1.5)),
    ),
    # A ball lit from a sun at its upper right: the light's direction moved.
    "effect-relight": (
        ("ellipse", GREY, (2, 6, 16, 16)),
        ("ellipse", Role.INK_SOFT, (10, 8.5, 6, 6)),
        ("ellipse", AMBER, (17, 1.5, 5.5, 5.5)),
    ),
    # Align the outer bands' edges so both sides read on a mid-tone highlight.
    "effect-panel-shift": (
        ("rect", Role.INK, (4, 4, 16, 4)),
        ("rect", GREEN, (1.5, 10.5, 6, 3)),
        ("rect", GREEN, (10.5, 10.5, 12, 3)),
        ("rect", Role.INK, (4, 16, 16, 4)),
    ),
    "effect-rgb-split": (
        ("rect", Role.INK, (10.5, 1.5, 3, 21)),
        ("rect", Role.INK, (3, 4.5, 12, 4.5)),
        ("rect", RED, (4.5, 5.5, 9, 2.5)),
        ("rect", Role.INK, (6, 9.75, 12, 4.5)),
        ("rect", GREEN, (7.5, 10.75, 9, 2.5)),
        ("rect", Role.INK, (9, 15, 12, 4.5)),
        ("rect", BLUE, (10.5, 16, 9, 2.5)),
    ),
    # A grid bent around a dent rather than scattered into separate pieces.
    "effect-dents": (
        ("line", Role.INK, (3, 6, 8, 6, 2.2)),
        ("line", Role.INK, (8, 6, 14, 8, 2.2)),
        ("line", Role.INK, (14, 8, 21, 6, 2.2)),
        ("line", Role.INK, (3, 18, 9, 17, 2.2)),
        ("line", Role.INK, (9, 17, 15, 20, 2.2)),
        ("line", Role.INK, (15, 20, 21, 18, 2.2)),
        ("line", Role.INK, (7, 3, 9, 12, 2.2)),
        ("line", Role.INK, (9, 12, 8, 21, 2.2)),
        ("line", Role.INK, (16, 3, 14, 12, 2.2)),
        ("line", Role.INK, (14, 12, 16, 21, 2.2)),
        ("line", RED, (3, 12, 9, 11, 2.2)),
        ("line", RED, (9, 11, 15, 15, 2.2)),
        ("line", RED, (15, 15, 21, 12, 2.2)),
    ),
    # Fine, irregular speckles across the pane.
    "effect-frosted-glass": (
        ("rect", Role.INK_SOFT, (2, 2, 20, 20)),
        ("rect", BLUE, (3.75, 4.5, 3, 3)),
        ("rect", Role.INK, (10.5, 3.75, 2.25, 2.25)),
        ("rect", BLUE, (17.25, 6, 2.25, 2.25)),
        ("rect", Role.INK, (7.5, 8.25, 2.25, 2.25)),
        ("rect", BLUE, (12, 9.75, 3, 3)),
        ("rect", Role.INK, (4.5, 12, 2.25, 2.25)),
        ("rect", Role.INK, (17.25, 12.75, 3, 3)),
        ("rect", BLUE, (8.25, 14.25, 2.25, 2.25)),
        ("rect", BLUE, (4.5, 18, 2.25, 2.25)),
        ("rect", Role.INK, (12, 17.25, 3, 3)),
        ("rect", BLUE, (17.25, 18.75, 1.5, 1.5)),
    ),
    "effect-jitter": (
        ("rect", Role.INK, (3, 4, 5, 5)),
        ("rect", AMBER, (10.5, 3, 4.5, 4.5)),
        ("rect", Role.INK, (18, 7, 5, 5)),
        ("rect", AMBER, (6, 12, 4.5, 4.5)),
        ("rect", Role.INK, (13.5, 15, 4.5, 5)),
        ("rect", Role.INK, (3, 18, 5, 5)),
    ),
    "effect-kaleidoscope": (
        ("poly", Role.INK, (12, 12, 12, 2, 19, 5)),
        ("poly", VIOLET, (12, 12, 19, 5, 22, 12)),
        ("poly", Role.INK, (12, 12, 22, 12, 19, 19)),
        ("poly", VIOLET, (12, 12, 19, 19, 12, 22)),
        ("poly", Role.INK, (12, 12, 12, 22, 5, 19)),
        ("poly", VIOLET, (12, 12, 5, 19, 2, 12)),
        ("poly", Role.INK, (12, 12, 2, 12, 5, 5)),
        ("poly", VIOLET, (12, 12, 5, 5, 12, 2)),
    ),
    "effect-polar-coordinates": (
        ("poly", BLUE, (2.3, 15.4, 4.3, 11.6, 7.8, 8.9, 12, 8, 16.2, 8.9, 19.7, 11.6, 21.7, 15.4,
                        18.3, 16.3, 17, 13.8, 14.7, 12.1, 12, 11.5, 9.3, 12.1, 7, 13.8, 5.7, 16.3)),
        ("poly", TEAL, (5.7, 16.3, 7, 13.8, 9.3, 12.1, 12, 11.5, 14.7, 12.1, 17, 13.8, 18.3, 16.3,
                        14.9, 17.2, 14.3, 16.1, 13.3, 15.3, 12, 15, 10.7, 15.3, 9.7, 16.1,
                        9.1, 17.2)),
        ("line", Role.INK, (12, 6.5, 12, 18, 1.6)),
    ),
    "effect-perspective-3d": (
        ("line", Role.INK, (7.5, 4.5, 16.5, 4.5, 1.8)),
        ("line", Role.INK, (3, 19.5, 21, 19.5, 1.8)),
        ("line", Role.INK, (7.5, 4.5, 3, 19.5, 1.8)),
        ("line", Role.INK, (16.5, 4.5, 21, 19.5, 1.8)),
        ("line", Role.INK, (12, 4.5, 12, 19.5, 1.8)),
        ("line", TEAL, (5.7, 10.5, 18.3, 10.5, 2)),
    ),
    "effect-sine-wave": (
        ("line", Role.INK_SOFT, (3, 18, 21, 18, 1.5)),
        ("line", PINK, (3, 12, 7, 6, 2.5)),
        ("line", PINK, (7, 6, 10, 7, 2.5)),
        ("line", PINK, (10, 7, 14, 15, 2.5)),
        ("line", PINK, (14, 15, 17, 16, 2.5)),
        ("line", PINK, (17, 16, 21, 10, 2.5)),
    ),
    "effect-skew": (
        ("line", Role.INK, (3, 4.5, 15, 4.5, 1.8)),
        ("line", Role.INK, (9, 19.5, 21, 19.5, 1.8)),
        ("line", Role.INK, (3, 4.5, 9, 19.5, 1.8)),
        ("line", Role.INK, (15, 4.5, 21, 19.5, 1.8)),
        ("line", Role.INK, (9, 4.5, 15, 19.5, 1.8)),
        ("line", BLUE, (6, 12, 18, 12, 2)),
    ),
    "effect-swirl": (
        ("line", Role.INK, (20, 6, 20, 15, 2.5)),
        ("line", Role.INK, (20, 15, 14, 20, 2.5)),
        ("line", Role.INK, (14, 20, 6, 18, 2.5)),
        ("line", TEAL, (6, 18, 4, 11, 2.5)),
        ("line", TEAL, (4, 11, 9, 6, 2.5)),
        ("line", TEAL, (9, 6, 15, 8, 2.5)),
        ("line", TEAL, (15, 8, 14, 13, 2.5)),
        ("line", TEAL, (14, 13, 11, 13, 2.5)),
    ),
    "effect-twist": (
        ("poly", Role.INK, (3, 3, 8, 3, 9, 8, 17, 14, 19, 21, 14, 21, 12, 16, 5, 10)),
        ("poly", GREEN, (11, 3, 16, 3, 17, 7, 21, 10, 21, 15, 13, 9)),
        ("poly", GREEN, (3, 13, 10, 18, 11, 21, 6, 21, 5, 19, 3, 18)),
    ),
    # A floor grid converging on a marked point on the horizon.
    "effect-vanishing-point": (
        ("line", Role.INK_SOFT, (2, 5, 22, 5, 1.5)),
        ("line", Role.INK, (12, 5, 2, 21, 1.8)),
        ("line", Role.INK, (12, 5, 12, 21, 2.25)),
        ("line", Role.INK, (12, 5, 22, 21, 1.8)),
        ("line", Role.INK, (8.25, 11, 15.75, 11, 1.5)),
        ("line", Role.INK, (6.375, 14, 17.625, 14, 1.5)),
        ("line", Role.INK, (2, 21, 22, 21, 1.8)),
        ("ellipse", AMBER, (9.5, 2.5, 5, 5)),
    ),
    "effect-wobble": (
        ("ring", Role.INK, (2.8, 2.8, 18.4, 18.4, 2.6)),
        ("ring", TEAL, (6.9, 6.9, 10.2, 10.2, 1.8)),
        ("ellipse", Role.INK, (10.5, 10.5, 3, 3)),
    ),
    # Blur's stacked soft discs, squared off around one solid cell: a box
    # average over that cell's neighbourhood.
    "effect-box-blur": (
        ("rect", Role.INK_SOFT, (2, 2, 20, 20)),
        ("rect", Role.INK_SOFT, (5, 5, 14, 14)),
        ("rect", Role.INK, (9, 9, 6, 6)),
    ),
    # A ball trailing straight streaks behind it.
    "effect-motion-blur": (
        ("line", Role.INK_SOFT, (2, 8, 13, 8, 2.2)),
        ("line", Role.INK_SOFT, (1.5, 12, 12, 12, 2.2)),
        ("line", Role.INK_SOFT, (2, 16, 13, 16, 2.2)),
        ("ellipse", Role.INK, (10, 5, 13, 14)),
        ("ellipse", BLUE, (11.5, 6.5, 10, 11)),
    ),
    # One square turned through three angles: a spin about the centre.
    "effect-radial-blur": (
        ("poly", Role.INK_SOFT, (5, 5, 19, 5, 19, 19, 5, 19)),
        ("poly", Role.INK_SOFT, (14.56, 21.56, 2.44, 14.56, 9.44, 2.44, 21.56, 9.44)),
        ("poly", PINK, (9.44, 21.56, 2.44, 9.44, 14.56, 2.44, 21.56, 14.56)),
    ),
    # Blur's soft discs, cut by an edge it leaves crisp.
    "effect-surface-blur": (
        ("ellipse", Role.INK_SOFT, (2, 2, 20, 20)),
        ("ellipse", Role.INK_SOFT, (6, 6, 12, 12)),
        ("line", Role.INK, (4, 20, 20, 4, 2.2)),
        ("line", TEAL, (4, 20, 20, 4, 1)),
    ),
    # A sharp square with its corners smeared outwards in widening wedges.
    # Four diagonal wedges, not a ring of rays: that sun is Brightness's.
    "effect-zoom-blur": (
        ("poly", Role.INK_SOFT, (9, 7, 7, 9, 1.5, 6, 6, 1.5)),
        ("poly", Role.INK_SOFT, (15, 7, 17, 9, 22.5, 6, 18, 1.5)),
        ("poly", Role.INK_SOFT, (15, 17, 17, 15, 22.5, 18, 18, 22.5)),
        ("poly", Role.INK_SOFT, (9, 17, 7, 15, 1.5, 18, 6, 22.5)),
        ("rect", Role.INK, (7, 7, 10, 10)),
        ("rect", VIOLET, (8.5, 8.5, 7, 7)),
    ),
    # A tile picked out against its ground by a darker band around it.
    "effect-local-contrast": (
        ("rect", Role.INK_SOFT, (2, 2, 20, 20)),
        ("rect", Role.INK, (6, 6, 12, 12)),
        ("rect", AMBER, (8.5, 8.5, 7, 7)),
    ),
    # Grain on the left, swept clean on the right.
    "effect-despeckle": (
        ("rect", TAN, (3, 3, 18, 18)),
        ("rect", Role.INK, (4.5, 4.5, 3, 3)),
        ("rect", Role.INK, (8, 10.5, 3, 3)),
        ("rect", Role.INK, (4.5, 16.5, 3, 3)),
        ("line", Role.INK, (12.5, 3, 12.5, 21, 1.5)),
    ),
    # Flat areas meeting along straight edges, one small fleck left to fold in.
    "effect-simplify-regions": (
        ("rect", GREY, (3, 3, 18, 18)),
        ("poly", GREEN, (3, 3, 14, 3, 9, 21, 3, 21)),
        ("poly", Role.INK_SOFT, (14, 3, 21, 3, 21, 12, 11.5, 12)),
        ("rect", Role.INK, (15.5, 15.5, 2.5, 2.5)),
    ),
    # Three values sorted by size, the middle one chosen.
    "effect-median": (
        ("rect", Role.INK_SOFT, (3, 14, 5, 7)),
        ("rect", Role.INK, (9.5, 8.5, 5, 12.5)),
        ("rect", RED, (10.5, 9.5, 3, 10.5)),
        ("rect", Role.INK_SOFT, (16, 3, 5, 18)),
    ),
    # Grain over the top-left half resolving into a smooth tone across a diagonal.
    # Diagonal rather than Despeckle's vertical sweep, and a tone rather than a clean ground.
    "effect-reduce-noise": (
        ("poly", Role.INK_SOFT, (3, 3, 21, 3, 3, 21)),
        ("poly", TEAL, (21, 3, 21, 21, 3, 21)),
        ("rect", Role.INK, (5, 5, 2.5, 2.5)),
        ("rect", Role.INK, (10.5, 4.5, 2.5, 2.5)),
        ("rect", Role.INK, (4.5, 10.5, 2.5, 2.5)),
        ("rect", Role.INK, (9, 9.5, 2.5, 2.5)),
        ("rect", Role.INK, (15, 5, 2, 2)),
        ("rect", Role.INK, (5, 15, 2, 2)),
    ),
    # Ink cells thinning out across a flat colour: a two-colour ramp.
    "effect-dither": (
        ("rect", VIOLET, (3, 3, 18, 18)),
        ("rect", Role.INK, (3, 3, 4.5, 4.5)),
        ("rect", Role.INK, (3, 7.5, 4.5, 4.5)),
        ("rect", Role.INK, (3, 12, 4.5, 4.5)),
        ("rect", Role.INK, (3, 16.5, 4.5, 4.5)),
        ("rect", Role.INK, (7.5, 3, 4.5, 4.5)),
        ("rect", Role.INK, (7.5, 12, 4.5, 4.5)),
        ("rect", Role.INK, (12, 7.5, 4.5, 4.5)),
        ("rect", Role.INK, (16.5, 16.5, 4.5, 4.5)),
    ),
    # A lit centre that darkens towards the corners.
    "effect-vignette": (
        ("rect", Role.INK, (2, 3, 20, 18)),
        ("ellipse", AMBER, (4.5, 5, 15, 14)),
    ),
    # Lines ruled over a flat colour at an even spacing.
    "effect-grid": (
        ("rect", GREEN, (3, 3, 18, 18)),
        ("line", Role.INK, (3, 3, 3, 21, 1.5)),
        ("line", Role.INK, (9, 3, 9, 21, 1.5)),
        ("line", Role.INK, (15, 3, 15, 21, 1.5)),
        ("line", Role.INK, (21, 3, 21, 21, 1.5)),
        ("line", Role.INK, (3, 3, 21, 3, 1.5)),
        ("line", Role.INK, (3, 9, 21, 9, 1.5)),
        ("line", Role.INK, (3, 15, 21, 15, 1.5)),
        ("line", Role.INK, (3, 21, 21, 21, 1.5)),
    ),
    # Two solid colours cell by cell; soft checks would read as transparency.
    "effect-checkerboard": (
        ("rect", Role.INK, (3, 3, 18, 18)),
        ("rect", AMBER, (3, 3, 6, 6)),
        ("rect", AMBER, (15, 3, 6, 6)),
        ("rect", AMBER, (9, 9, 6, 6)),
        ("rect", AMBER, (3, 15, 6, 6)),
        ("rect", AMBER, (15, 15, 6, 6)),
    ),
    # Diagonal bands at an even pitch.
    "effect-stripes": (
        ("rect", Role.INK_SOFT, (3, 3, 18, 18)),
        ("poly", PINK, (3, 3, 9, 3, 3, 9)),
        ("poly", PINK, (15, 3, 21, 3, 3, 21, 3, 15)),
        ("poly", PINK, (21, 9, 21, 15, 15, 21, 9, 21)),
    ),
    # Walls with a way through them.
    "effect-maze": (
        ("lit-rect", TEAL, (7.5, 3, 2.5, 11)),
        ("lit-rect", TEAL, (14.5, 10, 2.5, 11)),
        ("line", Role.INK, (8, 3, 21, 3, 3)),
        ("line", Role.INK, (3, 21, 15, 21, 2.4)),
        ("line", Role.INK, (3, 3, 3, 21, 2.4)),
        ("line", Role.INK, (21, 3, 21, 21, 3)),
    ),
}

# A handle is a face too: shade it across its round-capped stroke. Leave hairlines,
# soft shadows and the marks printed on the handle alone.
def _light_accents(shapes: tuple[Shape, ...], *, handles: bool) -> tuple[Shape, ...]:
    result = []
    for kind, paint, points in shapes:
        face = kind in ("poly", "rect", "ellipse")
        if paint in ACCENTS and (face or (handles and kind == "line" and points[-1] >= 3)):
            kind = "lit-" + kind
        result.append((kind, paint, points))
    return tuple(result)


for _name in TOOLBAR_AND_LAYERS | _DOCK_TOOLS | COMMAND_MENU_ART | OPERATION_MENU_ART:
    ICON_SHAPES[_name] = _light_accents(
        ICON_SHAPES[_name], handles=_name not in TOOLBAR_AND_LAYERS
    )
