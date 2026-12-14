"""The drawn icon set: that it exists, that it is a *set*, and that it reads
against every theme's backdrop.

Whether the icons are any *good* is a taste judgement no test can make. What
these assert is everything around it: the vocabulary and the artwork agree,
nothing renders blank, no two icons are indistinguishable, the neutrals invert
with the theme, and every accent clears a contrast ratio.
"""

import hashlib

import pytest
from PyQt5.QtGui import QColor, QIcon, QImage, QPainter, QPalette

from daubed.ui import icon_art, themes
from daubed.ui.icon_art import (
    ACCENTS,
    BADGE_COLOURS,
    EDGED,
    ICON_SHAPES,
    Role,
    paint_icon,
    paint_shapes,
)
from daubed.ui.icons import ICON_NAMES, RENDERED_SIZES, DrawnIconProvider

#: The document strip's badges, the one family drawn in fixed colours.
STRIP_BADGE_PREFIX = "strip-"

#: Light is Fusion's own window colour, the backdrop the helper check below
#: reads. Every palette theme's own is read from the registry; System is one
#: this program cannot know, so no test here speaks for it.
LIGHT_BACKDROP = QColor("#efefef")

#: The accents are fixed mid-tones, so a mid-tone window cannot clear 3:1:
#: that takes one at or below about `#3a3a3a`. Dim's is `#45484d`. Each floor
#: below is that theme's measured worst, rounded down: the ink outline carries
#: every icon's shape where its accent cannot.
ACCENT_FLOOR = 3.0
ACCENT_FLOORS = {
    "silver": 2.4,
    "ash": 1.5,
    "graphite": 1.9,
    "dim": 2.4,
    "mist": 2.5,
    "haze": 2.5,
    "slate": 1.6,
    "steel": 1.9,
    # The generated hue families keep their blue source's luminance, so each
    # lands within a hair of Light, Mid or Dim blue's floor.
    "light_green": 2.5,
    "mid_green": 1.6,
    "dim_green": 1.8,
    "light_teal": 2.5,
    "mid_teal": 1.6,
    "dim_teal": 1.8,
    "light_orange": 2.5,
    "mid_orange": 1.6,
    "dim_orange": 1.9,
    "light_rose": 2.5,
    "mid_rose": 1.6,
    "dim_rose": 1.9,
    "light_violet": 2.5,
    "mid_violet": 1.6,
    "dim_violet": 1.9,
}

BLACK = QColor("#000000")
WHITE = QColor("#ffffff")

#: Pixels contributed by the operation, not by its stack, at 16px (rim included).
LAYER_MARK_PIXEL_FLOORS = {
    "layer-add": 22,
    "layer-remove": 22,
    "layer-duplicate": 16,
    "layer-merge-down": 22,
    "layer-rename": 18,
    "layer-import": 18,
}


def _relative_luminance(colour: QColor) -> float:
    channels = []
    for raw in (colour.red(), colour.green(), colour.blue()):
        value = raw / 255.0
        channels.append(
            value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
        )
    red, green, blue = channels
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def contrast_ratio(one: QColor, other: QColor) -> float:
    first = _relative_luminance(one)
    second = _relative_luminance(other)
    return (max(first, second) + 0.05) / (min(first, second) + 0.05)


def _pixels(pixmap):
    """Every pixel as a QColor.

    `pixelColor`, never `pixel`: a `QPixmap` converts to
    `Format_ARGB32_Premultiplied`, and `pixel()` hands back a `QRgb` whose
    alpha byte reads 255 for a half-transparent pixel, so an alpha assertion
    written against it passes on artwork that is not actually translucent.
    """
    image = pixmap.toImage()
    return [
        image.pixelColor(x, y)
        for y in range(image.height())
        for x in range(image.width())
    ]


def test_the_contrast_helper_agrees_with_the_published_extremes(qapp):
    """A helper that computed contrast wrongly would make every assertion
    below pass for the wrong reason, so it is checked against the two ratios
    WCAG fixes by definition: black on white is 21, and anything on itself
    is 1."""
    assert contrast_ratio(BLACK, WHITE) == pytest.approx(21.0, abs=0.01)
    assert contrast_ratio(LIGHT_BACKDROP, LIGHT_BACKDROP) == pytest.approx(1.0)


@pytest.mark.parametrize("theme", themes.THEMES[1:], ids=lambda theme: theme.name)
def test_every_accent_clears_its_floor_against_every_palette_theme(qapp, theme):
    """System means the desktop's own palette, whose backdrop this program
    cannot know, so there is nothing for a test to check it against."""
    backdrop = theme.palette().color(QPalette.Window)
    floor = ACCENT_FLOORS.get(theme.name, ACCENT_FLOOR)
    for accent in ACCENTS:
        ratio = contrast_ratio(accent, backdrop)
        assert ratio >= floor, f"{accent.name()} on {backdrop.name()} is {ratio:.2f}"


def _edged_stacks():
    """`(icon, edged shape, the ink line under it)` for every edged use. The
    ink line is None when the icon has no matching one below the edged shape."""
    stacks = []
    for name, shapes in ICON_SHAPES.items():
        for index, (kind, paint, points) in enumerate(shapes):
            if isinstance(paint, Role) or paint.rgb() not in {c.rgb() for c in EDGED}:
                continue
            under = next(
                (
                    shape
                    for shape in shapes[:index]
                    if shape[0] == "line" == kind
                    and shape[1] is Role.INK
                    and shape[2][:4] == points[:4]
                    and shape[2][4] > points[4]
                ),
                None,
            )
            stacks.append((name, shapes[index], under))
    return stacks


def test_the_wand_is_drawn_in_black():
    """The colour was asked for by name, so it is the one thing here pinned."""
    wand = [shape for name, shape, _ in _edged_stacks() if name == "tool-wand"]
    assert any(shape[1] is icon_art.BLACK for shape in wand)


def test_an_edged_colour_is_only_drawn_over_a_wider_ink_line():
    """Revert: drop the wand's ink line, and black sits bare on Dark."""
    bare = [(name, shape) for name, shape, under in _edged_stacks() if under is None]
    assert not bare, f"edged colours with no ink line beneath them: {bare}"


@pytest.mark.parametrize("size", RENDERED_SIZES)
@pytest.mark.parametrize("theme", themes.THEMES[1:], ids=lambda theme: theme.name)
def test_an_edged_colour_reads_against_every_palette_theme(qapp, theme, size):
    """Rendered, not reasoned: the ink rim is under a pixel wide at 16px, so
    whether it reaches the accent floor depends on how it antialiases. The
    core must still come out as its own colour somewhere, not only as a blur
    of it into the rim."""
    palette = theme.palette()
    ink = palette.color(QPalette.ButtonText)
    backdrop = palette.color(QPalette.Window)
    floor = ACCENT_FLOORS.get(theme.name, ACCENT_FLOOR)
    for name, shape, under in _edged_stacks():
        seen = []
        stack = (shape,) if under is None else (under, shape)
        for pixel in _pixels(paint_shapes(stack, size, ink)):
            alpha = pixel.alphaF()
            if alpha == 0:
                continue
            seen.append(
                QColor(
                    *(
                        round(alpha * mine + (1 - alpha) * behind)
                        for mine, behind in (
                            (pixel.red(), backdrop.red()),
                            (pixel.green(), backdrop.green()),
                            (pixel.blue(), backdrop.blue()),
                        )
                    )
                )
            )
        core = shape[1]
        reached = (
            max(abs(mine - want) for mine, want in zip(p.getRgb()[:3], core.getRgb()[:3]))
            for p in seen
        )
        assert min(reached) <= 8, f"{name} at {size}px never reaches {core.name()}"
        best = max(contrast_ratio(p, backdrop) for p in seen)
        assert best >= floor, f"{name} at {size}px peaks at {best:.2f} on {backdrop.name()}"


def test_the_painter_scales_the_design_grid_to_the_size_asked_for(qapp):
    """A full-grid rectangle must fill whatever size it is rendered at, which
    is the whole claim the 24x24 grid makes."""
    full = (("rect", Role.INK, (0, 0, 24, 24)),)
    for size in (16, 24, 32):
        pixmap = paint_shapes(full, size, BLACK)
        assert pixmap.width() == size
        assert pixmap.height() == size
        image = pixmap.toImage()
        assert image.pixelColor(size // 2, size // 2) == BLACK
        assert image.pixelColor(0, 0).alpha() > 0


def test_the_painter_honours_the_device_pixel_ratio(qapp):
    """Without this a 1px detail is a blurred 2px band on a 2x display."""
    pixmap = paint_shapes((("rect", Role.INK, (0, 0, 24, 24)),), 24, BLACK, dpr=2.0)
    assert pixmap.width() == 48
    assert pixmap.devicePixelRatio() == 2.0


def test_a_2x_render_covers_the_same_part_of_the_grid_as_a_1x_one(qapp):
    """A shape over the top-left quarter of the grid covers the top-left
    quarter of the pixmap at any ratio. Qt scales a painter by the pixmap's
    ratio on its own, so scaling by it again draws the icon at twice its size
    and clips it; a full-grid fill cannot tell, since it still covers all."""
    quarter = (("rect", Role.INK, (0, 0, 12, 12)),)
    for dpr in (1.0, 2.0):
        image = paint_shapes(quarter, 24, BLACK, dpr=dpr).toImage()
        half = image.width() // 2
        assert image.pixelColor(half - 1, half - 1).alpha() == 255, dpr
        assert image.pixelColor(half, half).alpha() == 0, dpr
        assert image.pixelColor(half, 0).alpha() == 0, dpr


def test_the_strip_close_badge_is_square_not_a_disc(qapp):
    """Its corner is solid: a disc of the same size leaves that pixel empty."""
    image = paint_icon("strip-close", 12, BLACK).toImage()
    assert image.pixelColor(1, 1).alpha() == 255
    assert image.pixelColor(10, 10).alpha() == 255


def test_the_gradient_tool_icon_fades_left_to_right(qapp):
    """A ramp, not a stack of stripes: along the ramp's middle row the ink
    thins at every one of its five steps and ends at nothing. A flag of
    full-width stripes passes every other test here, with a constant alpha
    along any row."""
    image = paint_icon("tool-gradient", 24, BLACK).toImage()
    alphas = [image.pixelColor(x, 9).alpha() for x in (4, 8, 12, 15, 19)]
    assert all(left > right for left, right in zip(alphas, alphas[1:])), alphas
    assert alphas[-1] <= 8, alphas


@pytest.mark.parametrize("size", (16, 24))
@pytest.mark.parametrize("fixture", (True, False), ids=("face", "bucket"))
def test_a_lit_face_has_a_highlight_and_foot_inside_its_opaque_fill(qapp, size, fixture):
    base = icon_art.BLUE
    if fixture:
        image = paint_shapes((("lit-rect", base, (0, 0, 24, 24)),), size, BLACK).toImage()
        coords = ((size // 4, size // 4), (size - 3, size - 3))
    else:
        image = paint_icon("tool-fill", size, BLACK).toImage()
        coords = ((4, 5), (8, 9)) if size == 16 else ((6, 7), (12, 15))
    light, shade = (image.pixelColor(*xy) for xy in coords)
    assert light.alpha() == shade.alpha() == 255
    assert _relative_luminance(light) > _relative_luminance(base) > _relative_luminance(shade)


@pytest.mark.parametrize("size", (16, 24))
def test_the_shape_picker_shades_its_teal_face_without_a_matte(qapp, size):
    image = paint_icon("shape-rectangle", size, BLACK).toImage()
    shoulder = int(size * 0.30)
    foot = int(size * 0.77)
    light, shade = (image.pixelColor(pos, pos) for pos in (shoulder, foot))
    assert light.alpha() == shade.alpha() == 255
    assert (
        _relative_luminance(light) > _relative_luminance(icon_art.TEAL) > _relative_luminance(shade)
    )
    assert image.pixelColor(0, 0).alpha() == 0


@pytest.mark.parametrize("size,shoulder,foot", ((16, 6, 10), (24, 9, 15)))
def test_the_anchor_marker_shades_the_canvas_inside_its_ink_frame(qapp, size, shoulder, foot):
    image = paint_icon("anchor-marker", size, BLACK).toImage()
    lit, shade = (image.pixelColor(pos, pos) for pos in (shoulder, foot))
    assert lit.alpha() == shade.alpha() == 255
    assert (
        _relative_luminance(lit) > _relative_luminance(icon_art.BLUE) > _relative_luminance(shade)
    )
    assert image.pixelColor(size // 4, size // 4).rgb() == BLACK.rgb()
    assert image.pixelColor(0, 0).alpha() == 0


def test_the_marquee_dashes_stay_apart_at_menu_size(qapp):
    image = paint_icon("tool-select", 16, BLACK).toImage()
    # At the top edge the gap contains only the wash, between two solid dashes.
    assert image.pixelColor(6, 3).alpha() <= icon_art.SOFT_ALPHA
    assert min(image.pixelColor(x, 3).alpha() for x in (4, 8)) >= 220


def test_menu_effect_reuses_only_matching_active_ink(qapp):
    original = qapp.palette()
    palette = QPalette(original)
    palette.setColor(QPalette.ButtonText, BLACK)
    palette.setColor(QPalette.HighlightedText, WHITE)
    provider = DrawnIconProvider()
    try:
        outputs = []
        for background in (BLACK, WHITE, BLACK, QColor("#308cc6")):
            palette.setColor(QPalette.Highlight, background)
            qapp.setPalette(palette)
            icon = provider.icon("effect-blur")
            outputs.append(icon)
            fog = icon.pixmap(16, 16, QIcon.Active).toImage().pixelColor(7, 7)
            stronger = max((BLACK, WHITE), key=lambda c: contrast_ratio(c, background))
            assert fog.alpha() >= 200 and fog.rgb() == stronger.rgb()
        assert outputs[0] is not outputs[1] and outputs[0] is outputs[2]
        assert outputs[1] is outputs[3]
    finally:
        qapp.setPalette(original)


def test_the_maze_passage_survives_the_rim_at_menu_size(qapp):
    image = paint_icon("effect-maze", 16, BLACK).toImage()
    # Enter from upper left, under the first tooth, over the second and out.
    turns = ((3, 0), (3, 11), (8, 11), (8, 4), (12, 4), (12, 15))
    for (x, y), (u, v) in zip(turns, turns[1:]):
        for px in range(min(x, u), max(x, u) + 1):
            for py in range(min(y, v), max(y, v) + 1):
                assert image.pixelColor(px, py).alpha() < 128, (px, py)


@pytest.mark.parametrize("size, boundaries", [(16, (10, 12)), (24, (4, 18))])
def test_the_bucket_and_spill_have_a_visible_lip_on_ash(qapp, size, boundaries):
    palette = next(theme for theme in themes.THEMES if theme.name == "ash").palette()
    backdrop = palette.color(QPalette.Button)
    image = paint_icon("tool-fill", size, palette.color(QPalette.ButtonText)).toImage()
    for x in boundaries:
        pixel = image.pixelColor(x, round(size * 10 / 24))
        alpha = pixel.alphaF()
        seen = QColor(*(round(alpha * c + (1 - alpha) * b) for c, b in
                        zip(pixel.getRgb()[:3], backdrop.getRgb()[:3])))
        assert contrast_ratio(seen, backdrop) >= 3


def test_ink_soft_is_the_ink_colour_at_reduced_alpha(qapp):
    """`INK_SOFT` has to track the ink rather than be a fixed grey, or it
    stops inverting with the theme while everything around it does."""
    shapes = (("rect", Role.INK_SOFT, (0, 0, 24, 24)),)
    image = paint_shapes(shapes, 24, QColor("#112233")).toImage()
    pixel = image.pixelColor(12, 12)
    assert pixel.alpha() == icon_art.SOFT_ALPHA
    # Within one level per channel: the pixmap is premultiplied, so the ink
    # makes a round trip through a multiply and a divide before it is read.
    for got, wanted in zip(pixel.getRgb()[:3], (0x11, 0x22, 0x33)):
        assert abs(got - wanted) <= 1


def test_an_unknown_primitive_is_refused(qapp):
    """A typo'd kind that silently drew nothing would read as artwork that
    failed to land rather than as a mistake in the data."""
    with pytest.raises(ValueError, match="not a known icon primitive"):
        paint_shapes((("squiggle", Role.INK, (0, 0, 1, 1)),), 24, BLACK)


def test_a_name_with_no_artwork_is_refused(qapp):
    with pytest.raises(KeyError, match="has no artwork"):
        icon_art.paint_icon("not-an-icon", 24, BLACK)


def test_nothing_is_painted_outside_the_design_grid(qapp):
    """The grid is the contract every shape below is written against; a shape
    straying past it would clip differently at every size."""
    assert all(pixel.alpha() == 0 for pixel in _pixels(paint_shapes((), 24, BLACK)))


@pytest.mark.parametrize("name", LAYER_MARK_PIXEL_FLOORS)
def test_layer_operation_shapes_fit_the_design_grid(name):
    """Check the artwork, including round caps, before the painter clips it."""
    for kind, _, points in ICON_SHAPES[name]:
        kind = kind.removeprefix("lit-")
        if kind == "rect":
            x, y, width, height = points
            bounds = (x, y, x + width, y + height)
        elif kind == "line":
            x1, y1, x2, y2, width = points
            radius = width / 2
            bounds = (
                min(x1, x2) - radius,
                min(y1, y2) - radius,
                max(x1, x2) + radius,
                max(y1, y2) + radius,
            )
        else:
            assert kind == "poly", (name, kind)
            xs, ys = points[0::2], points[1::2]
            bounds = (min(xs), min(ys), max(xs), max(ys))
        assert all(0 <= edge <= icon_art.GRID for edge in bounds), (name, bounds)


@pytest.mark.parametrize("name", [name for name in ICON_NAMES if name.startswith("shape-")])
def test_picker_shape_art_stays_within_the_grid_including_the_outline(name):
    for kind, _, points in ICON_SHAPES[name]:
        if kind in ("rect", "ellipse", "ring"):
            x, y, w, h = points[:4]
            xs, ys = (x, x + w), (y, y + h)
            radius = points[-1] / 2 if kind == "ring" else 0
        else:
            coords = points[:4] if kind == "line" else points
            xs, ys = coords[::2], coords[1::2]
            radius = points[-1] / 2 if kind == "line" else 0
        assert 0 <= min(xs) - radius <= max(xs) + radius <= icon_art.GRID
        assert 0 <= min(ys) - radius <= max(ys) + radius <= icon_art.GRID


@pytest.mark.parametrize("name, floor", LAYER_MARK_PIXEL_FLOORS.items())
def test_layer_operation_marks_are_legible_at_16px(qapp, name, floor):
    """The operation must survive downscaling, not only its blue layer stack."""
    # Duplicate adds a second sheet to the first. The other marks sit over two sheets.
    stack = ICON_SHAPES[name][:1 if name == "layer-duplicate" else 3]
    counts = []
    for ink in (BLACK, WHITE):
        bare = paint_shapes(stack, 16, ink, lip=name in icon_art.TOOLBAR_AND_LAYERS,
                            solid_lip=name in icon_art._SOLID_LIP)
        count = sum(
            pixel.alpha() >= 128 and
            sum(abs(a - b) for a, b in zip(pixel.getRgb(), under.getRgb())) >= 60
            for pixel, under in zip(_pixels(paint_icon(name, 16, ink)), _pixels(bare))
        )
        counts.append(count)
        assert count >= floor, f"{name} with {ink.name()}: {count} mark pixels < {floor}"
    assert abs(counts[0] - counts[1]) <= 1, (name, counts)


@pytest.mark.parametrize("size", RENDERED_SIZES)
@pytest.mark.parametrize("ratio", (1, 2))
def test_finished_chrome_icons_fit_before_cropping(qapp, size, ratio):
    menu_art = icon_art.COMMAND_MENU_ART | icon_art.OPERATION_MENU_ART
    for name in sorted(icon_art.TOOLBAR_AND_LAYERS | icon_art._DOCK_TOOLS | menu_art):
        image = paint_shapes(
            ICON_SHAPES[name],
            size,
            BLACK,
            ratio,
            lip=name in icon_art._LIPPED,
            pad=2,
            solid_lip=name in icon_art._SOLID_LIP,
            menu=name in menu_art,
        ).toImage()
        start, end = 2 * ratio, (size + 2) * ratio
        for y in range(image.height()):
            for x in range(image.width()):
                if not (start <= x < end and start <= y < end):
                    assert image.pixelColor(x, y).alpha() == 0, (name, x, y)


@pytest.mark.parametrize("size,light,shade", ((16, (10, 4), (11, 5)), (24, (16, 6), (16, 8))))
def test_brush_handle_reads_as_a_lit_cylinder(qapp, size, light, shade):
    image = paint_icon("tool-brush", size, BLACK).toImage()
    shoulder, foot = (image.pixelColor(*point) for point in (light, shade))
    assert min(shoulder.alpha(), foot.alpha()) >= 245
    assert (
        _relative_luminance(shoulder)
        > _relative_luminance(icon_art.TAN)
        > _relative_luminance(foot)
    )


@pytest.mark.parametrize("size,light,shade", ((16, (4, 5), (12, 11)), (24, (6, 8), (19, 17))))
def test_save_body_is_lit_without_filling_the_corners(qapp, size, light, shade):
    image = paint_icon("file-save", size, BLACK).toImage()
    shoulder, foot = image.pixelColor(*light), image.pixelColor(*shade)
    assert shoulder.alpha() == foot.alpha() == 255
    assert (
        _relative_luminance(shoulder)
        > _relative_luminance(icon_art.BLUE)
        > _relative_luminance(foot)
    )
    assert image.pixelColor(0, 0).alpha() == 0


@pytest.mark.parametrize("size,light,shade", ((16, (4, 4), (12, 8)), (24, (6, 6), (18, 12))))
def test_tint_chip_has_a_highlight_and_a_shaded_foot(qapp, size, light, shade):
    image = paint_icon("adjust-tint", size, BLACK, menu=True).toImage()
    shoulder, foot = (image.pixelColor(*point) for point in (light, shade))
    assert shoulder.alpha() == foot.alpha() == 255
    assert (
        _relative_luminance(shoulder)
        > _relative_luminance(icon_art.TEAL)
        > _relative_luminance(foot)
    )


@pytest.mark.parametrize("size,y,axes", ((16, 1, (7, 8)), (24, 2, (10, 13))))
def test_brightness_sun_rays_keep_solid_ink_on_each_axis(qapp, size, y, axes):
    image = paint_icon("adjust-brightness-contrast", size, WHITE, menu=True).toImage()
    for x in axes:
        for i, j in ((x, y), (x, size - 1 - y), (y, x), (size - 1 - y, x)):
            assert image.pixelColor(i, j) == WHITE


@pytest.mark.parametrize("theme", (themes.LIGHT, themes.ASH, themes.HIGH_CONTRAST_DARK),
                         ids=lambda theme: theme.name)
@pytest.mark.parametrize("mode", (QIcon.Normal, QIcon.Active), ids=("plain", "highlighted"))
@pytest.mark.parametrize("first, second", (
    pytest.param(("effect-motion-blur", (11, 7)), ("effect-radial-blur", (8, 7)), id="blur"),
    pytest.param(("effect-sine-wave", (5, 4)), ("effect-skew", (8, 7)), id="distort"),
    pytest.param(("effect-clouds", (3, 5)), ("effect-grid", (7, 7)), id="render"),
))
def test_nearby_effect_faces_keep_distinct_hues_at_menu_size(qapp, theme, mode, first, second):
    # Sample opaque colour inside each drawing, not the theme-dependent rim or fringe.
    palette = theme.palette()
    faces = (palette.base().color(), palette.highlight().color())
    provider = DrawnIconProvider()
    hues = []
    for name, point in (first, second):
        icon = provider.menu_icon(name, palette.buttonText().color(), faces)
        colour = icon.pixmap(16, 16, mode).toImage().pixelColor(*point)
        assert colour.alpha() == 255 and colour.hsvSaturation() >= 40
        hues.append(colour.hsvHue())
    difference = abs(hues[0] - hues[1])
    assert min(difference, 360 - difference) >= 60


@pytest.mark.parametrize("name,size,points", (
    pytest.param("effect-dents", 16, ((2, 3), (2, 4), (13, 11), (13, 12)), id="grid"),
    pytest.param("effect-vanishing-point", 16, ((7, 11), (8, 11)), id="centre-line"),
    pytest.param("effect-jitter", 24, ((3, 4), (7, 8), (22, 7), (3, 22)), id="chips"),
    pytest.param("effect-panel-shift", 24, ((4, 4), (19, 7), (4, 16), (19, 19)), id="bands"),
))
def test_distort_menu_small_marks_keep_their_edges_on_ash(qapp, name, size, points):
    palette = themes.ASH.palette()
    face = palette.highlight().color()
    icon = DrawnIconProvider().menu_icon(
        name, palette.buttonText().color(), (palette.base().color(), face)
    )
    tile = QImage(size, size, QImage.Format_RGB32)
    tile.fill(face)
    painter = QPainter(tile)
    painter.drawPixmap(0, 0, icon.pixmap(size, size, QIcon.Active))
    painter.end()
    for point in points:
        assert contrast_ratio(tile.pixelColor(*point), face) >= 3, point


def test_jitter_menu_keeps_a_gap_between_the_two_lower_middle_chips(qapp):
    image = paint_icon("effect-jitter", 16, WHITE, menu=True).toImage()
    # The gap may catch the faint tail of the amber chip's rim, not both chips.
    assert image.pixelColor(8, 10).alpha() < 64
    assert all(image.pixelColor(x, 10).alpha() == 255 for x in (7, 10))


@pytest.mark.parametrize("name,ink,points", (
    pytest.param("effect-drop-shadow", "black", ((0, 5), (11, 6)), id="ash-disc"),
    pytest.param("effect-zoom-blur", "#e6e6e6", ((4, 7), (11, 7)), id="charcoal-square"),
))
def test_highlighted_operation_keeps_both_edges(qapp, name, ink, points):
    # Charcoal's ink just clears 4.5:1, but not 3:1 at the antialiased square's edge.
    face = QColor("#3d6a99")
    icon = DrawnIconProvider().menu_icon(name, QColor(ink), (QColor("#cccccc"), face))
    tile = QImage(16, 16, QImage.Format_RGB32)
    tile.fill(face)
    painter = QPainter(tile)
    painter.drawPixmap(0, 0, icon.pixmap(16, 16, QIcon.Active))
    painter.end()
    for point in points:
        assert contrast_ratio(tile.pixelColor(*point), face) >= 3


@pytest.mark.parametrize("name,points", (
    pytest.param("adjust-alpha-threshold", ((7, 2), (7, 13)), id="divider"),
    pytest.param("adjust-shadows-highlights", ((1, 9), (14, 9)), id="lower-plate"),
    pytest.param("effect-extremes-gradient", ((10, 8), (14, 3)), id="ramp-and-disc"),
    pytest.param("adjust-brightness-contrast", ((7, 3), (3, 6)), id="sun-rays"),
    pytest.param("image-flip-h", ((2, 3), (6, 8), (13, 3), (9, 8)), id="flip-h"),
    pytest.param("image-flip-v", ((3, 2), (7, 6), (3, 13), (7, 9)), id="flip-v"),
    pytest.param("image-sprite-offsets", ((7, 1), (6, 13)), id="head-and-origin"),
    pytest.param("layer-remove", ((11, 3), (11, 6)), id="minus-outline"),
    pytest.param("layer-merge-down", ((12, 1), (10, 7)), id="merge-arrow-outline"),
    pytest.param("adjust-luma-alpha", ((1, 6), (11, 6), (14, 6)), id="opacity-bars"),
    pytest.param("effect-feather", ((9, 3), (5, 11)), id="effect-quill"),
    pytest.param("select-feather", ((10, 5), (7, 8)), id="selection-quill"),
    pytest.param("image-offset", ((3, 4), (12, 4)), id="wrapped-tiles"),
    pytest.param("effect-rgb-split", ((7, 1), (8, 14)), id="channel-spine"),
    pytest.param("layer-add", ((7, 4), (14, 4), (11, 1), (11, 8)), id="plus-arms"),
    pytest.param("effect-bleed-edges", ((1, 1), (14, 1), (1, 14), (14, 14)), id="bleed-corners"),
))
def test_mid_tone_menu_highlight_keeps_structural_marks(qapp, name, points):
    palette = next(theme for theme in themes.THEMES if theme.name == "pale_teal").palette()
    face = palette.highlight().color()
    icon = DrawnIconProvider().menu_icon(
        name, palette.buttonText().color(), (palette.base().color(), face)
    )
    tile = QImage(16, 16, QImage.Format_RGB32)
    tile.fill(face)
    painter = QPainter(tile)
    painter.drawPixmap(0, 0, icon.pixmap(16, 16, QIcon.Active))
    painter.end()
    for point in points:
        assert contrast_ratio(tile.pixelColor(*point), face) >= 3, point


@pytest.mark.parametrize("size,edge,gap", ((16, 1, 4), (24, 2, 7)))
def test_bleed_corners_are_separate_from_the_middle_dashes(qapp, size, edge, gap):
    image = paint_icon("effect-bleed-edges", size, BLACK, menu=True).toImage()
    far = size - 1 - edge
    for y in (edge, far):
        assert all(image.pixelColor(x, y).getRgb()[:3] == (0, 0, 0)
                   and image.pixelColor(x, y).alpha() >= 250 for x in (edge, far))
        assert all(image.pixelColor(x, y).alpha() == 0 for x in (gap, size - 1 - gap))


@pytest.mark.parametrize("name", ("selection-copy", "selection-paste"))
@pytest.mark.parametrize("size,y,dashes,gaps", (
    (16, 2, (2, 6, 10), (4, 8)),
    (24, 3, (3, 9, 15), (6, 12)),
))
def test_selection_transfer_keeps_three_separate_marquee_dashes(qapp, name, size, y, dashes, gaps):
    image = paint_icon(name, size, BLACK, menu=True).toImage()
    assert all(image.pixelColor(x, y) == BLACK for x in dashes)
    assert all(image.pixelColor(x, y).alpha() == 0 for x in gaps)
    left, lower_gap = (2, 8) if size == 16 else (3, 12)
    assert image.pixelColor(left, lower_gap).alpha() == 0


@pytest.mark.parametrize("name,point", (
    ("layer-add", (7, 4)), ("layer-remove", (11, 3)), ("frame-play", (3, 7)),
))
def test_structural_dock_ink_follows_the_resolved_rim(qapp, name, point):
    # On a custom palette, the text ink and resolved contrast ink can differ.
    art = paint_icon(name, 16, QColor("#858585"), rim_ink=BLACK).toImage()
    assert art.pixelColor(*point) == BLACK


def test_auto_level_midtones_marker_is_grey_and_clear_of_the_baseline(qapp):
    art = paint_icon("adjust-auto-level-midtones", 16, BLACK, menu=True).toImage()
    assert art.pixelColor(7, 11).alpha() == 0
    pixel = art.pixelColor(7, 14)
    assert pixel.alpha() == 255 and pixel.red() >= 120 and pixel.hsvSaturation() <= 32


@pytest.mark.parametrize("size,join", ((16, (11, 4)), (24, (17, 6))))
def test_import_layer_arrowhead_stays_connected_to_its_coloured_shaft(qapp, size, join):
    image = paint_icon("layer-import", size, BLACK, menu=True).toImage()
    pixel = image.pixelColor(*join)
    assert pixel.green() - pixel.red() >= 40


def test_save_menu_rim_clears_three_to_one_on_ash_highlight(qapp):
    ink, face = QColor("black"), QColor("#3d6a99")
    icon = DrawnIconProvider().menu_icon("file-save", ink, (QColor("#cccccc"), face))
    tile = QImage(16, 16, QImage.Format_RGB32)
    tile.fill(face)
    painter = QPainter(tile)
    painter.drawPixmap(0, 0, icon.pixmap(16, 16, QIcon.Active))
    painter.end()
    assert themes.contrast_ratio(tile.pixelColor(1, 7), face) >= 3


def test_scissor_handles_keep_two_open_centres(qapp):
    image = paint_icon("edit-cut", 16, BLACK, menu=True).toImage()
    for x in (4, 11):
        assert image.pixelColor(x, 11).alpha() <= 24
        assert image.pixelColor(x, 13).alpha() >= 200


@pytest.mark.parametrize("size,edges,opening", (
    (16, ((5, 1), (10, 14), (1, 5), (14, 10)), (4, 4)),
    (24, ((5, 2), (18, 21), (2, 5), (21, 18)), (6, 6)),
))
def test_checked_pixel_grid_frame_keeps_strong_edges_and_open_cells(qapp, size, edges, opening):
    palette = themes.HIGH_CONTRAST_DARK.palette()
    # Fusion darkens the highlight behind an icon on a checked menu row.
    face = QColor("#2c7e86")
    faces = (palette.base().color(), palette.highlight().color(), palette.button().color(), face)
    icon = DrawnIconProvider().menu_icon("view-grid", palette.buttonText().color(), faces)
    tile = QImage(size, size, QImage.Format_RGB32)
    tile.fill(face)
    painter = QPainter(tile)
    painter.drawPixmap(0, 0, icon.pixmap(size, size, QIcon.Active, QIcon.On))
    painter.end()
    assert all(contrast_ratio(tile.pixelColor(*edge), face) >= 3 for edge in edges)
    assert tile.pixelColor(*opening).rgb() == face.rgb()


@pytest.mark.parametrize("size,rows,marks,gaps", (
    (16, (3, 12), (2, 7, 13), (4, 10)),
    (24, (4, 19), (3, 11, 20), (7, 16)),
))
def test_frame_view_perforations_stay_separate(qapp, size, rows, marks, gaps):
    image = paint_icon("view-frames", size, BLACK, menu=True).toImage()
    for y in rows:
        assert all(image.pixelColor(x, y).alpha() == 255 for x in marks)
        assert all(image.pixelColor(x, y).alpha() < 128 for x in gaps)


def test_bounds_crosshair_has_two_edges_but_no_extra_cursor_halo(qapp):
    # Across the vertical bar, away from both the soft circle and the junction.
    dock = paint_icon("tool-bounds", 16, BLACK).toImage()
    badge = paint_icon("tool-bounds", 16, BLACK, cursor=True).toImage()
    for x in (6, 9):
        assert dock.pixelColor(x, 6) == BLACK
        assert badge.pixelColor(x, 6).alpha() == 0


@pytest.mark.parametrize("size, gap_y", ((16, 7), (24, 10)))
def test_shapes_triangle_is_separate_from_both_lower_faces(qapp, size, gap_y):
    image = paint_icon("tool-shapes", size, BLACK).toImage()
    for x in range(size // 3, 2 * size // 3):
        assert image.pixelColor(x, gap_y).alpha() == 0


def test_lasso_keeps_a_break_between_left_dash_and_tail(qapp):
    image = paint_icon("tool-lasso", 16, BLACK).toImage()
    assert image.pixelColor(2, 8).alpha() == 255
    assert image.pixelColor(4, 9).alpha() == 0
    assert image.pixelColor(5, 11).alpha() == 255


@pytest.mark.parametrize("name", ("view-zoom-in", "view-zoom-out"))
def test_zoom_lens_keeps_open_space_around_the_mark(qapp, name):
    image = paint_icon(name, 16, BLACK).toImage()
    assert image.pixelColor(4, 4).alpha() < 128
    assert image.pixelColor(6, 6).alpha() >= 220


@pytest.mark.parametrize("size, y", ((16, 13), (24, 20)))
def test_folder_foot_reads_on_ash_button(qapp, size, y):
    palette = next(theme for theme in themes.THEMES if theme.name == "ash").palette()
    face = palette.color(QPalette.Button)
    image = paint_icon("file-open", size, palette.color(QPalette.ButtonText)).toImage()
    for x in range(size // 4, size // 2):
        pixel = image.pixelColor(x, y)
        seen = QColor(*(round(pixel.alphaF() * c + (1 - pixel.alphaF()) * b)
                        for c, b in zip(pixel.getRgb()[:3], face.getRgb()[:3])))
        assert contrast_ratio(seen, face) >= 3


@pytest.mark.parametrize("size", (16, 24))
def test_front_onion_frame_is_lit_but_the_ghost_frame_is_not(qapp, size):
    image = paint_icon("frame-onion", size, BLACK).toImage()
    light, foot = (image.pixelColor(round(p * size / 24), round(p * size / 24))
                   for p in (13, 19))
    assert light.alpha() == foot.alpha() == 255
    assert (
        _relative_luminance(light) > _relative_luminance(icon_art.BLUE) > _relative_luminance(foot)
    )
    assert image.pixelColor(size // 6, size // 6).alpha() == icon_art.SOFT_ALPHA


@pytest.mark.parametrize("name,role,edges", (
    ("layer-lock", QPalette.Highlight, ((5, 5), (10, 5))),
    ("layer-raise", QPalette.Button, ((5, 5), (10, 5), (7, 8), (8, 8))),
    ("layer-lower", QPalette.Button, ((5, 10), (10, 10), (7, 7), (8, 7))),
))
def test_small_layer_marks_keep_opposing_edges_on_ash(qapp, name, role, edges):
    palette = next(theme for theme in themes.THEMES if theme.name == "ash").palette()
    face = palette.color(role)
    icon = DrawnIconProvider().surface_icon(name, face, ink=palette.buttonText().color())
    image = icon.pixmap(16, 16, QIcon.Normal).toImage()
    for x, y in edges:
        pixel = image.pixelColor(x, y)
        assert pixel.alpha() == 255 and contrast_ratio(pixel, face) >= 3
    if name == "layer-lock":
        assert all(image.pixelColor(x, 5).alpha() == 0 for x in range(6, 10))


def test_actual_size_colon_keeps_two_separate_outlined_dots(qapp):
    palette = next(theme for theme in themes.THEMES if theme.name == "ash").palette()
    face = palette.button().color()
    icon = DrawnIconProvider().surface_icon(
        "view-zoom-actual", face, ink=palette.buttonText().color()
    )
    image = icon.pixmap(16, 16, QIcon.Normal).toImage()
    for y in (4, 6, 9, 11):
        for x in (7, 8):
            dot = image.pixelColor(x, y)
            seen = QColor(*(round(dot.alphaF() * c + (1 - dot.alphaF()) * b)
                            for c, b in zip(dot.getRgb()[:3], face.getRgb()[:3])))
            assert contrast_ratio(seen, face) >= 3, (x, y)
    assert all(image.pixelColor(x, 8).alpha() == 0 for x in (7, 8))


def test_actual_size_rim_follows_the_face_with_unchanged_ink(qapp):
    provider = DrawnIconProvider()
    for face in (WHITE, BLACK):
        icon = provider.surface_icon("view-zoom-actual", face, ink=BLACK)
        normal = icon.pixmap(16, 16, QIcon.Normal).toImage()
        dot = normal.pixelColor(7, 6)
        seen = QColor(*(round(dot.alphaF() * c + (1 - dot.alphaF()) * b)
                        for c, b in zip(dot.getRgb()[:3], face.getRgb()[:3])))
        assert contrast_ratio(seen, face) >= 3
        assert normal != icon.pixmap(16, 16, QIcon.Disabled).toImage()


def test_every_literal_colour_in_the_artwork_is_a_named_accent(qapp):
    """The contrast test walks `ACCENTS`, so a colour written straight into a
    shape would escape it and could vanish against one of the backdrops. An
    `EDGED` colour is checked by its own tests above instead, and a badge
    colour only ever sits over image content (next test)."""
    # `rgb()`, not `==`: QColor equality also compares the colour spec.
    allowed = {accent.rgb() for accent in (*ACCENTS, *EDGED, *BADGE_COLOURS)}
    strays = [
        (name, paint.name())
        for name, shapes in ICON_SHAPES.items()
        for _, paint, _ in shapes
        if not isinstance(paint, Role) and paint.rgb() not in allowed
    ]
    assert not strays, f"colours outside ACCENTS: {strays}"


def test_badge_colours_appear_only_in_strip_badges():
    """They skip the backdrop floor because a strip badge is drawn over a
    thumbnail; on any other icon they could vanish against a theme."""
    badge = {colour.rgb() for colour in BADGE_COLOURS}
    strays = [
        name
        for name, shapes in ICON_SHAPES.items()
        for _, paint, _ in shapes
        if not isinstance(paint, Role)
        and paint.rgb() in badge
        and not name.startswith(STRIP_BADGE_PREFIX)
    ]
    assert not strays, f"badge colours outside the strip badges: {strays}"


def test_the_vocabulary_and_the_artwork_are_the_same_set():
    """The closed-list discipline `icons.py` argues for, made mechanical. A
    name with no artwork renders as a blank square, which is the exact failure
    the closed vocabulary exists to prevent, and artwork with no name is a
    drawing nothing can ask for."""
    assert set(ICON_SHAPES) == set(ICON_NAMES)


@pytest.mark.parametrize("name", ICON_NAMES)
@pytest.mark.parametrize("size", (16, 24, 32))
def test_every_icon_renders_something(qapp, name, size):
    """A blank icon is indistinguishable from no icon set at all, so an entry
    that silently drew nothing would look like the seam not being wired."""
    inked = [
        pixel for pixel in _pixels(paint_icon(name, size, BLACK)) if pixel.alpha() > 0
    ]
    assert inked, f"{name} at {size}px painted nothing"


def _fingerprint(name, ink, size=24):
    image = paint_icon(name, size, ink).toImage()
    return hashlib.sha256(image.bits().asstring(image.byteCount())).hexdigest()


def test_no_two_icons_render_alike(qapp):
    """The test a "does it render" check cannot make: two icons drawn too
    similarly to tell apart both pass every other assertion here."""
    seen: dict[str, str] = {}
    for name in ICON_NAMES:
        digest = _fingerprint(name, BLACK)
        assert digest not in seen, f"{name} renders identically to {seen[digest]}"
        seen[digest] = name


#: The families that only ever appear in a menu, at 16px. Adjustments trend
#: toward a few shared motifs, so they are the ones a 24px-only check misses.
MENU_ONLY_PREFIXES = ("adjust-", "effect-")


def test_no_two_menu_only_icons_render_alike_at_16px(qapp):
    """The 24px test above, repeated at the only size these families are
    ever shown at."""
    names = [name for name in ICON_NAMES if name.startswith(MENU_ONLY_PREFIXES)]
    assert names
    seen: dict[str, str] = {}
    for name in names:
        digest = _fingerprint(name, BLACK, size=16)
        assert digest not in seen, f"{name} renders identically to {seen[digest]} at 16px"
        seen[digest] = name


#: The drawn arcs `value-reset` is closest to, the ones a 24px-only check
#: compares it against at a size it is never shown at.
RESET_NEIGHBOURS = ("edit-undo", "edit-redo", "image-rotate-ccw", "image-rotate-cw")


@pytest.mark.parametrize("ratio", (1.0, 2.0))
@pytest.mark.parametrize("size", RENDERED_SIZES)
def test_the_value_reset_icon_inks_and_differs_from_its_neighbours(qapp, size, ratio):
    """At every size and ratio it is rendered at, since a reset button shows
    it at 16px beside a number, where the 24px walk above does not look."""
    def rendered(name):
        image = paint_icon(name, size, BLACK, ratio).toImage()
        return image.bits().asstring(image.byteCount())

    reset = paint_icon("value-reset", size, BLACK, ratio)
    assert any(pixel.alpha() == 255 for pixel in _pixels(reset))
    for name in RESET_NEIGHBOURS:
        assert rendered("value-reset") != rendered(name), (name, size, ratio)


@pytest.mark.parametrize(
    "name", [name for name in ICON_NAMES if not name.startswith(STRIP_BADGE_PREFIX)]
)
def test_every_icon_changes_with_the_ink(qapp, name):
    """Catches an icon drawn entirely in accents, or with a hard-coded grey
    where `Role.INK` was meant: it would stay put while the rest of the set
    inverted, and read as the one icon the theme forgot. The strip badges are
    the deliberate exception: they sit over a thumbnail, not the theme.

    The two inks are passed straight to the painter rather than going through
    an application palette change, which on this build does not reliably reach
    a parented widget at all.
    """
    assert _fingerprint(name, BLACK) != _fingerprint(name, WHITE)
