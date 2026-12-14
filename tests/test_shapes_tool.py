"""The Shapes tool: bounded figures, three styles, one undo item per drag.

**The hollow-test guard this file is built around**: the paint value differs
from the background, from index 0 and from the transparent index, and the
transparent index is deliberately not 0, so a numpy-blank layer cannot pass for
it and a tool that wrote nothing at all cannot pass for one that drew. The
secondary value clears all four, since a filled-with-outline shape that quietly
wrote the primary into its interior would otherwise satisfy every colour-role
assertion here.

The document is larger than the pencil tests' 10x8 because a width-2 ring needs
room to be something other than the shape it is the outline of.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from daubed.core import geometry
from daubed.core.document import Document
from daubed.core.geometry import NO_SYMMETRY, Rect, Size, Symmetry, rect_between
from daubed.core.history import commands
from daubed.core.history.pixel_diff import PixelDiffItem
from daubed.core.layer import BlendMode, Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.rasterise import ellipse_mask, outline_of, polygon_coverage
from daubed.core.selection import Selection
from daubed.core.shape_outlines import shape_points, snapped_to_pixels
from daubed.tools import shapes as shapes_module
from daubed.tools.base import MOD_CONSTRAIN, MOD_SECONDARY, ToolContext
from daubed.tools.paint_blend import OVERWRITE, paint_composite
from daubed.tools.shapes import (
    HISTORY_DESCRIPTIONS,
    MAX_WIDTH,
    SHAPE_CHOICES,
    SHAPE_ELLIPSE,
    SHAPE_RECTANGLE,
    STYLE_FILLED,
    STYLE_FILLED_OUTLINE,
    STYLE_OUTLINE,
    ShapesTool,
    filled_mask,
)
from tests.test_tools import (
    MIRROR_SIZES,
    SYMMETRIES,
    changed_cells,
    fold_torus,
    make_plain_doc,
    make_symmetric_doc,
    make_tiled_doc,
    mirror_faults,
    mirrored_footprint,
    near_half,
    shown_footprint,
)

SIZE = Size(40, 32)
NEW_SHAPES = (
    "rounded_rectangle", "triangle", "right_triangle", "diamond", "pentagon", "hexagon",
    "octagon", "star_4", "star_5", "star_6", "arrow_right", "arrow_left", "arrow_up",
    "arrow_down", "heart", "cross",
)

#: None of 0 (a numpy blank), the background, or the transparent index.
PAINT_INDEX = 7
BACKGROUND_INDEX = 1
#: Away from 0 on purpose: every fixture that puts it there makes the "paints
#: index 0 over everything" bug invisible.
TRANSPARENT_INDEX = 5
#: One more thing to clear than the primary has, the primary itself.
SECONDARY_INDEX = 3

PAINT_COLOR = (12, 200, 90, 255)
BACKGROUND_COLOR = (200, 30, 30, 255)
SECONDARY_COLOR = (240, 40, 160, 255)


def make_palette() -> Palette:
    entries = np.zeros((8, 4), dtype=np.uint8)
    for i in range(8):
        entries[i] = (i * 17, 255 - i * 11, i * 5, 255)
    entries[TRANSPARENT_INDEX, 3] = 0
    return Palette(entries=entries, trns_length=8)


def make_indexed_doc() -> Document:
    layer = Layer(
        pixels=np.full((SIZE.h, SIZE.w), BACKGROUND_INDEX, dtype=np.uint8), name="L0"
    )
    return Document(
        size=SIZE, kind=PixelKind.INDEX8, layers=[layer], palette=make_palette()
    )


def make_rgba_doc() -> Document:
    layer = Layer(
        pixels=np.full((SIZE.h, SIZE.w, 4), BACKGROUND_COLOR, dtype=np.uint8), name="L0"
    )
    return Document(size=SIZE, kind=PixelKind.RGBA8, layers=[layer])


DOC_MAKERS = {"indexed": make_indexed_doc, "rgba": make_rgba_doc}


class Recorder:
    """Stands in for the canvas, capturing what the tool asked to redraw."""

    def __init__(self) -> None:
        self.calls: list[tuple[Rect, Layer | None]] = []

    def __call__(self, rect, layer=None) -> None:
        self.calls.append((rect, layer))


def context_for(doc: Document) -> tuple[ToolContext, Recorder]:
    recorder = Recorder()
    ctx = ToolContext(
        document=doc,
        invalidate=recorder,
        palette_index=PAINT_INDEX,
        primary_color=PAINT_COLOR,
        secondary_index=SECONDARY_INDEX,
        secondary_color=SECONDARY_COLOR,
    )
    return ctx, recorder


class PreviewRecorder:
    """Stands in for the canvas's floating block, keeping every push.

    Each push is kept alongside whether the document had a history item at the
    time, which is what pins that the clearing push at release arrives before
    the commit rather than after it.
    """

    def __init__(self, doc: Document) -> None:
        self._doc = doc
        self.pushes: list[tuple[object, bool]] = []

    def __call__(self, block) -> None:
        self.pushes.append((block, self._doc.history.can_undo))

    @property
    def shown(self) -> list:
        return [block for block, _ in self.pushes]

    @property
    def last(self):
        return self.shown[-1] if self.shown else None


def context_with_preview(doc: Document) -> tuple[ToolContext, PreviewRecorder, list]:
    """`context_for` plus both preview seams: the floating block, and a list
    the selection band would land in if anything pushed one.

    The band is recorded even though this tool must never push one, because
    `ToolContext`'s default for it is a no-op: a preview routed through the
    band would otherwise look exactly like one routed correctly.
    """
    ctx, _ = context_for(doc)
    preview = PreviewRecorder(doc)
    band: list = []
    ctx.show_floating_preview = preview
    ctx.show_selection_preview = band.append
    return ctx, preview, band


def paint_value(doc: Document):
    return PAINT_INDEX if doc.kind is PixelKind.INDEX8 else PAINT_COLOR


def secondary_value(doc: Document):
    return SECONDARY_INDEX if doc.kind is PixelKind.INDEX8 else SECONDARY_COLOR


def background_value(doc: Document):
    return BACKGROUND_INDEX if doc.kind is PixelKind.INDEX8 else BACKGROUND_COLOR


def cells_holding(doc: Document, value) -> np.ndarray:
    """Every pixel of the first layer currently equal to `value`."""
    pixels = doc.layers[0].pixels
    if doc.kind is PixelKind.INDEX8:
        return pixels == value
    return (pixels == np.array(value, dtype=np.uint8)).all(axis=2)


def shapes_tool(**options) -> ShapesTool:
    tool = ShapesTool()
    for name, value in options.items():
        tool.set_option(name, value)
    return tool


def drag(tool, ctx, start, end, modifiers=0, released=None, commit=True):
    """Press, move, release, then Finish: one whole gesture.

    `released` is what the *move and release* carry when that differs from the
    press, which is how a Constrain key let go mid-drag is driven. `commit=False` stops
    at the release, leaving the shape pending.
    """
    later = modifiers if released is None else released
    tool.on_press(ctx, start[0], start[1], modifiers)
    tool.on_move(ctx, end[0], end[1], later)
    tool.on_release(ctx, end[0], end[1], later)
    if commit:
        tool.commit(ctx)


# ----------------------------------------------------------------------
# The guard that the fixtures are not hollow
# ----------------------------------------------------------------------


def test_the_paint_value_differs_from_everything_it_could_hide_behind():
    assert PAINT_INDEX not in (0, BACKGROUND_INDEX, TRANSPARENT_INDEX)
    assert PAINT_COLOR != BACKGROUND_COLOR
    assert make_palette().transparent_index == TRANSPARENT_INDEX
    assert TRANSPARENT_INDEX != 0


def test_the_secondary_value_differs_from_the_primary_as_well():
    """A filled-with-outline shape that wrote one value into both the ring and
    the interior would pass every colour-role test here if these matched."""
    assert SECONDARY_INDEX not in (
        0,
        BACKGROUND_INDEX,
        TRANSPARENT_INDEX,
        PAINT_INDEX,
    )
    assert SECONDARY_COLOR not in (BACKGROUND_COLOR, PAINT_COLOR)


# ----------------------------------------------------------------------
# The options
# ----------------------------------------------------------------------


def test_the_options_are_shape_style_width_antialias_and_blend():
    tool = ShapesTool()
    assert [option.name for option in tool.options_schema()] == [
        "shape",
        "style",
        "width",
        "antialias",
        "blend",
    ]
    assert tool.option("shape") == SHAPE_RECTANGLE
    assert tool.option("style") == STYLE_OUTLINE
    assert tool.option("width") == 1
    assert tool.option("antialias") is False
    assert tool.option("blend") == "normal"


def test_the_width_range_is_one_to_the_declared_maximum():
    option = ShapesTool().find_option("width")
    assert (option.minimum, option.maximum) == (1, MAX_WIDTH)


def test_the_picker_has_all_eighteen_choices_in_order_with_icons_and_tips():
    option = ShapesTool().find_option("shape")
    expected = ("rectangle", "rounded_rectangle", "ellipse", *NEW_SHAPES[1:])
    assert tuple(value for value, _ in SHAPE_CHOICES) == expected
    assert set(HISTORY_DESCRIPTIONS) == set(expected)
    assert all(option.tip_for(value) for value in expected)
    assert [option.icon_for(value) for value in expected] == [f"shape-{v}" for v in expected]
    assert option.clamp("unknown-stored-shape") == SHAPE_RECTANGLE


def test_the_tool_is_live_only_from_release_until_the_commit():
    """Not before a press, and not mid-drag either: the drag is an ordinary
    stroke the canvas already tracks, so a focus loss there still cancels."""
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    tool = shapes_tool()
    assert tool.is_live is False

    tool.on_press(ctx, 5, 4)
    tool.on_move(ctx, 14, 11)
    assert tool.is_live is False

    tool.on_release(ctx, 14, 11)
    assert tool.is_live is True

    tool.commit(ctx)
    assert tool.is_live is False


def test_landing_a_shape_does_not_also_deselect():
    """Drawing inside a selection is not being finished with the region."""
    assert ShapesTool.deselects_on_commit is False


def test_the_class_carries_no_status_tip():
    """A builtin's tip lives in the Tools panel's own row table, where the
    wording is reviewed alongside the rest of that panel's prose."""
    assert ShapesTool.status_tip == ""


# ----------------------------------------------------------------------
# option_state: the style leaves the width live
# ----------------------------------------------------------------------


@pytest.mark.parametrize("style", [STYLE_FILLED, STYLE_OUTLINE, STYLE_FILLED_OUTLINE])
def test_every_style_keeps_the_width_live_showing_the_stored_value(style):
    """Filled draws no outline, so Width has no effect there, but it stays
    live so it can be set before switching to a style with one."""
    tool = shapes_tool(shape=SHAPE_ELLIPSE, style=style, width=4)
    state = tool.option_state("width")
    assert state.enabled is True
    assert state.value == 4


def test_the_shape_option_itself_is_never_greyed():
    state = shapes_tool(shape=SHAPE_ELLIPSE).option_state("shape")
    assert state.enabled is True
    assert state.value == SHAPE_ELLIPSE


# ----------------------------------------------------------------------
# The three shapes
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_filled_rectangle_covers_exactly_its_drag_rect(kind):
    doc = DOC_MAKERS[kind]()
    ctx, _ = context_for(doc)

    drag(shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED), ctx, (5, 4), (14, 11))

    expected = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    expected[4:12, 5:15] = True
    np.testing.assert_array_equal(cells_holding(doc, paint_value(doc)), expected)


def test_a_rectangle_drawn_backwards_covers_the_same_pixels():
    """Both ends are pixels rather than corners, so the drag's direction
    changes nothing about which pixels are in it."""
    forwards, backwards = make_indexed_doc(), make_indexed_doc()
    tool = shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED)

    drag(tool, context_for(forwards)[0], (5, 4), (14, 11))
    drag(tool, context_for(backwards)[0], (14, 11), (5, 4))

    np.testing.assert_array_equal(
        forwards.layers[0].pixels, backwards.layers[0].pixels
    )


def test_an_outlined_rectangle_is_a_ring_of_the_width_asked_for():
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)

    drag(
        shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_OUTLINE, width=2),
        ctx,
        (5, 4),
        (14, 11),
    )

    expected = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    expected[4:12, 5:15] = True
    expected[6:10, 7:13] = False
    np.testing.assert_array_equal(cells_holding(doc, PAINT_INDEX), expected)


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_filled_ellipse_is_the_one_the_rasteriser_draws(kind):
    doc = DOC_MAKERS[kind]()
    ctx, _ = context_for(doc)

    drag(shapes_tool(shape=SHAPE_ELLIPSE, style=STYLE_FILLED), ctx, (4, 4), (23, 15))

    rect = Rect(4, 4, 20, 12)
    expected = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    expected[rect.slices()] = ellipse_mask(rect)
    np.testing.assert_array_equal(cells_holding(doc, paint_value(doc)), expected)


def test_an_ellipse_dragged_off_the_canvas_is_cropped_not_squashed():
    """The tool hands the rasteriser the rect the hand dragged and the clipped
    one as the sample window. Clipping first would inscribe a narrower whole
    ellipse in the visible part instead of showing part of the real one."""
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)

    drag(shapes_tool(shape=SHAPE_ELLIPSE, style=STYLE_FILLED), ctx, (30, 10), (49, 21))

    rect = Rect(30, 10, 20, 12)
    window = rect.intersect(doc.rect)
    expected = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    expected[window.slices()] = ellipse_mask(rect, window=window)
    painted = cells_holding(doc, PAINT_INDEX)
    np.testing.assert_array_equal(painted, expected)
    # The premise: the cropped half is not the whole ellipse squashed into it.
    assert not np.array_equal(
        painted[window.slices()], ellipse_mask(Rect(30, 10, window.w, 12))
    )


def test_an_outlined_ellipse_has_no_straight_edge_along_the_canvas_boundary():
    """The erosion's False pad is right where the shape really ends and wrong
    where it carries on past the canvas, so the sample window is grown by the
    width and cropped back afterwards."""
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)

    drag(
        shapes_tool(shape=SHAPE_ELLIPSE, style=STYLE_OUTLINE, width=1),
        ctx,
        (30, 10),
        (49, 21),
    )

    painted = cells_holding(doc, PAINT_INDEX)
    filled = ellipse_mask(Rect(30, 10, 20, 12), window=Rect(30, 10, 10, 12))
    # Every cell of the rightmost visible column is inside the ellipse, which
    # carries on past the canvas, so the only outline crossing that column is
    # the shape's own top and bottom rim.
    assert filled[:, -1].all()
    assert painted[10, 39] and painted[21, 39]
    assert not painted[11:21, 39].any()


@pytest.mark.parametrize("shape", NEW_SHAPES)
def test_new_shape_masks_keep_the_solid_and_crop_the_real_outline(shape):
    rect = Rect(24, 3, 32, 26)
    window = rect.intersect(Rect(0, 0, SIZE.w, SIZE.h))
    tool = shapes_tool(shape=shape)
    no_ring, solid = tool._masks(shape, STYLE_FILLED, rect, rect)
    assert not no_ring.any()
    assert solid.any() and not solid.all()
    previous_ring = np.zeros_like(solid)
    for width in (1, 2, 8, MAX_WIDTH):
        tool.set_option("width", width)
        ring, inner = tool._masks(shape, STYLE_FILLED_OUTLINE, rect, rect)
        assert not (ring & inner).any()
        assert not (previous_ring & ~ring).any()
        np.testing.assert_array_equal(ring | inner, solid)
        np.testing.assert_array_equal(ring, outline_of(solid, width))
        previous_ring = ring

    tool.set_option("width", 1)
    doc = make_indexed_doc()
    drag(tool, context_for(doc)[0], (rect.x, rect.y), (rect.right - 1, rect.bottom - 1))
    painted = cells_holding(doc, PAINT_INDEX)
    expected = np.zeros_like(painted)
    expected[window.slices()] = outline_of(solid, 1)[:, :window.w]
    np.testing.assert_array_equal(painted, expected)


@pytest.mark.parametrize("kind", DOC_MAKERS)
@pytest.mark.parametrize("shape", NEW_SHAPES)
def test_new_shape_preview_lands_once_constrained_and_undoes_exactly(kind, shape):
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, preview, _ = context_with_preview(doc)
    tool = shapes_tool(shape=shape, style=STYLE_FILLED_OUTLINE)
    drag(tool, ctx, (3, 3), (26, 17), MOD_CONSTRAIN, commit=False)
    block = preview.last
    assert block.mask.shape == (24, 24)
    assert tool.is_live
    assert not doc.history.can_undo
    np.testing.assert_array_equal(doc.layers[0].pixels, before)

    tool.commit(ctx)
    assert preview.last is None
    (item,) = doc.history.undo_items()
    assert isinstance(item, PixelDiffItem)
    assert doc.history.undo_description == HISTORY_DESCRIPTIONS[shape]
    assert cells_holding(doc, paint_value(doc)).any()
    assert cells_holding(doc, secondary_value(doc)).any()
    expected = before.copy()
    expected[3:27, 3:27][block.mask] = block.pixels[block.mask]
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


def test_a_mirrored_right_triangle_lands_flipped_not_redrawn():
    tool = shapes_tool(shape="right_triangle", style=STYLE_FILLED)
    doc = make_indexed_doc()
    drag(tool, context_for(doc)[0], (3, 4), (13, 13))
    primary = cells_holding(doc, PAINT_INDEX)
    assert primary[4, 3] and not primary[4, 13]

    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    ctx.symmetry = Symmetry(horizontal=True)
    drag(tool, ctx, (3, 4), (13, 13))
    np.testing.assert_array_equal(cells_holding(doc, PAINT_INDEX), primary | primary[:, ::-1])


def test_a_translucent_filled_heart_blends_only_inside_its_silhouette():
    doc = make_rgba_doc()
    ctx, _ = context_for(doc)
    ctx.primary_color = (*PAINT_COLOR[:3], 128)
    tool = shapes_tool(shape="heart", style=STYLE_FILLED)
    rect = Rect(3, 3, 24, 24)
    drag(tool, ctx, (rect.x, rect.y), (rect.right - 1, rect.bottom - 1))
    solid = filled_mask("heart", rect, rect)
    assert solid.any() and not solid.all()
    expected = np.full_like(doc.layers[0].pixels, BACKGROUND_COLOR)
    alpha = 128 / 255
    rgb = np.rint(np.array(PAINT_COLOR[:3]) * alpha + np.array(BACKGROUND_COLOR[:3]) * (1 - alpha))
    expected[rect.slices()][solid] = (*rgb, 255)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


def full_array_build(shape, style, rect: Rect, window: Rect, width: int):
    """The ring and interior built from whole masks: the solid shape over a
    window grown by `width`, `outline_of`, then cropped back. The slow
    definition the tool's span arithmetic has to reproduce cell for cell."""
    grown = window.expanded(width)
    ring = outline_of(filled_mask(shape, rect, grown), width)[
        width : width + window.h, width : width + window.w
    ]
    solid = filled_mask(shape, rect, window)
    if style == STYLE_FILLED:
        return np.zeros_like(solid), solid
    if style == STYLE_OUTLINE:
        return ring, np.zeros_like(solid)
    return ring, solid & ~ring


#: Drags from anchor to end on the 40x32 document: one inside it, one past each
#: edge, one past a corner, and one past all four at once.
BUILD_DRAGS = {
    "inside": ((3, 2), (30, 25)),
    "off-left": ((-17, 4), (20, 27)),
    "off-right": ((12, 3), (61, 22)),
    "off-top": ((5, -13), (34, 18)),
    "off-bottom": ((6, 9), (27, 50)),
    "off-corner": ((-9, -7), (18, 14)),
    "past-all": ((-12, -10), (52, 44)),
}


@pytest.mark.parametrize("width", [1, 2, 5, 13, MAX_WIDTH])
@pytest.mark.parametrize("drag_name", sorted(BUILD_DRAGS))
@pytest.mark.parametrize("shape", [SHAPE_RECTANGLE, SHAPE_ELLIPSE, *NEW_SHAPES])
@pytest.mark.parametrize("style", [STYLE_OUTLINE, STYLE_FILLED, STYLE_FILLED_OUTLINE])
def test_the_built_masks_are_the_full_array_construction(style, shape, drag_name, width):
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    tool = shapes_tool(shape=shape, style=style, width=width)
    anchor, (x, y) = BUILD_DRAGS[drag_name]

    window, ring, interior = tool._build(ctx, shape, style, anchor, 0, x, y)

    rect = rect_between(anchor, x, y)
    assert window == rect.intersect(doc.rect)
    expected_ring, expected_interior = full_array_build(shape, style, rect, window, width)
    np.testing.assert_array_equal(ring, expected_ring)
    np.testing.assert_array_equal(interior, expected_interior)
    # A cropped ring or a concave figure can lie wholly outside the canvas.
    if drag_name == "inside":
        assert (ring | interior).any()


# ----------------------------------------------------------------------
# The Constrain key, read live
# ----------------------------------------------------------------------


def _filled(rect: Rect) -> np.ndarray:
    expected = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    expected[rect.slices()] = True
    return expected


def test_constrain_squares_a_rectangle_to_the_larger_extent():
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)

    drag(
        shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED),
        ctx,
        (5, 4),
        (18, 9),
        modifiers=MOD_CONSTRAIN,
    )

    np.testing.assert_array_equal(cells_holding(doc, PAINT_INDEX), _filled(Rect(5, 4, 14, 14)))


@pytest.mark.parametrize(
    "pressed, released, rect",
    [
        (MOD_CONSTRAIN, 0, Rect(5, 4, 14, 6)),
        (0, MOD_CONSTRAIN, Rect(5, 4, 14, 14)),
    ],
    ids=["let-go-mid-drag", "pressed-mid-drag"],
)
def test_the_release_decides_whether_the_shape_is_squared(pressed, released, rect):
    """Read live, not latched at press: the shape that lands is the one the
    preview showed at the release."""
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    tool = shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED)

    drag(tool, ctx, (5, 4), (18, 9), modifiers=pressed, released=released)

    np.testing.assert_array_equal(cells_holding(doc, PAINT_INDEX), _filled(rect))


def test_a_key_change_with_the_pointer_still_re_squares_the_preview():
    doc = make_indexed_doc()
    ctx, preview, _ = context_with_preview(doc)
    tool = shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED)
    tool.on_press(ctx, 5, 4, 0)
    tool.on_move(ctx, 18, 9, 0)
    assert preview.last.mask.shape == (6, 14)

    tool.on_modifiers_changed(ctx, 18, 9, MOD_CONSTRAIN)
    assert preview.last.mask.shape == (14, 14)
    tool.on_modifiers_changed(ctx, 18, 9, 0)
    assert preview.last.mask.shape == (6, 14)

    tool.on_modifiers_changed(ctx, 18, 9, MOD_CONSTRAIN)
    tool.on_release(ctx, 18, 9, MOD_CONSTRAIN)
    tool.commit(ctx)
    np.testing.assert_array_equal(cells_holding(doc, PAINT_INDEX), _filled(Rect(5, 4, 14, 14)))


def test_a_pending_shape_ignores_the_constrain_key():
    """After the release the geometry is fixed, constraint included."""
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    tool = shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED)
    drag(tool, ctx, (5, 4), (18, 9), commit=False)
    tool.on_modifiers_changed(ctx, 18, 9, MOD_CONSTRAIN)
    tool.commit(ctx)
    np.testing.assert_array_equal(cells_holding(doc, PAINT_INDEX), _filled(Rect(5, 4, 14, 6)))


def test_constrain_makes_an_ellipse_a_circle():
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    tool = shapes_tool(shape=SHAPE_ELLIPSE, style=STYLE_FILLED)

    drag(tool, ctx, (5, 4), (18, 9), modifiers=0, released=MOD_CONSTRAIN)

    square = Rect(5, 4, 14, 14)
    expected = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    expected[square.slices()] = ellipse_mask(square)
    np.testing.assert_array_equal(cells_holding(doc, PAINT_INDEX), expected)


# ----------------------------------------------------------------------
# Colour roles
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_filled_with_outline_rings_in_primary_and_fills_in_secondary(kind):
    doc = DOC_MAKERS[kind]()
    ctx, _ = context_for(doc)

    drag(
        shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED_OUTLINE, width=2),
        ctx,
        (5, 4),
        (14, 11),
    )

    ring = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    ring[4:12, 5:15] = True
    ring[6:10, 7:13] = False
    interior = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    interior[6:10, 7:13] = True
    np.testing.assert_array_equal(cells_holding(doc, paint_value(doc)), ring)
    np.testing.assert_array_equal(cells_holding(doc, secondary_value(doc)), interior)


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_right_drag_swaps_the_ring_and_the_fill_together(kind):
    doc = DOC_MAKERS[kind]()
    ctx, _ = context_for(doc)

    drag(
        shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED_OUTLINE, width=2),
        ctx,
        (5, 4),
        (14, 11),
        modifiers=MOD_SECONDARY,
    )

    ring = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    ring[4:12, 5:15] = True
    ring[6:10, 7:13] = False
    interior = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    interior[6:10, 7:13] = True
    np.testing.assert_array_equal(cells_holding(doc, secondary_value(doc)), ring)
    np.testing.assert_array_equal(cells_holding(doc, paint_value(doc)), interior)


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
@pytest.mark.parametrize("style", [STYLE_OUTLINE, STYLE_FILLED])
def test_a_shape_with_one_part_paints_the_value_the_drag_carries(kind, style):
    """The secondary fills only where there is an outline to tell it apart
    from. A lone fill is simply what the drag paints, as in every other tool
    here, and the right button still reaches the other value."""
    doc = DOC_MAKERS[kind]()
    ctx, _ = context_for(doc)

    drag(shapes_tool(shape=SHAPE_RECTANGLE, style=style, width=2), ctx, (5, 4), (14, 11))

    assert cells_holding(doc, paint_value(doc)).any()
    assert not cells_holding(doc, secondary_value(doc)).any()


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_see_through_value_lands_exactly_under_overwrite(kind):
    """Overwrite (an indexed document's only mode) writes the value as it
    is: the transparent index lands as a hole and a translucent colour lands
    as itself, never mixed with what was under it."""
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    if kind == "indexed":
        value = TRANSPARENT_INDEX
        ctx.palette_index = value
    else:
        value = (12, 200, 90, 100)
        ctx.primary_color = value

    tool = shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED, blend="overwrite")
    drag(tool, ctx, (5, 4), (14, 11))

    expected = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    expected[4:12, 5:15] = True
    np.testing.assert_array_equal(cells_holding(doc, value), expected)
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


# ----------------------------------------------------------------------
# History
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape,description",
    [
        (SHAPE_RECTANGLE, "Rectangle"),
        (SHAPE_ELLIPSE, "Ellipse"),
    ],
)
def test_one_drag_is_one_history_item_named_for_its_shape(shape, description):
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)

    drag(shapes_tool(shape=shape, style=STYLE_FILLED_OUTLINE, width=2), ctx, (5, 4), (14, 11))

    (item,) = doc.history.undo_items()
    assert isinstance(item, PixelDiffItem)
    assert doc.history.undo_description == description


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_undo_restores_the_layer_bit_exactly(kind):
    """Including where the shape landed on pixels that already held the value
    being written: `original` is captured before either write, so those come
    back as themselves rather than as whatever the shape put there."""
    doc = DOC_MAKERS[kind]()
    pixels = doc.layers[0].pixels
    # Inside the ring, inside the interior, and outside the shape entirely.
    pixels[4, 5] = paint_value(doc)
    pixels[7, 8] = paint_value(doc)
    pixels[8, 9] = secondary_value(doc)
    pixels[20, 30] = paint_value(doc)
    before = pixels.copy()
    ctx, _ = context_for(doc)

    drag(
        shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED_OUTLINE, width=2),
        ctx,
        (5, 4),
        (14, 11),
    )
    assert not np.array_equal(doc.layers[0].pixels, before)

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_undo_then_redo_round_trips_a_non_rectangular_shape(kind):
    """An ellipse does not fill its own bounding box, so this is the packed
    path rather than the whole-rect shortcut."""
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)

    drag(shapes_tool(shape=SHAPE_ELLIPSE, style=STYLE_FILLED), ctx, (4, 4), (23, 15))
    drawn = doc.layers[0].pixels.copy()
    (item,) = doc.history.undo_items()
    assert item.packed is not None

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, drawn)


def test_an_indexed_save_after_a_shape_keeps_the_palette_and_the_uncovered_holes(
    tmp_path,
):
    """Read back by Pillow, not by this project's own loader: `PLTE` and `tRNS`
    come back as they went in, and the transparent-index pixels in the corners
    of the ellipse's box, which the ellipse does not cover, are still holes."""
    from PIL import Image

    from daubed.io import png_doc

    doc = make_indexed_doc()
    rect = Rect(5, 4, 16, 12)
    doc.layers[0].pixels[rect.slices()] = TRANSPARENT_INDEX
    before = doc.layers[0].pixels.copy()
    entries = doc.palette.entries.copy()
    ctx, _ = context_for(doc)
    tool = shapes_tool(shape=SHAPE_ELLIPSE, style=STYLE_FILLED_OUTLINE, width=2)
    drag(tool, ctx, (5, 4), (20, 15))

    path = tmp_path / "after.png"
    png_doc.save(doc, path)
    with Image.open(path) as image:
        assert image.mode == "P"
        indices = np.array(image)
    # The chunks are walked by hand: Pillow folds a one-zero `tRNS` into an int.
    data, pos, chunks = path.read_bytes(), 8, {}
    while pos < len(data):
        length = int.from_bytes(data[pos : pos + 4], "big")
        chunks.setdefault(data[pos + 4 : pos + 8], data[pos + 8 : pos + 8 + length])
        pos += 12 + length
    palette = np.frombuffer(chunks[b"PLTE"], dtype=np.uint8).reshape(-1, 3)
    alphas = np.frombuffer(chunks[b"tRNS"], dtype=np.uint8)

    np.testing.assert_array_equal(palette, entries[:, :3])
    np.testing.assert_array_equal(alphas, entries[: len(alphas), 3])
    assert alphas[TRANSPARENT_INDEX] == 0
    covered = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    covered[rect.slices()] = ellipse_mask(rect)
    np.testing.assert_array_equal(indices[~covered], before[~covered])
    corners = ~covered & (before == TRANSPARENT_INDEX)
    assert corners.any()
    assert set(np.unique(indices[covered]).tolist()) == {PAINT_INDEX, SECONDARY_INDEX}


def test_a_shape_filling_its_own_bounding_box_stores_no_mask():
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)

    drag(shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED), ctx, (5, 4), (14, 11))

    (item,) = doc.history.undo_items()
    assert item.packed is None
    assert item.bounds == Rect(5, 4, 10, 8)


def test_the_layer_is_touched_before_it_is_acknowledged():
    """The compositor records the revision it is handed, so acknowledging
    before the touch names a revision the layer has already moved past."""
    doc = make_indexed_doc()
    seen = []
    ctx = ToolContext(
        document=doc,
        invalidate=lambda rect, layer: seen.append(layer.revision),
        palette_index=PAINT_INDEX,
    )
    before = doc.layers[0].revision

    drag(shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED), ctx, (5, 4), (14, 11))
    assert seen == [before + 1]


def test_the_invalidated_rect_is_the_clipped_shape_bounds():
    doc = make_indexed_doc()
    ctx, recorder = context_for(doc)

    drag(shapes_tool(shape=SHAPE_ELLIPSE, style=STYLE_FILLED), ctx, (30, 10), (49, 21))

    ((rect, layer),) = recorder.calls
    assert rect == rect_between((30, 10), 49, 21).intersect(doc.rect)
    assert layer is doc.layers[0]


# ----------------------------------------------------------------------
# The selection binds
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_filled_with_outline_shape_cannot_escape_the_selection(kind):
    """Drawn with both parts on purpose: a shape that clipped the mask it
    records while writing its two sub-masks unclipped would paint outside the
    selection and leave an undo that cannot reach what it painted."""
    doc = DOC_MAKERS[kind]()
    # Straddling the shape's top-left corner, so the selection edge cuts the
    # ring and the interior alike rather than only one of them.
    doc.selection = Selection.from_rect(Rect(2, 2, 10, 10))
    ctx, _ = context_for(doc)

    drag(
        shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED_OUTLINE, width=2),
        ctx,
        (5, 4),
        (24, 19),
    )

    allowed = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    allowed[2:12, 2:12] = True
    written = cells_holding(doc, paint_value(doc)) | cells_holding(
        doc, secondary_value(doc)
    )
    assert written.any()
    assert not (written & ~allowed).any()
    # Both parts really did land inside, so this is not green by drawing one.
    assert cells_holding(doc, paint_value(doc)).any()
    assert cells_holding(doc, secondary_value(doc)).any()


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_plain_filled_rectangle_cannot_escape_the_selection_either(kind):
    doc = DOC_MAKERS[kind]()
    doc.selection = Selection.from_rect(Rect(2, 2, 10, 10))
    ctx, _ = context_for(doc)

    drag(
        shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED), ctx, (5, 4), (24, 19)
    )

    expected = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    expected[4:12, 5:12] = True
    np.testing.assert_array_equal(cells_holding(doc, paint_value(doc)), expected)


def test_a_shape_entirely_outside_the_selection_records_nothing():
    doc = make_indexed_doc()
    doc.selection = Selection.from_rect(Rect(30, 20, 6, 6))
    ctx, recorder = context_for(doc)

    drag(shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED), ctx, (2, 2), (9, 9))

    assert not cells_holding(doc, PAINT_INDEX).any()
    assert not doc.history.can_undo
    assert recorder.calls == []


def test_an_undone_clipped_shape_leaves_no_trace():
    doc = make_indexed_doc()
    doc.selection = Selection.from_rect(Rect(8, 6, 12, 10))
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)

    drag(
        shapes_tool(shape=SHAPE_ELLIPSE, style=STYLE_FILLED_OUTLINE, width=2),
        ctx,
        (5, 4),
        (24, 19),
    )
    doc.history.undo(doc)

    np.testing.assert_array_equal(doc.layers[0].pixels, before)


# ----------------------------------------------------------------------
# What records nothing
# ----------------------------------------------------------------------


def test_a_drag_entirely_off_the_canvas_records_nothing():
    """The overscroll margin is real scene space, so a drag out there is an
    ordinary gesture rather than an error. There is simply nothing in it."""
    doc = make_indexed_doc()
    ctx, recorder = context_for(doc)

    drag(shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED), ctx, (-20, -9), (-5, -2))

    assert not doc.history.can_undo
    assert recorder.calls == []
    assert doc.layers[0].revision == 0


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_shape_that_writes_what_is_already_there_records_nothing(kind):
    """An undo step that does nothing when taken is worse than no step at all.

    Both kinds, because they are different comparisons: one uint8 per pixel
    against a broadcast row of four."""
    doc = DOC_MAKERS[kind]()
    ctx, recorder = context_for(doc)
    ctx.palette_index = BACKGROUND_INDEX
    ctx.primary_color = BACKGROUND_COLOR
    ctx.secondary_index = BACKGROUND_INDEX
    ctx.secondary_color = BACKGROUND_COLOR

    drag(
        shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED_OUTLINE, width=2),
        ctx,
        (5, 4),
        (14, 11),
    )

    assert not doc.history.can_undo
    assert recorder.calls == []
    assert doc.layers[0].revision == 0


def test_a_shape_whose_ring_alone_would_change_something_is_still_recorded():
    """The no-op guard asks about both parts, not only the interior."""
    doc = make_indexed_doc()
    doc.layers[0].pixels[:] = SECONDARY_INDEX
    ctx, _ = context_for(doc)

    drag(
        shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED_OUTLINE, width=2),
        ctx,
        (5, 4),
        (14, 11),
    )

    assert doc.history.can_undo
    assert cells_holding(doc, PAINT_INDEX).any()


def test_a_locked_layer_refuses_the_shape():
    doc = make_indexed_doc()
    doc.layers[0].locked = True
    ctx, _ = context_for(doc)
    messages = []
    ctx.show_status = messages.append

    drag(shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED), ctx, (5, 4), (14, 11))

    assert not cells_holding(doc, PAINT_INDEX).any()
    assert not doc.history.can_undo
    assert messages == [f"{doc.layers[0].name} is locked."]


def test_a_hidden_layer_refuses_the_shape():
    doc = make_indexed_doc()
    doc.layers[0].visible = False
    ctx, _ = context_for(doc)
    messages = []
    ctx.show_status = messages.append

    drag(shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED), ctx, (5, 4), (14, 11))

    assert not cells_holding(doc, PAINT_INDEX).any()
    assert not doc.history.can_undo
    assert messages == [f"{doc.layers[0].name} is hidden."]


def test_a_cancelled_drag_leaves_the_document_untouched():
    doc = make_indexed_doc()
    ctx, recorder = context_for(doc)
    tool = shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED)

    tool.on_press(ctx, 5, 4)
    tool.on_move(ctx, 14, 11)
    tool.on_cancel(ctx)
    # A release after a cancel must not revive the shape the cancel discarded.
    tool.on_release(ctx, 14, 11)
    tool.commit(ctx)

    assert not tool.is_live
    assert not cells_holding(doc, PAINT_INDEX).any()
    assert not doc.history.can_undo
    assert recorder.calls == []


def test_a_release_with_no_press_behind_it_does_nothing():
    doc = make_indexed_doc()
    ctx, recorder = context_for(doc)

    tool = ShapesTool()
    tool.on_release(ctx, 14, 11)
    tool.commit(ctx)

    assert not tool.is_live
    assert not doc.history.can_undo
    assert recorder.calls == []


def test_a_press_and_release_on_one_pixel_draws_that_pixel():
    """Both ends of a drag are pixels rather than corners, so the smallest
    gesture spans one pixel rather than none."""
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)

    drag(shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_OUTLINE), ctx, (6, 7), (6, 7))

    painted = cells_holding(doc, PAINT_INDEX)
    assert painted.sum() == 1
    assert painted[7, 6]


# ----------------------------------------------------------------------
# The live preview
# ----------------------------------------------------------------------


def block_cells_holding(block, value) -> np.ndarray:
    """Every cell of a preview block currently equal to `value`."""
    if block.kind is PixelKind.INDEX8:
        return block.pixels == value
    return (block.pixels == np.array(value, dtype=np.uint8)).all(axis=2)


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_drag_in_progress_previews_the_shape_in_the_values_it_will_write(kind):
    """The real paint values rather than a placeholder colour: the ring in the
    primary and the interior in the secondary, exactly as the commit writes
    them."""
    doc = DOC_MAKERS[kind]()
    ctx, preview, _ = context_with_preview(doc)
    tool = shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED_OUTLINE, width=2)

    tool.on_press(ctx, 5, 4)
    tool.on_move(ctx, 14, 11)

    block = preview.last
    assert block is not None
    assert block.kind is doc.kind
    assert block.rect == Rect(5, 4, 10, 8)
    ring = np.ones((8, 10), dtype=bool)
    ring[2:6, 2:8] = False
    np.testing.assert_array_equal(block.mask, np.ones((8, 10), dtype=bool))
    np.testing.assert_array_equal(block_cells_holding(block, paint_value(doc)), ring)
    np.testing.assert_array_equal(
        block_cells_holding(block, secondary_value(doc)), ~ring
    )
    # A preview is not an edit: nothing written, nothing recorded.
    assert not doc.history.can_undo
    assert not cells_holding(doc, paint_value(doc)).any()


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
@pytest.mark.parametrize("style", [STYLE_OUTLINE, STYLE_FILLED, STYLE_FILLED_OUTLINE])
def test_the_pending_preview_is_exactly_what_the_commit_then_writes(kind, style):
    """Not a second shape built its own way: the block left up at release and
    the pixels the commit lands agree on every cell, footprint and value alike.
    An ellipse, so the mask leaves part of its own bounding box out.

    The last move stops short of the release point on purpose, so a release
    that did not re-preview would leave the move's shape on screen instead."""
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, preview, _ = context_with_preview(doc)
    tool = shapes_tool(shape=SHAPE_ELLIPSE, style=style, width=2)

    tool.on_press(ctx, 4, 4)
    tool.on_move(ctx, 19, 12)
    tool.on_release(ctx, 23, 15)
    shown = preview.last
    tool.commit(ctx)

    after = doc.layers[0].pixels
    changed = before != after
    if changed.ndim == 3:
        changed = changed.any(axis=2)
    footprint = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    footprint[shown.rect.slices()] = shown.mask
    assert not shown.mask.all()
    np.testing.assert_array_equal(footprint, changed)
    landed = after[shown.rect.slices()][shown.mask]
    np.testing.assert_array_equal(shown.pixels[shown.mask], landed)


#: Every byte distinct in each, so a block written through a word view in the
#: wrong byte order cannot pass for the right one.
ASYMMETRIC_PRIMARY = (1, 2, 3, 250)
ASYMMETRIC_SECONDARY = (90, 60, 30, 200)


def ramp_selection() -> Selection:
    """A feather across the whole document: 0 at the left edge, full at the
    right, so the shape crosses no coverage, a faint tail and full cover."""
    coverage = np.linspace(0, 255, SIZE.w).astype(np.uint8)
    coverage = np.broadcast_to(coverage, (SIZE.h, SIZE.w)).copy()
    return Selection.from_coverage(Rect(0, 0, SIZE.w, SIZE.h), coverage)


def reference_rgba_block(style, ring, footprint, coverage):
    """What `_block` should hold, written one channel at a time: no word view,
    so no byte order to get wrong."""
    outline = ASYMMETRIC_PRIMARY
    fill = ASYMMETRIC_SECONDARY if style == STYLE_FILLED_OUTLINE else outline
    pixels = np.zeros(ring.shape + (4,), dtype=np.uint8)
    for channel in range(4):
        plane = pixels[..., channel]
        if style != STYLE_OUTLINE:
            plane[...] = fill[channel]
        if style != STYLE_FILLED:
            plane[ring & footprint] = outline[channel]
    if coverage is not None:
        alpha = pixels[..., 3].astype(np.float32) * coverage / np.float32(255.0)
        pixels[..., 3] = np.rint(alpha).astype(np.uint8)
    return pixels


@pytest.mark.parametrize("feathered", [False, True], ids=["hard", "feathered"])
@pytest.mark.parametrize("shape", [SHAPE_RECTANGLE, SHAPE_ELLIPSE])
@pytest.mark.parametrize("style", [STYLE_OUTLINE, STYLE_FILLED, STYLE_FILLED_OUTLINE])
def test_an_rgba_block_holds_each_value_byte_for_byte(style, shape, feathered):
    """The truecolour preview's pixels against a per-channel reference, the
    feather's alpha scaling included, with values whose bytes all differ."""
    doc = make_rgba_doc()
    if feathered:
        doc.selection = ramp_selection()
    ctx = ToolContext(
        document=doc,
        primary_color=ASYMMETRIC_PRIMARY,
        secondary_color=ASYMMETRIC_SECONDARY,
    )
    tool = shapes_tool(shape=shape, style=style, width=2)

    # From column 0, where the ramp's coverage is 0, so the feather cuts it.
    built = tool._build(ctx, shape, style, (0, 3), 0, 35, 27)
    block = tool._block(ctx, style, built, 0)

    window, ring, interior = built
    footprint = ring | interior
    coverage = None
    if feathered:
        coverage = np.where(footprint, doc.selection.coverage_window(window), 0)
        footprint = coverage > 0
    assert footprint.any()
    if feathered:
        # The ramp really cuts the shape and really leaves partial alpha in it.
        assert (ring | interior)[~footprint].any()
        assert ((coverage > 0) & (coverage < 255)).any()
    np.testing.assert_array_equal(block.mask, footprint)
    expected = reference_rgba_block(style, ring, footprint, coverage)
    np.testing.assert_array_equal(block.pixels, expected)


def test_the_preview_is_taken_down_at_commit_before_the_shape_lands():
    """A committed shape would otherwise stay drawn twice, once in the layer
    and once as a preview nothing cleared. Cleared *before* the write, so the
    two are never on screen at the same moment, and not at release, where the
    shape is still pending."""
    doc = make_indexed_doc()
    ctx, preview, _ = context_with_preview(doc)

    drag(shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED), ctx, (5, 4), (14, 11))

    assert preview.last is None
    assert doc.history.can_undo
    # One clearing push, and it arrived with no history item behind it yet.
    assert [had_history for block, had_history in preview.pushes if block is None] == [
        False
    ]


def test_a_cancelled_drag_takes_the_preview_down_as_well():
    doc = make_indexed_doc()
    ctx, preview, _ = context_with_preview(doc)
    tool = shapes_tool(shape=SHAPE_ELLIPSE, style=STYLE_FILLED)

    tool.on_press(ctx, 5, 4)
    tool.on_move(ctx, 14, 11)
    assert preview.last is not None

    tool.on_cancel(ctx)

    assert preview.last is None
    assert not doc.history.can_undo


def test_a_shape_drag_never_pushes_a_selection_band():
    """The band callback also drives the window's selection-area readout, so a
    shape drag routed through it would report a selection size while nothing
    is selected. The floating block has no such second job."""
    doc = make_indexed_doc()
    ctx, preview, band = context_with_preview(doc)

    drag(shapes_tool(shape=SHAPE_ELLIPSE, style=STYLE_FILLED), ctx, (5, 4), (14, 11))

    assert band == []
    # Not vacuous: the drag really did preview, through the other callback.
    assert any(block is not None for block in preview.shown)


def test_the_preview_is_narrowed_by_the_selection_the_commit_will_apply():
    """Offering pixels the release is about to discard would read as the drag
    and the commit disagreeing about where the edge is."""
    doc = make_indexed_doc()
    doc.selection = Selection.from_rect(Rect(2, 2, 10, 10))
    ctx, preview, _ = context_with_preview(doc)
    tool = shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED)

    tool.on_press(ctx, 5, 4)
    tool.on_move(ctx, 24, 19)

    block = preview.last
    footprint = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    footprint[block.rect.slices()] = block.mask
    allowed = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    allowed[2:12, 2:12] = True
    assert footprint.any()
    assert not (footprint & ~allowed).any()


def test_a_drag_with_nothing_on_the_canvas_previews_nothing():
    doc = make_indexed_doc()
    ctx, preview, _ = context_with_preview(doc)
    tool = shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED)

    tool.on_press(ctx, -20, -9)
    tool.on_move(ctx, -5, -2)

    assert preview.shown == [None, None]


def test_a_press_the_layer_refuses_previews_nothing_at_all():
    """No push at all rather than a cleared one: a refused press leaves the
    tool with no drag to describe."""
    doc = make_indexed_doc()
    doc.layers[0].locked = True
    ctx, preview, _ = context_with_preview(doc)
    tool = shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED)

    tool.on_press(ctx, 5, 4)
    tool.on_move(ctx, 14, 11)

    assert preview.pushes == []


# ----------------------------------------------------------------------
# Live until Finish
# ----------------------------------------------------------------------


def make_two_layer_doc() -> Document:
    layers = [
        Layer(
            pixels=np.full((SIZE.h, SIZE.w), BACKGROUND_INDEX, dtype=np.uint8),
            name=name,
        )
        for name in ("L0", "L1")
    ]
    return Document(
        size=SIZE, kind=PixelKind.INDEX8, layers=layers, palette=make_palette()
    )


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_release_leaves_the_shape_pending_with_nothing_written(kind):
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, preview, _ = context_with_preview(doc)
    tool = shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED)

    drag(tool, ctx, (5, 4), (14, 11), commit=False)

    assert tool.is_live
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert doc.layers[0].revision == 0
    assert ctx.invalidate.calls == []
    assert not doc.history.can_undo
    assert preview.last is not None
    assert preview.last.rect == Rect(5, 4, 10, 8)


def test_a_width_change_re_derives_the_pending_shape_without_writing():
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    ctx, preview, _ = context_with_preview(doc)
    tool = shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_OUTLINE, width=1)
    drag(tool, ctx, (5, 4), (20, 15), commit=False)
    first = preview.last
    first_pixels, first_mask = first.pixels.copy(), first.mask.copy()

    tool.set_option("width", 4)
    tool.options_changed(ctx)

    shown = preview.last
    thick = np.ones((12, 16), dtype=bool)
    thick[4:8, 4:12] = False
    assert shown is not first
    np.testing.assert_array_equal(shown.mask, thick)
    # A shown block is replaced, never rewritten: the canvas caches by identity.
    np.testing.assert_array_equal(first.pixels, first_pixels)
    np.testing.assert_array_equal(first.mask, first_mask)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    assert tool.is_live

    tool.commit(ctx)
    expected = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    expected[4:16, 5:21] = thick
    np.testing.assert_array_equal(cells_holding(doc, PAINT_INDEX), expected)


def test_a_style_or_shape_change_redraws_the_pending_shape_in_place():
    """The geometry stays where it was dragged; only what fills it changes."""
    doc = make_indexed_doc()
    ctx, preview, _ = context_with_preview(doc)
    tool = shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_OUTLINE, width=1)
    drag(tool, ctx, (5, 4), (20, 15), commit=False)
    rect = Rect(5, 4, 16, 12)
    assert preview.last.rect == rect
    assert not preview.last.mask.all()

    tool.set_option("style", STYLE_FILLED)
    tool.options_changed(ctx)
    assert preview.last.rect == rect
    assert preview.last.mask.all()

    tool.set_option("shape", SHAPE_ELLIPSE)
    tool.options_changed(ctx)
    assert preview.last.rect == rect
    np.testing.assert_array_equal(preview.last.mask, ellipse_mask(rect))
    assert not doc.history.can_undo


def test_options_changed_with_nothing_pending_does_nothing():
    doc = make_indexed_doc()
    ctx, preview, _ = context_with_preview(doc)
    tool = shapes_tool()

    tool.options_changed(ctx)
    # Mid-drag is not pending either; the next move re-previews anyway.
    tool.on_press(ctx, 5, 4)
    pushes = len(preview.pushes)
    tool.options_changed(ctx)

    assert len(preview.pushes) == pushes
    assert not doc.history.can_undo


def test_a_move_after_release_does_not_reshape_the_pending_shape():
    """Geometry is fixed at release; only the options stay editable."""
    doc = make_indexed_doc()
    ctx, preview, _ = context_with_preview(doc)
    tool = shapes_tool(style=STYLE_FILLED)
    drag(tool, ctx, (5, 4), (14, 11), commit=False)
    pushes = len(preview.pushes)

    tool.on_move(ctx, 30, 25)
    tool.commit(ctx)

    assert len(preview.pushes) == pushes + 1  # only the commit's clear
    expected = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    expected[4:12, 5:15] = True
    np.testing.assert_array_equal(cells_holding(doc, PAINT_INDEX), expected)


def test_a_press_while_pending_lands_the_first_shape_and_starts_a_second():
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    tool = shapes_tool(style=STYLE_FILLED)
    drag(tool, ctx, (2, 2), (6, 6), commit=False)

    tool.on_press(ctx, 20, 15)

    (item,) = doc.history.undo_items()
    assert isinstance(item, PixelDiffItem)
    assert cells_holding(doc, PAINT_INDEX)[2:7, 2:7].all()

    tool.on_move(ctx, 25, 20)
    tool.on_release(ctx, 25, 20)
    assert tool.is_live
    assert not cells_holding(doc, PAINT_INDEX)[15:21, 20:26].any()

    tool.commit(ctx)
    assert len(doc.history.undo_items()) == 2
    assert cells_holding(doc, PAINT_INDEX)[15:21, 20:26].all()


def test_escape_discards_a_pending_shape_with_nothing_recorded():
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    ctx, preview, _ = context_with_preview(doc)
    tool = shapes_tool(style=STYLE_FILLED)
    drag(tool, ctx, (5, 4), (14, 11), commit=False)

    tool.on_cancel(ctx)
    tool.commit(ctx)

    assert not tool.is_live
    assert preview.last is None
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    # Escape is "throw it away", so it leaves nothing for a Redo either.
    assert tool.can_redo_step(ctx) is False


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_ctrl_z_discards_a_pending_shape_and_a_redo_brings_it_back(kind):
    """The modifiers come back too: the release's constraint and the right
    button, so a restore that dropped either would land a different shape."""
    modifiers = MOD_CONSTRAIN | MOD_SECONDARY
    direct = DOC_MAKERS[kind]()
    drag(
        shapes_tool(style=STYLE_FILLED_OUTLINE, width=2),
        context_for(direct)[0],
        (5, 4),
        (18, 9),
        modifiers=modifiers,
    )

    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, preview, _ = context_with_preview(doc)
    tool = shapes_tool(style=STYLE_FILLED_OUTLINE, width=2)
    drag(tool, ctx, (5, 4), (18, 9), modifiers=modifiers, commit=False)

    tool.discard_for_step_back(ctx)
    assert not tool.is_live
    assert preview.last is None
    assert not doc.history.can_undo
    np.testing.assert_array_equal(doc.layers[0].pixels, before)

    assert tool.can_redo_step(ctx) is True
    assert tool.redo_step(ctx) is True
    assert tool.is_live
    assert preview.last is not None
    assert tool.can_redo_step(ctx) is False

    tool.commit(ctx)
    assert len(doc.history.undo_items()) == 1
    np.testing.assert_array_equal(doc.layers[0].pixels, direct.layers[0].pixels)


def test_a_redo_restores_the_constraint_the_release_had_not_the_press():
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    tool = shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED)
    drag(tool, ctx, (5, 4), (18, 9), modifiers=0, released=MOD_CONSTRAIN, commit=False)
    tool.discard_for_step_back(ctx)
    assert tool.redo_step(ctx) is True
    tool.commit(ctx)
    np.testing.assert_array_equal(cells_holding(doc, PAINT_INDEX), _filled(Rect(5, 4, 14, 14)))


def test_a_redo_waits_behind_a_real_undo_taken_after_the_discard():
    """Ctrl+Z, Ctrl+Z, Ctrl+Y: the second press undid a real edit, so the
    first Redo is that edit's. Restoring the shape first would leave the edit
    unreachable until the shape landed and cleared the redo branch."""
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    drag(shapes_tool(style=STYLE_FILLED), ctx, (20, 15), (25, 20))
    tool = shapes_tool(style=STYLE_FILLED)
    drag(tool, ctx, (2, 2), (6, 6), commit=False)
    tool.discard_for_step_back(ctx)
    assert tool.can_redo_step(ctx) is True

    doc.history.undo(doc)
    assert tool.can_redo_step(ctx) is False
    # The window asks the tool first, so a refusal must not drop the shape.
    assert tool.redo_step(ctx) is False

    doc.history.redo(doc)
    assert tool.can_redo_step(ctx) is True
    assert tool.redo_step(ctx) is True
    assert tool.is_live


def test_a_redo_is_refused_once_the_layer_it_was_drawn_on_is_gone():
    """Swapped out behind the history's back, so only the layer check can
    notice: every recorded removal also moves the history, which refuses first."""
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    tool = shapes_tool(style=STYLE_FILLED)
    drag(tool, ctx, (5, 4), (14, 11), commit=False)
    tool.discard_for_step_back(ctx)

    doc.layers[0] = doc.layers[0].duplicate()

    assert tool.can_redo_step(ctx) is False
    assert tool.redo_step(ctx) is False
    assert not tool.is_live


def test_a_pending_shape_lands_on_the_layer_it_was_drawn_on():
    """The active layer changed between release and Finish."""
    doc = make_two_layer_doc()
    ctx, _ = context_for(doc)
    tool = shapes_tool(style=STYLE_FILLED)
    drag(tool, ctx, (5, 4), (14, 11), commit=False)

    doc.active_index = 1
    tool.commit(ctx)

    assert (doc.layers[0].pixels[4:12, 5:15] == PAINT_INDEX).all()
    assert not (doc.layers[1].pixels == PAINT_INDEX).any()


def _refuse(layer, how: str) -> None:
    """Lock or hide `layer` directly, not through a command, so the history
    holds only what the tool itself recorded."""
    if how == "locked":
        layer.locked = True
    else:
        layer.visible = False


@pytest.mark.parametrize("how", ["locked", "hidden"])
def test_a_pending_shape_whose_layer_is_refused_after_release_lands_nothing(how):
    """`can_paint` asked at press only would let Finish write into the layer."""
    doc = make_indexed_doc()
    before = doc.layers[0].pixels.copy()
    ctx, preview, _ = context_with_preview(doc)
    messages = []
    ctx.show_status = messages.append
    tool = shapes_tool(style=STYLE_FILLED)
    drag(tool, ctx, (5, 4), (14, 11), commit=False)
    assert messages == [], "an accepted press says nothing"

    _refuse(doc.layers[0], how)
    tool.commit(ctx)

    assert np.array_equal(doc.layers[0].pixels, before)
    assert doc.history.undo_items() == ()
    assert not tool.is_live
    assert preview.last is None
    assert messages == [f"Not applied: {doc.layers[0].name} is {how}."]


def test_an_accepted_commit_says_nothing():
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    messages = []
    ctx.show_status = messages.append
    tool = shapes_tool(style=STYLE_FILLED)
    drag(tool, ctx, (5, 4), (14, 11), commit=False)

    tool.commit(ctx)

    assert doc.history.can_undo
    assert messages == []


def test_a_pending_shape_asks_the_layer_it_was_drawn_on_not_the_active_one():
    """A locked active layer elsewhere does not refuse a shape bound for an
    unlocked one."""
    doc = make_two_layer_doc()
    ctx, _ = context_for(doc)
    tool = shapes_tool(style=STYLE_FILLED)
    drag(tool, ctx, (5, 4), (14, 11), commit=False)

    doc.active_index = 1
    doc.layers[1].locked = True
    tool.commit(ctx)

    assert (doc.layers[0].pixels[4:12, 5:15] == PAINT_INDEX).all()
    assert len(doc.history.undo_items()) == 1


def test_a_pending_shape_whose_layer_was_deleted_lands_nowhere():
    doc = make_two_layer_doc()
    doc.active_index = 1
    ctx, recorder = context_for(doc)
    tool = shapes_tool(style=STYLE_FILLED)
    drag(tool, ctx, (5, 4), (14, 11), commit=False)

    commands.remove_layer(doc, 1)
    tool.commit(ctx)

    assert not tool.is_live
    assert len(doc.history.undo_items()) == 1  # the removal alone
    assert recorder.calls == []
    assert not (doc.layers[0].pixels == PAINT_INDEX).any()


def test_a_selection_made_while_pending_clips_the_commit():
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    tool = shapes_tool(style=STYLE_FILLED)
    drag(tool, ctx, (5, 4), (24, 19), commit=False)

    doc.selection = Selection.from_rect(Rect(2, 2, 10, 10))
    tool.commit(ctx)

    expected = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    expected[4:12, 5:12] = True
    np.testing.assert_array_equal(cells_holding(doc, PAINT_INDEX), expected)


def test_a_commit_with_nothing_pending_does_nothing_at_all():
    """Finish, a tool switch and a document swap all fire regardless."""
    doc = make_indexed_doc()
    ctx, preview, _ = context_with_preview(doc)
    tool = shapes_tool(style=STYLE_FILLED)

    tool.commit(ctx)
    assert preview.pushes == []
    assert ctx.invalidate.calls == []
    assert not doc.history.can_undo

    # A second Finish after a real one lands nothing twice.
    drag(tool, ctx, (5, 4), (14, 11))
    pushes = len(preview.pushes)
    tool.commit(ctx)
    assert len(preview.pushes) == pushes
    assert len(doc.history.undo_items()) == 1


# ----------------------------------------------------------------------
# Mirror painting
# ----------------------------------------------------------------------

#: Drags in the top-left quarter at either mirror size, one reaching off the
#: canvas, each clear of both centre lines so no copy overlaps the primary.
NEAR_DRAGS = {"inside": ((0, 0), (3, 2)), "off-the-edge": ((-2, -1), (3, 2))}

STYLES = (STYLE_OUTLINE, STYLE_FILLED, STYLE_FILLED_OUTLINE)


def test_a_mirrored_shape_lands_its_exact_mirror_image_as_one_undo_item():
    """Every shape, style, mirror and size below, reported together: on a
    background that is its own mirror the result is too; the primary's half
    is what the shape alone paints; the pending preview shows every copy the
    commit then lands; one undo takes all of them back and one redo restores
    them. Revert: skip the union."""
    failures = []
    for kind, size_name, shape, style, mirror, drag_name in itertools.product(
        sorted(DOC_MAKERS), sorted(MIRROR_SIZES), (SHAPE_RECTANGLE, SHAPE_ELLIPSE),
        STYLES, sorted(SYMMETRIES), sorted(NEAR_DRAGS),
    ):
        size, symmetry = MIRROR_SIZES[size_name], SYMMETRIES[mirror]
        start, end = NEAR_DRAGS[drag_name]
        plain = make_symmetric_doc(kind, size)
        before = plain.layers[0].pixels.copy()
        drag(shapes_tool(shape=shape, style=style), context_for(plain)[0], start, end)
        alone = plain.layers[0].pixels

        doc = make_symmetric_doc(kind, size)
        ctx, preview, _ = context_with_preview(doc)
        ctx.symmetry = symmetry
        tool = shapes_tool(shape=shape, style=style)
        drag(tool, ctx, start, end, commit=False)
        shown = shown_footprint(preview.last, size)
        tool.commit(ctx)
        result = doc.layers[0].pixels.copy()

        faults = mirror_faults(result, symmetry)
        if not mirror_faults(alone, symmetry):
            faults.append("the shape alone is already symmetric: a hollow case")
        near = near_half(size, symmetry)
        if not np.array_equal(result[near], alone[near]):
            faults.append("the primary differs from the shape alone")
        if not np.array_equal(shown, changed_cells(before, result)):
            faults.append("the preview is not what landed")
        if len(doc.history.undo_items()) != 1:
            faults.append(f"{len(doc.history.undo_items())} history items")
        doc.history.undo(doc)
        if not np.array_equal(doc.layers[0].pixels, before):
            faults.append("undo left something behind")
        doc.history.redo(doc)
        if not np.array_equal(doc.layers[0].pixels, result):
            faults.append("redo did not restore every copy")
        if faults:
            case = f"{kind}/{size_name}/{shape}/{style}/{mirror}/{drag_name}"
            failures.append(f"{case}: {'; '.join(faults)}")
    assert not failures, "\n".join(failures)


def test_an_ellipse_straddling_the_line_lands_symmetric():
    """Its rect is off-centre across the vertical line, the case where drawing
    the ellipse again at the mirrored rect could disagree with a flip. The
    copies overlap, so only the flip equality holds."""
    failures = []
    for kind, size_name, style, mirror in itertools.product(
        sorted(DOC_MAKERS), sorted(MIRROR_SIZES), STYLES, ("h", "both")
    ):
        size, symmetry = MIRROR_SIZES[size_name], SYMMETRIES[mirror]
        results = []
        for setting in (NO_SYMMETRY, symmetry):
            doc = make_symmetric_doc(kind, size)
            ctx, _ = context_for(doc)
            ctx.symmetry = setting
            drag(shapes_tool(shape=SHAPE_ELLIPSE, style=style), ctx, (1, 1), (6, 5))
            results.append(doc.layers[0].pixels)
        alone, result = results
        faults = mirror_faults(result, symmetry)
        if not mirror_faults(alone, symmetry):
            faults.append("the ellipse alone is already symmetric: a hollow case")
        if faults:
            failures.append(f"{kind}/{size_name}/{style}/{mirror}: {'; '.join(faults)}")
    assert not failures, "\n".join(failures)


#: The `inside` drag's rect at 10x8 and each of its mirror images, primary first.
COPY_RECTS = {
    "h": [Rect(0, 0, 4, 3), Rect(6, 0, 4, 3)],
    "v": [Rect(0, 0, 4, 3), Rect(0, 5, 4, 3)],
    "both": [Rect(0, 0, 4, 3), Rect(6, 0, 4, 3), Rect(0, 5, 4, 3), Rect(6, 5, 4, 3)],
}


@pytest.mark.parametrize("mirror", sorted(COPY_RECTS))
def test_each_mirrored_copy_is_invalidated_on_its_own_after_the_touch(mirror):
    """One rect per copy, none spanning the gap between them, each naming
    the revision the touch made. Revert: invalidate the union window."""
    doc = make_symmetric_doc("indexed", MIRROR_SIZES["even"])
    seen = []
    ctx = ToolContext(
        document=doc,
        invalidate=lambda rect, layer: seen.append((rect, layer, layer.revision)),
        palette_index=PAINT_INDEX,
        symmetry=SYMMETRIES[mirror],
    )
    revision = doc.layers[0].revision

    drag(shapes_tool(style=STYLE_FILLED), ctx, *NEAR_DRAGS["inside"])

    assert [rect for rect, _, _ in seen] == COPY_RECTS[mirror]
    assert all(layer is doc.layers[0] for _, layer, _ in seen)
    assert all(seen_revision == revision + 1 for _, _, seen_revision in seen)


#: Toggle sequences applied to a pending shape, each step then re-previewed.
TOGGLE_SEQUENCES = {
    "gains": (NO_SYMMETRY, (SYMMETRIES["h"], NO_SYMMETRY, SYMMETRIES["both"])),
    "loses": (SYMMETRIES["both"], (SYMMETRIES["v"], NO_SYMMETRY)),
}


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
@pytest.mark.parametrize("sequence", sorted(TOGGLE_SEQUENCES))
@pytest.mark.parametrize("hook", ["options_changed", "symmetry_changed"])
def test_a_pending_shape_follows_the_mirror_toggles_live(kind, sequence, hook):
    """Read from each event's context, not latched at press: the preview gains
    or loses its copies as the toggles change, and the commit lands what the
    preview last showed. Revert: latch the symmetry at press, or make
    `symmetry_changed` a no-op."""
    size = MIRROR_SIZES["even"]
    doc = make_symmetric_doc(kind, size)
    before = doc.layers[0].pixels.copy()
    ctx, preview, _ = context_with_preview(doc)
    pressed, toggles = TOGGLE_SEQUENCES[sequence]
    plain, plain_preview, _ = context_with_preview(make_symmetric_doc(kind, size))
    drag(shapes_tool(style=STYLE_FILLED), plain, *NEAR_DRAGS["inside"], commit=False)
    alone = shown_footprint(plain_preview.last, size)
    tool = shapes_tool(style=STYLE_FILLED)
    ctx.symmetry = pressed
    drag(tool, ctx, *NEAR_DRAGS["inside"], commit=False)
    shown = shown_footprint(preview.last, size)
    np.testing.assert_array_equal(shown, mirrored_footprint(alone, pressed))

    for symmetry in toggles:
        ctx.symmetry = symmetry
        getattr(tool, hook)(ctx)
        shown = shown_footprint(preview.last, size)
        np.testing.assert_array_equal(shown, mirrored_footprint(alone, symmetry))

    tool.commit(ctx)
    np.testing.assert_array_equal(changed_cells(before, doc.layers[0].pixels), shown)


# ----------------------------------------------------------------------
# Tile painting
# ----------------------------------------------------------------------

TILE_BOTH = Symmetry(tile_horizontal=True, tile_vertical=True)

#: An even size and an odd one, the torus oracle's.
TORUS_SIZES = {"even": Size(16, 8), "odd": Size(9, 7)}

#: Per size, a drag across the right edge and one across the bottom-right
#: corner, each smaller than the document so no copy overlaps itself.
TORUS_DRAGS = {
    "even": {"right-edge": ((12, 2), (19, 5)), "corner": ((12, 5), (19, 10))},
    "odd": {"right-edge": ((6, 1), (11, 4)), "corner": ((6, 4), (11, 8))},
}


def plane_of(doc: Document) -> Document:
    """`doc` laid 3x3: the plane a document tiled both ways wraps onto."""
    pixels = doc.layers[0].pixels
    tiled = np.tile(pixels, (3, 3) + (1,) * (pixels.ndim - 2))
    size = Size(doc.size.w * 3, doc.size.h * 3)
    layer = Layer(pixels=tiled, name="L0")
    return Document(size=size, kind=doc.kind, layers=[layer], palette=doc.palette)


def on_the_plane(doc, plane_symmetry, make_tool, start, end) -> tuple[np.ndarray, np.ndarray]:
    """The same drag under `plane_symmetry` on `doc`'s 3x3 plane, offset into
    its middle tile: the plane's pixels before and after."""
    plane = plane_of(doc)
    before = plane.layers[0].pixels.copy()
    ctx, _ = context_for(plane)
    ctx.symmetry = plane_symmetry
    w, h = doc.size.w, doc.size.h
    drag(make_tool(), ctx, (start[0] + w, start[1] + h), (end[0] + w, end[1] + h))
    return before, plane.layers[0].pixels


def tiled_gesture_faults(doc, symmetry, make_tool, start, end, expected) -> list[str]:
    """Drag on `doc` under `symmetry` and list how it falls short: not
    `expected`, a preview other than what landed, more than one history
    item, or an undo or a redo that misses a copy."""
    before = doc.layers[0].pixels.copy()
    ctx, preview, _ = context_with_preview(doc)
    ctx.symmetry = symmetry
    tool = make_tool()
    drag(tool, ctx, start, end, commit=False)
    shown = shown_footprint(preview.last, doc.size)
    tool.commit(ctx)
    result = doc.layers[0].pixels.copy()
    faults = []
    if not np.array_equal(result, expected):
        faults.append("differs from the oracle")
    if not np.array_equal(shown, changed_cells(before, result)):
        faults.append("the preview is not what landed")
    if len(doc.history.undo_items()) != 1:
        faults.append(f"{len(doc.history.undo_items())} history items")
    doc.history.undo(doc)
    if not np.array_equal(doc.layers[0].pixels, before):
        faults.append("undo left a copy behind")
    doc.history.redo(doc)
    if not np.array_equal(doc.layers[0].pixels, result):
        faults.append("redo did not restore every copy")
    return faults


# Controls: `_build_copies` clipping the window to the document on a tiled
# axis loses the wrapped piece, and `symmetry_union` skipping the lattice
# stage lands the shape once: red for every case. Both kinds, both sizes.
def test_a_shape_tiled_both_ways_is_the_same_shape_on_the_torus():
    """**The torus oracle.** Wrapped both ways the document is a torus, so a
    shape across the right edge or a corner equals the same shape drawn with
    no symmetry on a 3x3 plane of the document, offset into its middle tile
    and folded back. Every shape, style and width, reported together, each
    also previewing what it lands, as one undo item that one undo and one
    redo take whole."""
    failures = []
    for kind, size_name, shape, style, width in itertools.product(
        sorted(DOC_MAKERS), sorted(TORUS_SIZES), (SHAPE_RECTANGLE, SHAPE_ELLIPSE),
        STYLES, (1, 2),
    ):
        size = TORUS_SIZES[size_name]
        for drag_name, (start, end) in sorted(TORUS_DRAGS[size_name].items()):
            def make_tool():
                return shapes_tool(shape=shape, style=style, width=width)

            doc = make_tiled_doc(kind, size)
            plane_before, plane = on_the_plane(doc, NO_SYMMETRY, make_tool, start, end)
            expected = fold_torus(plane, plane_before, None, size)
            middle = changed_cells(
                plane_before[size.h : 2 * size.h, size.w : 2 * size.w],
                plane[size.h : 2 * size.h, size.w : 2 * size.w],
            )
            faults = []
            if np.array_equal(changed_cells(doc.layers[0].pixels, expected), middle):
                faults.append("nothing wraps: a hollow case")
            faults += tiled_gesture_faults(doc, TILE_BOTH, make_tool, start, end, expected)
            if faults:
                case = f"{kind}/{size_name}/{shape}/{style}/w{width}/{drag_name}"
                failures.append(f"{case}: {'; '.join(faults)}")
    assert not failures, "\n".join(failures)


# Control: `symmetry_union` ignoring the limit builds the preview over every
# copy, a window the size of the image: red.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_past_the_preview_window_a_pending_shape_shows_its_own_copy_alone(kind, monkeypatch):
    """A drag across the corner with wrap puts a piece in each corner, so its
    window is the whole image. At a limit that window meets, the preview is
    every copy, as before; one pixel under, the preview is the shape alone,
    clipped to the image as with tiling off, while the commit still lands
    the torus oracle as one history item that one undo takes whole."""
    size = TORUS_SIZES["even"]
    start, end = TORUS_DRAGS["even"]["corner"]

    def make_tool():
        return shapes_tool(style=STYLE_FILLED_OUTLINE)

    plane_before, plane = on_the_plane(
        make_tiled_doc(kind, size), NO_SYMMETRY, make_tool, start, end
    )
    expected = fold_torus(plane, plane_before, None, size)
    alone_doc = make_tiled_doc(kind, size)
    alone_ctx, alone_preview, _ = context_with_preview(alone_doc)
    drag(make_tool(), alone_ctx, start, end, commit=False)
    alone = alone_preview.last
    document = Rect.from_size(size)
    assert alone.rect != document, "the premise: the shape alone is not the whole image"

    for limit, window in ((document.area, document), (document.area - 1, alone.rect)):
        monkeypatch.setattr(geometry, "MAX_PREVIEW_WINDOW", limit)
        doc = make_tiled_doc(kind, size)
        before = doc.layers[0].pixels.copy()
        ctx, preview, _ = context_with_preview(doc)
        ctx.symmetry = TILE_BOTH
        tool = make_tool()
        drag(tool, ctx, start, end, commit=False)
        assert preview.last.rect == window, limit
        if window == alone.rect:
            np.testing.assert_array_equal(preview.last.mask, alone.mask)
            np.testing.assert_array_equal(preview.last.pixels, alone.pixels)
        tool.commit(ctx)
        np.testing.assert_array_equal(doc.layers[0].pixels, expected, err_msg=str(limit))
        assert len(doc.history.undo_items()) == 1, limit
        doc.history.undo(doc)
        np.testing.assert_array_equal(doc.layers[0].pixels, before, err_msg=str(limit))


#: Mirror Horizontally with wrap both ways.
MIRROR_WRAP = Symmetry(horizontal=True, tile_horizontal=True, tile_vertical=True)

#: Across the right edge and off-centre on the seam, so a shape and its mirror
#: image across the seam (a mirror line too, on a torus) are different sets.
MIRROR_WRAP_DRAGS = {"even": ((13, 2), (19, 5)), "odd": ((7, 1), (11, 4))}


# Control: `symmetry_union` skipping the mirror stage when tiling lands the
# shape without its twin: red for every case.
def test_a_mirrored_shape_with_wrap_is_the_mirrored_shape_on_the_torus():
    """Mirror Horizontally plus wrap: the torus oracle with Mirror
    Horizontally on in the 3x3 reference too (the plane's centre line is the
    middle tile's, so its mirror is the document's), on a background that is
    its own mirror, so the result is its own left/right flip as well. One
    undo item. Outline and Filled, each one value, since where a copy's
    outline meets another copy's fill the torus keeps the outline and the
    plane's tiles would disagree."""
    failures = []
    for kind, size_name, shape, style in itertools.product(
        sorted(DOC_MAKERS), sorted(TORUS_SIZES), (SHAPE_RECTANGLE, SHAPE_ELLIPSE),
        (STYLE_OUTLINE, STYLE_FILLED),
    ):
        size = TORUS_SIZES[size_name]
        start, end = MIRROR_WRAP_DRAGS[size_name]

        def make_tool():
            return shapes_tool(shape=shape, style=style)

        doc = make_symmetric_doc(kind, size)
        plane_before, plane = on_the_plane(doc, SYMMETRIES["h"], make_tool, start, end)
        expected = fold_torus(plane, plane_before, None, size)
        unmirrored_before, unmirrored = on_the_plane(doc, NO_SYMMETRY, make_tool, start, end)
        faults = []
        if not mirror_faults(fold_torus(unmirrored, unmirrored_before, None, size), MIRROR_WRAP):
            faults.append("the wrapped shape alone is already symmetric: a hollow case")
        faults += tiled_gesture_faults(doc, MIRROR_WRAP, make_tool, start, end, expected)
        faults += mirror_faults(doc.layers[0].pixels, MIRROR_WRAP)
        if faults:
            failures.append(f"{kind}/{size_name}/{shape}/{style}: {'; '.join(faults)}")
    assert not failures, "\n".join(failures)


#: Interval 5 across and 4 down on 20x12, each row of bricks 2 along from the
#: one above: a 3x2 rectangle has about twenty translates meeting the image.
BRICK_SIZE = Size(20, 12)
BRICKS = {
    "plain": Symmetry(
        tile_horizontal=True, tile_vertical=True,
        interval_horizontal=5, interval_vertical=4, shift=2,
    ),
    "mirror-h": Symmetry(
        horizontal=True, tile_horizontal=True, tile_vertical=True,
        interval_horizontal=5, interval_vertical=4, shift=2,
    ),
}
BRICK_DRAG = ((6, 5), (8, 6))


def brick_reference(symmetry: Symmetry) -> np.ndarray:
    """Every lattice translate of `BRICK_DRAG`'s rect and its mirror image,
    painted one by one: row `k` at `y + 4k`, along `5m + 2k`."""
    rect = rect_between(BRICK_DRAG[0], *BRICK_DRAG[1])
    rects = [rect]
    if symmetry.horizontal:
        rects.append(Rect(BRICK_SIZE.w - rect.right, rect.y, rect.w, rect.h))
    out = np.zeros((BRICK_SIZE.h, BRICK_SIZE.w), dtype=bool)
    document = Rect.from_size(BRICK_SIZE)
    for copy, k, m in itertools.product(rects, range(-3, 5), range(-4, 7)):
        moved = copy.translated(5 * m + 2 * k, 4 * k).intersect(document)
        if not moved.is_empty:
            out[moved.slices()] = True
    return out


# Control: `_folded_union` stepping each lattice row by `gcd(px, 2 * shift)`
# across, as the pattern lookup does under a mirror, fills whole rows: red
# under Mirror Horizontally.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
@pytest.mark.parametrize("bricks", sorted(BRICKS))
def test_a_small_interval_lands_every_lattice_translate_by_either_path(
    bricks, kind, monkeypatch
):
    """A 3x2 filled rectangle at interval 5x4, shift 2: forced onto the fold
    path and onto the placement path, both land exactly every translate of
    the rectangle and its mirror image, as one undo item."""
    symmetry = BRICKS[bricks]
    expected = brick_reference(symmetry)
    assert expected.sum() > 8 * 6, "the premise: many translates land"
    for max_placed in (0, 10**9):
        def union(*args, max_placed=max_placed, **kwargs):
            return geometry.symmetry_union(*args, max_placed=max_placed, **kwargs)

        monkeypatch.setattr("daubed.tools.shapes.symmetry_union", union)
        doc = make_plain_doc(kind, BRICK_SIZE)
        before = doc.layers[0].pixels.copy()
        ctx, recorder = context_for(doc)
        ctx.symmetry = symmetry
        drag(shapes_tool(style=STYLE_FILLED), ctx, *BRICK_DRAG)
        path = "fold" if max_placed == 0 else "placement"
        np.testing.assert_array_equal(
            changed_cells(before, doc.layers[0].pixels), expected, err_msg=path
        )
        assert len(doc.history.undo_items()) == 1, path
        if max_placed == 0:
            assert [rect for rect, _ in recorder.calls] == [Rect.from_size(BRICK_SIZE)]


#: Interval 8 across on 40x8 with Copies across 3: a fourth copy, and a fifth,
#: would still fit on the image.
COPIES_SIZE = Size(40, 8)
COPIES_ACROSS_3 = Symmetry(tile_horizontal=True, interval_horizontal=8, count_horizontal=3)


# Control: `symmetry_union` ignoring the counts lands five copies: red.
@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_a_rectangle_with_copies_across_3_lands_three_times_and_not_a_fourth(kind):
    """A filled 3x3 rectangle at columns 2 to 4: copies at 10 and 18 too,
    nothing at 26 or 34, previewed as it lands, as one undo item."""
    doc = make_plain_doc(kind, COPIES_SIZE)
    expected = doc.layers[0].pixels.copy()
    for k in range(3):
        expected[2:5, 2 + 8 * k : 5 + 8 * k] = paint_value(doc)
    faults = tiled_gesture_faults(
        doc, COPIES_ACROSS_3, lambda: shapes_tool(style=STYLE_FILLED), (2, 2), (4, 4), expected
    )
    assert not faults, faults


#: A filled 8x4 rectangle across the right edge of 16x8, and the two rects its
#: pieces cover there, the primary's first.
SEAM_DRAG = ((12, 2), (19, 5))
SEAM_RECTS = [Rect(12, 2, 4, 4), Rect(0, 2, 4, 4)]


# Control: `_placed_union` handing back its window rather than each copy's
# rect invalidates the whole width: red.
def test_a_shape_across_a_wrapped_edge_invalidates_each_piece_on_its_own():
    """Two narrow rects, one per side, none wider than the shape, each naming
    the revision the touch made; folded copies acknowledge their one window
    instead."""
    for symmetry, expected in (
        (TILE_BOTH, SEAM_RECTS),
        (
            Symmetry(tile_horizontal=True, tile_vertical=True,
                     interval_horizontal=2, interval_vertical=2),
            [Rect(0, 0, 16, 8)],
        ),
    ):
        doc = make_tiled_doc("indexed", TORUS_SIZES["even"])
        seen = []
        ctx = ToolContext(
            document=doc,
            invalidate=lambda rect, layer, seen=seen: seen.append((rect, layer, layer.revision)),
            palette_index=PAINT_INDEX,
            symmetry=symmetry,
        )
        revision = doc.layers[0].revision
        drag(shapes_tool(style=STYLE_FILLED), ctx, *SEAM_DRAG)
        assert [rect for rect, _, _ in seen] == expected
        assert all(layer is doc.layers[0] for _, layer, _ in seen)
        assert all(seen_revision == revision + 1 for _, _, seen_revision in seen)


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
def test_the_selection_is_not_tiled(kind):
    """A selection over the left half and a rectangle across the right edge:
    the wrapped piece lands inside it, the piece the hand drew does not, and
    the preview agrees."""
    doc = make_tiled_doc(kind, TORUS_SIZES["even"])
    doc.selection = Selection.from_rect(Rect(0, 0, 8, 8))
    before = doc.layers[0].pixels.copy()
    ctx, preview, _ = context_with_preview(doc)
    ctx.symmetry = TILE_BOTH
    tool = shapes_tool(style=STYLE_FILLED)
    drag(tool, ctx, *SEAM_DRAG, commit=False)
    shown = shown_footprint(preview.last, doc.size)
    tool.commit(ctx)

    changed = changed_cells(before, doc.layers[0].pixels)
    expected = np.zeros_like(changed)
    expected[SEAM_RECTS[1].slices()] = True
    np.testing.assert_array_equal(changed, expected)
    np.testing.assert_array_equal(shown, expected)


# ----------------------------------------------------------------------
# Anti-alias and Blend
# ----------------------------------------------------------------------

#: An ellipse with a curve on every side, wide enough for its ring and
#: interior to meet along a seam of partly covered pixels.
AA_START, AA_END = (3, 4), (33, 24)
AA_RECT = rect_between(AA_START, *AA_END)


def make_varied_rgba_doc(seed: int = 3, opaque: bool = True) -> Document:
    """Every channel differs pixel to pixel, so a composite that read the
    wrong `before` cannot pass."""
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, (SIZE.h, SIZE.w, 4), dtype=np.uint8)
    if opaque:
        pixels[..., 3] = 255
    return Document(size=SIZE, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


def aa_coverage(shape, window, width):
    """The coverage Shapes anti-aliases `shape` in `AA_RECT` with."""
    if shape == SHAPE_ELLIPSE:
        return shapes_module.ellipse_coverage(AA_RECT, window, width)
    return polygon_coverage(snapped_to_pixels(shape_points(shape, AA_RECT)), window, width)


class _Spy:
    def __init__(self, monkeypatch, name):
        self.calls = 0
        real = getattr(ShapesTool, name)

        def counted(tool, *args, **kwargs):
            self.calls += 1
            return real(tool, *args, **kwargs)

        monkeypatch.setattr(ShapesTool, name, counted)


HARD_CASES = [
    ("rgba", SHAPE_ELLIPSE, {"antialias": False}),
    ("rgba", SHAPE_ELLIPSE, {"blend": "overwrite", "antialias": False}),
    ("indexed", SHAPE_ELLIPSE, {"antialias": False}),
    ("rgba", SHAPE_RECTANGLE, {"antialias": True}),
    ("indexed", SHAPE_RECTANGLE, {"antialias": True}),
    ("rgba", "star_5", {"antialias": False}),
    ("indexed", "star_5", {"antialias": False}),
]


@pytest.mark.parametrize("style", [STYLE_OUTLINE, STYLE_FILLED, STYLE_FILLED_OUTLINE])
@pytest.mark.parametrize(("kind", "shape", "options"), HARD_CASES)
def test_the_hard_path_is_taken_whenever_the_boolean_write_is_exact(
    monkeypatch, kind, shape, options, style
):
    doc = DOC_MAKERS[kind]()
    ctx, _ = context_for(doc)
    if options.get("blend") == "overwrite":
        ctx.primary_color = (12, 200, 90, 100)
    spy = _Spy(monkeypatch, "_cover")
    drag(shapes_tool(shape=shape, style=style, width=2, **options), ctx, AA_START, AA_END)
    assert spy.calls == 0
    assert len(doc.history.undo_items()) == 1


def test_a_translucent_normal_colour_takes_the_coverage_path(monkeypatch):
    doc = make_rgba_doc()
    ctx, _ = context_for(doc)
    ctx.primary_color = (12, 200, 90, 100)
    spy = _Spy(monkeypatch, "_cover")
    drag(shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED), ctx, AA_START, AA_END)
    assert spy.calls > 0


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
@pytest.mark.parametrize("style", [STYLE_OUTLINE, STYLE_FILLED, STYLE_FILLED_OUTLINE])
def test_anti_alias_leaves_a_rectangle_byte_for_byte(kind, style):
    results = []
    for antialias in (False, True):
        doc = DOC_MAKERS[kind]()
        ctx, _ = context_for(doc)
        tool = shapes_tool(shape=SHAPE_RECTANGLE, style=style, width=3, antialias=antialias)
        drag(tool, ctx, AA_START, AA_END)
        results.append(doc.layers[0].pixels.copy())
    assert np.array_equal(*results)


def test_anti_alias_is_in_effect_on_every_shape_but_the_rectangle():
    layer = make_rgba_doc().layers[0]
    tool = shapes_tool(antialias=True)
    for shape in (SHAPE_RECTANGLE, SHAPE_ELLIPSE, *NEW_SHAPES):
        paint = tool._paint(layer, shape, STYLE_FILLED, PAINT_COLOR, PAINT_COLOR)
        assert paint.antialias == (shape != SHAPE_RECTANGLE), shape


def _drawn(kind, shape, antialias, style=STYLE_FILLED_OUTLINE):
    doc = DOC_MAKERS[kind]()
    ctx, _ = context_for(doc)
    drag(shapes_tool(shape=shape, style=style, width=2, antialias=antialias), ctx, AA_START, AA_END)
    return doc


@pytest.mark.parametrize("shape", [s for s in NEW_SHAPES if s != "cross"])
def test_anti_alias_softens_every_diagonal_and_curved_shape(shape):
    doc = _drawn("rgba", shape, True)
    pixels = doc.layers[0].pixels.reshape(-1, 4)
    pure = (pixels == BACKGROUND_COLOR).all(axis=1)
    for value in (paint_value(doc), secondary_value(doc)):
        pure |= (pixels == value).all(axis=1)
    assert (~pure).sum() > 10


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
@pytest.mark.parametrize("style", [STYLE_OUTLINE, STYLE_FILLED, STYLE_FILLED_OUTLINE])
def test_an_anti_aliased_cross_is_its_hard_self(kind, style):
    """All its sides are straight and snap whole, at a box (31x21) whose width
    does not divide by three."""
    on, off = (_drawn(kind, "cross", antialias, style) for antialias in (True, False))
    assert np.array_equal(on.layers[0].pixels, off.layers[0].pixels)


@pytest.mark.parametrize("kind", sorted(DOC_MAKERS))
@pytest.mark.parametrize("shape", NEW_SHAPES)
def test_an_anti_aliased_new_shape_previews_commits_once_and_undoes_exactly(kind, shape):
    doc = DOC_MAKERS[kind]()
    before = doc.layers[0].pixels.copy()
    ctx, preview, _ = context_with_preview(doc)
    tool = shapes_tool(shape=shape, style=STYLE_FILLED_OUTLINE, width=2, antialias=True)
    drag(tool, ctx, AA_START, AA_END, commit=False)
    block = preview.last
    window = block_window(block)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    tool.commit(ctx)
    (item,) = doc.history.undo_items()
    assert isinstance(item, PixelDiffItem)
    after = doc.layers[0].pixels
    if kind == "indexed":
        # Stippled: each pixel holds one of the two values or is untouched.
        allowed = (after == before) | (after == PAINT_INDEX) | (after == SECONDARY_INDEX)
        assert allowed.all()
        assert np.array_equal(block.pixels[block.mask], after[window.slices()][block.mask])
    else:
        base = before[window.slices()][block.mask]
        landed = after[window.slices()][block.mask].astype(np.float64)
        assert np.abs(_over(block.pixels[block.mask], base) - landed).max() <= 2.0
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


@pytest.mark.parametrize("shape", ["star_5", "heart", "arrow_right"])
def test_an_anti_aliased_indexed_new_shape_stipples_rather_than_hard_edges(shape):
    soft, hard = (_drawn("indexed", shape, antialias) for antialias in (True, False))
    assert not np.array_equal(soft.layers[0].pixels, hard.layers[0].pixels)


@pytest.mark.parametrize("antialias", [False, True])
@pytest.mark.parametrize("hidden_rgb", [False, True], ids=["opaque", "alpha0"])
def test_a_clear_colour_under_normal_lands_nothing(antialias, hidden_rgb):
    """Including over an alpha-0 pixel with RGB under it, which a composite
    would zero and a byte guard would then record as a change."""
    doc = make_rgba_doc()
    if hidden_rgb:
        doc.layers[0].pixels[..., 3] = 0
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    ctx.primary_color = (10, 20, 30, 0)
    ctx.secondary_color = (10, 20, 30, 0)
    tool = shapes_tool(
        shape=SHAPE_ELLIPSE, style=STYLE_FILLED_OUTLINE, width=2, antialias=antialias
    )
    drag(tool, ctx, AA_START, AA_END)
    assert np.array_equal(doc.layers[0].pixels, before)
    assert not doc.history.undo_items()


@pytest.mark.parametrize("antialias", [False, True])
def test_a_clear_fill_under_an_opaque_outline_lands_the_outline_alone(antialias):
    landed = []
    for style, fill in ((STYLE_FILLED_OUTLINE, (1, 2, 3, 0)), (STYLE_OUTLINE, None)):
        doc = make_varied_rgba_doc()
        ctx, _ = context_for(doc)
        if fill is not None:
            ctx.secondary_color = fill
        tool = shapes_tool(shape=SHAPE_ELLIPSE, style=style, width=2, antialias=antialias)
        drag(tool, ctx, AA_START, AA_END)
        landed.append(doc.layers[0].pixels.copy())
    assert np.array_equal(*landed)


def test_a_clear_colour_under_overwrite_still_punches_a_hole():
    doc = make_rgba_doc()
    ctx, _ = context_for(doc)
    ctx.primary_color = (0, 0, 0, 0)
    tool = shapes_tool(shape=SHAPE_RECTANGLE, style=STYLE_FILLED, blend="overwrite")
    drag(tool, ctx, (5, 4), (14, 11))
    assert (doc.layers[0].pixels[4:12, 5:15] == 0).all()
    assert len(doc.history.undo_items()) == 1


@pytest.mark.parametrize("mode", [BlendMode.NORMAL, BlendMode.MULTIPLY])
def test_a_translucent_shape_composites_each_pixel(mode):
    doc = make_varied_rgba_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    value = (12, 200, 90, 100)
    ctx.primary_color = value
    tool = shapes_tool(shape=SHAPE_ELLIPSE, style=STYLE_FILLED, blend=mode.value)
    drag(tool, ctx, AA_START, AA_END)
    footprint = ellipse_mask(AA_RECT, window=Rect(0, 0, SIZE.w, SIZE.h))
    ones = np.ones((1, int(footprint.sum())), dtype=np.float32)
    expected = paint_composite(before[footprint][None], value, ones, mode)[0]
    assert np.array_equal(doc.layers[0].pixels[footprint], expected)
    assert np.array_equal(doc.layers[0].pixels[~footprint], before[~footprint])


def _float_area_mean(before, outline_value, fill_value, cr, ci, mode):
    """The two-value definition in float: each value's own full composite,
    mixed by area in premultiplied space, then lerped in from `before`."""
    ones = np.ones((1, before.shape[0]), dtype=np.float32)
    x_o = paint_composite(before[None], outline_value, ones, mode)[0].astype(np.float64) / 255
    x_f = paint_composite(before[None], fill_value, ones, mode)[0].astype(np.float64) / 255
    b = before.astype(np.float64) / 255
    to, tf = cr / 255.0, ci / 255.0
    alpha = b[:, 3] * (1 - to - tf) + x_o[:, 3] * to + x_f[:, 3] * tf
    premult = (
        b[:, :3] * (b[:, 3] * (1 - to - tf))[:, None]
        + x_o[:, :3] * (x_o[:, 3] * to)[:, None]
        + x_f[:, :3] * (x_f[:, 3] * tf)[:, None]
    )
    rgb = premult / np.where(alpha > 0, alpha, 1)[:, None]
    return np.concatenate([rgb, alpha[:, None]], axis=1) * 255


@pytest.mark.parametrize(
    "mode", [BlendMode.NORMAL, OVERWRITE, BlendMode.MULTIPLY, BlendMode.DARKEN], ids=str
)
@pytest.mark.parametrize("shape", [SHAPE_ELLIPSE, "star_5"])
def test_anti_aliased_pixels_land_the_area_mean_of_each_values_composite(mode, shape):
    """Darken is a mode where painting both values into an empty layer and
    compositing once gives a different answer, so this pins which was built."""
    doc = make_varied_rgba_doc(opaque=False)
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    outline_value, fill_value = (240, 20, 60, 255), (20, 90, 230, 160)
    ctx.primary_color, ctx.secondary_color = outline_value, fill_value
    tool = shapes_tool(
        shape=shape, style=STYLE_FILLED_OUTLINE, width=2, antialias=True, blend=mode.value
    )
    drag(tool, ctx, AA_START, AA_END)
    after = doc.layers[0].pixels
    whole = Rect(0, 0, SIZE.w, SIZE.h)
    ring, inner, _ = aa_coverage(shape, whole, 2)
    both = (ring > 0) & (inner > 0)
    assert both.sum() > 20
    expected = _float_area_mean(
        before[both], outline_value, fill_value, ring[both], inner[both], mode
    )
    assert np.abs(after[both].astype(np.float64) - expected).max() <= 2.0
    for value, steps, alone in (
        (outline_value, ring, (ring > 0) & (inner == 0)),
        (fill_value, inner, (inner > 0) & (ring == 0)),
    ):
        fraction = steps[alone].astype(np.float32)[None] / np.float32(255.0)
        landed = paint_composite(before[alone][None], value, fraction, mode)[0]
        assert np.array_equal(after[alone], landed)


@pytest.mark.parametrize("mode", [BlendMode.NORMAL, OVERWRITE], ids=str)
def test_the_raw_write_equals_the_composite_at_full_coverage(mode):
    rng = np.random.default_rng(11)
    before = rng.integers(0, 256, (500, 4), dtype=np.uint8)
    steps = np.full(500, 255, dtype=np.uint8)
    for value in (
        (0, 0, 0, 255),
        (255, 255, 255, 255),
        (12, 200, 90, 255),
        (5, 6, 7, 0),
        (90, 1, 2, 77),
    ):
        if mode is BlendMode.NORMAL and value[3] != 255:
            continue
        ones = np.ones((1, 500), dtype=np.float32)
        assert np.array_equal(
            shapes_module._landed_one(before, value, steps, mode),
            paint_composite(before[None], value, ones, mode)[0],
        )


def test_an_anti_aliased_indexed_shape_stipples_its_values():
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    tool = shapes_tool(shape=SHAPE_ELLIPSE, style=STYLE_FILLED_OUTLINE, width=2, antialias=True)
    drag(tool, ctx, AA_START, AA_END)
    pixels = doc.layers[0].pixels
    assert set(np.unique(pixels).tolist()) == {BACKGROUND_INDEX, PAINT_INDEX, SECONDARY_INDEX}
    hard = make_indexed_doc()
    hard_ctx, _ = context_for(hard)
    drag(
        shapes_tool(shape=SHAPE_ELLIPSE, style=STYLE_FILLED_OUTLINE, width=2),
        hard_ctx,
        AA_START,
        AA_END,
    )
    # The stipple differs from the hard ring somewhere: it is not the hard path.
    assert not np.array_equal(pixels, hard.layers[0].pixels)


@pytest.mark.parametrize("shape", [SHAPE_ELLIPSE, "star_5"])
def test_a_mirrored_anti_aliased_indexed_shape_dithers_as_its_own_mirror(shape):
    doc = make_plain_doc("indexed", SIZE)
    ctx, _ = context_for(doc)
    ctx.symmetry = Symmetry(horizontal=True)
    tool = shapes_tool(shape=shape, style=STYLE_OUTLINE, width=1, antialias=True)
    drag(tool, ctx, (2, 3), (15, 27))
    pixels = doc.layers[0].pixels
    assert (pixels == PAINT_INDEX).sum() > 0
    assert np.array_equal(pixels, pixels[:, ::-1])


@pytest.mark.parametrize("mode", [BlendMode.NORMAL, BlendMode.MULTIPLY])
@pytest.mark.parametrize("shape", [SHAPE_ELLIPSE, "star_5"])
def test_a_feathered_selection_scales_the_anti_aliased_coverage(mode, shape):
    doc = make_varied_rgba_doc()
    doc.selection = ramp_selection()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    value = PAINT_COLOR
    tool = shapes_tool(shape=shape, style=STYLE_OUTLINE, width=2, antialias=True, blend=mode.value)
    drag(tool, ctx, AA_START, AA_END)
    whole = Rect(0, 0, SIZE.w, SIZE.h)
    ring, _, _ = aa_coverage(shape, whole, 2)
    feather = doc.selection.coverage_window(whole).astype(np.float32) / np.float32(255.0)
    steps = np.rint(ring * feather).astype(np.uint8)
    lands = steps > 0
    fraction = steps[lands].astype(np.float32)[None] / np.float32(255.0)
    expected = paint_composite(before[lands][None], value, fraction, mode)[0]
    assert np.array_equal(doc.layers[0].pixels[lands], expected)
    assert np.array_equal(doc.layers[0].pixels[~lands], before[~lands])
    doc.history.undo(doc)
    assert np.array_equal(doc.layers[0].pixels, before)


def test_the_normal_preview_scales_a_partial_pixels_alpha_by_its_coverage():
    doc = make_rgba_doc()
    ctx, preview, _ = context_with_preview(doc)
    tool = shapes_tool(shape=SHAPE_ELLIPSE, style=STYLE_OUTLINE, width=1, antialias=True)
    drag(tool, ctx, AA_START, AA_END, commit=False)
    block = preview.last
    ring, _, _ = shapes_module.ellipse_coverage(AA_RECT, block_window(block), 1)
    partial = (ring > 0) & (ring < 255)
    assert partial.any()
    assert np.array_equal(block.mask, ring > 0)
    expected = np.rint(ring[partial].astype(np.float32) / 255.0 * PAINT_COLOR[3])
    assert np.array_equal(block.pixels[..., 3][partial], expected.astype(np.uint8))
    assert (block.pixels[..., :3][partial] == PAINT_COLOR[:3]).all()


def block_window(block) -> Rect:
    return Rect(block.origin.x, block.origin.y, block.pixels.shape[1], block.pixels.shape[0])


def test_a_multiply_preview_shows_the_bytes_the_commit_lands():
    doc = make_varied_rgba_doc()
    ctx, preview, _ = context_with_preview(doc)
    tool = shapes_tool(
        shape=SHAPE_ELLIPSE, style=STYLE_FILLED_OUTLINE, width=2, antialias=True, blend="multiply"
    )
    drag(tool, ctx, AA_START, AA_END, commit=False)
    block = preview.last
    window = block_window(block)
    tool.commit(ctx)
    landed = doc.layers[0].pixels[window.slices()]
    assert np.array_equal(block.pixels[block.mask], landed[block.mask])


def test_the_preview_reads_the_latched_layer_after_an_active_layer_switch():
    doc = make_varied_rgba_doc()
    other = np.zeros_like(doc.layers[0].pixels)
    other[...] = (255, 255, 255, 255)
    doc.layers.append(Layer(pixels=other, name="L1"))
    ctx, preview, _ = context_with_preview(doc)
    tool = shapes_tool(shape=SHAPE_ELLIPSE, style=STYLE_FILLED, antialias=True, blend="multiply")
    drag(tool, ctx, AA_START, AA_END, commit=False)
    first = preview.last.pixels.copy()
    doc.active_index = 1
    tool.options_changed(ctx)
    assert np.array_equal(preview.last.pixels, first)


@pytest.mark.parametrize("change", [("antialias", True), ("blend", "multiply")])
@pytest.mark.parametrize("shape", [SHAPE_ELLIPSE, "star_5"])
def test_changing_anti_alias_or_blend_re_previews_a_pending_shape(change, shape):
    doc = make_varied_rgba_doc()
    ctx, preview, _ = context_with_preview(doc)
    tool = shapes_tool(shape=shape, style=STYLE_FILLED_OUTLINE, width=2)
    drag(tool, ctx, AA_START, AA_END, commit=False)
    first = preview.last
    tool.set_option(*change)
    tool.options_changed(ctx)
    last = preview.last
    assert last is not first
    changed = not np.array_equal(last.mask, first.mask) or not np.array_equal(
        last.pixels[last.mask], first.pixels[first.mask]
    )
    assert changed


def test_blend_greys_on_an_indexed_document():
    from daubed.tools.paint_blend import INDEXED_FORCES_OVERWRITE

    tool = ShapesTool()
    state = tool.option_state("blend", make_indexed_doc())
    assert not state.enabled
    assert state.reason == INDEXED_FORCES_OVERWRITE
    assert tool.option_state("blend", make_rgba_doc()).enabled


def test_a_translucent_mirrored_shape_has_the_opaque_ones_footprint():
    """The coverage path's union and outline-beats-fill rule, overlap
    included, against the hard path's boolean one."""
    footprints = []
    for value in ((12, 200, 90, 255), (12, 200, 90, 120)):
        doc = make_rgba_doc()
        before = doc.layers[0].pixels.copy()
        ctx, _ = context_for(doc)
        ctx.symmetry = Symmetry(horizontal=True)
        ctx.primary_color = value
        ctx.secondary_color = (value[0], 30, 200, value[3])
        tool = shapes_tool(shape=SHAPE_ELLIPSE, style=STYLE_FILLED_OUTLINE, width=2)
        drag(tool, ctx, (6, 3), (24, 27))
        footprints.append((doc.layers[0].pixels != before).any(axis=2))
    assert footprints[0].any()
    assert np.array_equal(*footprints)


@pytest.mark.parametrize("antialias", [False, True])
@pytest.mark.parametrize("shape", [SHAPE_ELLIPSE, "star_5"])
def test_a_clear_fill_leaves_hidden_rgb_under_the_interior_alone(antialias, shape):
    """Over alpha-0 pixels a clear composite zeroes the RGB hidden there, so
    an undropped clear fill would change the interior."""
    doc = make_varied_rgba_doc()
    doc.layers[0].pixels[..., 3] = 0
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    ctx.secondary_color = (1, 2, 3, 0)
    tool = shapes_tool(shape=shape, style=STYLE_FILLED_OUTLINE, width=2, antialias=antialias)
    drag(tool, ctx, AA_START, AA_END)
    ring, inner, _ = aa_coverage(shape, Rect(0, 0, SIZE.w, SIZE.h), 2)
    interior_only = (inner > 0) & (ring == 0)
    assert interior_only.sum() > (50 if shape == SHAPE_ELLIPSE else 20)
    assert np.array_equal(doc.layers[0].pixels[interior_only], before[interior_only])


def _over(block_pixels, base):
    """Source-over of straight RGBA `block_pixels` onto opaque `base`, (n, 4)."""
    a = block_pixels[:, 3:4].astype(np.float64) / 255
    rgb = block_pixels[:, :3] * a + base[:, :3] * (1 - a)
    return np.concatenate([rgb, np.full((len(base), 1), 255.0)], axis=1)


def test_the_two_value_normal_preview_composites_as_the_commit_lands():
    doc = make_varied_rgba_doc()
    ctx, preview, _ = context_with_preview(doc)
    ctx.primary_color, ctx.secondary_color = (240, 20, 60, 255), (20, 90, 230, 160)
    tool = shapes_tool(shape=SHAPE_ELLIPSE, style=STYLE_FILLED_OUTLINE, width=2, antialias=True)
    drag(tool, ctx, AA_START, AA_END, commit=False)
    block = preview.last
    window = block_window(block)
    base = doc.layers[0].pixels[window.slices()][block.mask].copy()
    shown = _over(block.pixels[block.mask], base)
    tool.commit(ctx)
    landed = doc.layers[0].pixels[window.slices()][block.mask].astype(np.float64)
    assert np.abs(shown - landed).max() <= 2.0
