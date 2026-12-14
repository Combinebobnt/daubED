"""The paint tools' Blend option: Brush and Spray, through `tools/paint_blend.py`.

The pixel maths is pinned against a per-pixel reference in `test_stamp.py`;
this file checks what the tools do with it. The cross-check that carries the
most weight is the layer equivalence: a stroke painted with a blend mode must
look like the same stroke painted Normal on an empty layer above, set to that
mode, and flattened. That is a second, independent route to the same picture,
through `core/flatten.py` rather than `core/stamp.py`. Overwrite, the one
choice that is not a layer mode, has no layer to compare against, so it is
checked against the tools it must agree with instead: the Eraser, the hard
stroke reference (real Pencil at size 1) and Normal.
"""

from __future__ import annotations

import numpy as np
import pytest
from stroke_fixtures import TIERS, apply_tier, make_selection

from daubed.core.document import Document, save_flatten
from daubed.core.geometry import NO_SYMMETRY, Size, Symmetry
from daubed.core.layer import (
    BLEND_CHOICES,
    SUPPORTED_BLEND_MODES,
    BlendMode,
    Layer,
    PixelKind,
)
from daubed.core.palette import Palette
from daubed.core.stamp import TIP_SHAPES, composite_blend, composite_over, composite_source
from daubed.tools.base import ToolContext
from daubed.tools.brush import BrushTool
from daubed.tools.defaults import prune_to_overrides
from daubed.tools.eraser import EraserTool
from daubed.tools.fill import ALPHA_MODE_STRAIGHT, FillTool
from daubed.tools.gradient import GradientTool
from daubed.tools.paint_blend import (
    INDEXED_FORCES_OVERWRITE,
    OVERWRITE,
    PAINT_BLEND_CHOICES,
    PAINT_SOURCE_BAND_ROWS,
    paint_source,
)
from daubed.tools.pencil import PencilTool
from daubed.tools.recolour import RecolourTool
from daubed.tools.spray import SprayTool
from daubed.tools.text import TextTool
from tests.hard_stroke_reference import HardStrokeReference

SIZE = Size(48, 40)
PAINT_INDEX = 7
TRANSPARENT_INDEX = 5
#: Translucent and not grey, so every channel of every mode moves.
PAINT_COLOR = (90, 140, 220, 200)
OPAQUE_COLOR = (90, 140, 220, 255)


def _backdrop(alpha: int) -> np.ndarray:
    """A colour gradient, so a blend has a different Cb at every pixel."""
    ys, xs = np.mgrid[0 : SIZE.h, 0 : SIZE.w]
    pixels = np.empty((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    pixels[:, :, 0] = (xs * 255 // (SIZE.w - 1)).astype(np.uint8)
    pixels[:, :, 1] = (ys * 255 // (SIZE.h - 1)).astype(np.uint8)
    pixels[:, :, 2] = 160
    pixels[:, :, 3] = alpha
    return pixels


def make_rgba_doc(alpha: int = 255) -> Document:
    layer = Layer(pixels=_backdrop(alpha), name="L0")
    return Document(size=SIZE, kind=PixelKind.RGBA8, layers=[layer])


def make_layered_doc(alpha: int, mode: BlendMode) -> Document:
    """The backdrop with an empty layer above it set to `mode`, active."""
    base = Layer(pixels=_backdrop(alpha), name="L0")
    top = Layer(
        pixels=np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8),
        name="L1",
        blend_mode=mode,
    )
    return Document(
        size=SIZE, kind=PixelKind.RGBA8, layers=[base, top], active_index=1
    )


def make_indexed_doc() -> Document:
    entries = np.zeros((8, 4), dtype=np.uint8)
    for i in range(8):
        entries[i] = (i * 17, 255 - i * 11, i * 5, 255)
    entries[TRANSPARENT_INDEX, 3] = 0
    layer = Layer(pixels=np.full((SIZE.h, SIZE.w), 1, dtype=np.uint8), name="L0")
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[layer],
        palette=Palette(entries=entries, trns_length=8),
    )


def context_for(doc: Document, colour=PAINT_COLOR, symmetry=NO_SYMMETRY) -> ToolContext:
    return ToolContext(
        document=doc,
        symmetry=symmetry,
        invalidate=lambda rect, layer=None: None,
        palette_index=PAINT_INDEX,
        primary_color=colour,
        secondary_index=3,
        secondary_color=(240, 40, 160, 255),
    )


def make_tool(cls, **options):
    tool = cls()
    for name, value in options.items():
        tool.set_option(name, value)
    return tool


def stroke(tool, ctx, points):
    """Press, one `on_move` per later point, release."""
    first, *rest = points
    tool.on_press(ctx, *first)
    for point in rest:
        tool.on_move(ctx, *point)
    tool.on_release(ctx, *points[-1])


def dwell(tool, ctx, x, y, ticks):
    tool.on_press(ctx, x, y)
    for _ in range(ticks):
        tool.on_tick(ctx, x, y)
    tool.on_release(ctx, x, y)


SOFT_STROKE = [(6, 8), (40, 30), (12, 34)]


# ----------------------------------------------------------------------
# Schema and the effective value
# ----------------------------------------------------------------------


@pytest.mark.parametrize("cls", [BrushTool, SprayTool])
def test_blend_offers_normal_then_overwrite_then_the_other_layer_modes_in_the_panels_order(cls):
    option = cls().find_option("blend")
    assert option.choices == PAINT_BLEND_CHOICES
    assert option.choices[1] == ("overwrite", "Overwrite")
    layer_modes = option.choices[:1] + option.choices[2:]
    assert layer_modes == BLEND_CHOICES
    assert [value for value, _label in layer_modes] == [
        mode.value for mode in SUPPORTED_BLEND_MODES
    ]
    assert len(option.choices) == len(BlendMode) + 1 == 13
    assert option.default == "normal"


def test_blend_sits_after_edge_on_the_brush_scatter_on_the_spray_and_mode_on_the_gradient():
    brush = [option.name for option in BrushTool().options_schema()]
    assert brush.index("blend") == brush.index("edge") + 1
    spray = [option.name for option in SprayTool().options_schema()]
    assert spray.index("blend") == spray.index("scatter") + 1
    gradient = [option.name for option in GradientTool().options_schema()]
    assert gradient.index("blend") == gradient.index("mode") + 1


def test_text_offers_blend_after_anti_alias_defaulting_to_normal():
    text = [option.name for option in TextTool().options_schema()]
    assert text.index("blend") == text.index("rendering") + 1
    option = TextTool().find_option("blend")
    assert (option.choices, option.default) == (PAINT_BLEND_CHOICES, "normal")


def test_only_stroke_tools_blend_tips_talk_about_a_stroke_crossing_itself():
    from daubed.tools.line import LineTool
    from daubed.tools.shapes import ShapesTool

    def says_stroke(cls):
        return "crosses itself" in cls().find_option("blend").tip

    assert all(says_stroke(cls) for cls in (BrushTool, SprayTool, LineTool))
    assert not any(
        says_stroke(cls) for cls in (FillTool, GradientTool, ShapesTool, TextTool)
    )


@pytest.mark.parametrize("cls", [EraserTool, RecolourTool])
def test_the_eraser_and_recolour_gain_no_blend_option(cls):
    """Both inherit the Brush's `_write`, which reads the stroke's mode, and
    declare no `blend`. Each answers Normal for itself instead."""
    tool = cls()
    assert tool.find_option("blend") is None
    assert tool._blend_mode(make_rgba_doc().layers[0]) is BlendMode.NORMAL


@pytest.mark.parametrize("cls", [BrushTool, SprayTool, GradientTool, FillTool, TextTool])
def test_blend_is_greyed_to_overwrite_on_an_indexed_document(cls):
    """Painting an index replaces the pixel, so a greyed Normal would misstate
    what an index with partial palette alpha does."""
    tool = make_tool(cls, blend="multiply")
    state = tool.option_state("blend", make_indexed_doc())
    assert state.enabled is False
    assert state.value == "overwrite"
    assert state.reason == INDEXED_FORCES_OVERWRITE
    # The stored choice is not rewritten by being looked at.
    assert tool.option("blend") == "multiply"
    live = tool.option_state("blend", make_rgba_doc())
    assert (live.enabled, live.value, live.reason) == (True, "multiply", "")
    assert tool.option_state("blend", None).value == "multiply"


@pytest.mark.parametrize("cls", [BrushTool, SprayTool])
def test_an_indexed_stroke_ignores_a_stored_blend(cls):
    """Byte-identical whichever mode is stored, and the stored value survives
    the stroke."""
    results = []
    for blend in ("normal", "overwrite", "multiply"):
        doc = make_indexed_doc()
        tool = make_tool(cls, blend=blend, hardness=40)
        if cls is SprayTool:
            tool.set_option("scatter", "bayer")
            dwell(tool, context_for(doc), 20, 20, ticks=12)
        else:
            stroke(tool, context_for(doc), SOFT_STROKE)
        assert tool.option("blend") == blend
        results.append(doc.layers[0].pixels.copy())
    assert all(np.array_equal(results[0], result) for result in results[1:])
    assert (results[0] == PAINT_INDEX).any()


@pytest.mark.parametrize("cls", [BrushTool, SprayTool])
def test_a_stored_overwrite_survives_opening_an_indexed_document(cls):
    tool = make_tool(cls, blend="overwrite")
    state = tool.option_state("blend", make_indexed_doc())
    assert (state.enabled, state.value) == (False, "overwrite")
    assert tool.option("blend") == "overwrite"
    live = tool.option_state("blend", make_rgba_doc())
    assert (live.enabled, live.value, live.reason) == (True, "overwrite", "")


def test_a_stored_normal_is_pruned_and_a_stored_mode_is_kept():
    assert prune_to_overrides({"brush": {"blend": "normal"}}) == {}
    assert prune_to_overrides({"text": {"blend": "normal"}}) == {}
    assert prune_to_overrides({"text": {"blend": "overwrite"}}) == {
        "text": {"blend": "overwrite"}
    }
    assert prune_to_overrides({"spray": {"blend": "screen"}}) == {
        "spray": {"blend": "screen"}
    }
    assert prune_to_overrides({"brush": {"blend": "overwrite"}}) == {
        "brush": {"blend": "overwrite"}
    }


def test_the_gradients_stored_overwrite_is_pruned_and_a_stored_normal_is_kept():
    """The Gradient's default is Overwrite, so the Brush's pruning inverts."""
    assert GradientTool().option("blend") == "overwrite"
    assert prune_to_overrides({"gradient": {"blend": "overwrite"}}) == {}
    assert prune_to_overrides({"gradient": {"blend": "normal"}}) == {
        "gradient": {"blend": "normal"}
    }


def test_the_fills_stored_overwrite_is_pruned_and_a_stored_normal_is_kept():
    """The Fill's default is Overwrite too, so the Brush's pruning inverts."""
    assert prune_to_overrides({"fill": {"blend": "overwrite"}}) == {}
    assert prune_to_overrides({"fill": {"blend": "normal"}}) == {
        "fill": {"blend": "normal"}
    }


def test_an_unknown_stored_blend_clamps_to_normal():
    tool = make_tool(BrushTool, blend="luminosity")
    assert tool.option("blend") == "normal"
    for cls in (BrushTool, SprayTool):
        assert make_tool(cls, blend="overwrite").option("blend") == "overwrite"


# ----------------------------------------------------------------------
# A blended stroke is a blended layer
# ----------------------------------------------------------------------


def _equivalence_pair(cls, mode, alpha, paint, **options):
    """`mode` painted directly, and Normal on an empty `mode` layer above."""
    direct = make_rgba_doc(alpha)
    paint(make_tool(cls, blend=mode.value, **options), context_for(direct))
    layered = make_layered_doc(alpha, mode)
    paint(make_tool(cls, **options), context_for(layered))
    return direct, layered


@pytest.mark.parametrize("alpha", [255, 128])
@pytest.mark.parametrize(
    "mode",
    [BlendMode.MULTIPLY, BlendMode.SCREEN, BlendMode.OVERLAY],
    ids=lambda m: m.value,
)
def test_a_blended_brush_stroke_equals_a_normal_stroke_on_a_blended_layer(
    mode, alpha
):
    """Within one step, over pixels the stroke covers by at least a quarter.

    Not tighter and not everywhere, because the two routes round in different
    places: the layer route stores the top layer's alpha as a uint8 before it
    blends, and over a translucent backdrop the straight-alpha divide scales
    that half step up. At tiny coverage the stored alpha is a few units and
    the half step is a large fraction of it. Overlay is here because it is
    the mode an argument swap would change (Multiply and Screen are
    symmetric), so a Cb/Cs mix-up cannot pass.
    """
    direct, layered = _equivalence_pair(
        BrushTool,
        mode,
        alpha,
        lambda tool, ctx: stroke(tool, ctx, SOFT_STROKE),
        size=13,
        hardness=40,
    )
    top_alpha = layered.layers[1].pixels[:, :, 3]
    covered = top_alpha >= PAINT_COLOR[3] // 4
    assert covered.sum() > 200, "the stroke must cover a real area"
    got = direct.layers[0].pixels[covered].astype(np.int16)
    want = save_flatten(layered)[covered].astype(np.int16)
    assert np.abs(got - want).max() <= 1
    # And the mode did something: Normal would differ by far more.
    normal = make_rgba_doc(alpha)
    stroke(make_tool(BrushTool, size=13, hardness=40), context_for(normal), SOFT_STROKE)
    assert np.abs(normal.layers[0].pixels[covered].astype(np.int16) - want).max() > 8


@pytest.mark.parametrize("alpha", [255, 128])
@pytest.mark.parametrize(
    "mode", [BlendMode.MULTIPLY, BlendMode.OVERLAY], ids=lambda m: m.value
)
def test_a_blended_spray_equals_a_normal_spray_on_a_blended_layer(mode, alpha):
    """Spray paints a binary mask at the colour's own alpha, so the layer
    route's stored alpha is exact and every painted pixel is compared."""
    direct, layered = _equivalence_pair(
        SprayTool,
        mode,
        alpha,
        lambda tool, ctx: dwell(tool, ctx, 22, 18, ticks=15),
        size=17,
        scatter="bayer",
    )
    painted = layered.layers[1].pixels[:, :, 3] > 0
    assert painted.sum() > 50
    got = direct.layers[0].pixels.astype(np.int16)
    want = save_flatten(layered).astype(np.int16)
    assert np.abs(got - want).max() <= 1


@pytest.mark.parametrize("alpha", [255, 128])
@pytest.mark.parametrize(
    "mode", [BlendMode.MULTIPLY, BlendMode.OVERLAY], ids=lambda m: m.value
)
def test_a_blended_fill_equals_a_default_fill_on_a_blended_layer(mode, alpha):
    """Tolerance 100 under Straight floods the whole gradient on the direct
    side and the whole empty layer on the other. The layered side fills at
    the Fill's default, Overwrite, which over `(0, 0, 0, 0)` at full coverage
    writes Normal's bytes."""
    regions = []

    def paint(tool, ctx):
        tool.on_press(ctx, 20, 20)
        regions.append(tool._last_fill.flooded)

    direct, layered = _equivalence_pair(
        FillTool, mode, alpha, paint, tolerance=100, alpha_mode=ALPHA_MODE_STRAIGHT
    )
    for flooded in regions:
        assert (flooded.rect.w, flooded.rect.h) == (SIZE.w, SIZE.h)
        assert flooded.region.all()
    assert (layered.layers[1].pixels == PAINT_COLOR).all()
    got = direct.layers[0].pixels.astype(np.int16)
    want = save_flatten(layered).astype(np.int16)
    assert np.abs(got - want).max() <= 1
    # And the mode did something: Normal would differ by far more.
    normal = make_rgba_doc(alpha)
    make_tool(
        FillTool, blend="normal", tolerance=100, alpha_mode=ALPHA_MODE_STRAIGHT
    ).on_press(context_for(normal), 20, 20)
    assert np.abs(normal.layers[0].pixels.astype(np.int16) - want).max() > 8


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("selection", ["none", "rect", "feather"])
@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("hardness", [40, 100])
def test_the_layer_equivalence_holds_under_selection_mirror_and_tiling(
    monkeypatch, tier, selection, mirrored, hardness
):
    """The same cross-check through every path that reshapes coverage first.

    At hardness 100 with an opaque colour the layer route's Normal stroke takes
    the disc write and, under a feather, `blend_through`, while the blended
    stroke takes the coverage path and `clip_coverage`: two different routes
    to the same coverage. `tile16` makes the flush span several tiles of this
    48x40 document. The one-step and quarter-coverage allowances are the
    ones the test above explains.
    """
    apply_tier(monkeypatch, tier)
    colour = OPAQUE_COLOR if hardness == 100 else PAINT_COLOR
    symmetry = Symmetry(horizontal=True, vertical=True) if mirrored else NO_SYMMETRY
    tool_options = dict(size=11, hardness=hardness)
    docs = []
    for doc, blend in (
        (make_rgba_doc(128), "overlay"),
        (make_layered_doc(128, BlendMode.OVERLAY), "normal"),
    ):
        doc.selection = make_selection(selection, SIZE.w, SIZE.h)
        tool = make_tool(BrushTool, blend=blend, **tool_options)
        stroke(tool, context_for(doc, colour, symmetry), SOFT_STROKE)
        docs.append(doc)
    direct, layered = docs
    covered = layered.layers[1].pixels[:, :, 3] >= colour[3] // 4
    assert covered.sum() > 100
    got = direct.layers[0].pixels[covered].astype(np.int16)
    want = save_flatten(layered)[covered].astype(np.int16)
    assert np.abs(got - want).max() <= 1
    # Nothing outside what the layer route painted moved either.
    untouched = layered.layers[1].pixels[:, :, 3] == 0
    assert np.array_equal(direct.layers[0].pixels[untouched], _backdrop(128)[untouched])


# ----------------------------------------------------------------------
# Overwrite: the colour as-is, alpha included
# ----------------------------------------------------------------------

#: Alpha 0 over RGB that is not black, so a pixel written verbatim can be told
#: apart from one whose old RGB was kept.
CLEAR_COLOR = (10, 200, 30, 0)
HALF_COLOR = (90, 140, 220, 128)


def test_a_soft_clear_overwrite_stroke_is_the_erasers_stroke():
    """The Eraser at the same size, hardness and Smooth edge, strength 100,
    over an opaque gradient: alpha equal everywhere, RGB equal wherever any
    alpha is left, and where the Eraser took alpha to 0 the Brush wrote the
    colour verbatim instead of keeping the old RGB."""
    options = dict(size=13, hardness=40, edge="smooth")
    erased = make_rgba_doc()
    stroke(make_tool(EraserTool, strength=100, **options), context_for(erased), SOFT_STROKE)
    painted = make_rgba_doc()
    stroke(
        make_tool(BrushTool, blend="overwrite", **options),
        context_for(painted, CLEAR_COLOR),
        SOFT_STROKE,
    )
    got, want = painted.layers[0].pixels, erased.layers[0].pixels
    holes = want[:, :, 3] == 0
    soft = (want[:, :, 3] > 0) & (want[:, :, 3] < 255)
    assert holes.sum() > 20 and soft.sum() > 20, "the stroke needs a core and an edge"
    assert np.array_equal(got[:, :, 3], want[:, :, 3])
    visible = ~holes
    assert np.array_equal(got[visible], want[visible])
    assert (got[holes] == CLEAR_COLOR).all()


@pytest.mark.parametrize("size", [1, 9, 2, 4, 6])
@pytest.mark.parametrize("tip", TIP_SHAPES)
@pytest.mark.parametrize("alpha", [0, 128, 255])
def test_a_full_hardness_overwrite_stroke_is_the_hard_writes(alpha, tip, size):
    """Byte for byte at the same size and tip, with no coverage buffer: the
    disc write is Overwrite at coverage 1, at every alpha.

    Two controls, each checked by reverting. Dropping Overwrite from
    `_needs_coverage` reddens only the buffer assertion, since the coverage
    path at coverage 1 writes the same bytes. Reading a stored Overwrite as
    Normal reddens the pixels too, since a clear Normal colour paints nothing.
    The tip and even-size legs add no control of their own: both sides take
    StrokeTool's disc write. Size 1 keeps the real Pencil comparison.
    """
    colour = (12, 200, 90, alpha)
    points = [(6, 8), (30, 14), (20, 32)]
    brushed = make_rgba_doc()
    ctx = context_for(brushed, colour)
    tool = make_tool(
        BrushTool, blend="overwrite", size=size, tip=tip, hardness=100, spacing=2
    )
    tool.on_press(ctx, *points[0])
    allocated = tool._coverage is not None
    for point in points[1:]:
        tool.on_move(ctx, *point)
    tool.on_release(ctx, *points[-1])

    reference_doc = make_rgba_doc()
    reference_cls = PencilTool if size == 1 else HardStrokeReference
    stroke(
        make_tool(reference_cls, size=size, tip=tip, spacing=2),
        context_for(reference_doc, colour),
        points,
    )
    assert not np.array_equal(reference_doc.layers[0].pixels, _backdrop(255))
    assert np.array_equal(brushed.layers[0].pixels, reference_doc.layers[0].pixels)
    assert not allocated, "Overwrite at hardness 100 must keep the disc write"


def _banded_backdrop() -> np.ndarray:
    """Half alpha with a fully transparent band whose RGB is not black, so a
    lerp that mixed in hidden RGB would show."""
    pixels = _backdrop(128)
    pixels[16:22, :, 3] = 0
    return pixels


@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("selection", ["none", "rect", "feather"])
@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("hardness", [40, 100])
def test_an_opaque_overwrite_stroke_is_a_normal_one_byte_for_byte(
    monkeypatch, tier, selection, mirrored, hardness
):
    """With no alpha to replace the two agree, through every path that
    reshapes coverage first. A straight-alpha lerp in `composite_overwrite`
    turns the soft cells red, which is checked by doing it."""
    apply_tier(monkeypatch, tier)
    symmetry = Symmetry(horizontal=True, vertical=True) if mirrored else NO_SYMMETRY
    results = {}
    for blend in ("normal", "overwrite"):
        layer = Layer(pixels=_banded_backdrop(), name="L0")
        doc = Document(size=SIZE, kind=PixelKind.RGBA8, layers=[layer])
        doc.selection = make_selection(selection, SIZE.w, SIZE.h)
        tool = make_tool(BrushTool, blend=blend, size=11, hardness=hardness)
        stroke(tool, context_for(doc, OPAQUE_COLOR, symmetry), SOFT_STROKE)
        results[blend] = doc.layers[0].pixels
    assert not np.array_equal(results["normal"], _banded_backdrop())
    assert np.array_equal(results["overwrite"], results["normal"])


def test_a_translucent_overwrite_stroke_replaces_alpha():
    """At a soft stroke's solid centre over opaque pixels, Normal composites a
    half-alpha colour to opaque and Overwrite leaves the colour itself."""
    x, y = 20, 20
    centre = {}
    for blend in ("normal", "overwrite"):
        doc = make_rgba_doc()
        tool = make_tool(BrushTool, blend=blend, size=13, hardness=40)
        stroke(tool, context_for(doc, HALF_COLOR), [(x, y)])
        centre[blend] = tuple(int(c) for c in doc.layers[0].pixels[y, x])
    assert centre["overwrite"] == HALF_COLOR
    assert centre["normal"][3] == 255


def test_a_truecolour_stipple_follows_the_strokes_mode():
    """Edge Stipple, a half-alpha colour over opaque pixels: both modes paint
    the same pixels, Normal composites each one at full coverage (as the
    Spray's binary mask does) and Overwrite writes the colour verbatim. The
    raw write both used to take reddens the Normal half."""
    before = make_rgba_doc().layers[0].pixels.copy()
    painted = {}
    for blend in ("normal", "overwrite"):
        doc = make_rgba_doc()
        tool = make_tool(BrushTool, blend=blend, edge="stipple", size=15, hardness=30)
        stroke(tool, context_for(doc, HALF_COLOR), [(20, 20)])
        after = doc.layers[0].pixels
        changed = (after != before).any(axis=2)
        assert changed.sum() > 10
        painted[blend] = (changed, after)
    normal_mask, normal = painted["normal"]
    overwrite_mask, overwrite = painted["overwrite"]
    assert np.array_equal(normal_mask, overwrite_mask)
    full = composite_over(before, HALF_COLOR, np.ones(before.shape[:2], np.float32))
    assert np.array_equal(normal[normal_mask], full[normal_mask])
    assert (overwrite[overwrite_mask] == HALF_COLOR).all()


def test_a_clear_overwrite_spray_writes_the_colour_itself():
    """Every sprayed pixel is fully covered, so each changed pixel is the
    clear colour verbatim. Routed to Normal the same spray would change
    nothing, which is checked by doing it."""
    doc = make_rgba_doc()
    before = doc.layers[0].pixels.copy()
    tool = make_tool(SprayTool, blend="overwrite", scatter="bayer", flow=100, size=13)
    dwell(tool, context_for(doc, CLEAR_COLOR), 20, 20, ticks=4)
    after = doc.layers[0].pixels
    changed = (after != before).any(axis=2)
    assert changed.sum() > 10
    assert (after[changed] == CLEAR_COLOR).all()


def test_an_opaque_overwrite_spray_is_a_normal_one_byte_for_byte():
    results = {}
    for blend in ("normal", "overwrite"):
        doc = make_rgba_doc(alpha=128)
        tool = make_tool(SprayTool, blend=blend, scatter="bayer", size=13)
        dwell(tool, context_for(doc, OPAQUE_COLOR), 20, 20, ticks=8)
        results[blend] = doc.layers[0].pixels
    assert not np.array_equal(results["normal"], _backdrop(128))
    assert np.array_equal(results["overwrite"], results["normal"])


# ----------------------------------------------------------------------
# Per stroke, not per dab
# ----------------------------------------------------------------------


LINE = [(5, 20), (42, 20)]


def test_a_multiply_stroke_crossing_itself_darkens_once():
    """Retraced in a second `on_move`, so the retrace is a second segment
    flush: within one segment dabs only merge coverage and could not
    double-blend whatever `_end_segment` reads."""
    once = make_rgba_doc()
    stroke(make_tool(BrushTool, blend="multiply", size=9), context_for(once), LINE)
    crossing = make_rgba_doc()
    stroke(
        make_tool(BrushTool, blend="multiply", size=9),
        context_for(crossing),
        [*LINE, (5, 20)],
    )
    assert np.array_equal(crossing.layers[0].pixels, once.layers[0].pixels)


def test_two_multiply_strokes_darken_twice():
    doc = make_rgba_doc()
    ctx = context_for(doc)
    stroke(make_tool(BrushTool, blend="multiply", size=9), ctx, LINE)
    first = doc.layers[0].pixels[20, 20].copy()
    stroke(make_tool(BrushTool, blend="multiply", size=9), ctx, LINE)
    second = doc.layers[0].pixels[20, 20]
    assert (second[:3] < first[:3]).all()


def test_a_full_hardness_opaque_multiply_stroke_blends_rather_than_overwrites():
    """The disc write the Brush takes at hardness 100 overwrites, so a blend
    mode has to take the coverage path even there."""
    doc = make_rgba_doc()
    tool = make_tool(BrushTool, blend="multiply", size=7, hardness=100)
    ctx = context_for(doc, OPAQUE_COLOR)
    before = doc.layers[0].pixels.copy()
    stroke(tool, ctx, [(20, 20)])
    want = composite_blend(
        before[20:21, 20:21], OPAQUE_COLOR, np.ones((1, 1), np.float32), BlendMode.MULTIPLY
    )
    assert np.array_equal(doc.layers[0].pixels[20:21, 20:21], want)
    assert tuple(doc.layers[0].pixels[20, 20]) != OPAQUE_COLOR


def test_a_stippled_multiply_stroke_blends_each_painted_pixel_at_full_coverage():
    doc = make_rgba_doc()
    before = doc.layers[0].pixels.copy()
    tool = make_tool(BrushTool, blend="multiply", edge="stipple", size=15, hardness=30)
    stroke(tool, context_for(doc), [(20, 20)])
    after = doc.layers[0].pixels
    changed = (after != before).any(axis=2)
    assert changed.any()
    full = composite_blend(
        before, PAINT_COLOR, np.ones(before.shape[:2], np.float32), BlendMode.MULTIPLY
    )
    assert np.array_equal(after[changed], full[changed])


def test_undoing_a_multiply_stroke_restores_the_layer_byte_for_byte():
    doc = make_rgba_doc(alpha=128)
    before = doc.layers[0].pixels.copy()
    stroke(
        make_tool(BrushTool, blend="multiply", size=13, hardness=40),
        context_for(doc),
        SOFT_STROKE,
    )
    assert not np.array_equal(doc.layers[0].pixels, before)
    doc.history.undo(doc)
    assert np.array_equal(doc.layers[0].pixels, before)


def test_undoing_a_clear_overwrite_stroke_restores_the_layer_byte_for_byte():
    """Alpha included: the holes the stroke cut come back opaque, with the
    RGB they had."""
    doc = make_rgba_doc()
    before = doc.layers[0].pixels.copy()
    stroke(
        make_tool(BrushTool, blend="overwrite", size=13, hardness=40),
        context_for(doc, CLEAR_COLOR),
        SOFT_STROKE,
    )
    assert (doc.layers[0].pixels[:, :, 3] == 0).any()
    doc.history.undo(doc)
    assert np.array_equal(doc.layers[0].pixels, before)


def test_a_spray_mode_changed_mid_stroke_waits_for_the_next_stroke():
    doc = make_rgba_doc()
    tool = make_tool(SprayTool, blend="multiply", scatter="bayer", size=13)
    ctx = context_for(doc)
    tool.on_press(ctx, 20, 20)
    tool.set_option("blend", "screen")
    for _ in range(10):
        tool.on_tick(ctx, 20, 20)
    tool.on_release(ctx, 20, 20)
    want = make_rgba_doc()
    dwell(
        make_tool(SprayTool, blend="multiply", scatter="bayer", size=13),
        context_for(want),
        20,
        20,
        ticks=10,
    )
    assert np.array_equal(doc.layers[0].pixels, want.layers[0].pixels)


def test_a_mode_changed_mid_stroke_waits_for_the_next_stroke():
    """Second half: a clear colour pressed in Normal at hardness 100 takes the
    coverage path and paints nothing. Switched to Overwrite mid-stroke, a dab
    that asked the live option instead of the latched mode would take the disc
    write and cut holes. Not the reverse direction: a stroke pressed with no
    buffer takes the disc write whatever the mode says."""
    doc = make_rgba_doc()
    tool = make_tool(BrushTool, blend="multiply", size=9)
    ctx = context_for(doc)
    tool.on_press(ctx, *LINE[0])
    tool.set_option("blend", "screen")
    tool.on_move(ctx, *LINE[1])
    tool.on_release(ctx, *LINE[1])
    want = make_rgba_doc()
    stroke(make_tool(BrushTool, blend="multiply", size=9), context_for(want), LINE)
    assert np.array_equal(doc.layers[0].pixels, want.layers[0].pixels)

    doc = make_rgba_doc()
    tool = make_tool(BrushTool, blend="normal", size=9, hardness=100)
    ctx = context_for(doc, CLEAR_COLOR)
    tool.on_press(ctx, *LINE[0])
    assert tool._coverage is not None
    tool.set_option("blend", "overwrite")
    tool.on_move(ctx, *LINE[1])
    tool.on_release(ctx, *LINE[1])
    assert np.array_equal(doc.layers[0].pixels, _backdrop(255))


# ----------------------------------------------------------------------
# A per-pixel source
# ----------------------------------------------------------------------


@pytest.mark.parametrize("mode", [BlendMode.NORMAL, BlendMode.MULTIPLY])
def test_a_banded_per_pixel_source_is_the_whole_array_composite(mode):
    """600 rows is not a multiple of the band, so the last band is short."""
    assert 600 % PAINT_SOURCE_BAND_ROWS
    rng = np.random.default_rng(282)
    before = rng.integers(0, 256, (600, 9, 4), dtype=np.uint8)
    source = rng.integers(0, 256, (600, 9, 4), dtype=np.uint8)
    assert np.array_equal(
        paint_source(before, source, mode), composite_source(before, source, mode)
    )


def test_an_overwrite_source_is_the_source_itself():
    source = np.zeros((3, 4, 4), dtype=np.uint8)
    assert paint_source(np.ones_like(source), source, OVERWRITE) is source
