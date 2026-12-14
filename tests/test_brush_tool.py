"""The Brush: soft edges on truecolour, stipple on indexed.

Built around the same hollow-test guard `test_tools.py` is, where the paint
value differs from the background and from the transparent index, and around a
second one this tool needs specifically. "The Brush at hardness 100 is
bit-exact with a hard stroke" passes identically whether the falloff works or was
never written, because that path short-circuits past it. The assertions that
decide whether soft painting actually shipped are the ones below at hardness
99 and 50, and they were verified by reverting the falloff and watching them go
red rather than by reading them.

The documents here are larger than `test_tools.py`'s 10x8: a size-17 dab needs
room for a ramp that is not entirely clipped by the document edge.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from stroke_fixtures import (
    PATHS,
    SELECTIONS,
    TIERS,
    PerDabBrush,
    apply_tier,
    fractional_pointer,
    gesture,
    make_selection,
    run_pair,
)

from daubed.core.document import Document
from daubed.core.geometry import (
    MAX_SYMMETRY_COPIES,
    SUBPIXEL,
    Rect,
    Size,
    Symmetry,
    line_points,
)
from daubed.core.layer import BlendMode, Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection, pack_mask
from daubed.core.stamp import (
    TIP_FULL_ROUND,
    TIP_ROUND,
    TIP_SHAPES,
    TIP_SQUARE,
    composite_blend,
    composite_over,
    dab_coverage,
    dab_mask,
)
from daubed.core.transform import PointF
from daubed.tools import brush as brush_module
from daubed.tools.base import MOD_SECONDARY, OptionState, ToolContext
from daubed.tools.brush import (
    INDEXED_FORCES_STIPPLE,
    MAX_SIZE,
    MIN_SIZE,
    BrushTool,
)
from daubed.tools.eraser import EraserTool
from daubed.tools.pencil import PencilTool
from tests.hard_stroke_reference import HardStrokeReference

SIZE = Size(48, 40)

PAINT_INDEX = 7
BACKGROUND_INDEX = 1
TRANSPARENT_INDEX = 5
PAINT_COLOR = (12, 200, 90, 255)
BACKGROUND_COLOR = (200, 30, 30, 255)

#: The right button's pair, distinct from everything above for the same reason
#: the primary is: a secondary dab that quietly wrote the primary value would
#: pass if these matched.
SECONDARY_INDEX = 3
SECONDARY_COLOR = (240, 40, 160, 255)


def make_palette() -> Palette:
    entries = np.zeros((8, 4), dtype=np.uint8)
    for i in range(8):
        entries[i] = (i * 17, 255 - i * 11, i * 5, 255)
    entries[TRANSPARENT_INDEX, 3] = 0
    return Palette(entries=entries, trns_length=8)


def make_indexed_doc() -> Document:
    layer = Layer(
        pixels=np.full((SIZE.h, SIZE.w), BACKGROUND_INDEX, dtype=np.uint8),
        name="L0",
    )
    return Document(
        size=SIZE, kind=PixelKind.INDEX8, layers=[layer], palette=make_palette()
    )


def make_rgba_doc(fill=BACKGROUND_COLOR) -> Document:
    layer = Layer(
        pixels=np.full((SIZE.h, SIZE.w, 4), fill, dtype=np.uint8), name="L0"
    )
    return Document(size=SIZE, kind=PixelKind.RGBA8, layers=[layer])


class Recorder:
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


def brush(**options) -> BrushTool:
    """A Brush with `options` set. Smoothing is 0 unless given, so a stroke
    with a pointer tests the path it names rather than the smoother."""
    options.setdefault("smoothing", 0)
    tool = BrushTool()
    for name, value in options.items():
        tool.set_option(name, value)
    return tool


def stroke(tool, ctx, points):
    """Press, move through the rest, release: one whole gesture."""
    first, *rest = points
    tool.on_press(ctx, *first)
    for point in rest:
        tool.on_move(ctx, *point)
    tool.on_release(ctx, *points[-1])


def test_the_fixtures_are_not_hollow():
    assert PAINT_INDEX not in (0, BACKGROUND_INDEX, TRANSPARENT_INDEX)
    assert PAINT_COLOR != BACKGROUND_COLOR
    assert SECONDARY_INDEX not in (
        0,
        BACKGROUND_INDEX,
        TRANSPARENT_INDEX,
        PAINT_INDEX,
    )
    assert SECONDARY_COLOR not in (BACKGROUND_COLOR, PAINT_COLOR)


def test_a_secondary_drag_stamps_the_secondary_value():
    """The Brush overrides `_stamp` rather than `_paint`, so it takes the
    value it is handed: this pins that the value handed to it is the one the
    button asked for, on the indexed path where a dab writes it outright."""
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    tool = brush(size=5, edge="stipple", hardness=100)
    tool.on_press(ctx, 20, 20, MOD_SECONDARY)
    tool.on_move(ctx, 26, 20, MOD_SECONDARY)
    tool.on_release(ctx, 26, 20, MOD_SECONDARY)

    painted = doc.layers[0].pixels
    assert (painted == SECONDARY_INDEX).any()
    assert not (painted == PAINT_INDEX).any()


# ----------------------------------------------------------------------
# Schema
# ----------------------------------------------------------------------


def test_the_brush_declares_size_tip_hardness_antialias_edge_blend_spacing_and_smoothing():
    schema = {option.name: option for option in BrushTool().options_schema()}
    assert set(schema) == {
        "size",
        "tip",
        "hardness",
        "antialias",
        "edge",
        "blend",
        "spacing",
        "smoothing",
    }
    assert all(option.is_built for option in schema.values())
    assert MIN_SIZE <= schema["size"].default <= MAX_SIZE
    assert schema["tip"].default == "round"
    assert schema["hardness"].default == 75
    assert schema["antialias"].default is False
    assert schema["edge"].default == "smooth"
    assert schema["blend"].default == "normal"
    assert schema["spacing"].default == 1
    assert schema["smoothing"].default == 4


def test_antialias_sits_between_hardness_and_edge():
    """Strip order carries meaning here: `antialias` decides whether the rim
    has a fraction at all, and `edge` decides how that fraction is painted, so
    the gate reads before the thing it gates."""
    order = [option.name for option in BrushTool().options_schema()]
    assert order.index("hardness") < order.index("antialias") < order.index("edge")


def test_antialias_is_off_by_default():
    """First run has to behave exactly as the build before it did: this
    editor's asset class is hard-edged pixel art."""
    assert BrushTool().option("antialias") is False


def test_the_brush_opens_visibly_different_from_the_pencil():
    """A tool named for softness that opens indistinguishable from the Pencil
    is a tool nobody can tell apart from the Pencil."""
    assert BrushTool().option("hardness") < 100
    assert BrushTool().option("size") > PencilTool().option("size")


def test_a_stored_size_of_one_is_kept_as_a_single_pixel():
    """Size 1 is the Pencil's single pixel, so a stored 1 stays 1 rather
    than clamping up to the three-pixel plus of size 3."""
    tool = brush()
    tool.set_option("size", 1)
    assert tool.option("size") == 1 == MIN_SIZE


# ----------------------------------------------------------------------
# Hardness 100 is the hard write, exactly
# ----------------------------------------------------------------------


@pytest.mark.parametrize("tip", TIP_SHAPES)
@pytest.mark.parametrize("maker", [make_indexed_doc, make_rgba_doc])
@pytest.mark.parametrize("size", [1, 3, 7, 17, 2, 4, 6])
def test_full_hardness_is_bit_exact_with_the_hard_write(maker, size, tip):
    """The short-circuit, asserted. Note this passes whether or not the falloff
    works. It is the hardness-99 and hardness-50 tests below that discriminate.

    Anti-aliasing off, which is the default: with it on a larger Brush
    deliberately differs from the hard write, as the pair below asserts.

    Per tip and at even sizes as well as odd, as a regression guard with no
    control of their own: both sides take StrokeTool's disc write. Size 1
    keeps the real Pencil comparison; larger dabs use an independent schema.
    The soft Square leg in `test_tools.py` catches coverage ignoring the tip.
    """
    points = [(6, 6), (20, 14), (30, 30)]

    brush_doc = maker()
    brush_ctx, _ = context_for(brush_doc)
    stroke(brush(size=size, tip=tip, hardness=100, spacing=2), brush_ctx, points)

    reference_doc = maker()
    reference_ctx, _ = context_for(reference_doc)
    reference = sized_hard_stroke(size)
    reference.set_option("tip", tip)
    reference.set_option("spacing", 2)
    stroke(reference, reference_ctx, points)

    assert np.array_equal(brush_doc.layers[0].pixels, reference_doc.layers[0].pixels)


def test_full_hardness_allocates_no_coverage_buffer():
    doc = make_rgba_doc()
    ctx, _ = context_for(doc)
    tool = brush(size=11, hardness=100)
    tool.on_press(ctx, 20, 20)
    assert tool._coverage is None
    tool.on_release(ctx, 20, 20)


# ----------------------------------------------------------------------
# Size 1: one pixel, keeping what the Pencil cannot do there
# ----------------------------------------------------------------------


def _changed(doc, before) -> np.ndarray:
    differs = doc.layers[0].pixels != before
    return differs if differs.ndim == 2 else differs.any(axis=2)


SMALL_DAB_STORED = [
    {"hardness": 75},
    {"hardness": 40},
    {"hardness": 100, "antialias": True},
    {"hardness": 30, "antialias": True},
]


# An anti-aliased dab has a rim at every size, so those are filtered out here, not skipped.
@pytest.mark.parametrize(
    "stored, size",
    [
        (stored, size)
        for size in (1, 2)
        for stored in SMALL_DAB_STORED
        if not stored.get("antialias")
    ],
    ids=str,
)
def test_a_small_dab_is_the_hard_writes_block_with_no_buffer(stored, size):
    """Whatever Hardness is stored, a 1x1 or 2x2 dab without Anti-alias has
    no edge, so an opaque Normal dab keeps the disc write and allocates no
    whole-document buffer, and paints the solid block. The pixels alone
    cannot tell, since those kernels are 1.0 at every hardness: the buffer is
    what this checks. Control: leave `_hardness()` on the stored value (soft
    settings allocate, red). Anti-aliased sizes 1 and 2 are tested below."""
    doc = make_rgba_doc()
    ctx, _ = context_for(doc)
    before = doc.layers[0].pixels.copy()
    tool = brush(size=size, **stored)
    assert tool._needs_coverage(doc.layers[0], PAINT_COLOR) is False
    tool.on_press(ctx, 20, 20)
    assert tool._coverage is None
    tool.on_release(ctx, 20, 20)

    reference_doc = make_rgba_doc()
    reference_ctx, _ = context_for(reference_doc)
    stroke(sized_hard_stroke(size), reference_ctx, [(20, 20)])
    assert np.array_equal(doc.layers[0].pixels, reference_doc.layers[0].pixels)
    changed = _changed(doc, before)
    assert int(changed.sum()) == size * size
    assert changed[21 - size : 21, 21 - size : 21].all()
    assert (doc.layers[0].pixels[changed] == PAINT_COLOR).all()


def sized_hard_stroke(size: int) -> PencilTool | HardStrokeReference:
    tool = PencilTool() if size == 1 else HardStrokeReference()
    tool.set_option("size", size)
    return tool


def test_a_size_one_multiply_dab_blends_one_pixel():
    """What the Pencil cannot do at one pixel: blend. Exactly one pixel
    changes, to the Multiply of the colour over it, not the colour itself."""
    doc = make_rgba_doc()
    ctx, _ = context_for(doc)
    before = doc.layers[0].pixels.copy()
    stroke(brush(size=1, blend=BlendMode.MULTIPLY.value), ctx, [(20, 20)])
    changed = _changed(doc, before)
    assert int(changed.sum()) == 1 and changed[20, 20]
    expected = composite_blend(
        before[20:21, 20:21], PAINT_COLOR, np.ones((1, 1), np.float32), BlendMode.MULTIPLY
    )[0, 0]
    np.testing.assert_array_equal(doc.layers[0].pixels[20, 20], expected)
    assert tuple(expected) != PAINT_COLOR


def test_a_translucent_size_one_stroke_composites_each_pixel_once():
    """A translucent colour crossing its own pixel twice blends it once, from
    the stroke's `before`, where the Pencil would write the colour verbatim."""
    colour = (12, 200, 90, 128)
    doc = make_rgba_doc()
    ctx, _ = context_for(doc)
    ctx.primary_color = colour
    before = doc.layers[0].pixels.copy()
    stroke(brush(size=1), ctx, [(20, 20), (21, 20), (20, 20)])
    once = composite_over(before[20:21, 20:22], colour, np.ones((1, 2), np.float32))
    np.testing.assert_array_equal(doc.layers[0].pixels[20:21, 20:22], once)
    assert int(_changed(doc, before).sum()) == 2


# ----------------------------------------------------------------------
# A translucent colour blends at hardness 100, as it does at 99
# ----------------------------------------------------------------------

#: Half alpha, so a blend and an overwrite disagree about every covered pixel
#: of an opaque background: the overwrite leaves alpha 128, the blend 255.
TRANSLUCENT_COLOR = (12, 200, 90, 128)


def translucent_context(doc: Document, button: int) -> ToolContext:
    """`context_for`, with the pressed button's colour made translucent and
    the other button's left opaque, so latching the wrong one is visible."""
    ctx, _ = context_for(doc)
    if button & MOD_SECONDARY:
        ctx.secondary_color = TRANSLUCENT_COLOR
    else:
        ctx.primary_color = TRANSLUCENT_COLOR
    return ctx


@pytest.mark.parametrize("button", [0, MOD_SECONDARY])
def test_a_translucent_colour_at_full_hardness_blends_like_hardness_99(button):
    """Hardness 99's solid core is coverage 1.0 through `composite_over`, so
    hardness 100 must put exactly the same pixels there, not overwrite them.

    Over an opaque background: over a transparent one a blend at coverage 1.0
    and an overwrite give the same pixel, and this would pass either way.
    """
    radius, x, y = 6, 20, 20
    assert BACKGROUND_COLOR[3] == 255

    results = {}
    for hardness in (99, 100):
        doc = make_rgba_doc()
        ctx = translucent_context(doc, button)
        tool = brush(size=2 * radius + 1, hardness=hardness)
        tool.on_press(ctx, x, y, button)
        tool.on_release(ctx, x, y, button)
        results[hardness] = doc.layers[0].pixels

    core = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    core[y - radius : y + radius + 1, x - radius : x + radius + 1] = (
        dab_coverage(2 * radius + 1, 99) == 1.0
    )
    assert core.sum() > 100
    assert np.array_equal(results[100][core], results[99][core])
    # Blended over opaque red, not the colour written verbatim.
    assert (results[100][core][:, 3] == 255).all()
    assert not (results[100][core] == TRANSLUCENT_COLOR).all(axis=1).any()


def test_a_translucent_colour_takes_no_bigger_step_into_100_than_between_97_and_99():
    """Over the whole dab, rim included, not only the solid core: stepping
    hardness 97, 98, 99, 100 changes the pixels by less at each step, so 100
    is not a jump. Measured at 5, 3 and 1 levels; the overwrite this replaced
    moved the whole core by 127."""
    painted = {}
    for hardness in (97, 98, 99, 100):
        doc = make_rgba_doc()
        ctx = translucent_context(doc, 0)
        stroke(brush(size=17, hardness=hardness), ctx, [(20, 20)])
        painted[hardness] = doc.layers[0].pixels.astype(np.int16)

    def step(low, high):
        return int(np.abs(painted[high] - painted[low]).max())

    earlier = max(step(97, 98), step(98, 99))
    assert earlier > 0, "the sweep never reached the rim"
    assert step(99, 100) <= earlier


def test_a_translucent_colour_at_full_hardness_does_allocate_the_buffer():
    """The pair to the no-buffer test above: only an opaque colour may keep
    the short-circuit."""
    doc = make_rgba_doc()
    ctx = translucent_context(doc, 0)
    tool = brush(size=11, hardness=100)
    tool.on_press(ctx, 20, 20)
    assert tool._coverage is not None
    tool.on_release(ctx, 20, 20)


def test_an_opaque_secondary_keeps_the_short_circuit_under_a_translucent_primary():
    """The decision is the pressed button's colour, not the primary's."""
    doc = make_rgba_doc()
    ctx = translucent_context(doc, 0)
    tool = brush(size=11, hardness=100)
    tool.on_press(ctx, 20, 20, MOD_SECONDARY)
    assert tool._coverage is None
    tool.on_release(ctx, 20, 20, MOD_SECONDARY)


# ----------------------------------------------------------------------
# Anti-aliasing: the opposite of each of the two above, plus the rim
# ----------------------------------------------------------------------


@pytest.mark.parametrize("maker", [make_indexed_doc, make_rgba_doc])
@pytest.mark.parametrize("size", [3, 7, 17])
def test_an_antialiased_full_hardness_stroke_is_not_the_hard_writes(maker, size):
    """The pair to the bit-exactness test above. Ticking the box has to change
    what a hard stroke lays down, or the option is decorative."""
    points = [(6, 6), (20, 14), (30, 30)]

    brush_doc = maker()
    brush_ctx, _ = context_for(brush_doc)
    stroke(
        brush(size=size, hardness=100, spacing=2, antialias=True),
        brush_ctx,
        points,
    )

    reference_doc = maker()
    reference_ctx, _ = context_for(reference_doc)
    reference = sized_hard_stroke(size)
    reference.set_option("spacing", 2)
    stroke(reference, reference_ctx, points)

    assert not np.array_equal(brush_doc.layers[0].pixels, reference_doc.layers[0].pixels)


def test_an_antialiased_full_hardness_stroke_does_allocate_the_buffer():
    """The pair to the no-buffer test above: at hardness 100 with the box
    ticked the dab is fractional, so the short-circuit must not be taken."""
    doc = make_rgba_doc()
    ctx, _ = context_for(doc)
    tool = brush(size=11, hardness=100, antialias=True)
    tool.on_press(ctx, 20, 20)
    assert tool._coverage is not None
    tool.on_release(ctx, 20, 20)


@pytest.mark.parametrize("tip", [TIP_FULL_ROUND, TIP_SQUARE])
def test_a_stored_antialias_paints_no_rim_on_a_non_round_tip(tip):
    """The paint path derives what the strip shows as stored: a stored True on another
    tip is the hard mask, exactly the brush colour, with no buffer. Not taking
    the derivation would reach `dab_coverage`'s refusal and raise."""
    doc = make_rgba_doc()
    ctx, _ = context_for(doc)
    before = doc.layers[0].pixels.copy()
    tool = brush(size=7, hardness=100, antialias=True, tip=tip)
    tool.on_press(ctx, 20, 20)
    assert tool._coverage is None
    tool.on_release(ctx, 20, 20)
    changed = (doc.layers[0].pixels != before).any(axis=2)
    expected = np.zeros_like(changed)
    expected[17:24, 17:24] = dab_mask(7, tip)
    np.testing.assert_array_equal(changed, expected)
    assert (doc.layers[0].pixels[changed] == PAINT_COLOR).all()


def test_an_antialiased_hard_dab_leaves_partial_alpha_in_the_rim_ring():
    """The control for the wiring, and it fails on either half of it being
    missing: the short-circuit still being taken, or `antialias` not reaching
    `dab_coverage`. Aliased at the same settings, the same ring is all-or-nothing.
    """
    radius = 8
    soft_doc = make_rgba_doc(fill=(0, 0, 0, 0))
    soft_ctx, _ = context_for(soft_doc)
    stroke(brush(size=2 * radius + 1, hardness=100, antialias=True), soft_ctx, [(20, 20)])

    hard_doc = make_rgba_doc(fill=(0, 0, 0, 0))
    hard_ctx, _ = context_for(hard_doc)
    stroke(brush(size=2 * radius + 1, hardness=100), hard_ctx, [(20, 20)])

    soft_alpha = soft_doc.layers[0].pixels[:, :, 3]
    hard_alpha = hard_doc.layers[0].pixels[:, :, 3]
    assert set(np.unique(hard_alpha)) == {0, 255}
    assert ((soft_alpha > 0) & (soft_alpha < 255)).any()
    assert soft_alpha.max() == 255

    # The fractional pixels are the rim, not the core.
    partial = (soft_alpha > 0) & (soft_alpha < 255)
    rows, cols = np.nonzero(partial)
    distances = np.hypot(cols - 20, rows - 20)
    assert distances.min() > radius - 1.5
    assert distances.max() < radius + 1.5


@pytest.mark.parametrize("hardness", [20, 50])
def test_an_antialiased_soft_dab_is_close_to_the_aliased_one(hardness):
    """At low hardness the ramp is already below the rim window across the
    whole falloff band, so the option is nearly a no-op there. That it is
    *nearly* rather than exactly is what stops this being a claim that the
    option does nothing. Half hardness still counts as soft: measured 24 of
    255 at worst, where 75 reaches 60."""
    soft = make_rgba_doc(fill=(0, 0, 0, 0))
    stroke(
        brush(size=17, hardness=hardness, antialias=True),
        context_for(soft)[0],
        [(20, 20)],
    )
    plain = make_rgba_doc(fill=(0, 0, 0, 0))
    stroke(brush(size=17, hardness=hardness), context_for(plain)[0], [(20, 20)])

    a = soft.layers[0].pixels[:, :, 3].astype(int)
    b = plain.layers[0].pixels[:, :, 3].astype(int)
    assert np.abs(a - b).max() < 40


def antialiased_alpha(size, pointers, smoothing=4, tip=TIP_ROUND, scale=1.0, hardness=100):
    """The alpha an anti-aliased stroke along `pointers` leaves on a clear
    document, every event carrying its pointer."""
    doc = make_rgba_doc(fill=(0, 0, 0, 0))
    ctx, _ = context_for(doc)
    ctx.scale = scale
    tool = brush(size=size, hardness=hardness, antialias=True, smoothing=smoothing, tip=tip)
    first, *rest = pointers
    ctx.pointer = PointF(*first)
    tool.on_press(ctx, math.floor(first[0]), math.floor(first[1]))
    for x, y in rest:
        ctx.pointer = PointF(x, y)
        tool.on_move(ctx, math.floor(x), math.floor(y))
    tool.on_release(ctx, math.floor(pointers[-1][0]), math.floor(pointers[-1][1]))
    return doc.layers[0].pixels[:, :, 3].astype(int)


DIAGONAL = [(6.0 + i, 6.0 + i) for i in range(25)]
HORIZONTAL = [(6.0 + i, 20.0) for i in range(30)]


# Control: dropping `_antialias`'s `side == 2` clause leaves size 2 the hard
# 2x2, with no partial alpha anywhere: red.
def test_an_antialiased_size_two_stroke_is_soft_at_100_percent():
    """Size 2 has a rim with Anti-alias on. Thresholds a little under the
    probe's figures (diagonal peak 252, horizontal core rows 215 each, a click
    179, the 2x2 at 70% with a faint ring), so they test the shape rather
    than pin bytes."""
    diagonal = antialiased_alpha(2, DIAGONAL)
    assert ((diagonal > 0) & (diagonal < 255)).any()
    assert diagonal.max() >= 230
    horizontal = antialiased_alpha(2, HORIZONTAL)
    column = horizontal[:, 20]
    core = np.sort(column)[-2:]
    assert (core >= 200).all(), column.tolist()
    assert ((column > 0) & (column < 100)).sum() == 2, column.tolist()
    click = antialiased_alpha(2, [(20.0, 20.0)])
    assert 165 <= click.max() < 255


def test_an_antialiased_size_two_stroke_on_whole_pixels_is_soft_too():
    """Smoothing 0 at 100% keeps the stroke on whole pixels, where a straight
    horizontal drag sits on the corner between rows: two core rows at the
    kernel's 70% plus a faint row either side, with no hard fallback."""
    column = antialiased_alpha(2, HORIZONTAL, smoothing=0)[:, 20]
    core = np.sort(column)[-2:]
    assert (core >= 165).all() and (core < 255).all(), column.tolist()
    assert ((column > 0) & (column < 60)).sum() == 2, column.tolist()


# Control: `_antialias` back at `side == 2 or ...` leaves size 1 the hard pixel: red.
def test_an_antialiased_size_one_stroke_is_soft_on_every_tip():
    """Size 1 has a rim with Anti-alias on, on either path: a horizontal drag
    is a faint row either side of a core row well short of opaque (measured
    37, 181, 37), and a click is a dot with a faint ring. All three tips are
    the same single pixel, so they share it."""
    for smoothing in (0, 4):
        column = antialiased_alpha(1, HORIZONTAL, smoothing=smoothing)[:, 20]
        lit = column[column > 0]
        assert lit.size == 3 and lit.max() < 255 and lit.min() < 100, column.tolist()
        strokes = [
            antialiased_alpha(1, DIAGONAL, tip=tip, smoothing=smoothing) for tip in TIP_SHAPES
        ]
        for other in strokes[1:]:
            np.testing.assert_array_equal(other, strokes[0])
    click = antialiased_alpha(1, [(20.0, 20.0)])
    assert 0 < click.max() < 255 and int((click > 0).sum()) == 9


# Control: passing the stored tip at size 2 reaches `dab_coverage`'s refusal: red.
def test_every_tip_paints_the_same_antialiased_size_two_and_none_rims_above_it():
    """At size 2 the three tips are the same 2x2, so they share the Round rim.
    From size 3 Anti-alias is still Round only: Full round and Square paint
    exactly what they paint with it off. Smoothing 0, the whole-pixel path,
    since only `_stamp` reads the tip (the between-pixels kernel is Round by
    construction)."""
    strokes = [antialiased_alpha(2, DIAGONAL, tip=tip, smoothing=0) for tip in TIP_SHAPES]
    for other in strokes[1:]:
        np.testing.assert_array_equal(other, strokes[0])
    assert ((strokes[0] > 0) & (strokes[0] < 255)).any()
    for tip in (TIP_FULL_ROUND, TIP_SQUARE):
        docs = []
        for antialias in (False, True):
            doc = make_rgba_doc(fill=(0, 0, 0, 0))
            ctx, _ = context_for(doc)
            stroke(brush(size=3, hardness=100, antialias=antialias, tip=tip), ctx,
                   [(6, 6), (20, 14), (30, 30)])
            docs.append(doc.layers[0].pixels)
        np.testing.assert_array_equal(docs[0], docs[1])


# Control: the rim back at `(side - 1) / 2` measures about one pixel narrow at
# sizes 3 to 6: red.
@pytest.mark.parametrize("size", [1, 2, 3, 4, 5, 6])
def test_an_antialiased_stroke_is_as_wide_as_its_size(size):
    """Alpha summed across a straight horizontal anti-aliased drag on the
    between-pixels path, at hardness 100, is the brush size: measured 1.000 at
    size 1, 1.906 at size 2 and within 0.04 from 3 to 6. The whole-pixel path is left out on
    purpose: a size-2 drag there sits on the pixel corner and measures 1.55."""
    width = antialiased_alpha(size, HORIZONTAL)[:, 20].sum() / 255
    assert abs(width - size) < 0.15, width


def test_an_antialiased_size_two_reads_its_hardness():
    """With a rim to fade, size 2 honours Hardness as sizes 3 and up do;
    without Anti-alias it still ignores it."""
    hard = antialiased_alpha(2, [(20.0, 20.0)], hardness=100)
    soft = antialiased_alpha(2, [(20.0, 20.0)], hardness=0)
    assert soft.sum() < hard.sum()
    assert brush(size=2, hardness=0, antialias=True)._hardness() == 0
    assert brush(size=2, hardness=0)._hardness() == 100


def test_an_antialiased_size_two_indexed_stroke_stipples_its_rim():
    """On an indexed document the size-2 rim stipples: some rim pixels take
    the index and some keep the background, and no other index appears."""
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    ctx.scale = 1.0
    tool = brush(size=2, hardness=100, antialias=True, smoothing=4)
    ctx.pointer = PointF(*DIAGONAL[0])
    tool.on_press(ctx, 6, 6)
    for x, y in DIAGONAL[1:]:
        ctx.pointer = PointF(x, y)
        tool.on_move(ctx, int(x), int(y))
    tool.on_release(ctx, 30, 30)
    pixels = doc.layers[0].pixels
    assert set(np.unique(pixels)) == {BACKGROUND_INDEX, PAINT_INDEX}
    # The band either side of the diagonal holds both: a stippled rim.
    band = [pixels[y, x + 2] for y, x in zip(range(8, 28), range(8, 28))]
    band += [pixels[y + 2, x] for y, x in zip(range(8, 28), range(8, 28))]
    assert BACKGROUND_INDEX in band and PAINT_INDEX in band


def test_an_antialiased_indexed_rim_invents_no_palette_entry():
    """Available on indexed documents by decision, where the rim stipples
    through the Bayer path a soft edge already uses. The founding rule still
    holds: no colour is invented and no new index appears."""
    doc = make_indexed_doc()
    before = doc.palette.entries.copy()
    ctx, _ = context_for(doc)
    stroke(brush(size=17, hardness=100, antialias=True), ctx, [(20, 20)])

    painted = doc.layers[0].pixels
    assert np.array_equal(doc.palette.entries, before)
    assert set(np.unique(painted)) <= {BACKGROUND_INDEX, PAINT_INDEX}
    # The rim is a band, not a clean circle: both states occur at d ~ radius.
    ring = np.zeros(painted.shape, dtype=bool)
    for y in range(SIZE.h):
        for x in range(SIZE.w):
            if 7.0 < np.hypot(x - 20, y - 20) <= 9.0:
                ring[y, x] = True
    assert (painted[ring] == PAINT_INDEX).any()
    assert (painted[ring] != PAINT_INDEX).any()


def test_an_antialiased_stroke_crossing_itself_does_not_darken():
    """The `np.maximum` accumulation has to still hold now that hardness 100
    reaches the coverage buffer at all."""
    crossing = make_rgba_doc(fill=(0, 0, 0, 0))
    stroke(
        brush(size=13, hardness=100, antialias=True),
        context_for(crossing)[0],
        [(10, 10), (30, 30), (10, 10)],
    )
    once = make_rgba_doc(fill=(0, 0, 0, 0))
    stroke(
        brush(size=13, hardness=100, antialias=True),
        context_for(once)[0],
        [(10, 10), (30, 30)],
    )
    assert np.array_equal(crossing.layers[0].pixels, once.layers[0].pixels)


# ----------------------------------------------------------------------
# Between-pixel dabs, zoomed in with Anti-alias on
# ----------------------------------------------------------------------


def fine_stroke(tool, ctx, pointers, scale=4.0):
    """Press, move and release at scene `pointers`, each event carrying it as
    `ctx.pointer` at `scale` and its floored pixel as `x, y`, the way the
    canvas reports a drag."""
    ctx.scale = scale

    def at(point):
        ctx.pointer = PointF(*point)
        return math.floor(point[0]), math.floor(point[1])

    first, *rest = pointers
    tool.on_press(ctx, *at(first))
    for point in rest:
        tool.on_move(ctx, *at(point))
    tool.on_release(ctx, *at(pointers[-1]))


def counting(tool, name):
    """Wrap `tool.<name>` to count its calls, returning the counter list."""
    calls = []
    original = getattr(tool, name)

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    setattr(tool, name, counted)
    return calls


def line_metrics(alpha: np.ndarray, x0: int, x1: int) -> tuple[float, float]:
    """Ink CV (std over mean of each column's ink) and wobble (the largest
    distance of a column's coverage centroid from the straight line fitted
    through all of them, in pixels) over columns `x0..x1`."""
    columns = alpha[:, x0:x1].astype(np.float64) / 255.0
    ink = columns.sum(axis=0)
    rows = np.arange(alpha.shape[0])[:, None]
    centre = (columns * rows).sum(axis=0) / ink
    xs = np.arange(x0, x1)
    fit = np.polyval(np.polyfit(xs, centre, 1), xs)
    return float(ink.std() / ink.mean()), float(np.abs(centre - fit).max())


def zoomed_line_events(scale: int, every: int) -> list[tuple[float, float]]:
    """A slope-0.3 line from (10, 12.3) to (110, 42.3) as a 400% view reports
    it: an event every `every` screen pixels, each the scene corner of the
    screen pixel under the true path."""
    (x0, y0), (x1, y1) = (10.0, 12.3), (110.0, 42.3)
    step = every / scale
    events = []
    for i in range(int((x1 - x0) / step) + 1):
        tx = x0 + i * step
        ty = y0 + (y1 - y0) * (tx - x0) / (x1 - x0)
        sx, sy = math.floor((tx + 0.5) * scale), math.floor((ty + 0.5) * scale)
        events.append((sx / scale, sy / scale))
    return events


def wide_clear_doc() -> Document:
    size = Size(120, 60)
    pixels = np.zeros((size.h, size.w, 4), dtype=np.uint8)
    return Document(size=size, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


# Control: `BrushTool._sub_pixel` forced False puts the stroke back on whole
# pixels (wobble about 0.3 px): red.
def test_a_zoomed_in_antialiased_diagonal_is_smooth():
    """Side 3 at hardness 75 drawn at 400% with an event every 2 screen
    pixels, measured from the layer's alpha: on whole pixels its edge wobbles
    about 0.3 px off the line; between pixels under 0.07, with the ink per
    column even to within 3.5%."""
    doc = wide_clear_doc()
    ctx, _ = context_for(doc)
    tool = brush(size=3, hardness=75, antialias=True)
    fine = counting(tool, "_stamp_fine")
    fine_stroke(tool, ctx, zoomed_line_events(4, 2))
    assert fine, "the stroke never took the between-pixels path"
    cv, wobble = line_metrics(doc.layers[0].pixels[:, :, 3], 25, 95)
    assert wobble < 0.07, wobble
    assert cv < 0.035, cv


def whole_pixel_union(side, hardness, antialias, points, size) -> np.ndarray:
    """The coverage today's stroke leaves, written out: the max-union of
    `dab_coverage` quantised to bytes, stamped along `line_points` between
    the floored events."""
    union = np.zeros((size.h, size.w), dtype=np.uint8)
    kernel = np.rint(dab_coverage(side, hardness, antialias) * 255).astype(np.uint8)
    path = [points[0]]
    for a, b in zip(points, points[1:]):
        path += line_points(*a, *b)[1:]
    # Placed by the kernel's own box, wider than `side` when anti-aliased.
    box = kernel.shape[0]
    r = box // 2
    for x, y in path:
        np.maximum(union[y - r : y - r + box, x - r : x - r + box], kernel,
                   out=union[y - r : y - r + box, x - r : x - r + box])
    return union


@pytest.mark.parametrize(
    "case,smoothing",
    [
        ("no-pointer", 0),
        ("no-pointer", 4),
        ("zoom-300", 0),
        ("zoom-100", 0),
        ("antialias-off", 0),
        ("antialias-off", 4),
    ],
)
def test_a_stroke_off_the_fine_path_paints_exactly_what_it_did(case, smoothing):
    """No pointer, a zoom under 400% with Smoothing 0, or Anti-alias off:
    never a fine dab, and the pixels are the whole-pixel union of
    `dab_coverage` along Bresenham."""
    pointers = [(8.25, 9.5), (30.75, 21.0), (41.5, 12.25)]
    antialias = case != "antialias-off"
    doc = make_rgba_doc(fill=(0, 0, 0, 0))
    ctx, _ = context_for(doc)
    tool = brush(size=5, hardness=75, antialias=antialias, smoothing=smoothing)
    fine = counting(tool, "_stamp_fine")
    if case == "no-pointer":
        # At 400%, so only the missing pointer keeps the stroke off the fine path.
        ctx.scale = 4.0
        assert ctx.pointer is None
        stroke(tool, ctx, [(math.floor(x), math.floor(y)) for x, y in pointers])
    else:
        scale = {"zoom-300": 3.0, "zoom-100": 1.0}.get(case, 4.0)
        fine_stroke(tool, ctx, pointers, scale=scale)
    assert not fine
    points = [(math.floor(x), math.floor(y)) for x, y in pointers]
    union = whole_pixel_union(5, 75, antialias, points, SIZE)
    clear = np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    expected = composite_over(clear, PAINT_COLOR, union.astype(np.float32) / 255.0)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


def fine_ctx(doc: Document, recorder) -> ToolContext:
    ctx = matrix_ctx(doc, recorder)
    ctx.scale = 4.0
    return ctx


@pytest.mark.parametrize("kind", ["index8", "rgba8"])
def test_one_straight_gesture_leaves_the_same_pixels_however_it_is_split(kind):
    """A collinear gesture as 1, 3 and 17 events: every fine dab is placed
    from the segment's integer ends and the carry, so the splits agree to the
    byte."""
    start, step = (5.25, 6.5), (2.0, 0.75)
    results = []
    for ks in ([17], [5, 11, 17], list(range(1, 18))):
        doc = matrix_doc(kind)
        ctx = fine_ctx(doc, Recorder())
        tool = brush(size=5, hardness=60, antialias=True)
        fine = counting(tool, "_stamp_fine")
        pointers = [start] + [(start[0] + k * step[0], start[1] + k * step[1]) for k in ks]
        fine_stroke(tool, ctx, pointers)
        assert fine
        results.append(doc.layers[0].pixels.copy())
    assert not np.array_equal(results[0], matrix_doc(kind).layers[0].pixels)
    for other in results[1:]:
        np.testing.assert_array_equal(results[0], other)


def test_a_fine_stroke_retracing_itself_does_not_darken():
    """Out and back along a 3-4-5 line 20 px long, a whole number of steps,
    so the return leg's dabs land on the outbound ones: the crossing is the
    single pass, byte for byte."""
    out, back = (10.25, 10.25), (22.25, 26.25)
    crossing = make_rgba_doc(fill=(0, 0, 0, 0))
    tool = brush(size=13, hardness=100, antialias=True)
    fine = counting(tool, "_stamp_fine")
    fine_stroke(tool, context_for(crossing)[0], [out, back, out])
    assert fine
    once = make_rgba_doc(fill=(0, 0, 0, 0))
    fine_stroke(brush(size=13, hardness=100, antialias=True), context_for(once)[0], [out, back])
    np.testing.assert_array_equal(crossing.layers[0].pixels, once.layers[0].pixels)


def recorded_centres(tool) -> list[tuple[int, int]]:
    """Every fine dab's pointer centre, in `SUBPIXEL` units, as it is boxed."""
    centres = []
    original = tool._fine_box

    def boxed(cx, cy, side):
        centres.append((cx, cy))
        return original(cx, cy, side)

    tool._fine_box = boxed
    return centres


def test_fine_spacing_measures_straight_line_distance():
    """Spacing 4 on a 45 degree stroke: 4 px between dab centres, where
    Bresenham's counted steps put them 5.66 px apart."""
    doc = make_rgba_doc()
    ctx, _ = context_for(doc)
    tool = brush(size=5, hardness=75, antialias=True, spacing=4)
    centres = recorded_centres(tool)
    fine_stroke(tool, ctx, [(5.0, 5.0), (15.0, 15.0), (30.0, 30.0)])
    # Measured from 4.625 to 29.625 on both axes: 35.4 px, nine dabs 4 apart.
    assert len(centres) == 9
    gaps = [math.dist(a, b) / SUBPIXEL for a, b in zip(centres, centres[1:])]
    assert all(abs(gap - 4.0) < 2 / SUBPIXEL for gap in gaps), gaps


@pytest.mark.parametrize(
    "scale,expected", [(4.0, (9.625, 6.625)), (8.0, (9.5625, 6.5625))]
)
def test_the_centre_is_the_middle_of_the_screen_pixel_under_the_pointer(scale, expected):
    """The pointer is the screen pixel's top-left corner; pixel `i`'s centre
    is `i`. An odd dab is centred there and an even one half a pixel up-left,
    which is where each one's box and phase put it."""
    ctx, _ = context_for(make_rgba_doc())
    ctx.pointer, ctx.scale = PointF(10.0, 7.0), scale
    assert BrushTool._centre(ctx) == expected
    cx, cy = (round(v * SUBPIXEL) for v in expected)
    even = (expected[0] - 0.5, expected[1] - 0.5)
    for side, radius, centre in ((3, 1.0, expected), (4, 1.5, even)):
        left, top, fx, fy = BrushTool._fine_box(cx, cy, side)
        assert (left + radius + fx, top + radius + fy) == centre, side


@pytest.mark.parametrize("change", [("antialias", False), ("tip", TIP_SQUARE)])
def test_a_mid_stroke_change_off_the_rim_paints_whole_pixels_then_resumes(change):
    """Anti-alias off, or Round to Square: that segment takes today's whole-pixel
    write along Bresenham, and back on Round 7 the walk resumes from the last
    event's centre, its first dab one step from it, as after a press: no
    distance is carried over from before the whole-pixel segment."""
    doc = make_rgba_doc()
    ctx, _ = context_for(doc)
    ctx.scale = 4.0
    tool = brush(size=7, hardness=75, antialias=True)
    fine = counting(tool, "_stamp_fine")
    whole = counting(tool, "_stamp")
    centres = recorded_centres(tool)

    def move(x, y):
        ctx.pointer = PointF(x, y)
        tool.on_move(ctx, math.floor(x), math.floor(y))

    ctx.pointer = PointF(8.25, 8.5)
    tool.on_press(ctx, 8, 8)
    move(18.5, 12.25)
    assert fine and not whole
    fine.clear()
    tool.set_option(*change)
    move(30.75, 14.0)
    assert not fine
    assert len(whole) == len(line_points(18, 12, 30, 14)) - 1
    tool.set_option(*(("antialias", True) if change[0] == "antialias" else ("tip", TIP_ROUND)))
    centres.clear()
    move(40.25, 16.5)
    assert fine and len(whole) == len(line_points(18, 12, 30, 14)) - 1
    last = (round((30.75 + 0.125 - 0.5) * SUBPIXEL), round((14.0 + 0.125 - 0.5) * SUBPIXEL))
    step = tool._fine_step(tool._side())
    # Within the rounding of the dab's two coordinates.
    assert abs(math.dist(centres[0], last) - step) <= 1, (centres[0], last, step)
    tool.on_release(ctx, 40, 16)


@pytest.mark.parametrize("smoothing", [0, 4])
def test_a_fine_indexed_stroke_stipples_repeats_and_paints_only_covered_pixels(smoothing):
    """On an indexed document the fractional coverage still stipples: some
    covered pixels paint and some do not, the same gesture repeats itself
    exactly, and nothing lands where the stroke left no coverage."""
    pointers = [(6.25, 7.5), (20.75, 14.25), (36.5, 9.75)]
    runs = []
    for _ in range(2):
        doc = make_indexed_doc()
        ctx, _ = context_for(doc)
        tool = brush(size=7, hardness=50, antialias=True, smoothing=smoothing)
        covered = []
        original = tool._end_segment

        def end(layer, tool=tool, original=original, covered=covered):
            covered.append(tool._coverage.copy())
            original(layer)

        tool._end_segment = end
        fine = counting(tool, "_stamp_fine")
        fine_stroke(tool, ctx, pointers)
        assert fine
        runs.append((doc.layers[0].pixels.copy(), covered[-1]))
    (first, coverage), (second, _) = runs
    np.testing.assert_array_equal(first, second)
    painted = first == PAINT_INDEX
    assert painted.any()
    assert not painted[coverage == 0].any()
    partial = (coverage > 0) & (coverage < 255)
    assert painted[partial].any() and not painted[partial].all()


@pytest.mark.parametrize("kind", ["rect", "feather"])
def test_a_fine_stroke_paints_nothing_outside_the_selection(kind):
    doc = make_rgba_doc()
    if kind == "rect":
        doc.selection = Selection.from_rect(Rect(12, 8, 20, 18))
        outside = np.ones((SIZE.h, SIZE.w), dtype=bool)
        outside[8:26, 12:32] = False
    else:
        ramp = np.zeros((SIZE.h, SIZE.w), dtype=np.uint8)
        ramp[8:26, 12:32] = np.linspace(40, 255, 20).astype(np.uint8)[None, :]
        doc.selection = Selection.from_coverage(Rect(0, 0, SIZE.w, SIZE.h), ramp)
        outside = ramp == 0
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    tool = brush(size=9, hardness=50, antialias=True)
    fine = counting(tool, "_stamp_fine")
    fine_stroke(tool, ctx, [(4.25, 4.5), (40.75, 30.25), (6.5, 34.0)])
    assert fine
    changed = (doc.layers[0].pixels != before).any(axis=2)
    assert changed.any()
    assert not changed[outside].any()


def test_a_lattice_the_tiling_dialog_accepts_never_refuses_a_fine_press():
    """The dialog bounds with `reach()`, which cannot know the zoom of the
    next stroke, so with Anti-alias on it counts the fine box's extra pixel:
    whatever it accepts, a press at 400% paints. Among the lattices tried is
    one the whole-pixel reach would have accepted and the fine press refused."""
    straddles = 0
    for side in (2, 3, 4, 6, 9, 17):
        for interval in range(1, 9):
            for both in (False, True):
                symmetry = Symmetry(
                    horizontal=True, tile_horizontal=True, tile_vertical=both,
                    interval_horizontal=interval, interval_vertical=interval if both else None,
                )
                size = Size(24, 20)
                tool = brush(size=side, hardness=75, antialias=True)
                # The anti-aliased box is `side + 2`; the fine box a pixel wider again.
                assert tool.reach() == (side + 2) // 2 + 1
                whole = symmetry.copy_bound(size, (side + 2) // 2) <= MAX_SYMMETRY_COPIES
                accepted = symmetry.copy_bound(size, tool.reach()) <= MAX_SYMMETRY_COPIES
                straddles += whole and not accepted
                if not accepted:
                    continue
                doc = make_sized_doc("rgba", size)
                ctx, _ = context_for(doc)
                messages = []
                ctx.show_status = messages.append
                ctx.symmetry = symmetry
                ctx.pointer, ctx.scale = PointF(5.25, 6.75), 4.0
                tool.on_press(ctx, 5, 6)
                assert tool._scratch is not None and not messages, (side, interval, both)
                tool.on_release(ctx, 5, 6)
    assert straddles


# ----------------------------------------------------------------------
# Stroke smoothing
# ----------------------------------------------------------------------


# Control: smoothing 0 leaves the stroke on whole pixels (wobble about 0.32
# every 1 px, 0.43 every 2): red.
@pytest.mark.parametrize("every", [1, 2])
def test_a_smoothed_antialiased_diagonal_at_100_percent_is_smooth(every):
    """Side 3, hardness 75, Smoothing 4, drawn at 100% as whole-pixel events:
    measured from the layer's alpha, the centreline stays within 0.12 px of
    straight and the ink per column within 2%."""
    doc = wide_clear_doc()
    ctx, _ = context_for(doc)
    tool = brush(size=3, hardness=75, antialias=True, smoothing=4)
    fine = counting(tool, "_stamp_fine")
    fine_stroke(tool, ctx, zoomed_line_events(1, every), scale=1.0)
    assert fine
    cv, wobble = line_metrics(doc.layers[0].pixels[:, :, 3], 25, 95)
    assert wobble < 0.12, wobble
    assert cv < 0.02, cv


def test_a_smoothed_horizontal_gesture_leaves_the_same_pixels_however_it_is_split():
    """Diagonals are not byte-stable across splits (a 1e-6 px float
    difference can flip a 1/256 unit); an axis-aligned gesture is exact."""
    results = []
    for ks in ([30], [7, 19, 30], list(range(1, 31))):
        doc = make_rgba_doc(fill=(0, 0, 0, 0))
        ctx, _ = context_for(doc)
        tool = brush(size=5, hardness=60, antialias=True, smoothing=4)
        fine = counting(tool, "_stamp_fine")
        fine_stroke(tool, ctx, [(6.0, 12.0)] + [(6.0 + k, 12.0) for k in ks], scale=1.0)
        assert fine
        results.append(doc.layers[0].pixels.copy())
    for other in results[1:]:
        np.testing.assert_array_equal(results[0], other)


def diagonal_events(start, end, count):
    """`count` whole-pixel events from `start` to `end` at 100%."""
    return [
        (float(round(start[0] + (end[0] - start[0]) * k / count)),
         float(round(start[1] + (end[1] - start[1]) * k / count)))
        for k in range(count + 1)
    ]


# Controls, each red: `_flush_smoothed` a no-op at release (last centre about
# 4 px short), and the terminal dab skipped (short by the walk's carry).
def test_a_smoothed_stroke_ends_on_the_last_pointer_centre():
    events = diagonal_events((5, 5), (30, 17), 25)
    doc = make_rgba_doc(fill=(0, 0, 0, 0))
    ctx, _ = context_for(doc)
    tool = brush(size=5, hardness=75, antialias=True, smoothing=4)
    centres = recorded_centres(tool)
    fine_stroke(tool, ctx, events, scale=1.0)
    end = (30 * SUBPIXEL, 17 * SUBPIXEL)
    assert math.dist(centres[-1], end) <= 1, centres[-1]


# Control: `_flush_smoothed` a no-op at release puts the last centre at least
# 8 px short: red.
def test_a_smoothed_stroke_at_spacing_4_keeps_its_dabs_evenly_spaced():
    """38 px, 4k + 2: dabs at 0, 4, ... 36 along it and none at the end."""
    doc = make_rgba_doc(fill=(0, 0, 0, 0))
    ctx, _ = context_for(doc)
    tool = brush(size=5, hardness=75, antialias=True, smoothing=8, spacing=4)
    centres = recorded_centres(tool)
    fine_stroke(tool, ctx, [(5.0 + k, 10.0) for k in range(39)], scale=1.0)
    assert centres == [((5 + 4 * k) * SUBPIXEL, 10 * SUBPIXEL) for k in range(10)]


def test_a_pause_leaves_the_tail_until_the_release_which_is_one_history_item():
    doc = make_rgba_doc(fill=(0, 0, 0, 0))
    start = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    ctx.scale = 1.0
    tool = brush(size=3, hardness=100, antialias=True, smoothing=4)
    ctx.pointer = PointF(5.0, 10.0)
    tool.on_press(ctx, 5, 10)
    ctx.pointer = PointF(30.0, 10.0)
    tool.on_move(ctx, 30, 10)
    alpha = doc.layers[0].pixels[10, :, 3]
    # Painted to about 26 (4 px behind the pointer), the window not yet full.
    assert alpha[25] and not alpha[29:].any()
    tool.on_release(ctx, 30, 10)
    assert doc.layers[0].pixels[10, 29:31, 3].all()
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, start)


def test_cancel_mid_smoothed_stroke_restores_and_paints_no_tail():
    doc = make_rgba_doc(fill=(0, 0, 0, 0))
    start = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    ctx.scale = 1.0
    tool = brush(size=3, hardness=75, antialias=True, smoothing=4)
    ctx.pointer = PointF(5.0, 10.0)
    tool.on_press(ctx, 5, 10)
    ctx.pointer = PointF(30.0, 14.0)
    tool.on_move(ctx, 30, 14)
    assert not np.array_equal(doc.layers[0].pixels, start)
    tool.on_cancel(ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, start)
    tool.on_release(ctx, 30, 14)
    np.testing.assert_array_equal(doc.layers[0].pixels, start)
    assert not doc.history.undo_items()


def test_smoothing_at_400_percent_rounds_a_corner_by_a_quarter_of_its_100_percent_cut():
    """The window is screen pixels, so 1 image px at 400%: a right angle drawn
    as quarter-pixel events is cut by about 0.36 px, where 100% cuts 1.44."""
    doc = make_rgba_doc(fill=(0, 0, 0, 0))
    ctx, _ = context_for(doc)
    tool = brush(size=3, hardness=75, antialias=True, smoothing=4)
    walked = counting(tool, "_walk_path")
    path = [(10 + k / 4, 10.0) for k in range(41)] + [(20.0, 10 + k / 4) for k in range(1, 41)]
    fine_stroke(tool, ctx, path, scale=4.0)
    # The corner's centre: the pointer corner plus half a screen pixel less half a pixel.
    corner = ((20 + 0.125 - 0.5) * SUBPIXEL, (10 + 0.125 - 0.5) * SUBPIXEL)
    # The smoothed path's vertices, one per pixel of arc, one of them at the corner's.
    vertices = [v for (call,) in walked for v in call]
    cut = min(math.dist(v, corner) for v in vertices) / SUBPIXEL
    assert 0.25 < cut < 0.5, cut


def test_a_mid_smoothed_stroke_antialias_off_flushes_the_tail_on_whole_pixels_once():
    """Anti-alias off mid-drag: the pending tail is stamped on whole pixels,
    each position once, with no unpainted gap along the path; back on, the
    fine walk resumes from that event, and the release does not flush again."""
    doc = make_rgba_doc(fill=(0, 0, 0, 0))
    ctx, _ = context_for(doc)
    ctx.scale = 1.0
    tool = brush(size=7, hardness=100, antialias=True, smoothing=4)
    whole = counting(tool, "_stamp")
    fine = counting(tool, "_stamp_fine")

    def move(x, y):
        ctx.pointer = PointF(float(x), float(y))
        tool.on_move(ctx, x, y)

    ctx.pointer = PointF(4.0, 20.0)
    tool.on_press(ctx, 4, 20)
    for x in range(5, 21):
        move(x, 20)
    assert fine and not whole
    tool.set_option("antialias", False)
    move(24, 20)
    stamped = [call[1:3] for call in whole]
    assert len(stamped) == len(set(stamped)), stamped
    # The pending tail from the last emitted point (16, 4 px behind 20), then on to the event.
    assert [x for x, _ in stamped] == list(range(17, 25))
    tool.set_option("antialias", True)
    fine.clear()
    for x in range(25, 41):
        move(x, 20)
    assert fine
    tool.on_release(ctx, 40, 20)
    alpha = doc.layers[0].pixels[20, :, 3]
    # Opaque throughout: the size-1 dabs went through the stroke's buffer, so
    # a later fine dab's rim cannot lower them.
    assert (alpha[4:41] == 255).all(), alpha[4:41]


#: A buffered stroke switched mid-drag to a setting that would start on the
#: disc write, then back: (tool factory, document kind, zoom, option name,
#: start value, switched value).
SWITCHED_SEGMENT_CASES = {
    "aa-size": (
        lambda: brush(size=7, hardness=100, antialias=True), "rgba", 4.0, "size", 7, 1
    ),
    "soft-size": (lambda: brush(size=7, hardness=50), "rgba", 1.0, "size", 7, 2),
    "aa-tip": (
        lambda: brush(size=7, hardness=100, antialias=True, tip=TIP_ROUND),
        "rgba",
        4.0,
        "tip",
        TIP_ROUND,
        TIP_SQUARE,
    ),
    "eraser-indexed-size": (
        lambda: eraser_tool(size=7, hardness=50), "index8", 1.0, "size", 7, 2
    ),
}


def eraser_tool(**options) -> EraserTool:
    tool = EraserTool()
    for name, value in options.items():
        tool.set_option(name, value)
    return tool


@pytest.mark.parametrize("case", SWITCHED_SEGMENT_CASES)
def test_a_buffered_stroke_keeps_a_switched_segments_pixels_painted(case):
    """A buffered stroke keeps its buffer through a mid-drag switch to a
    setting that would start on the disc write, so a later overlapping dab's
    flush cannot rewrite the switched segment's pixels from `before`."""
    make_tool, kind, scale, name, start, switched = SWITCHED_SEGMENT_CASES[case]
    if kind == "index8":
        doc = make_indexed_doc()
    else:
        doc = make_rgba_doc(fill=(0, 0, 0, 0))
    ctx, _ = context_for(doc)
    ctx.scale = scale
    tool = make_tool()
    pixels = doc.layers[0].pixels

    def painted():
        if kind == "index8":
            return pixels == TRANSPARENT_INDEX
        return pixels[..., 3] == 255

    def move(x):
        ctx.pointer = PointF(float(x), 20.0)
        tool.on_move(ctx, x, 20)

    ctx.pointer = PointF(4.0, 20.0)
    tool.on_press(ctx, 4, 20)
    for x in range(5, 21):
        move(x)
    tool.set_option(name, switched)
    move(24)
    mask = painted()
    assert mask[:, 21:25].any()
    tool.set_option(name, start)
    for x in range(25, 41):
        move(x)
    tool.on_release(ctx, 40, 20)
    lowered = np.argwhere(mask & ~painted())
    assert not lowered.size, lowered.tolist()


def test_a_mid_stroke_size_switch_matches_the_per_dab_reference():
    """`PerDabCoverage`'s control: the reference takes the same per-stroke
    decision, so the two still agree across a 7 -> 2 -> 7 switch."""
    steps = (
        [("press", 4, 20)]
        + [("move", x, 20) for x in range(5, 21)]
        + [("option", "size", 2), ("move", 24, 20), ("option", "size", 7)]
        + [("move", x, 20) for x in range(25, 41)]
        + [("release",)]
    )
    for kind in ("rgba8", "index8"):
        new, ref = brush_pair(size=7, hardness=50)
        assert run_pair(lambda: matrix_doc(kind), matrix_ctx, new, ref, steps)


def test_a_release_after_a_whole_pixel_flush_does_not_flush_again():
    doc = make_rgba_doc(fill=(0, 0, 0, 0))
    ctx, _ = context_for(doc)
    ctx.scale = 1.0
    tool = brush(size=7, hardness=100, antialias=True, smoothing=4)
    ctx.pointer = PointF(4.0, 20.0)
    tool.on_press(ctx, 4, 20)
    ctx.pointer = PointF(20.0, 20.0)
    tool.on_move(ctx, 20, 20)
    flushes = counting(tool, "_flush_smoothed")
    tool.set_option("antialias", False)
    ctx.pointer = PointF(24.0, 20.0)
    tool.on_move(ctx, 24, 20)
    assert len(flushes) == 1
    tool.on_release(ctx, 24, 20)
    assert len(flushes) == 1
    assert len(doc.history.undo_items()) == 1


def test_the_eraser_declares_the_brushes_antialias_and_answers_from_it():
    """The Eraser inherits `_stamp`, which reads `antialias`, and declares the
    Brush's own option rather than a lookalike, so it answers from it."""
    from daubed.tools.eraser import EraserTool

    tool = EraserTool()
    assert tool.find_option("antialias") == BrushTool().find_option("antialias")
    assert tool._antialias() is False
    tool.set_option("antialias", True)
    assert tool._antialias() is True


# ----------------------------------------------------------------------
# The discriminating pair
# ----------------------------------------------------------------------


def test_hardness_99_differs_from_100_and_leaves_partial_alpha():
    """One step of hardness must be one step of behaviour, and a soft dab over
    transparency must produce alpha strictly between 0 and 255.

    This is the assertion that decides whether soft painting shipped. Reverting
    the falloff in `core/stamp.py` turns it red; that was checked, not assumed.
    """
    soft_doc = make_rgba_doc(fill=(0, 0, 0, 0))
    soft_ctx, _ = context_for(soft_doc)
    stroke(brush(size=13, hardness=99), soft_ctx, [(20, 20)])

    hard_doc = make_rgba_doc(fill=(0, 0, 0, 0))
    hard_ctx, _ = context_for(hard_doc)
    stroke(brush(size=13, hardness=100), hard_ctx, [(20, 20)])

    assert not np.array_equal(soft_doc.layers[0].pixels, hard_doc.layers[0].pixels)
    alpha = soft_doc.layers[0].pixels[:, :, 3]
    assert alpha.max() == 255
    assert ((alpha > 0) & (alpha < 255)).any()


def test_a_stipple_at_half_hardness_is_ragged_and_repeatable():
    """Indexed: the rim must hold both painted and unpainted pixels inside the
    disc, and the identical stroke must reproduce the identical pattern, which
    is what a document-anchored Bayer matrix buys and a dab-anchored one would
    not."""
    first = make_indexed_doc()
    first_ctx, _ = context_for(first)
    stroke(brush(size=17, hardness=50), first_ctx, [(20, 20)])

    pixels = first.layers[0].pixels
    painted = pixels == PAINT_INDEX
    assert painted.any()
    # Inside the disc but off the solid core: both states must occur there.
    rim = np.zeros_like(painted)
    for y in range(SIZE.h):
        for x in range(SIZE.w):
            distance = np.hypot(x - 20, y - 20)
            if 4.5 < distance <= 8.0:
                rim[y, x] = True
    assert painted[rim].any()
    assert (~painted[rim]).any()

    second = make_indexed_doc()
    second_ctx, _ = context_for(second)
    stroke(brush(size=17, hardness=50), second_ctx, [(20, 20)])
    assert np.array_equal(first.layers[0].pixels, second.layers[0].pixels)


def test_a_soft_indexed_stroke_invents_no_palette_entry():
    """The founding rule, on the tool most likely to break it."""
    doc = make_indexed_doc()
    before = doc.palette.entries.copy()
    ctx, _ = context_for(doc)
    stroke(brush(size=15, hardness=20), ctx, [(15, 15), (30, 25)])
    assert np.array_equal(doc.palette.entries, before)
    assert set(np.unique(doc.layers[0].pixels)) <= {BACKGROUND_INDEX, PAINT_INDEX}


# ----------------------------------------------------------------------
# Stroke-level behaviour
# ----------------------------------------------------------------------


def test_a_slow_and_a_fast_stroke_leave_the_same_marks():
    """The coverage buffer, like the spacing counter, must not restart per
    mouse event."""
    slow_doc = make_rgba_doc(fill=(0, 0, 0, 0))
    slow_ctx, _ = context_for(slow_doc)
    slow = brush(size=9, hardness=40, spacing=3)
    slow.on_press(slow_ctx, 6, 20)
    for x in range(7, 41):
        slow.on_move(slow_ctx, x, 20)
    slow.on_release(slow_ctx, 40, 20)

    fast_doc = make_rgba_doc(fill=(0, 0, 0, 0))
    fast_ctx, _ = context_for(fast_doc)
    fast = brush(size=9, hardness=40, spacing=3)
    fast.on_press(fast_ctx, 6, 20)
    fast.on_move(fast_ctx, 22, 20)
    fast.on_move(fast_ctx, 40, 20)
    fast.on_release(fast_ctx, 40, 20)

    assert np.array_equal(slow_doc.layers[0].pixels, fast_doc.layers[0].pixels)


def test_overlapping_dabs_within_one_stroke_do_not_darken():
    """Accumulating by maximum rather than by adding, asserted where adding
    would show: a stroke crossing itself."""
    doc = make_rgba_doc(fill=(0, 0, 0, 0))
    ctx, _ = context_for(doc)
    stroke(brush(size=13, hardness=30), ctx, [(20, 10), (20, 30), (20, 10)])
    crossing = doc.layers[0].pixels[20, 20]

    once = make_rgba_doc(fill=(0, 0, 0, 0))
    once_ctx, _ = context_for(once)
    stroke(brush(size=13, hardness=30), once_ctx, [(20, 10), (20, 30)])
    assert np.array_equal(crossing, once.layers[0].pixels[20, 20])


def test_two_strokes_in_a_row_do_not_share_coverage():
    """Left behind, stroke two inherits stroke one and the symptom reads as
    "the brush remembers where I painted"."""
    shared_doc = make_rgba_doc(fill=(0, 0, 0, 0))
    shared_ctx, _ = context_for(shared_doc)
    tool = brush(size=11, hardness=30)
    stroke(tool, shared_ctx, [(12, 12)])
    assert tool._coverage is None
    stroke(tool, shared_ctx, [(34, 28)])

    fresh_doc = make_rgba_doc(fill=(0, 0, 0, 0))
    fresh_ctx, _ = context_for(fresh_doc)
    stroke(brush(size=11, hardness=30), fresh_ctx, [(12, 12)])
    stroke(brush(size=11, hardness=30), fresh_ctx, [(34, 28)])

    assert np.array_equal(shared_doc.layers[0].pixels, fresh_doc.layers[0].pixels)


def test_a_soft_stroke_is_one_history_item():
    doc = make_rgba_doc()
    ctx, _ = context_for(doc)
    stroke(brush(size=9, hardness=50), ctx, [(10, 10), (20, 20), (30, 25)])
    assert len(doc.history.undo_items()) == 1


def test_cancel_puts_a_soft_stroke_back():
    doc = make_rgba_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    tool = brush(size=11, hardness=40)
    tool.on_press(ctx, 20, 20)
    tool.on_move(ctx, 25, 22)
    tool.on_cancel(ctx)
    assert np.array_equal(doc.layers[0].pixels, before)
    assert not doc.history.undo_items()


def test_a_selection_clips_a_soft_dab():
    """Through `clip_coverage`, so a partly clipped dab stays soft rather than
    turning into a hard edge at the selection boundary."""
    doc = make_rgba_doc(fill=(0, 0, 0, 0))
    mask = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    mask[:, :20] = True
    doc.selection = Selection(bounds=Rect(0, 0, SIZE.w, SIZE.h), packed=pack_mask(mask))
    ctx, _ = context_for(doc)
    stroke(brush(size=17, hardness=30), ctx, [(20, 20)])
    alpha = doc.layers[0].pixels[:, :, 3]
    assert alpha[:, 20:].max() == 0
    assert alpha[:, :20].max() > 0
    assert ((alpha > 0) & (alpha < 255)).any()


def test_a_dab_entirely_outside_the_document_paints_nothing():
    doc = make_rgba_doc()
    before = doc.layers[0].pixels.copy()
    ctx, recorder = context_for(doc)
    stroke(brush(size=7, hardness=50), ctx, [(-40, -40)])
    assert np.array_equal(doc.layers[0].pixels, before)
    assert recorder.calls == []


# ----------------------------------------------------------------------
# What the document does to the options
# ----------------------------------------------------------------------


def test_an_indexed_document_forces_the_stipple_without_rewriting_the_choice():
    """Derived, not enforced on the way in: opening an indexed file must not
    silently rewrite a truecolour preference."""
    tool = brush(edge="smooth")
    indexed = make_indexed_doc()
    assert tool.effective_edge(indexed) == "stipple"
    assert tool.option("edge") == "smooth"
    assert tool.effective_edge(make_rgba_doc()) == "smooth"
    assert tool.effective_edge(None) == "smooth"


def test_option_state_reports_the_display_value_not_the_stored_one():
    """The widget-lies seam: a greyed combo showing Smooth while the paint path
    stipples is the failure this hook exists to make impossible."""
    tool = brush(edge="smooth")
    forced = tool.option_state("edge", make_indexed_doc())
    assert forced.enabled is False
    assert forced.value == "stipple"
    assert forced.reason == INDEXED_FORCES_STIPPLE

    free = tool.option_state("edge", make_rgba_doc())
    assert free.enabled is True
    assert free.value == "smooth"
    assert free.reason == ""


def test_edge_greys_on_an_indexed_document_with_stipple_stored():
    """Forced equals stored here, and a live combo would offer a Smooth that
    stores and then snaps straight back to Stipple."""
    tool = brush(edge="stipple")
    forced = tool.option_state("edge", make_indexed_doc())
    assert forced.enabled is False
    assert forced.value == "stipple"
    assert forced.reason == INDEXED_FORCES_STIPPLE

    free = tool.option_state("edge", make_rgba_doc())
    assert free.enabled is True
    assert free.value == "stipple"
    assert free.reason == ""


def test_a_stipple_chosen_on_a_truecolour_document_is_honoured():
    """Stipple is an option, not only an indexed fallback."""
    doc = make_rgba_doc(fill=(0, 0, 0, 0))
    ctx, _ = context_for(doc)
    stroke(brush(size=15, hardness=40, edge="stipple"), ctx, [(20, 20)])
    alpha = doc.layers[0].pixels[:, :, 3]
    # A stipple writes the colour outright or not at all, never a fraction.
    assert set(np.unique(alpha)) <= {0, 255}
    assert (alpha == 255).any()


def test_every_other_option_reports_its_stored_value():
    """Anti-alias included: it stays available on an indexed document, where
    its rim stipples, rather than greying like Edge. Blend greys there too and
    is checked in `test_paint_blend.py`."""
    tool = brush(size=19, antialias=True)
    for name in ("size", "tip", "hardness", "antialias", "spacing"):
        state = tool.option_state(name, make_indexed_doc())
        assert state.enabled is True
        assert state.value == tool.option(name)


@pytest.mark.parametrize("small", [1, 2])
@pytest.mark.parametrize("cls", [BrushTool, EraserTool], ids=lambda c: c.name)
def test_hardness_stays_live_at_sizes_one_and_two_showing_its_stored_value(cls, small):
    """A 1x1 dab has no edge to soften, and every pixel of a 2x2 one is the
    same distance from its centre, on either kind of document; the stored
    value stays editable for when the size comes back up. Edge stays live: it
    still decides a pixel a feathered selection only partly covers."""
    tool = cls()
    tool.set_option("hardness", 40)
    tool.set_option("size", 3)
    for document in (None, make_rgba_doc(), make_indexed_doc()):
        assert tool.option_state("hardness", document) == OptionState(True, 40)
    tool.set_option("size", small)
    for document in (None, make_rgba_doc(), make_indexed_doc()):
        state = tool.option_state("hardness", document)
        assert state == OptionState(True, 40)
    assert tool.option("hardness") == 40
    assert tool.option_state("edge", make_rgba_doc()).enabled is True


@pytest.mark.parametrize("size", [1, 2, 3, 7])
@pytest.mark.parametrize("tip", TIP_SHAPES)
def test_antialias_stays_live_showing_the_stored_value_at_every_tip_and_size(tip, size):
    """Neither size nor tip greys Anti-alias: the paint path derives what it
    uses (no rim off Round, none at sizes 1 and 2), and the strip shows what
    is stored so it can be set before it applies."""
    for stored in (True, False):
        tool = brush(size=size, antialias=stored, tip=tip)
        for document in (None, make_rgba_doc(), make_indexed_doc()):
            assert tool.option_state("antialias", document) == OptionState(True, stored)


# ----------------------------------------------------------------------
# One write per tile per segment, against the per-dab reference
# ----------------------------------------------------------------------

#: A document spanning several real 128-pixel tiles, with partial ones at the
#: right and bottom edges.
LARGE_MATRIX_SIZE = Size(300, 200)


def matrix_doc(kind: str, size: Size = SIZE, selection: str = "none") -> Document:
    """Noisy pixels rather than a flat fill, so a composite over the wrong
    `before` shows, and on indexed every palette entry occurs, the transparent
    index (5, not 0) among them."""
    rng = np.random.default_rng(11)
    if kind == "index8":
        pixels = rng.integers(0, 8, (size.h, size.w), dtype=np.uint8)
        layer = Layer(pixels=pixels, name="L0")
        doc = Document(
            size=size, kind=PixelKind.INDEX8, layers=[layer], palette=make_palette()
        )
    else:
        pixels = rng.integers(0, 256, (size.h, size.w, 4), dtype=np.uint8)
        pixels[::3, :, 3] = 255
        pixels[1::7, :, 3] = 0
        doc = Document(size=size, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])
    doc.selection = make_selection(selection, size.w, size.h)
    return doc


def matrix_ctx(doc: Document, recorder) -> ToolContext:
    return ToolContext(
        document=doc,
        invalidate=recorder,
        palette_index=PAINT_INDEX,
        primary_color=PAINT_COLOR,
        secondary_index=SECONDARY_INDEX,
        secondary_color=SECONDARY_COLOR,
    )


def brush_pair(**options) -> tuple[BrushTool, BrushTool]:
    options.setdefault("smoothing", 0)
    new, ref = BrushTool(), PerDabBrush()
    for tool in (new, ref):
        for name, value in options.items():
            tool.set_option(name, value)
    return new, ref


#: Smooth is not offered on indexed (it is forced to Stipple), so that
#: combination would only repeat the Stipple cell.
BRUSH_CELLS = [
    cell
    for cell in itertools.product(
        ("index8", "rgba8"),
        ("smooth", "stipple"),
        (False, True),
        (0, 75),
        SELECTIONS,
        PATHS,
        TIERS,
    )
    if not (cell[0] == "index8" and cell[1] == "smooth")
]


@pytest.mark.parametrize(
    "kind,edge,antialias,hardness,selection,path,tier", BRUSH_CELLS
)
def test_the_batched_brush_matches_the_per_dab_reference(
    monkeypatch, kind, edge, antialias, hardness, selection, path, tier
):
    """Equal pixels after every event and an equal history item after
    release. The colour-change path is the one that needs the flush to write
    the union of the squares rather than their bounding box."""
    apply_tier(monkeypatch, tier)
    new, ref = brush_pair(size=11, hardness=hardness, antialias=antialias, edge=edge)
    changed = run_pair(
        lambda: matrix_doc(kind, selection=selection),
        matrix_ctx,
        new,
        ref,
        gesture(path, SIZE.w, SIZE.h),
    )
    assert changed


#: The anti-aliased cells again, zoomed to 400% with a pointer between
#: pixels, at an odd and an even size, so every dab takes the fine path.
FINE_BRUSH_CELLS = [
    cell
    for cell in itertools.product(
        ("index8", "rgba8"),
        ("smooth", "stipple"),
        # Even 10 rather than smaller: a size-6 dab at hardness 0 along the
        # edge path never reaches the inset rectangle selection with ink.
        (11, 10),
        (0, 75),
        SELECTIONS,
        PATHS,
        TIERS,
        (0, 4),
    )
    if not (cell[0] == "index8" and cell[1] == "smooth")
    # Smoothed once, on the whole-document scratch: the smoother moves no
    # write, only where the dabs go.
    and not (cell[7] and cell[6] != "clone")
]


@pytest.mark.parametrize(
    "kind,edge,side,hardness,selection,path,tier,smoothing", FINE_BRUSH_CELLS
)
def test_the_batched_fine_brush_matches_the_per_dab_reference(
    monkeypatch, kind, edge, side, hardness, selection, path, tier, smoothing
):
    """Between-pixel dabs accumulate into the same buffer and flush through
    the same per-tile write, checked against each dab writing its whole box
    as it lands."""
    apply_tier(monkeypatch, tier)
    new, ref = brush_pair(
        size=side, hardness=hardness, antialias=True, edge=edge, smoothing=smoothing
    )
    fine = counting(new, "_stamp_fine")
    changed = run_pair(
        lambda: matrix_doc(kind, selection=selection),
        fine_ctx,
        new,
        ref,
        gesture(path, SIZE.w, SIZE.h),
        pointer=fractional_pointer,
    )
    assert changed
    assert fine


@pytest.mark.parametrize("kind", ["index8", "rgba8"])
@pytest.mark.parametrize("selection", ["none", "mask"])
@pytest.mark.parametrize("path", ["diagonal", "zigzag", "colour_change"])
def test_the_batched_brush_matches_the_reference_across_real_tiles(
    monkeypatch, kind, selection, path
):
    """The production tile size, on a document several tiles across."""
    apply_tier(monkeypatch, "tile128")
    size = LARGE_MATRIX_SIZE
    new, ref = brush_pair(size=25, hardness=75)
    changed = run_pair(
        lambda: matrix_doc(kind, size, selection),
        matrix_ctx,
        new,
        ref,
        gesture(path, size.w, size.h),
    )
    assert changed


def test_a_segment_composites_once_per_tile_not_once_per_dab(monkeypatch):
    """The point of the batching, counted rather than timed: the per-dab write
    called `composite_over` once per dab (now reached through `paint_composite`)."""
    apply_tier(monkeypatch, "tile16")
    calls = []
    real = brush_module.paint_composite

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(brush_module, "paint_composite", counting)
    doc = make_rgba_doc()
    ctx, _ = context_for(doc)
    radius, start, end = 4, (5, 5), (40, 30)
    tool = brush(size=2 * radius + 1, hardness=50)
    tool.on_press(ctx, *start)
    calls.clear()
    tool.on_move(ctx, *end)

    dabs = line_points(*start, *end)[1:]
    tiles = set()
    for x, y in dabs:
        x0, y0 = max(0, x - radius), max(0, y - radius)
        x1, y1 = min(SIZE.w - 1, x + radius), min(SIZE.h - 1, y + radius)
        for row in range(y0 // 16, y1 // 16 + 1):
            for col in range(x0 // 16, x1 // 16 + 1):
                tiles.add((row, col))
    assert 1 <= len(tiles) < len(dabs)
    assert len(calls) == len(tiles)
    tool.on_release(ctx, *end)


@pytest.mark.parametrize("tier", TIERS)
def test_a_segments_ink_lands_before_the_touch_and_the_invalidate(monkeypatch, tier):
    """The hard rule, for a write that is now deferred to the end of the
    segment: the touch and the invalidate must both see the finished ink, or
    the compositor acknowledges a revision the layer then moves past."""
    apply_tier(monkeypatch, tier)
    doc = make_rgba_doc()
    layer = doc.layers[0]
    seen = []
    real_touch = layer.touch

    def touch(rect=None):
        seen.append(("touch", layer.pixels.copy(), None))
        real_touch(rect)

    def invalidate(rect, target=None):
        seen.append(("invalidate", layer.pixels.copy(), layer.revision))

    monkeypatch.setattr(layer, "touch", touch)
    ctx = ToolContext(
        document=doc,
        invalidate=invalidate,
        palette_index=PAINT_INDEX,
        primary_color=PAINT_COLOR,
    )
    tool = brush(size=11, hardness=50)
    tool.on_press(ctx, 10, 10)
    for target in [(30, 12), (20, 30)]:
        seen.clear()
        before = layer.pixels.copy()
        tool.on_move(ctx, *target)
        assert not np.array_equal(layer.pixels, before)
        assert [event for event, _, _ in seen] == ["touch", "invalidate"]
        for _, pixels, _ in seen:
            assert np.array_equal(pixels, layer.pixels)
        assert seen[-1][2] == layer.revision
    tool.on_release(ctx, 20, 30)


# ----------------------------------------------------------------------
# Mirror painting
# ----------------------------------------------------------------------

MIRROR_SYMMETRIES = {
    "h": Symmetry(horizontal=True),
    "v": Symmetry(vertical=True),
    "both": Symmetry(horizontal=True, vertical=True),
}


def make_sized_doc(kind: str, size: Size) -> Document:
    if kind == "indexed":
        pixels = np.full((size.h, size.w), BACKGROUND_INDEX, dtype=np.uint8)
        return Document(
            size=size,
            kind=PixelKind.INDEX8,
            layers=[Layer(pixels=pixels, name="L0")],
            palette=make_palette(),
        )
    pixels = np.full((size.h, size.w, 4), BACKGROUND_COLOR, dtype=np.uint8)
    return Document(size=size, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


#: Off-axis gestures in the top-left quarter, with the zoom each is drawn at:
#: quarter pixels at 400%, where no centre falls on a whole pixel, and fifths
#: at 500%, where these put every centre on one (a pointer at `k + 0.4` is a
#: screen pixel whose centre is `k + 0.5`), first along a row and a column.
FINE_MIRROR_GESTURES = {
    "quarters": (4.0, [(4.25, 6.5), (11.75, 3.25), (8.5, 10.75)]),
    "whole-pixels": (5.0, [(4.4, 6.4), (11.4, 6.4), (11.4, 10.4), (6.6, 3.2)]),
}


# Control: deriving a copy's box from `floor` of its own mirrored centre
# instead of mirroring the original's box puts each twin of a whole-pixel dab
# a pixel off: red on "whole-pixels".
@pytest.mark.parametrize("gesture", sorted(FINE_MIRROR_GESTURES))
@pytest.mark.parametrize("symmetry", sorted(MIRROR_SYMMETRIES))
@pytest.mark.parametrize("size", [Size(48, 40), Size(47, 39)], ids=["even", "odd"])
@pytest.mark.parametrize("kind", ["indexed", "rgba"])
@pytest.mark.parametrize("side", [1, 2, 3, 4, 6])
@pytest.mark.parametrize("smoothing", [0, 4])
def test_a_fine_mirrored_stroke_is_the_exact_pixel_mirror(
    smoothing, side, kind, size, symmetry, gesture
):
    """Each mirror image is the original's kernel flipped into the pixel
    mirror of its box, so the whole image is its own mirror byte for byte,
    on lines through pixel centres (odd) and between pixels (even)."""
    doc = make_sized_doc(kind, size)
    ctx, _ = context_for(doc)
    ctx.symmetry = MIRROR_SYMMETRIES[symmetry]
    tool = brush(size=side, hardness=60, antialias=True, smoothing=smoothing)
    fine = counting(tool, "_stamp_fine")
    scale, pointers = FINE_MIRROR_GESTURES[gesture]
    fine_stroke(tool, ctx, pointers, scale=scale)
    assert fine
    pixels = doc.layers[0].pixels
    assert not np.array_equal(pixels, make_sized_doc(kind, size).layers[0].pixels)
    if ctx.symmetry.horizontal:
        np.testing.assert_array_equal(pixels, np.flip(pixels, axis=1))
    if ctx.symmetry.vertical:
        np.testing.assert_array_equal(pixels, np.flip(pixels, axis=0))


#: One click per document edge and one per corner, in scene coordinates on a
#: 24x20 image: each anti-aliased box pokes out past the edge it sits on.
EDGE_DABS = [(0.25, 9.5), (23.75, 9.5), (11.5, 0.25), (11.5, 19.75), (0.5, 0.5), (23.5, 19.5)]


@pytest.mark.parametrize("symmetry", sorted(MIRROR_SYMMETRIES))
@pytest.mark.parametrize("kind", ["indexed", "rgba"])
@pytest.mark.parametrize("side", [1, 2, 3, 4])
@pytest.mark.parametrize("scale", [1.0, 4.0], ids=["whole-pixel", "fine"])
def test_an_antialiased_dab_at_every_edge_mirrors_exactly(scale, side, kind, symmetry):
    """A dab whose `side + 2` box crosses the image edge is clipped there, and
    its mirror copy is clipped at the opposite edge the same way, on both
    paths: the image stays its own mirror byte for byte."""
    size = Size(24, 20)
    doc = make_sized_doc(kind, size)
    ctx, _ = context_for(doc)
    ctx.symmetry = MIRROR_SYMMETRIES[symmetry]
    tool = brush(size=side, hardness=100, antialias=True, smoothing=0)
    fine = counting(tool, "_stamp_fine")
    for point in EDGE_DABS:
        fine_stroke(tool, ctx, [point], scale=scale)
    assert bool(fine) == (scale == 4.0)
    pixels = doc.layers[0].pixels
    assert not np.array_equal(pixels, make_sized_doc(kind, size).layers[0].pixels)
    if ctx.symmetry.horizontal:
        np.testing.assert_array_equal(pixels, np.flip(pixels, axis=1))
    if ctx.symmetry.vertical:
        np.testing.assert_array_equal(pixels, np.flip(pixels, axis=0))


@pytest.mark.parametrize("kind", ["indexed", "rgba"])
@pytest.mark.parametrize("side", [1, 2, 3, 6])
@pytest.mark.parametrize("smoothing", [0, 4])
def test_a_fine_tiled_stroke_repeats_exactly_and_wraps_at_the_edge(smoothing, side, kind):
    """Tiled every 16 pixels across a 48-wide image, a stroke crossing the
    right edge: every copy, the wrapped ones included, is the original moved
    by whole tiles, so the image is periodic to the byte."""
    size = Size(48, 20)
    doc = make_sized_doc(kind, size)
    ctx, _ = context_for(doc)
    ctx.symmetry = Symmetry(tile_horizontal=True, interval_horizontal=16)
    tool = brush(size=side, hardness=60, antialias=True, smoothing=smoothing)
    fine = counting(tool, "_stamp_fine")
    fine_stroke(tool, ctx, [(40.25, 5.5), (47.75, 9.25), (46.5, 14.75)])
    assert fine
    pixels = doc.layers[0].pixels
    assert not np.array_equal(pixels, make_sized_doc(kind, size).layers[0].pixels)
    np.testing.assert_array_equal(pixels, np.roll(pixels, 16, axis=1))


# Control: the whole-pixel reach back on `side // 2` drops the wrapped copy
# of the rim's outer ring, red on rgba (indexed never stipples that faint ring).
@pytest.mark.parametrize("kind", ["indexed", "rgba"])
@pytest.mark.parametrize("side", [1, 2, 3])
def test_a_whole_pixel_antialiased_tiled_dab_wraps_its_rim(side, kind):
    """At 100% with Smoothing 0, an anti-aliased dab by either edge of a
    48-wide image tiled every 16: its rim, a pixel past the hard box, wraps
    with it, so the image is periodic to the byte."""
    size = Size(48, 20)
    doc = make_sized_doc(kind, size)
    ctx, _ = context_for(doc)
    ctx.symmetry = Symmetry(tile_horizontal=True, interval_horizontal=16)
    tool = brush(size=side, hardness=100, antialias=True, smoothing=0)
    fine = counting(tool, "_stamp_fine")
    for point in [(1.5, 10.5), (46.4, 10.2)]:
        fine_stroke(tool, ctx, [point], scale=1.0)
    assert not fine
    pixels = doc.layers[0].pixels
    assert not np.array_equal(pixels, make_sized_doc(kind, size).layers[0].pixels)
    np.testing.assert_array_equal(pixels, np.roll(pixels, 16, axis=1))


@pytest.mark.parametrize("symmetry", sorted(MIRROR_SYMMETRIES))
@pytest.mark.parametrize("size", [Size(48, 40), Size(47, 39)], ids=["even", "odd"])
@pytest.mark.parametrize("kind", ["indexed", "rgba-stipple"])
@pytest.mark.parametrize("tier", TIERS)
def test_a_mirrored_soft_stipple_is_the_exact_mirror_of_its_twin(
    monkeypatch, tier, kind, size, symmetry
):
    """The discriminating case for the dither fold: a soft dab off the axis.
    Unfolded, the Bayer phase at a pixel and at its mirror differ, so the twin
    would dither differently and the sprite would not be symmetric. Run on
    both scratch tiers, since the stipple is written by the per-tile flush."""
    apply_tier(monkeypatch, tier)
    doc = make_sized_doc("indexed" if kind == "indexed" else "rgba", size)
    ctx, _ = context_for(doc)
    ctx.symmetry = MIRROR_SYMMETRIES[symmetry]
    tool = brush(size=9, hardness=40, edge="stipple")
    stroke(tool, ctx, [(6, 8), (12, 5), (9, 11)])

    pixels = doc.layers[0].pixels
    if pixels.ndim == 2:
        painted = pixels == PAINT_INDEX
    else:
        painted = (pixels == PAINT_COLOR).all(axis=2)
    assert painted.any()
    if ctx.symmetry.horizontal:
        assert np.array_equal(pixels, np.flip(pixels, axis=1))
    if ctx.symmetry.vertical:
        assert np.array_equal(pixels, np.flip(pixels, axis=0))
