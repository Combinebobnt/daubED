"""The Eraser: the Brush's shape, taking alpha out instead of painting colour.

**The indexed fixture puts the transparent index at 5, not 0**, and carries a
duplicate-RGB pair (indices 2 and 6, both opaque), the same discipline
`test_recolour_tool.py` states for itself: every indexed fixture elsewhere in
the suite puts the transparent index at 0, so an eraser that wrote index 0
would pass silently there.

Qt-free throughout, like `tools/` itself.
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
    PerDabEraser,
    apply_tier,
    assert_reference_mro,
    gesture,
    make_selection,
    run_pair,
)

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size, Symmetry
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.core.stamp import dab_coverage, stipple_mask
from daubed.core.transform import PointF
from daubed.io import png_chunks, png_codec, png_doc
from daubed.io.png_doc import document_from_png, document_to_png
from daubed.tools.base import MOD_SECONDARY, ToolContext
from daubed.tools.brush import INDEXED_FORCES_STIPPLE, BrushTool
from daubed.tools.eraser import NO_EMPTY_TO_ERASE_TO, EraserTool
from daubed.tools.pencil import PencilTool
from daubed.tools.stroke import disc_mask
from tests import png_fixtures
from tests.hard_stroke_reference import HardStrokeReference

SIZE = Size(48, 40)

BACKGROUND_INDEX = 1
DUP_A = 2
DUP_B = 6
TRANSPARENT_INDEX = 5
PAINT_INDEX = 7

PAINT_COLOR = (12, 200, 90, 255)
BACKGROUND_COLOR = (200, 30, 30, 255)
SECONDARY_COLOR = (240, 40, 160, 255)


def make_palette() -> Palette:
    entries = np.zeros((8, 4), dtype=np.uint8)
    for i in range(8):
        entries[i] = (i * 17, 255 - i * 11, i * 5, 255)
    entries[TRANSPARENT_INDEX, 3] = 0
    entries[DUP_B] = entries[DUP_A]
    return Palette(entries=entries, trns_length=8)


def make_indexed_doc(fill=BACKGROUND_INDEX) -> Document:
    layer = Layer(pixels=np.full((SIZE.h, SIZE.w), fill, dtype=np.uint8), name="L0")
    return Document(
        size=SIZE, kind=PixelKind.INDEX8, layers=[layer], palette=make_palette()
    )


def make_opaque_only_palette() -> Palette:
    """No entry anywhere is fully transparent: `can_add_blank_layer` is False."""
    entries = np.zeros((8, 4), dtype=np.uint8)
    for i in range(8):
        entries[i] = (i * 17, 255 - i * 11, i * 5, 255)
    return Palette(entries=entries, trns_length=8)


def make_indexed_doc_with_no_transparent_index() -> Document:
    layer = Layer(
        pixels=np.full((SIZE.h, SIZE.w), BACKGROUND_INDEX, dtype=np.uint8), name="L0"
    )
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[layer],
        palette=make_opaque_only_palette(),
    )


def make_rgba_doc(fill=BACKGROUND_COLOR) -> Document:
    layer = Layer(pixels=np.full((SIZE.h, SIZE.w, 4), fill, dtype=np.uint8), name="L0")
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
        secondary_index=PAINT_INDEX,
        secondary_color=SECONDARY_COLOR,
    )
    return ctx, recorder


def eraser(**options) -> EraserTool:
    tool = EraserTool()
    for name, value in options.items():
        tool.set_option(name, value)
    return tool


def stroke(tool, ctx, points, modifiers=0):
    """Press, move through the rest, release: one whole gesture."""
    first, *rest = points
    tool.on_press(ctx, *first, modifiers)
    for point in rest:
        tool.on_move(ctx, *point, modifiers)
    tool.on_release(ctx, *points[-1], modifiers)


def test_the_fixtures_are_not_hollow():
    palette = make_palette()
    assert TRANSPARENT_INDEX != 0
    assert not palette.opaque_lut[TRANSPARENT_INDEX]
    assert np.array_equal(palette.entries[DUP_A], palette.entries[DUP_B])
    assert palette.opaque_lut[DUP_A] and palette.opaque_lut[DUP_B]
    opaque_only = make_opaque_only_palette()
    assert opaque_only.transparent_index is None


# ----------------------------------------------------------------------
# Class attributes and schema
# ----------------------------------------------------------------------


def test_the_class_attributes_the_design_depends_on():
    assert EraserTool.name == "eraser"
    assert EraserTool.title == "Eraser"
    assert EraserTool.history_description == "Eraser"
    assert EraserTool.wants_secondary_drag is True
    # The panel's written row carries the tip; a shipped class carries none.
    assert EraserTool.status_tip == ""


def test_an_indexed_document_greys_edge_reading_stipple_with_the_reason():
    """Inherited from the Brush rather than declared here, so pinned on the
    Eraser itself: a greyed Edge must read what the erase actually does."""
    tool = eraser(edge="smooth")
    forced = tool.option_state("edge", make_indexed_doc())
    assert (forced.enabled, forced.value) == (False, "stipple")
    assert forced.reason == INDEXED_FORCES_STIPPLE
    assert tool.option("edge") == "smooth"

    free = tool.option_state("edge", make_rgba_doc())
    assert (free.enabled, free.value, free.reason) == (True, "smooth", "")


def test_the_options_are_size_tip_hardness_strength_antialias_edge_and_spacing():
    tool = EraserTool()
    schema = {option.name: option for option in tool.options_schema()}
    assert list(schema) == [
        "size", "tip", "hardness", "strength", "antialias", "edge", "spacing"
    ]
    # The Brush's own declaration: default off, same label and tooltip.
    assert schema["antialias"] == BrushTool().find_option("antialias")
    assert schema["antialias"].default is False
    assert tool.option("antialias") is False
    assert schema["size"].default == 7
    assert schema["tip"].default == "round"
    # Hardness defaults to 100, not the Brush's 75: a soft-edged eraser by
    # default is a surprise on the pixel-art asset class this program exists
    # for, and an indexed document forces Stipple regardless.
    assert schema["hardness"].default == 100
    assert schema["strength"].minimum == 1 and schema["strength"].default == 100
    assert schema["edge"].default == "smooth"
    assert schema["spacing"].default == 1


# ----------------------------------------------------------------------
# Availability
# ----------------------------------------------------------------------


def test_availability_refuses_an_indexed_palette_with_no_transparent_index():
    refusing = make_indexed_doc_with_no_transparent_index()
    availability = EraserTool.availability(refusing)
    assert availability.enabled is False
    assert availability.reason == NO_EMPTY_TO_ERASE_TO


def test_availability_allows_an_indexed_palette_that_has_one():
    assert EraserTool.availability(make_indexed_doc()).enabled is True


def test_availability_always_allows_truecolour():
    assert EraserTool.availability(make_rgba_doc()).enabled is True


def test_a_stroke_on_a_palette_with_no_transparent_index_writes_and_records_nothing():
    """The second guard, independent of the UI having greyed anything: the
    `self._empty is None` check in `_stamp`, latched from `on_press` before
    `StrokeTool.on_press` would otherwise open a scratch clone."""
    doc = make_indexed_doc_with_no_transparent_index()
    before = doc.layers[0].pixels.copy()
    ctx, recorder = context_for(doc)

    stroke(eraser(size=7), ctx, [(10, 10), (20, 10)])

    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo
    assert recorder.calls == []


# ----------------------------------------------------------------------
# Indexed: bit-exact with a hard write at hardness 100, strength 100
# ----------------------------------------------------------------------


@pytest.mark.parametrize("size", [1, 3, 7, 17, 2, 4])
def test_hard_full_strength_erase_is_bit_exact_with_a_hard_write_of_the_transparent_index(
    size,
):
    """Even sizes as well as odd, as a regression guard with no control of its
    own: both sides take the disc write. Size 1 keeps the real Pencil leg."""
    points = [(10, 10), (30, 20), (15, 30)]

    erase_doc = make_indexed_doc()
    erase_ctx, _ = context_for(erase_doc)
    stroke(eraser(size=size, hardness=100, strength=100), erase_ctx, points)

    reference_doc = make_indexed_doc()
    reference = PencilTool() if size == 1 else HardStrokeReference()
    reference.set_option("size", size)
    # A palette index, not an RGBA tuple: the hard write takes `ctx.paint_value`,
    # so the transparent index has to arrive as the primary colour.
    reference_ctx = ToolContext(
        document=reference_doc,
        invalidate=lambda *a, **k: None,
        palette_index=TRANSPARENT_INDEX,
        primary_color=PAINT_COLOR,
    )
    stroke(reference, reference_ctx, points)

    np.testing.assert_array_equal(erase_doc.layers[0].pixels, reference_doc.layers[0].pixels)


@pytest.mark.parametrize("maker", [make_indexed_doc, make_rgba_doc])
@pytest.mark.parametrize("strength", [100, 50])
def test_the_paint_colours_alpha_plays_no_part_in_an_erase(maker, strength):
    """The Brush blends a translucent colour at hardness 100 where an opaque
    one takes the disc write. The Eraser writes nothing of the paint colour, so
    its own predicate must decide, and an opaque primary must erase exactly as
    a translucent one does."""
    points = [(10, 10), (30, 20), (15, 30)]
    results = []
    for alpha in (255, 128):
        doc = maker()
        ctx, _ = context_for(doc)
        ctx.primary_color = PAINT_COLOR[:3] + (alpha,)
        stroke(eraser(size=13, hardness=100, strength=strength), ctx, points)
        results.append(doc.layers[0].pixels)
    assert not np.array_equal(results[0], maker().layers[0].pixels)
    np.testing.assert_array_equal(results[0], results[1])


# ----------------------------------------------------------------------
# Truecolour: RGB survives, only alpha moves
# ----------------------------------------------------------------------


def test_a_soft_erase_on_truecolour_lowers_alpha_and_leaves_rgb_unchanged():
    doc = make_rgba_doc()
    ctx, _ = context_for(doc)
    stroke(eraser(size=17, hardness=30, strength=100), ctx, [(24, 20)])

    pixels = doc.layers[0].pixels
    touched = pixels[:, :, 3] < 255
    assert touched.any()
    assert (pixels[:, :, 3][touched] > 0).any(), "some pixels only partly erased"
    assert np.array_equal(pixels[:, :, :3], np.full_like(pixels[:, :, :3], BACKGROUND_COLOR[:3]))


def test_a_hard_erase_on_truecolour_at_hardness_100_still_takes_the_coverage_path():
    """`_needs_coverage`'s truecolour clause: RGB surviving under a zeroed
    alpha is only possible through `composite_erase`, which only the
    coverage path calls. Revert the clause back to hardness-alone and this
    goes red, because the base Brush short-circuit writes the whole pixel."""
    doc = make_rgba_doc()
    ctx, _ = context_for(doc)
    stroke(eraser(size=13, hardness=100, strength=100), ctx, [(24, 20)])

    pixels = doc.layers[0].pixels
    erased = pixels[:, :, 3] == 0
    assert erased.any()
    survived_rgb = pixels[:, :, :3][erased]
    background_rgb = np.array(BACKGROUND_COLOR[:3], dtype=np.uint8)
    assert np.array_equal(survived_rgb, np.broadcast_to(background_rgb, survived_rgb.shape))


def test_the_default_options_erase_a_hard_disc_with_no_dither_on_truecolour():
    """Hardness 100, strength 100 and a Smooth edge: every pixel of the
    hard disc goes fully transparent and nothing else moves, so there is
    neither a soft rim nor a dithered hole."""
    radius, press = 3, (24, 20)
    doc = make_rgba_doc()
    ctx, _ = context_for(doc)
    tool = eraser()
    assert tool.option("size") == 2 * radius + 1

    stroke(tool, ctx, [press])

    disc = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    x, y = press
    disc[y - radius : y + radius + 1, x - radius : x + radius + 1] = disc_mask(radius)
    alpha = doc.layers[0].pixels[:, :, 3]
    np.testing.assert_array_equal(alpha == 0, disc)
    assert (alpha[~disc] == 255).all()


def test_stipple_edge_on_truecolour_leaves_rgb_byte_identical_under_the_holes():
    """The `_write` three-way split's own positive control. Collapsing the
    `elif stipple` branch back to the Brush's `region[painted] = value`
    writes `(0, 0, 0, 0)` into every dithered hole, which is transparent
    *black*: this fixture's background is not black, so that regression
    would show up as zeroed RGB where the dither pattern says a pixel
    survived."""
    doc = make_rgba_doc()
    ctx, _ = context_for(doc)
    radius, hardness, strength = 8, 50, 100
    press = (20, 16)

    tool = eraser(size=2 * radius + 1, hardness=hardness, edge="stipple", strength=strength)
    stroke(tool, ctx, [press])

    kernel = dab_coverage(2 * radius + 1, hardness) * (strength / 100.0)
    origin_x, origin_y = press[0] - radius, press[1] - radius
    expected_painted = stipple_mask(kernel, origin_x, origin_y)

    window = doc.layers[0].pixels[
        origin_y : origin_y + kernel.shape[0], origin_x : origin_x + kernel.shape[1]
    ]
    rgb = window[:, :, :3]
    background_rgb = np.array(BACKGROUND_COLOR[:3], dtype=np.uint8)
    # Every pixel keeps its RGB, painted or not: only alpha ever moves here.
    assert np.all(rgb == background_rgb)
    assert np.array_equal(window[:, :, 3] == 0, expected_painted)
    assert expected_painted.any() and not expected_painted.all()


# ----------------------------------------------------------------------
# Strength
# ----------------------------------------------------------------------


def test_strength_50_halves_alpha_on_truecolour_and_a_second_stroke_halves_it_again():
    doc = make_rgba_doc()
    ctx, _ = context_for(doc)
    point = (20, 16)

    # A stroke that crosses itself: pressing and moving back over the same
    # spot must not go past the stroke's own strength cap.
    stroke(eraser(size=11, hardness=100, strength=50), ctx, [point, (22, 16), point])
    once = int(doc.layers[0].pixels[16, 20, 3])
    assert once == pytest.approx(127, abs=1)

    stroke(eraser(size=11, hardness=100, strength=50), ctx, [point])
    twice = int(doc.layers[0].pixels[16, 20, 3])
    assert twice < once
    assert twice == pytest.approx(once * 0.5, abs=1)


def test_strength_50_on_indexed_thins_the_stipple_rather_than_doing_nothing():
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    radius, strength = 8, 50
    press = (20, 16)

    stroke(eraser(size=2 * radius + 1, hardness=100, strength=strength), ctx, [press])

    kernel = dab_coverage(2 * radius + 1, 100) * (strength / 100.0)
    origin_x, origin_y = press[0] - radius, press[1] - radius
    expected_painted = stipple_mask(kernel, origin_x, origin_y)

    window = doc.layers[0].pixels[
        origin_y : origin_y + kernel.shape[0], origin_x : origin_x + kernel.shape[1]
    ]
    assert np.array_equal(window == TRANSPARENT_INDEX, expected_painted)
    assert np.all(window[~expected_painted] == BACKGROUND_INDEX)
    assert expected_painted.any() and not expected_painted.all()


# ----------------------------------------------------------------------
# Size 1: one pixel
# ----------------------------------------------------------------------


def test_a_size_one_erase_takes_out_exactly_one_truecolour_pixel():
    doc = make_rgba_doc()
    ctx, _ = context_for(doc)
    before = doc.layers[0].pixels.copy()
    stroke(eraser(size=1), ctx, [(20, 16)])
    after = doc.layers[0].pixels
    changed = (after != before).any(axis=2)
    assert int(changed.sum()) == 1 and changed[16, 20]
    assert after[16, 20, 3] == 0
    np.testing.assert_array_equal(after[16, 20, :3], before[16, 20, :3])


def test_a_size_one_indexed_erase_writes_the_transparent_index_with_no_buffer():
    """Hardness 50 stored, but a 1x1 dab has no edge, so the indexed erase
    keeps the disc write of the transparent index (5 here, not 0) rather than
    allocating a buffer to stipple a single fully covered pixel."""
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    before = doc.layers[0].pixels.copy()
    tool = eraser(size=1, hardness=50)
    tool.on_press(ctx, 20, 16)
    assert tool._coverage is None
    tool.on_release(ctx, 20, 16)
    after = doc.layers[0].pixels
    assert int((after != before).sum()) == 1
    assert after[16, 20] == TRANSPARENT_INDEX


# ----------------------------------------------------------------------
# Anti-alias: the Brush's option, erasing
# ----------------------------------------------------------------------


def fine_erase(tool, ctx, pointers, scale=4.0):
    """A stroke whose every event carries its scene pointer, as the canvas
    sends one, so an anti-aliased dab can sit between pixels."""
    ctx.scale = scale

    def at(point):
        ctx.pointer = PointF(*point)
        return math.floor(point[0]), math.floor(point[1])

    first, *rest = pointers
    tool.on_press(ctx, *at(first))
    for point in rest:
        tool.on_move(ctx, *at(point))
    tool.on_release(ctx, *at(pointers[-1]))


# Control: `_antialias` overridden back to False leaves the rim all-or-nothing: red.
def test_an_antialiased_hard_erase_leaves_partial_alpha_in_the_rim_and_rgb_intact():
    radius = 8
    alphas = {}
    for antialias in (False, True):
        doc = make_rgba_doc()
        ctx, _ = context_for(doc)
        stroke(eraser(size=2 * radius + 1, hardness=100, antialias=antialias), ctx, [(20, 20)])
        pixels = doc.layers[0].pixels
        assert (pixels[:, :, :3] == BACKGROUND_COLOR[:3]).all(), antialias
        alphas[antialias] = pixels[:, :, 3]

    assert set(np.unique(alphas[False])) == {0, 255}
    soft = alphas[True]
    partial = (soft > 0) & (soft < 255)
    assert partial.any() and soft.min() == 0
    rows, cols = np.nonzero(partial)
    distances = np.hypot(cols - 20, rows - 20)
    assert distances.min() > radius - 1.5 and distances.max() < radius + 1.5


# Control: `_needs_coverage` without its `_antialias()` clause takes the disc
# write on an indexed layer, the same pixels as Anti-alias off: red.
def test_an_antialiased_indexed_erase_stipples_its_rim_with_the_transparent_index():
    results = {}
    for antialias in (False, True):
        doc = make_indexed_doc()
        before_palette = doc.palette.entries.copy()
        ctx, _ = context_for(doc)
        tool = eraser(size=17, hardness=100, antialias=antialias)
        tool.on_press(ctx, 20, 20)
        assert (tool._coverage is not None) is antialias
        tool.on_release(ctx, 20, 20)
        assert np.array_equal(doc.palette.entries, before_palette)
        results[antialias] = doc.layers[0].pixels

    soft = results[True]
    assert set(np.unique(soft)) == {BACKGROUND_INDEX, TRANSPARENT_INDEX}
    assert not np.array_equal(soft, results[False])
    ring = np.zeros(soft.shape, dtype=bool)
    ys, xs = np.mgrid[0 : SIZE.h, 0 : SIZE.w]
    ring[(np.hypot(xs - 20, ys - 20) > 7.0) & (np.hypot(xs - 20, ys - 20) <= 9.0)] = True
    assert (soft[ring] == TRANSPARENT_INDEX).any()
    assert (soft[ring] == BACKGROUND_INDEX).any()


@pytest.mark.parametrize("size", [1, 2])
def test_an_antialiased_small_erase_is_soft_as_the_brushes_is(size):
    """At sizes 1 and 2 the Brush's rim reaches the ring around the dab, on
    every tip; the Eraser inherits that derivation, so a click there takes
    alpha out partly, and an indexed one stipples through the buffer."""
    truecolour = make_rgba_doc()
    ctx, _ = context_for(truecolour)
    stroke(eraser(size=size, antialias=True, tip="square"), ctx, [(20, 16)])
    alpha = truecolour.layers[0].pixels[:, :, 3]
    assert ((alpha > 0) & (alpha < 255)).any()
    assert int((alpha < 255).sum()) > size * size

    indexed = make_indexed_doc()
    ctx, _ = context_for(indexed)
    tool = eraser(size=size, antialias=True)
    tool.on_press(ctx, 20, 16)
    assert tool._coverage is not None
    tool.on_release(ctx, 20, 16)
    assert set(np.unique(indexed.layers[0].pixels)) <= {BACKGROUND_INDEX, TRANSPARENT_INDEX}


ZOOMED_SYMMETRIES = {
    "none": None,
    "mirror": Symmetry(horizontal=True, vertical=True),
    "tile": Symmetry(tile_horizontal=True, interval_horizontal=16),
}


# Control: drop `_stamp_fine`'s override and the between-pixels dabs stipple
# the drawing colour's index (7) instead of the transparent one: red. Mirrored
# and tiled copies reach it through the same call.
@pytest.mark.parametrize("symmetry", sorted(ZOOMED_SYMMETRIES))
@pytest.mark.parametrize("scale", [4.0, 8.0])
def test_a_zoomed_in_antialiased_indexed_erase_writes_only_the_transparent_index(
    scale, symmetry
):
    doc = make_indexed_doc()
    ctx, _ = context_for(doc)
    if ZOOMED_SYMMETRIES[symmetry] is not None:
        ctx.symmetry = ZOOMED_SYMMETRIES[symmetry]
    tool = eraser(size=5, hardness=100, antialias=True)
    pointers = [(6.3 + i * 0.7, 6.1 + i * 0.5) for i in range(30)]
    fine_erase(tool, ctx, pointers, scale=scale)
    pixels = doc.layers[0].pixels
    assert (pixels == TRANSPARENT_INDEX).any()
    assert set(np.unique(pixels)) == {BACKGROUND_INDEX, TRANSPARENT_INDEX}


def test_a_zoomed_in_antialiased_truecolour_erase_keeps_rgb_and_softens_the_rim():
    doc = make_rgba_doc()
    ctx, _ = context_for(doc)
    pointers = [(6.3 + i * 0.7, 6.1 + i * 0.5) for i in range(30)]
    fine_erase(eraser(size=5, hardness=100, antialias=True), ctx, pointers)
    pixels = doc.layers[0].pixels
    assert (pixels[:, :, :3] == BACKGROUND_COLOR[:3]).all()
    alpha = pixels[:, :, 3]
    assert (alpha == 0).any() and ((alpha > 0) & (alpha < 255)).any()


# ----------------------------------------------------------------------
# The document's own selection
# ----------------------------------------------------------------------


def test_the_selection_clips_the_erase():
    doc = make_rgba_doc()
    doc.selection = Selection.from_rect(Rect(0, 0, 20, SIZE.h))
    ctx, _ = context_for(doc)

    stroke(eraser(size=7, hardness=100), ctx, [(5, 20), (35, 20)])

    pixels = doc.layers[0].pixels
    assert (pixels[:, 20:, 3] == 255).all(), "nothing outside the selection changed"
    assert (pixels[:, :20, 3] < 255).any(), "the stroke really erased inside it"


# ----------------------------------------------------------------------
# History
# ----------------------------------------------------------------------


def test_a_stroke_is_one_history_item_named_eraser_and_undo_redo_are_exact():
    doc = make_rgba_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)

    stroke(eraser(size=9, hardness=100), ctx, [(10, 10), (20, 10), (20, 20)])
    after = doc.layers[0].pixels.copy()
    assert not np.array_equal(after, before)
    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_description == "Eraser"

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after)


def test_cancel_restores_every_pixel_and_records_nothing():
    doc = make_rgba_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    tool = eraser(size=9, hardness=100)
    tool.on_press(ctx, 10, 10)
    tool.on_move(ctx, 20, 10)
    assert not np.array_equal(doc.layers[0].pixels, before)

    tool.on_cancel(ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo


# ----------------------------------------------------------------------
# Both buttons erase identically
# ----------------------------------------------------------------------


def test_a_right_drag_erases_identically_to_a_left_drag():
    left_doc = make_rgba_doc()
    left_ctx, _ = context_for(left_doc)
    points = [(10, 10), (25, 18)]
    stroke(eraser(size=11, hardness=100, strength=60), left_ctx, points)

    right_doc = make_rgba_doc()
    right_ctx, _ = context_for(right_doc)
    stroke(eraser(size=11, hardness=100, strength=60), right_ctx, points, modifiers=MOD_SECONDARY)

    np.testing.assert_array_equal(left_doc.layers[0].pixels, right_doc.layers[0].pixels)


# ----------------------------------------------------------------------
# Saving what the erase did
# ----------------------------------------------------------------------


def test_erasing_an_rgb_png_saves_it_as_rgba_and_says_which_chunks_went():
    """An opaque RGB source has no alpha to hold a hole, so the first erase
    promotes the file to RGBA on save. `sBIT` and `bKGD` are sized for three
    channels and are dropped, and the document's warning names them."""
    rng = np.random.default_rng(41)
    pixels = rng.integers(0, 256, size=(SIZE.h, SIZE.w, 3), dtype=np.uint8)
    data = png_fixtures.build_png(
        SIZE.w,
        SIZE.h,
        8,
        2,
        pixels,
        extra_chunks=(
            ("before_plte", "sBIT", bytes([8, 8, 8])),
            ("after_plte", "bKGD", bytes(6)),
        ),
    )
    doc = document_from_png(png_codec.decode(data))
    ctx, _ = context_for(doc)
    stroke(eraser(size=7), ctx, [(24, 20)])

    written = png_codec.encode(document_to_png(doc))

    reread = png_codec.decode(written)
    assert reread.color_type == 6
    assert reread.pixels[20, 24, 3] == 0
    np.testing.assert_array_equal(reread.pixels[20, 24, :3], pixels[20, 24])
    chunk_types = {chunk.type for chunk in png_chunks.read_chunks(written)}
    assert not chunk_types & {"sBIT", "bKGD"}
    warning = next(w for w in doc.warnings if w.startswith("colour type changed"))
    assert "bKGD" in warning and "sBIT" in warning


def test_erasing_an_rgb_png_names_the_rgba_change_before_the_save():
    """The Save anyway? prompt reads `losses`, and only the status bar after
    saving used to mention the promotion. An untouched RGB file says nothing.

    Revert: drop the `gains_alpha` append from `png_doc.losses`. The erased
    document's losses come back empty.
    """
    rng = np.random.default_rng(42)
    pixels = rng.integers(0, 256, size=(SIZE.h, SIZE.w, 3), dtype=np.uint8)
    data = png_fixtures.build_png(SIZE.w, SIZE.h, 8, 2, pixels)
    doc = document_from_png(png_codec.decode(data))
    assert png_doc.losses(doc) == ()

    ctx, _ = context_for(doc)
    stroke(eraser(size=7), ctx, [(24, 20)])

    assert png_doc.losses(doc) == (png_doc.RGB_GAINS_ALPHA_WARNING,)
    assert "RGBA" in png_doc.RGB_GAINS_ALPHA_WARNING


# ----------------------------------------------------------------------
# One write per tile per segment, against the per-dab reference
# ----------------------------------------------------------------------


def matrix_doc(kind: str, selection: str) -> Document:
    """Noisy pixels, so an erase from the wrong `before` shows. The indexed
    one holds every palette entry, the transparent index (5) among them."""
    rng = np.random.default_rng(13)
    if kind == "index8":
        pixels = rng.integers(0, 8, (SIZE.h, SIZE.w), dtype=np.uint8)
        doc = Document(
            size=SIZE,
            kind=PixelKind.INDEX8,
            layers=[Layer(pixels=pixels, name="L0")],
            palette=make_palette(),
        )
    else:
        pixels = rng.integers(0, 256, (SIZE.h, SIZE.w, 4), dtype=np.uint8)
        pixels[::3, :, 3] = 255
        doc = Document(size=SIZE, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])
    doc.selection = make_selection(selection, SIZE.w, SIZE.h)
    return doc


def matrix_ctx(doc: Document, recorder) -> ToolContext:
    return ToolContext(
        document=doc,
        invalidate=recorder,
        palette_index=PAINT_INDEX,
        primary_color=PAINT_COLOR,
        secondary_index=PAINT_INDEX,
        secondary_color=SECONDARY_COLOR,
    )


#: The colour-change path is a no-op for an eraser, so it also gets a strength
#: change between segments, which is what does change its writes.
ERASER_PATHS = (*PATHS, "strength_change")

ERASER_CELLS = [
    cell
    for cell in itertools.product(
        ("index8", "rgba8"),
        ("smooth", "stipple"),
        (0, 75),
        (100, 40),
        SELECTIONS,
        ERASER_PATHS,
        TIERS,
    )
    if not (cell[0] == "index8" and cell[1] == "smooth")
]


def test_the_eraser_reference_reaches_the_per_dab_body():
    assert_reference_mro(PerDabEraser, EraserTool)


@pytest.mark.parametrize("kind,edge,hardness,strength,selection,path,tier", ERASER_CELLS)
def test_the_batched_eraser_matches_the_per_dab_reference(
    monkeypatch, kind, edge, hardness, strength, selection, path, tier
):
    apply_tier(monkeypatch, tier)
    new, ref = EraserTool(), PerDabEraser()
    for tool in (new, ref):
        for name, value in dict(size=11, hardness=hardness, strength=strength, edge=edge).items():
            tool.set_option(name, value)
    if path == "strength_change":
        steps = gesture(
            "colour_change", SIZE.w, SIZE.h, change=("option", "strength", 140 - strength)
        )
    else:
        steps = gesture(path, SIZE.w, SIZE.h)
    changed = run_pair(
        lambda: matrix_doc(kind, selection), matrix_ctx, new, ref, steps
    )
    assert changed


# ----------------------------------------------------------------------
# Mirror painting
# ----------------------------------------------------------------------

MIRROR_SYMMETRIES = {
    "h": Symmetry(horizontal=True),
    "v": Symmetry(vertical=True),
    "both": Symmetry(horizontal=True, vertical=True),
}


@pytest.mark.parametrize("symmetry", sorted(MIRROR_SYMMETRIES))
@pytest.mark.parametrize("kind", ["indexed", "rgba-stipple"])
@pytest.mark.parametrize("tier", TIERS)
def test_a_mirrored_stippled_erase_is_the_exact_mirror_of_its_twin(
    monkeypatch, tier, kind, symmetry
):
    """Both of the Eraser's stipple writes (the transparent index on an
    indexed image, the binary alpha mask under Edge Stipple on a truecolour
    one) fold across the axis, or a soft hole off the axis dithers
    differently from its twin."""
    apply_tier(monkeypatch, tier)
    doc = make_indexed_doc() if kind == "indexed" else make_rgba_doc()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    ctx.symmetry = MIRROR_SYMMETRIES[symmetry]
    tool = eraser(size=9, hardness=40, edge="stipple")
    stroke(tool, ctx, [(6, 8), (12, 5), (9, 11)])

    pixels = doc.layers[0].pixels
    assert not np.array_equal(pixels, before)
    if ctx.symmetry.horizontal:
        assert np.array_equal(pixels, np.flip(pixels, axis=1))
    if ctx.symmetry.vertical:
        assert np.array_equal(pixels, np.flip(pixels, axis=0))
