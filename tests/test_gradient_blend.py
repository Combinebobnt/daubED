"""The Gradient's Blend option: Overwrite by default, Normal and the layer
modes composite the ramp over the layer, so a clear endpoint fades out."""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document, save_flatten
from daubed.core.geometry import Point, Rect
from daubed.core.gradient import (
    REPEAT_NONE,
    SHAPE_LINEAR,
    apply_repeat,
    lerp_rgba_premultiplied,
    parameter_field,
)
from daubed.core.layer import BlendMode, Layer, PixelKind
from daubed.core.selection import Selection
from daubed.tools.base import ToolContext
from daubed.tools.gradient import (
    BLEND_UNUSED_IN_ALPHA_MODE,
    MODE_ALPHA,
    MODE_COLOUR,
    MODE_OPTION,
    GradientTool,
)
from tests.test_gradient_tool import (
    DOC_MAKERS,
    END_IDX,
    SIZE,
    START_IDX,
    context_for,
    drag,
    make_indexed_doc,
)

RED = (255, 0, 0, 255)
CLEAR_BLACK = (0, 0, 0, 0)
WHITE = (255, 255, 255, 255)
GREEN_END = (30, 220, 90, 60)


def blend_ctx(doc: Document, start=RED, end=CLEAR_BLACK) -> ToolContext:
    return ToolContext(
        document=doc,
        invalidate=lambda rect, layer=None: None,
        show_handles=lambda handles: None,
        palette_index=START_IDX,
        primary_color=start,
        secondary_index=END_IDX,
        secondary_color=end,
    )


def colourful(alpha: int = 255) -> np.ndarray:
    """A different backdrop colour at every pixel, so every mode moves."""
    ys, xs = np.mgrid[0 : SIZE.h, 0 : SIZE.w]
    pixels = np.empty((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    pixels[:, :, 0] = (xs * 255 // (SIZE.w - 1)).astype(np.uint8)
    pixels[:, :, 1] = (ys * 255 // (SIZE.h - 1)).astype(np.uint8)
    pixels[:, :, 2] = 160
    pixels[:, :, 3] = alpha
    return pixels


def clear_with_hidden_rgb() -> np.ndarray:
    """Partial alpha everywhere, plus alpha-0 pixels whose RGB is nonzero."""
    pixels = colourful(alpha=170)
    pixels[4:7, 4:9] = (200, 90, 30, 0)
    return pixels


def rgba_doc(pixels: np.ndarray) -> Document:
    return Document(size=SIZE, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels.copy())])


def paint(doc: Document, blend=None, *, ctx=None, commit=False, **options) -> GradientTool:
    """A full-width linear gradient, start colour at the left."""
    ctx = ctx or blend_ctx(doc)
    tool = GradientTool()
    if blend is not None:
        tool.set_option("blend", blend)
    for name, value in options.items():
        tool.set_option(name, value)
    drag(tool, ctx, 0, 0, SIZE.w - 1, 0)
    if commit:
        tool.commit(ctx)
    return tool


def ramp_over(region: Rect, end) -> np.ndarray:
    t = parameter_field(SHAPE_LINEAR, region, Point(0, 0), Point(SIZE.w - 1, 0))
    return lerp_rgba_premultiplied(RED, end, apply_repeat(t, REPEAT_NONE))


def test_a_fresh_gradient_overwrites_with_the_ramp_alpha_included():
    assert GradientTool().option("blend") == "overwrite"
    doc = rgba_doc(colourful())
    paint(doc)
    expected = ramp_over(Rect(0, 0, SIZE.w, SIZE.h), CLEAR_BLACK)
    assert np.array_equal(doc.layers[0].pixels, expected)


def test_a_normal_gradient_toward_clear_fades_red_out_over_the_layer():
    doc = rgba_doc(np.full((SIZE.h, SIZE.w, 4), WHITE, dtype=np.uint8))
    ctx = blend_ctx(doc)
    tool = GradientTool()
    tool.set_option("blend", "normal")
    # An even span, so the middle column sits at t = 0.5 exactly.
    drag(tool, ctx, 2, 0, 12, 0)
    pixels = doc.layers[0].pixels.astype(int)
    assert (pixels[:, :, 3] == 255).all()
    assert (pixels[:, :3] == RED).all()
    assert (pixels[:, 12:] == WHITE).all()
    assert np.abs(pixels[:, 7] - (255, 127, 127, 255)).max() <= 1


@pytest.mark.parametrize("end_alpha", [255, 128, 0])
@pytest.mark.parametrize(
    "mode", [BlendMode.NORMAL, BlendMode.MULTIPLY, BlendMode.SCREEN], ids=lambda m: m.value
)
def test_a_blended_gradient_equals_an_overwrite_one_on_an_empty_blended_layer(
    mode, end_alpha
):
    end = (30, 220, 90, end_alpha)
    direct = rgba_doc(colourful())
    paint(direct, mode.value, ctx=blend_ctx(direct, end=end))
    empty = np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    layered = Document(
        size=SIZE,
        kind=PixelKind.RGBA8,
        layers=[
            Layer(pixels=colourful(), name="L0"),
            Layer(pixels=empty, name="L1", blend_mode=mode),
        ],
        active_index=1,
    )
    paint(layered, ctx=blend_ctx(layered, end=end))
    difference = save_flatten(direct).astype(int) - save_flatten(layered).astype(int)
    assert np.abs(difference).max() <= 1


def test_an_all_clear_normal_gradient_changes_nothing_and_records_nothing():
    pixels = clear_with_hidden_rgb()
    doc = rgba_doc(pixels)
    paint(doc, "normal", ctx=blend_ctx(doc, start=(10, 20, 30, 0)), commit=True)
    assert np.array_equal(doc.layers[0].pixels, pixels)
    assert not doc.history.can_undo


def test_an_all_clear_normal_gradient_through_a_feather_changes_nothing_and_records_nothing():
    """The hidden RGB sits inside the feather's fully covered core, the one
    place a zeroed RGB could show: at partial coverage `blend_through` keeps
    `original` for two transparent pixels anyway."""
    pixels = clear_with_hidden_rgb()
    doc = rgba_doc(pixels)
    coverage = np.full((8, 10), 255, dtype=np.uint8)
    coverage[:, 0] = 90
    coverage[-1, :] = 40
    doc.selection = Selection.from_coverage(Rect(2, 2, 10, 8), coverage)
    assert doc.selection.coverage_window(Rect(4, 4, 5, 3)).min() == 255
    paint(doc, "normal", ctx=blend_ctx(doc, start=(10, 20, 30, 0)), commit=True)
    assert np.array_equal(doc.layers[0].pixels, pixels)
    assert not doc.history.can_undo


def test_a_normal_gradient_under_a_hard_selection_writes_only_inside_it():
    pixels = colourful()
    doc = rgba_doc(pixels)
    inside = Rect(3, 2, 7, 5)
    doc.selection = Selection(bounds=inside)
    paint(doc, "normal")
    after = doc.layers[0].pixels
    outside = np.ones((SIZE.h, SIZE.w), dtype=bool)
    outside[inside.slices()] = False
    assert np.array_equal(after[outside], pixels[outside])
    assert not np.array_equal(after[inside.slices()], pixels[inside.slices()])


def test_a_normal_gradient_through_a_feather_is_a_one_step_composite_at_its_fraction():
    pixels = colourful(alpha=200)
    region = Rect(1, 1, 12, 9)
    coverage = np.random.default_rng(282).integers(1, 256, (region.h, region.w), dtype=np.uint8)
    coverage[[0, -1], :] = 255
    coverage[:, [0, -1]] = 255
    doc = rgba_doc(pixels)
    doc.selection = Selection.from_coverage(region, coverage)
    paint(doc, "normal", ctx=blend_ctx(doc, end=GREEN_END))

    ramp = ramp_over(region, GREEN_END) / 255.0
    dst = pixels[region.slices()] / 255.0
    src_a = ramp[:, :, 3] * (coverage / 255.0)
    out_a = src_a + dst[:, :, 3] * (1.0 - src_a)
    under = dst[:, :, :3] * (dst[:, :, 3] * (1.0 - src_a))[:, :, None]
    out_rgb = (ramp[:, :, :3] * src_a[:, :, None] + under) / out_a[:, :, None]
    expected = np.rint(np.dstack((out_rgb, out_a)) * 255.0)
    assert np.abs(doc.layers[0].pixels[region.slices()] - expected).max() <= 1


def test_blend_on_an_indexed_layer_paints_what_overwrite_paints():
    results = []
    for blend in ("overwrite", "normal", "multiply"):
        doc = make_indexed_doc()
        ctx, _, _ = context_for(doc)
        tool = GradientTool()
        tool.set_option("blend", blend)
        drag(tool, ctx, 0, 0, SIZE.w - 1, 0)
        assert tool.option("blend") == blend
        results.append(doc.layers[0].pixels.copy())
    assert all(np.array_equal(results[0], result) for result in results[1:])
    assert (results[0] == END_IDX).any() and (results[0] == START_IDX).any()


@pytest.mark.parametrize(("kind", "shown"), [("rgba", "multiply"), ("indexed", "overwrite")])
def test_alpha_mode_greys_blend_with_the_reason(kind, shown):
    doc = DOC_MAKERS[kind]()
    assert doc.kind is not PixelKind.INDEX8 or doc.palette.transparent_index is not None
    tool = GradientTool()
    tool.set_option("blend", "multiply")
    tool.set_option(MODE_OPTION, MODE_ALPHA)
    state = tool.option_state("blend", doc)
    assert (state.enabled, state.value, state.reason) == (
        False,
        shown,
        BLEND_UNUSED_IN_ALPHA_MODE,
    )
    tool.set_option(MODE_OPTION, MODE_COLOUR)
    assert tool.option_state("blend", doc).reason != BLEND_UNUSED_IN_ALPHA_MODE


def test_alpha_mode_ignores_a_stored_blend():
    results = []
    for blend in ("overwrite", "multiply"):
        doc = rgba_doc(colourful(alpha=200))
        paint(doc, blend, mode=MODE_ALPHA)
        results.append(doc.layers[0].pixels.copy())
    assert np.array_equal(results[0], results[1])


def test_a_live_blend_change_recomposites_from_the_original_and_undo_restores_it():
    pixels = colourful(alpha=200)
    fresh = rgba_doc(pixels)
    paint(fresh, "normal")

    doc = rgba_doc(pixels)
    ctx = blend_ctx(doc)
    tool = paint(doc, "normal", ctx=ctx)
    for blend in ("multiply", "normal"):
        tool.set_option("blend", blend)
        tool.options_changed(ctx)
    assert np.array_equal(doc.layers[0].pixels, fresh.layers[0].pixels)

    tool.commit(ctx)
    doc.history.undo(doc)
    assert np.array_equal(doc.layers[0].pixels, pixels)
