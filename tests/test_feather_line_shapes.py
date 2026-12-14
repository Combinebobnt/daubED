"""Line and Shapes under a feathered selection: the preview and the commit
blend through the coverage out to its faintest tail, and one undo takes all
of it back.

**The fixture is not hollow.** The selection holds three coverage levels
(255, 128, and a 40 tail below the 50% edge the ants trace), the background
is opaque except one row and one column that are fully transparent over
non-zero RGB (a straight-alpha lerp would leak that RGB into the result), and every paint
value differs from both.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import NO_SYMMETRY, Rect, Size, Symmetry
from daubed.core.layer import Layer, PixelKind
from daubed.core.selection import Selection
from daubed.tools.base import ToolContext
from daubed.tools.line import LineTool
from daubed.tools.shapes import (
    SHAPE_ELLIPSE,
    SHAPE_RECTANGLE,
    STYLE_FILLED,
    STYLE_FILLED_OUTLINE,
    STYLE_OUTLINE,
    ShapesTool,
)

SIZE = Size(30, 24)

PAINT_COLOR = (12, 200, 90, 255)
SECONDARY_COLOR = (240, 40, 160, 255)
BACKGROUND_COLOR = (200, 30, 30, 255)
#: Fully transparent, over RGB nobody could see before the edit.
HIDDEN_COLOR = (50, 60, 70, 0)
HIDDEN_ROW = 10
#: A second transparent band, in the 128 columns, so an outline's ring meets it.
HIDDEN_COLUMN = 12

FEATHER_BOUNDS = Rect(4, 4, 20, 12)
#: Columns of `FEATHER_BOUNDS` at each coverage level, in document x.
FULL_XS = range(4, 10)
HALF_XS = range(10, 16)
TAIL_XS = range(16, 24)
TAIL = 40


def make_doc() -> Document:
    pixels = np.empty((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    pixels[...] = BACKGROUND_COLOR
    pixels[HIDDEN_ROW] = HIDDEN_COLOR
    pixels[:, HIDDEN_COLUMN] = HIDDEN_COLOR
    return Document(
        size=SIZE, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def feathered_selection() -> Selection:
    coverage = np.full((FEATHER_BOUNDS.h, FEATHER_BOUNDS.w), 255, dtype=np.uint8)
    coverage[:, HALF_XS.start - 4 : HALF_XS.stop - 4] = 128
    coverage[:, TAIL_XS.start - 4 :] = TAIL
    selection = Selection.from_coverage(FEATHER_BOUNDS, coverage)
    assert selection.bounds == FEATHER_BOUNDS
    assert selection.coverage is not None and selection.packed is not None
    return selection


def coverage_over_document(selection: Selection) -> np.ndarray:
    return selection.filled_coverage_window(Rect(0, 0, SIZE.w, SIZE.h))


class PreviewRecorder:
    def __init__(self) -> None:
        self.calls: list = []

    def __call__(self, block) -> None:
        self.calls.append(block)

    @property
    def last(self):
        return self.calls[-1]


def context_for(doc: Document) -> tuple[ToolContext, PreviewRecorder]:
    preview = PreviewRecorder()
    ctx = ToolContext(
        document=doc,
        show_floating_preview=preview,
        primary_color=PAINT_COLOR,
        secondary_color=SECONDARY_COLOR,
    )
    return ctx, preview


def assert_blended(after, before, full, coverage) -> None:
    """`after` is `before` moved toward `full` (the same gesture with no
    selection) by coverage / 255: a straight lerp over opaque pixels, and the
    full edit's RGB at `coverage` of its alpha over the transparent row.

    Requires the partial pixels to include opaque and transparent ones the
    edit moved, and some in the sub-50% tail, or a hard gate could pass.
    """
    t = coverage.astype(np.float64) / 255.0
    partial = (coverage > 0) & (coverage < 255)
    edited = (full != before).any(axis=2)
    opaque = before[:, :, 3] == 255
    hidden = before[:, :, 3] == 0
    assert (partial & edited & opaque).sum() >= 2
    assert (partial & edited & hidden).sum() >= 1
    assert (edited & (coverage > 0) & (coverage < 128)).sum() >= 1

    lerp = before + (full.astype(np.float64) - before) * t[:, :, None]
    check = partial & opaque
    np.testing.assert_allclose(after[check], lerp[check], atol=1.0)
    check = partial & hidden & edited
    np.testing.assert_array_equal(after[check][:, :3], full[check][:, :3])
    expected_alpha = full[:, :, 3] * t
    np.testing.assert_allclose(after[check][:, 3], expected_alpha[check], atol=1.0)
    np.testing.assert_array_equal(after[coverage == 255], full[coverage == 255])
    np.testing.assert_array_equal(after[coverage == 0], before[coverage == 0])


def block_on_document(block):
    """A preview block's pixels and mask placed at their document position."""
    pixels = np.zeros((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    mask = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    rect = block.rect.intersect(Rect(0, 0, SIZE.w, SIZE.h))
    local = rect.translated(-block.origin.x, -block.origin.y)
    pixels[rect.slices()] = block.pixels[local.slices()]
    mask[rect.slices()] = True if block.mask is None else block.mask[local.slices()]
    return pixels, mask


# ----------------------------------------------------------------------
# Line
# ----------------------------------------------------------------------


def draw_line(doc: Document, row: int, *, commit: bool = True) -> PreviewRecorder:
    ctx, preview = context_for(doc)
    tool = LineTool()
    tool.on_press(ctx, 1, row)
    tool.on_move(ctx, 28, row)
    tool.on_release(ctx, 28, row)
    if commit:
        tool.commit(ctx)
    return preview


def draw_lines(doc: Document) -> None:
    for row in (6, HIDDEN_ROW, 14):
        draw_line(doc, row)


def test_a_line_blends_through_the_feather_and_stays_exact_inside_it():
    """Revert: the boolean write through `window()`'s 50% shape."""
    plain = make_doc()
    before = plain.layers[0].pixels.copy()
    draw_lines(plain)
    full = plain.layers[0].pixels.copy()

    doc = make_doc()
    doc.selection = feathered_selection()
    draw_lines(doc)

    assert_blended(
        doc.layers[0].pixels, before, full, coverage_over_document(doc.selection)
    )


def test_undoing_a_feathered_line_restores_the_faint_tail_too():
    """Revert: record only `coverage >= 128`, so undo leaves the tail."""
    doc = make_doc()
    doc.selection = feathered_selection()
    before = doc.layers[0].pixels.copy()

    draw_line(doc, 6)

    tail = slice(TAIL_XS.start, TAIL_XS.stop)
    assert (doc.layers[0].pixels[6, tail] != before[6, tail]).any()
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


def test_a_feathered_line_preview_fades_its_alpha_and_agrees_with_the_commit():
    """Revert: build the preview without scaling its alpha by coverage."""
    doc = make_doc()
    doc.selection = feathered_selection()
    before = doc.layers[0].pixels.copy()

    preview = draw_line(doc, 6, commit=False)
    shown = preview.last
    pixels, mask = block_on_document(shown)
    shown_pixels, shown_mask = shown.pixels.copy(), shown.mask.copy()

    for xs, level in ((FULL_XS, 255), (HALF_XS, 128), (TAIL_XS, TAIL)):
        np.testing.assert_array_equal(pixels[6, xs.start : xs.stop, 3], level)
        np.testing.assert_array_equal(
            pixels[6, xs.start : xs.stop, :3],
            np.broadcast_to(PAINT_COLOR[:3], (len(xs), 3)),
        )
        assert mask[6, xs.start : xs.stop].all()

    ctx, _ = context_for(doc)
    tool = LineTool()
    tool.on_press(ctx, 1, 6)
    tool.on_move(ctx, 28, 6)
    tool.on_release(ctx, 28, 6)
    tool.commit(ctx)
    changed = (doc.layers[0].pixels != before).any(axis=2)
    np.testing.assert_array_equal(mask, changed)
    # The block already shown was not written into afterwards.
    np.testing.assert_array_equal(shown.pixels, shown_pixels)
    np.testing.assert_array_equal(shown.mask, shown_mask)


def test_a_hard_selection_line_preview_keeps_full_alpha():
    doc = make_doc()
    doc.selection = Selection.from_rect(FEATHER_BOUNDS)
    pixels, mask = block_on_document(draw_line(doc, 6, commit=False).last)
    assert mask[6].sum() == FEATHER_BOUNDS.w
    np.testing.assert_array_equal(pixels[6][mask[6]], np.broadcast_to(PAINT_COLOR, (20, 4)))


# ----------------------------------------------------------------------
# Shapes
# ----------------------------------------------------------------------

#: A drag from inside the 255 columns out past the tail, crossing every row
#: kind, so each style's ring and interior meet every coverage level.
SHAPE_DRAG = ((6, 5), (26, 15))


def draw_shape(doc: Document, shape: str, style: str, *, commit: bool = True):
    ctx, preview = context_for(doc)
    tool = ShapesTool()
    tool.set_option("shape", shape)
    tool.set_option("style", style)
    (x0, y0), (x1, y1) = SHAPE_DRAG
    tool.on_press(ctx, x0, y0)
    tool.on_move(ctx, x1, y1)
    tool.on_release(ctx, x1, y1)
    if commit:
        tool.commit(ctx)
    return preview


STYLES = (STYLE_FILLED, STYLE_OUTLINE, STYLE_FILLED_OUTLINE)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("shape", (SHAPE_RECTANGLE, SHAPE_ELLIPSE))
def test_a_shape_blends_through_the_feather_and_stays_exact_inside_it(shape, style):
    """Revert: the boolean writes through `window()`'s 50% shape."""
    plain = make_doc()
    before = plain.layers[0].pixels.copy()
    draw_shape(plain, shape, style)
    full = plain.layers[0].pixels.copy()

    doc = make_doc()
    doc.selection = feathered_selection()
    draw_shape(doc, shape, style)

    assert_blended(
        doc.layers[0].pixels, before, full, coverage_over_document(doc.selection)
    )


def test_a_filled_with_outline_shape_blends_both_of_its_values():
    """Outline and fill each reach the partial pixels, not just one of them."""
    doc = make_doc()
    doc.selection = feathered_selection()
    draw_shape(doc, SHAPE_RECTANGLE, STYLE_FILLED_OUTLINE)
    pixels = doc.layers[0].pixels.astype(np.float64)
    background = np.asarray(BACKGROUND_COLOR, dtype=np.float64)
    ring_pixel = pixels[5, 14]
    fill_pixel = pixels[8, 14]
    for got, colour in ((ring_pixel, PAINT_COLOR), (fill_pixel, SECONDARY_COLOR)):
        midpoint = background + (np.asarray(colour) - background) * 128 / 255
        np.testing.assert_allclose(got, midpoint, atol=1.0)


@pytest.mark.parametrize("style", STYLES)
def test_undoing_a_feathered_shape_restores_the_faint_tail_too(style):
    """Revert: record only `coverage >= 128`, so undo leaves the tail."""
    doc = make_doc()
    doc.selection = feathered_selection()
    before = doc.layers[0].pixels.copy()

    draw_shape(doc, SHAPE_RECTANGLE, style)

    changed = (doc.layers[0].pixels != before).any(axis=2)
    assert changed[:, TAIL_XS.start : TAIL_XS.stop].any()
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


@pytest.mark.parametrize("style", STYLES)
def test_a_feathered_shape_preview_fades_its_alpha_and_agrees_with_the_commit(style):
    """Revert: build the preview without scaling its alpha by coverage."""
    doc = make_doc()
    doc.selection = feathered_selection()
    before = doc.layers[0].pixels.copy()

    shown = draw_shape(doc, SHAPE_RECTANGLE, style, commit=False).last
    pixels, mask = block_on_document(shown)
    coverage = coverage_over_document(doc.selection)
    assert (mask & (coverage == TAIL)).any()
    np.testing.assert_array_equal(pixels[mask][:, 3], coverage[mask])

    draw_shape(doc, SHAPE_RECTANGLE, style)
    changed = (doc.layers[0].pixels != before).any(axis=2)
    np.testing.assert_array_equal(mask, changed)


# ----------------------------------------------------------------------
# Mirror painting
# ----------------------------------------------------------------------

H_ONLY = Symmetry(horizontal=True)

#: In the selection's tail, so its mirror image lands in the full and half
#: columns (and on the hidden column): both copies inside the feather.
MIRROR_XS = (17, 22)


def draw_mirrored(doc: Document, what: str, symmetry) -> None:
    ctx, _ = context_for(doc)
    ctx.symmetry = symmetry
    (x0, x1) = MIRROR_XS
    if what == "line":
        for row in (6, HIDDEN_ROW, 14):
            tool = LineTool()
            tool.on_press(ctx, x0, row)
            tool.on_move(ctx, x1, row)
            tool.on_release(ctx, x1, row)
            tool.commit(ctx)
        return
    tool = ShapesTool()
    tool.set_option("shape", SHAPE_RECTANGLE)
    tool.set_option("style", STYLE_FILLED_OUTLINE)
    tool.on_press(ctx, x0, 5)
    tool.on_move(ctx, x1, 15)
    tool.on_release(ctx, x1, 15)
    tool.commit(ctx)


@pytest.mark.parametrize("what", ["line", "shape"])
def test_a_mirrored_gesture_blends_both_copies_through_the_feather(what):
    """The unmirrored selection narrows the union, so each copy blends by the
    coverage where it lands: the primary through the faint tail, its twin
    through the full and half columns. Revert: skip the union."""
    plain = make_doc()
    before = plain.layers[0].pixels.copy()
    draw_mirrored(plain, what, H_ONLY)
    full = plain.layers[0].pixels.copy()
    alone = make_doc()
    draw_mirrored(alone, what, NO_SYMMETRY)
    edited = (full != before).any(axis=2)
    # Both copies landed: the left half moves only once mirrored.
    assert edited[:, : SIZE.w // 2].any()
    assert not (alone.layers[0].pixels != before)[:, : SIZE.w // 2].any()

    doc = make_doc()
    doc.selection = feathered_selection()
    draw_mirrored(doc, what, H_ONLY)
    after = doc.layers[0].pixels
    coverage = coverage_over_document(doc.selection)
    assert (edited & (coverage == TAIL)).any()
    assert (edited & (coverage == 128)).any() and (edited & (coverage == 255)).any()
    assert_blended(after, before, full, coverage)


@pytest.mark.parametrize("what", ["line", "shape"])
def test_one_undo_restores_both_feathered_copies_tail_included(what):
    """The primary's faint tail and its twin across the line both move, and
    one undo restores both. Revert: skip the union, and the twin is never
    drawn."""
    doc = make_doc()
    doc.selection = feathered_selection()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    ctx.symmetry = H_ONLY
    (x0, x1) = MIRROR_XS
    if what == "line":
        tool = LineTool()
        tool.on_press(ctx, x0, 6)
        tool.on_move(ctx, x1, 6)
        tool.on_release(ctx, x1, 6)
    else:
        tool = ShapesTool()
        tool.set_option("style", STYLE_FILLED)
        tool.on_press(ctx, x0, 5)
        tool.on_move(ctx, x1, 15)
        tool.on_release(ctx, x1, 15)
    tool.commit(ctx)

    changed = (doc.layers[0].pixels != before).any(axis=2)
    assert changed[:, TAIL_XS.start : TAIL_XS.stop].any()
    assert changed[:, SIZE.w - x1 - 1 : SIZE.w - x0].any()
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


# ----------------------------------------------------------------------
# Tile painting
# ----------------------------------------------------------------------

WRAP = Symmetry(tile_horizontal=True, tile_vertical=True)

#: From five columns in from the right edge to four past it, so a piece lands
#: on each side of the seam.
SEAM_XS = (25, 33)


def seam_selection() -> Selection:
    """A feather across the seam: full and half at the left edge, the tail at
    the right, so the two pieces of one gesture blend through different
    levels."""
    bounds = Rect(0, 4, SIZE.w, 12)
    coverage = np.full((bounds.h, bounds.w), 255, dtype=np.uint8)
    coverage[:, 2:6] = 128
    coverage[:, SEAM_XS[0] - 1 :] = TAIL
    return Selection.from_coverage(bounds, coverage)


def draw_across_the_seam(doc: Document, what: str) -> None:
    ctx, _ = context_for(doc)
    ctx.symmetry = WRAP
    x0, x1 = SEAM_XS
    rows = (6, HIDDEN_ROW, 14) if what == "line" else (5,)
    for row in rows:
        if what == "line":
            tool = LineTool()
            end = (x1, row)
        else:
            tool = ShapesTool()
            tool.set_option("style", STYLE_FILLED_OUTLINE)
            end = (x1, 15)
        tool.on_press(ctx, x0, row)
        tool.on_move(ctx, *end)
        tool.on_release(ctx, *end)
        tool.commit(ctx)


@pytest.mark.parametrize("what", ["line", "shape"])
def test_a_gesture_across_a_wrapped_seam_blends_both_pieces_through_the_feather(what):
    """The untiled selection narrows the wrapped union, so each piece blends
    by the coverage where it lands: the drawn one through the faint tail, the
    wrapped one through the full and half columns."""
    plain = make_doc()
    before = plain.layers[0].pixels.copy()
    draw_across_the_seam(plain, what)
    full = plain.layers[0].pixels.copy()
    edited = (full != before).any(axis=2)
    assert edited[:, :4].any() and edited[:, SEAM_XS[0] :].any(), "the premise: it wraps"

    doc = make_doc()
    doc.selection = seam_selection()
    draw_across_the_seam(doc, what)
    coverage = coverage_over_document(doc.selection)
    assert (edited & (coverage == TAIL)).any()
    assert (edited & (coverage == 128)).any() and (edited & (coverage == 255)).any()
    assert_blended(doc.layers[0].pixels, before, full, coverage)


@pytest.mark.parametrize("what", ["line", "shape"])
def test_one_undo_restores_both_feathered_pieces_across_the_seam(what):
    """The drawn piece's faint tail and the wrapped piece both move, as one
    undo item that restores both."""
    doc = make_doc()
    doc.selection = seam_selection()
    before = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    ctx.symmetry = WRAP
    tool = LineTool() if what == "line" else ShapesTool()
    tool.on_press(ctx, SEAM_XS[0], 6)
    tool.on_move(ctx, SEAM_XS[1], 6 if what == "line" else 15)
    tool.on_release(ctx, SEAM_XS[1], 6 if what == "line" else 15)
    tool.commit(ctx)

    changed = (doc.layers[0].pixels != before).any(axis=2)
    assert changed[:, SEAM_XS[0] :].any() and changed[:, :4].any()
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
