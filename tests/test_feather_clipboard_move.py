"""Cut, Paste, Move and whole-image geometry under a feathered selection.

A block lifted through a feather keeps its pixels unscaled and carries the
coverage beside them: the erase takes `coverage` of the alpha away, the stamp
blends through it, and every transform and geometry command carries it through
the same array call as the pixels or the mask. A block with no coverage lands
exactly as it always did.

**The fixture is not hollow.** The feather holds four coverage levels (255,
170, 85 below the 50% edge, 25 in the tail, plus a 60 bottom row); row 5 is
fully transparent over non-zero RGB across the whole document, so a
straight-alpha lerp would leak that RGB; row 7 of the piece is half
transparent, so an erase that zeroed rather than scaled alpha shows.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from daubed.core import clipboard, geom_ops
from daubed.core.document import Document
from daubed.core.geometry import Point, Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.selection import Selection
from daubed.core.transform import (
    AffineTransform,
    PointF,
    resample_coverage,
    transformed_block,
    transformed_selection,
)
from daubed.tools.base import ToolContext
from daubed.tools.move import MoveTool
from daubed.tools.select_bounds import MoveBoundsTool
from tests.ops_fixtures import adversarial_palette

SIZE = Size(28, 16)
BACKGROUND = (200, 30, 30, 255)
HIDDEN = (50, 60, 70, 0)
HIDDEN_ROW = 5
HALF_ALPHA_ROW = 7

FEATHER = Rect(2, 3, 8, 7)
#: Moved by this, the piece lands clear of the hole it left.
SHIFT = 14


def make_doc() -> Document:
    pixels = np.empty((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    pixels[...] = BACKGROUND
    ys, xs = np.mgrid[0 : SIZE.h, 0 : SIZE.w]
    piece = FEATHER.slices()
    pixels[piece + (0,)] = (20 + 9 * xs[piece]).astype(np.uint8)
    pixels[piece + (1,)] = (90 + 11 * ys[piece]).astype(np.uint8)
    pixels[piece + (2,)] = 180
    pixels[HALF_ALPHA_ROW, FEATHER.x : FEATHER.right, 3] = 150
    pixels[HIDDEN_ROW] = HIDDEN
    return Document(
        size=SIZE, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def feather_coverage() -> np.ndarray:
    coverage = np.full((FEATHER.h, FEATHER.w), 255, dtype=np.uint8)
    coverage[:, 3:5] = 170
    coverage[:, 5:7] = 85
    coverage[:, 7] = 25
    coverage[-1, :] = 60
    return coverage


def feathered_selection() -> Selection:
    selection = Selection.from_coverage(FEATHER, feather_coverage())
    assert selection.bounds == FEATHER
    assert selection.coverage is not None and selection.packed is not None
    return selection


def feathered_doc() -> Document:
    doc = make_doc()
    doc.selection = feathered_selection()
    doc.validate()
    return doc


def premultiplied_lerp(
    original: np.ndarray, candidate: np.ndarray, coverage: np.ndarray
) -> np.ndarray:
    """A float64 reference for the premultiplied blend, independent of
    `blend_through`'s own arithmetic."""
    t = coverage.astype(np.float64) / 255.0
    dst = original.astype(np.float64) / 255.0
    src = candidate.astype(np.float64) / 255.0
    src_a = src[..., 3] * t
    dst_a = dst[..., 3] * (1.0 - t)
    out_a = src_a + dst_a
    safe = np.where(out_a > 0.0, out_a, 1.0)
    rgb = (src[..., :3] * src_a[..., None] + dst[..., :3] * dst_a[..., None]) / safe[
        ..., None
    ]
    out = np.empty(original.shape, dtype=np.float64)
    out[..., :3] = np.where(out_a[..., None] > 0.0, rgb * 255.0, original[..., :3])
    out[..., 3] = out_a * 255.0
    return out


def assert_lerped(after, before, candidate, coverage) -> None:
    """`after` is the premultiplied blend of `before` toward `candidate`: within
    one level where partial, exact at 0 and 255, and not the hard answer."""
    partial = (coverage > 0) & (coverage < 255)
    assert partial.sum() >= 8
    expected = premultiplied_lerp(before, candidate, coverage)
    np.testing.assert_allclose(after[partial], expected[partial], atol=1.0)
    np.testing.assert_array_equal(after[coverage == 255], candidate[coverage == 255])
    np.testing.assert_array_equal(after[coverage == 0], before[coverage == 0])
    moved = partial & (np.abs(candidate.astype(int) - before).max(axis=2) > 2)
    assert moved.sum() >= 8, "too few partial pixels where the blend shows"


# ----------------------------------------------------------------------
# The block
# ----------------------------------------------------------------------


def test_a_feathered_lift_carries_the_coverage_out_to_the_tail_unscaled():
    doc = feathered_doc()
    block = clipboard.lift(doc, doc.selection)

    np.testing.assert_array_equal(block.coverage, feather_coverage())
    np.testing.assert_array_equal(block.mask, feather_coverage() > 0)
    np.testing.assert_array_equal(
        block.pixels, doc.layers[0].pixels[FEATHER.slices()]
    )
    assert block.nbytes == (
        block.pixels.nbytes + block.mask.nbytes + block.coverage.nbytes
    )


def test_a_hard_lift_carries_no_coverage():
    doc = make_doc()
    doc.selection = Selection.from_rect(FEATHER)
    assert clipboard.lift(doc, doc.selection).coverage is None


def test_a_block_refuses_coverage_it_cannot_hold():
    pixels = np.zeros((2, 3, 4), dtype=np.uint8)
    coverage = np.array([[255, 128, 0], [10, 0, 0]], dtype=np.uint8)
    with pytest.raises(ValueError, match="mask must be its coverage"):
        clipboard.PixelBlock(
            pixels=pixels,
            kind=PixelKind.RGBA8,
            origin=Point(0, 0),
            mask=coverage >= 128,
            coverage=coverage,
        )
    with pytest.raises(ValueError, match="needs a mask"):
        clipboard.PixelBlock(
            pixels=pixels, kind=PixelKind.RGBA8, origin=Point(0, 0), coverage=coverage
        )
    with pytest.raises(TypeError):
        clipboard.PixelBlock(
            pixels=pixels,
            kind=PixelKind.RGBA8,
            origin=Point(0, 0),
            mask=coverage > 0,
            coverage=coverage.astype(np.float32),
        )
    with pytest.raises(ValueError, match="truecolour"):
        clipboard.PixelBlock(
            pixels=np.zeros((2, 3), dtype=np.uint8),
            kind=PixelKind.INDEX8,
            origin=Point(0, 0),
            palette=adversarial_palette(),
            mask=coverage > 0,
            coverage=coverage,
        )


def test_moving_a_block_keeps_its_coverage():
    doc = feathered_doc()
    block = clipboard.lift(doc, doc.selection)
    moved = block.translated(3, -1)
    assert moved.coverage is block.coverage


# ----------------------------------------------------------------------
# Cut and Paste
# ----------------------------------------------------------------------


def test_a_cut_leaves_one_minus_coverage_and_a_paste_carries_coverage():
    """A boolean erase with a lift that drops the coverage turns this red."""
    doc = feathered_doc()
    before = doc.layers[0].pixels.copy()
    block = clipboard.lift(doc, doc.selection)
    clipboard.erase(doc.layers[0], block, clipboard.empty_value(doc))
    after = doc.layers[0].pixels

    coverage = doc.selection.filled_coverage_window(doc.rect)
    t = coverage.astype(np.float64) / 255.0
    expected_alpha = np.rint(before[..., 3] * (1.0 - t))
    np.testing.assert_allclose(after[..., 3], expected_alpha, atol=1.0)
    partial = (coverage > 0) & (coverage < 255) & (before[..., 3] > 0)
    assert (after[..., 3][partial] > 0).all(), "a soft ghost, not a hard hole"
    np.testing.assert_array_equal(after[..., :3], before[..., :3])
    np.testing.assert_array_equal(after[coverage == 0], before[coverage == 0])

    # Pasted onto a transparent layer whose hidden RGB must not leak in.
    target = np.empty_like(before)
    target[...] = (5, 6, 7, 0)
    layer = Layer(pixels=target, name="T")
    clipboard.stamp(layer, block)
    piece = before[FEATHER.slices()]
    local = feather_coverage()
    landed = layer.pixels[FEATHER.slices()]
    np.testing.assert_allclose(
        landed[..., 3], np.rint(piece[..., 3] * (local / 255.0)), atol=1.0
    )
    shows = (local > 0) & (piece[..., 3] > 0)
    np.testing.assert_allclose(landed[shows][:, :3], piece[shows][:, :3], atol=1.0)


def test_erase_selection_under_a_feather_takes_coverage_of_the_alpha():
    doc = feathered_doc()
    before = doc.layers[0].pixels.copy()
    clipboard.erase_selection(doc, doc.selection)
    coverage = doc.selection.filled_coverage_window(doc.rect)
    expected = np.rint(before[..., 3] * (1.0 - coverage / 255.0))
    np.testing.assert_allclose(doc.layers[0].pixels[..., 3], expected, atol=1.0)
    tail = coverage == 25
    assert (doc.layers[0].pixels[..., 3][tail & (before[..., 3] == 255)] > 200).all()


def test_a_feathered_block_into_an_indexed_document_keeps_its_half_shape():
    """An indexed pixel cannot hold a fraction, so the feather degrades to the
    50% shape the ants traced, as Convert to Indexed does."""
    palette = adversarial_palette()
    colour = palette.lut_straight[3]
    pixels = np.empty((FEATHER.h, FEATHER.w, 4), dtype=np.uint8)
    pixels[...] = colour
    coverage = feather_coverage()
    block = clipboard.PixelBlock(
        pixels=pixels,
        kind=PixelKind.RGBA8,
        origin=FEATHER.top_left,
        mask=coverage > 0,
        coverage=coverage,
    )
    indexed = Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((SIZE.h, SIZE.w), dtype=np.uint8), name="I")],
        palette=palette,
    )
    adapted = clipboard.adapt(block, indexed)
    assert adapted.coverage is None
    np.testing.assert_array_equal(adapted.mask, coverage >= 128)

    truecolour = make_doc()
    assert clipboard.adapt(block, truecolour).coverage is coverage


# ----------------------------------------------------------------------
# Move
# ----------------------------------------------------------------------


def move_context(doc: Document) -> ToolContext:
    return ToolContext(document=doc, invalidate=lambda rect, layer=None: None)


def move_and_commit(doc: Document, dx: int, dy: int = 0) -> None:
    tool = MoveTool()
    ctx = move_context(doc)
    # The centre, clear of every resize handle.
    start = (FEATHER.x + FEATHER.w // 2, FEATHER.y + FEATHER.h // 2)
    tool.on_press(ctx, *start)
    tool.on_move(ctx, start[0] + dx, start[1] + dy)
    tool.on_release(ctx, start[0] + dx, start[1] + dy)
    assert tool._piece.origin == FEATHER.translated(dx, dy).top_left
    tool.commit(ctx)


def test_a_moved_feathered_piece_lands_with_its_soft_edge_over_the_background():
    """`stamp` as a plain replacement write turns this red."""
    doc = feathered_doc()
    before = doc.layers[0].pixels.copy()
    piece = before[FEATHER.slices()].copy()
    undo_depth = len(doc.history.undo_items())

    move_and_commit(doc, SHIFT)

    landed = FEATHER.translated(SHIFT, 0)
    after = doc.layers[0].pixels
    assert_lerped(
        after[landed.slices()], before[landed.slices()], piece, feather_coverage()
    )
    # The committed selection is the feather, moved.
    assert doc.selection.bounds == landed
    np.testing.assert_array_equal(doc.selection.coverage, feather_coverage())
    doc.validate()

    assert len(doc.history.undo_items()) == undo_depth + 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert doc.selection == feathered_selection()


def test_a_feathered_piece_dropped_back_in_place_leaves_a_soft_ghost():
    """Expected, not a defect: the lift took coverage of the alpha away and the
    drop blends back through the same coverage, so the band comes out fainter
    than it started while fully covered and untouched pixels are exact."""
    doc = feathered_doc()
    before = doc.layers[0].pixels.copy()
    tool = MoveTool()
    ctx = move_context(doc)
    start = (FEATHER.x + FEATHER.w // 2, FEATHER.y + FEATHER.h // 2)
    tool.on_press(ctx, *start)
    tool.on_move(ctx, start[0] + SHIFT, start[1])
    tool.on_move(ctx, *start)
    tool.on_release(ctx, *start)
    assert tool._piece.origin == FEATHER.top_left
    tool.commit(ctx)

    after = doc.layers[0].pixels[FEATHER.slices()]
    original = before[FEATHER.slices()]
    coverage = feather_coverage()
    ghost = original.copy()
    ghost[..., 3] = np.rint(original[..., 3] * (1.0 - coverage / 255.0))
    assert_lerped(after, ghost, original, coverage)
    partial = (coverage > 0) & (coverage < 255) & (original[..., 3] > 0)
    assert (after[..., 3][partial] < original[..., 3][partial]).all()
    outside = np.ones((SIZE.h, SIZE.w), dtype=bool)
    outside[FEATHER.slices()] = False
    np.testing.assert_array_equal(doc.layers[0].pixels[outside], before[outside])


@pytest.mark.parametrize("shape", ["rect", "lasso"])
def test_a_plain_soft_edged_sprite_moves_byte_identically(shape):
    """A block with no coverage lands by plain replacement, semi-transparent
    pixels included. A `stamp` that blended every block, treating a missing
    coverage as the pixel's own alpha, turns this red."""
    doc = make_doc()
    sprite = FEATHER
    pixels = doc.layers[0].pixels
    alphas = np.array([0, 40, 128, 200, 255], dtype=np.uint8)
    ys, xs = np.mgrid[0 : sprite.h, 0 : sprite.w]
    pixels[sprite.slices() + (3,)] = alphas[(xs + ys) % alphas.size]
    if shape == "rect":
        doc.selection = Selection.from_rect(sprite)
        mask = np.ones((sprite.h, sprite.w), dtype=bool)
    else:
        mask = (xs + 2 * ys) % 5 != 0
        mask[0, :] = mask[:, 0] = mask[-1, :] = mask[:, -1] = True
        doc.selection = Selection.from_mask(sprite, mask)
        assert doc.selection.packed is not None
    doc.validate()
    before = pixels.copy()

    move_and_commit(doc, SHIFT)

    expected = before.copy()
    expected[sprite.slices()][mask] = (0, 0, 0, 0)
    landed = sprite.translated(SHIFT, 0)
    expected[landed.slices()][mask] = before[sprite.slices()][mask]
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


def test_a_turned_feathered_piece_keeps_coverage_aligned_with_its_pixels():
    """The coverage and the pixels come through the same gather, so a cell's
    coverage and colour were sampled from the same source cell."""
    coverage = feather_coverage()
    pixels = np.zeros((FEATHER.h, FEATHER.w, 4), dtype=np.uint8)
    pixels[..., 0] = coverage
    pixels[..., 3] = 255
    block = clipboard.PixelBlock(
        pixels=pixels,
        kind=PixelKind.RGBA8,
        origin=FEATHER.top_left,
        mask=coverage > 0,
        coverage=coverage,
    )
    turn = AffineTransform(angle=0.4, pivot=PointF(6.0, 6.5))
    turned = transformed_block(block, turn)

    assert turned.coverage is not None
    reached = turned.coverage > 0
    np.testing.assert_array_equal(turned.mask, reached)
    np.testing.assert_array_equal(turned.pixels[..., 0][reached], turned.coverage[reached])
    assert ((turned.coverage > 0) & (turned.coverage < 255)).any()


# ----------------------------------------------------------------------
# Selection transforms and whole-image geometry
# ----------------------------------------------------------------------


def test_resample_coverage_is_the_mask_gather_over_values():
    from daubed.core.transform import resample_mask

    coverage = feather_coverage()
    turn = AffineTransform(sx=1.6, sy=0.7, angle=-0.9, pivot=PointF(5.0, 5.0))
    destination = turn.bbox_of(FEATHER)
    values = resample_coverage(coverage, FEATHER, turn, destination)
    bits = resample_mask(coverage > 0, FEATHER, turn, destination)
    assert values.dtype == np.uint8
    np.testing.assert_array_equal(values > 0, bits)


def test_a_scaled_feathered_selection_keeps_its_coverage():
    doubled = transformed_selection(
        feathered_selection(), AffineTransform(sx=2.0, sy=2.0, pivot=PointF(2.0, 3.0))
    )
    expected = np.repeat(np.repeat(feather_coverage(), 2, axis=0), 2, axis=1)
    assert doubled.bounds == Rect(2, 3, 16, 14)
    np.testing.assert_array_equal(doubled.coverage, expected)


def document_coverage(selection: Selection, size: Size) -> np.ndarray:
    return selection.filled_coverage_window(Rect.from_size(size))


def _placed(coverage: np.ndarray, size: Size, dx: int, dy: int) -> np.ndarray:
    """`coverage` over the old document, placed at `(dx, dy)` in a new one."""
    out = np.zeros((size.h, size.w), dtype=np.uint8)
    old = Rect(dx, dy, coverage.shape[1], coverage.shape[0])
    kept = old.intersect(Rect.from_size(size))
    out[kept.slices()] = coverage[kept.translated(-dx, -dy).slices()]
    return out


GEOMETRY = [
    (
        "flip horizontal",
        lambda doc: geom_ops.flipped(doc, True),
        lambda cov: np.flip(cov, axis=1),
    ),
    (
        "flip vertical",
        lambda doc: geom_ops.flipped(doc, False),
        lambda cov: np.flip(cov, axis=0),
    ),
    (
        "rotate 90 clockwise",
        lambda doc: geom_ops.rotated_quarter(doc, True),
        lambda cov: np.rot90(cov, k=-1),
    ),
    (
        "rotate 90 anticlockwise",
        lambda doc: geom_ops.rotated_quarter(doc, False),
        lambda cov: np.rot90(cov, k=1),
    ),
    (
        "rotate 180",
        geom_ops.rotated_half,
        lambda cov: np.rot90(cov, k=2),
    ),
    (
        # Cuts into the feather, so the clip has something to remove.
        "crop",
        lambda doc: geom_ops.cropped(doc, Rect(4, 2, 20, 12)),
        lambda cov: cov[Rect(4, 2, 20, 12).slices()],
    ),
    (
        "canvas shrink",
        lambda doc: geom_ops.canvas_resized(
            doc, Size(22, 10), geom_ops.Anchor.BOTTOM_RIGHT
        ),
        lambda cov: _placed(cov, Size(22, 10), -6, -6),
    ),
    (
        "canvas grow",
        lambda doc: geom_ops.canvas_resized(doc, Size(34, 20), geom_ops.Anchor.CENTER),
        lambda cov: _placed(cov, Size(34, 20), 3, 2),
    ),
    (
        "scale",
        lambda doc: geom_ops.scaled(doc, Size(SIZE.w * 2, SIZE.h * 2)),
        lambda cov: np.repeat(np.repeat(cov, 2, axis=0), 2, axis=1),
    ),
    (
        # Crosses the wrap on both axes.
        "offset wrap",
        lambda doc: geom_ops.offset_wrapped(doc, -5, -6),
        lambda cov: np.roll(cov, (-6, -5), axis=(0, 1)),
    ),
]


@pytest.mark.parametrize(
    "run, array_fn", [case[1:] for case in GEOMETRY], ids=[c[0] for c in GEOMETRY]
)
def test_whole_image_geometry_carries_the_feather(run, array_fn):
    """Dropping coverage in any operation's selection twin turns its case red."""
    doc = feathered_doc()
    geometry = run(doc)
    selection = geometry.selection

    assert selection is not None and selection.coverage is not None
    expected = array_fn(document_coverage(doc.selection, SIZE))
    np.testing.assert_array_equal(
        document_coverage(selection, geometry.size), expected
    )


def test_a_rotated_move_selection_bounds_keeps_partial_coverage():
    """Resampling a feathered selection through `resample_mask` turns this red."""
    doc = feathered_doc()
    ctx = ToolContext(document=doc, scale=8.0)
    tool = MoveBoundsTool()
    tool.adopt_selection(ctx)
    tool._gesture.transform = AffineTransform(
        angle=math.radians(30.0),
        pivot=PointF(FEATHER.x + FEATHER.w / 2.0, FEATHER.y + FEATHER.h / 2.0),
    )
    tool.commit(ctx)

    coverage = doc.selection.coverage
    assert coverage is not None
    assert ((coverage > 0) & (coverage < 255)).any()
    assert set(np.unique(coverage)) <= {0, *np.unique(feather_coverage())}
    doc.validate()
