"""Whole-image geometry preparer tests.

Every preparer here is checked two ways: the array/offset/selection arithmetic
by hand on small deterministic fixtures, and, for a representative case per
op, by assembling the result into a real `Document` and calling `validate()`,
since nothing else exercised that invariant when these were written (no `apply_geometry`
existed yet to find a broken one on its own).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from daubed.core import geom_ops
from daubed.core.clipboard import empty_value
from daubed.core.document import Document
from daubed.core.geom_ops import (
    Anchor,
    canvas_resized,
    cropped,
    flipped,
    rotated_half,
    rotated_quarter,
    scaled,
)
from daubed.core.geometry import Point, Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.core.transform import Resample


def _palette(n=8, transparent=(0,)):
    rng = np.random.default_rng(5)
    rgb = bytes(rng.integers(0, 256, size=n * 3, dtype=np.uint8))
    alphas = [255] * n
    for i in transparent:
        alphas[i] = 0
    return Palette.from_rgb_bytes(rgb, bytes(alphas))


def _indexed_doc(h=4, w=4, n=8, offsets=None, selection=None, seed=0, fill=None,
                  transparent=(0,)) -> Document:
    rng = np.random.default_rng(seed)
    if fill is None:
        pixels = rng.integers(0, n, size=(h, w), dtype=np.uint8)
    else:
        pixels = np.full((h, w), fill, dtype=np.uint8)
    return Document(
        size=Size(w, h),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=_palette(n=n, transparent=transparent),
        offsets=offsets,
        selection=selection,
    )


def _rgba_doc(h=4, w=4, offsets=None, selection=None, seed=0) -> Document:
    rng = np.random.default_rng(seed)
    return Document(
        size=Size(w, h),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8), name="L0")],
        offsets=offsets,
        selection=selection,
    )


def _apply(doc: Document, geometry: geom_ops.Geometry) -> Document:
    """A throwaway document carrying a prepared `Geometry`, for chaining a
    second op onto the first or for validating the result."""
    return dataclasses.replace(
        doc,
        layers=geometry.layers,
        size=geometry.size,
        offsets=geometry.offsets,
        selection=geometry.selection,
    )


def _mask_selection(rect: Rect, pattern: np.ndarray) -> Selection:
    return Selection.from_mask(rect, pattern)


# ----------------------------------------------------------------------
# cropped
# ----------------------------------------------------------------------


def test_cropped_shrinks_pixels_size_and_offset():
    doc = _indexed_doc(h=6, w=8, offsets=Point(5, 3))
    original = doc.layers[0].pixels.copy()
    g = cropped(doc, Rect(2, 1, 4, 3))

    assert g.size == Size(4, 3)
    assert np.array_equal(g.layers[0].pixels, original[1:4, 2:6])
    assert g.offsets == Point(3, 2)
    _apply(doc, g).validate()


def test_cropped_to_the_whole_document_is_a_no_op():
    doc = _indexed_doc(h=5, w=5)
    assert cropped(doc, doc.rect) is None
    # A rect that merely clips to the whole document (e.g. one that extends
    # past the edge) is the same no-op once intersected.
    assert cropped(doc, Rect(0, 0, 999, 999)) is None


def test_cropped_translates_and_clips_a_rectangle_selection():
    doc = _indexed_doc(h=6, w=8, selection=Selection.from_rect(Rect(1, 1, 4, 4)))
    g = cropped(doc, Rect(2, 1, 4, 3))
    assert g.selection == Selection.from_rect(Rect(0, 0, 3, 3))
    assert g.selection.packed is None  # stayed a free rectangle
    _apply(doc, g).validate()


def test_cropped_selection_entirely_outside_the_crop_becomes_none():
    doc = _indexed_doc(h=6, w=8, selection=Selection.from_rect(Rect(0, 0, 1, 1)))
    g = cropped(doc, Rect(5, 5, 3, 1))
    assert g.selection is None
    _apply(doc, g).validate()


def test_cropped_carries_a_masked_selection():
    pattern = np.array([[True, False], [False, True]])
    doc = _indexed_doc(h=6, w=8, selection=_mask_selection(Rect(1, 1, 2, 2), pattern))
    g = cropped(doc, Rect(1, 1, 2, 2))
    assert g.selection.bounds == Rect(0, 0, 2, 2)
    assert np.array_equal(g.selection.window(g.selection.bounds), pattern)
    _apply(doc, g).validate()


# ----------------------------------------------------------------------
# content_bounds and trimmed
# ----------------------------------------------------------------------


def _indexed_blank(h, w, transparent=(0,), background=None) -> Document:
    """An indexed document filled with a transparent index, ready to have
    content painted into it. `background` defaults to the first transparent
    entry."""
    if background is None:
        background = transparent[0]
    return _indexed_doc(h=h, w=w, fill=background, transparent=transparent)


def test_content_bounds_finds_the_tight_box_around_a_non_zero_transparent_index():
    """The transparent index is 5, not 0, deliberately: a `!= 0` test or a
    `np.zeros`-shaped assumption would report the whole canvas as content
    and this is the fixture that catches it."""
    doc = _indexed_blank(8, 10, transparent=(5,))
    doc.layers[0].pixels[3:6, 2:7] = 1

    assert geom_ops.content_bounds(doc) == Rect(2, 3, 5, 3)


def test_content_bounds_reads_every_transparent_index_not_just_the_first():
    """A palette with two transparent entries. Compositing consults the
    per-index alpha LUT rather than one sentinel index, and so must this: a
    sentinel comparison against index 5 reports the index-6 border as
    content and trims to the whole canvas instead."""
    doc = _indexed_blank(8, 10, transparent=(5, 6), background=5)
    doc.layers[0].pixels[0, :] = 6
    doc.layers[0].pixels[:, 0] = 6
    doc.layers[0].pixels[4:6, 4:8] = 2

    assert geom_ops.content_bounds(doc) == Rect(4, 4, 4, 2)


def test_content_bounds_counts_a_hidden_layer():
    """Visibility is a view state, so trimming to the visible layers alone
    would throw away pixels the user turned off a minute ago."""
    doc = _indexed_blank(8, 8, transparent=(0,))
    doc.layers[0].pixels[1:3, 1:3] = 1
    hidden = np.zeros((8, 8), dtype=np.uint8)
    hidden[6, 6] = 2
    doc.layers.append(Layer(pixels=hidden, name="hidden", visible=False))

    assert geom_ops.content_bounds(doc) == Rect(1, 1, 6, 6)


def test_content_bounds_counts_partial_alpha_as_content():
    doc = _rgba_doc(h=6, w=6)
    doc.layers[0].pixels[:, :, 3] = 0
    doc.layers[0].pixels[2, 4, 3] = 1

    assert geom_ops.content_bounds(doc) == Rect(4, 2, 1, 1)


def test_content_bounds_is_none_when_nothing_is_opaque():
    doc = _indexed_blank(4, 4, transparent=(0,))
    assert geom_ops.content_bounds(doc) is None


def test_trimmed_cuts_to_the_content_and_moves_the_offset():
    doc = _indexed_blank(8, 10, transparent=(5,))
    doc.layers[0].pixels[3:6, 2:7] = 1
    doc.offsets = Point(4, 4)

    g = geom_ops.trimmed(doc)

    assert g.size == Size(5, 3)
    assert (g.layers[0].pixels == 1).all()
    # The sprite must not move: the origin follows the crop by the same delta.
    assert g.offsets == Point(2, 1)
    _apply(doc, g).validate()


def test_trimmed_is_a_no_op_when_the_content_already_fills_the_canvas():
    doc = _indexed_doc(h=4, w=4, fill=1, transparent=(0,))
    assert geom_ops.trimmed(doc) is None


def test_trimmed_refuses_an_entirely_transparent_document():
    doc = _indexed_blank(4, 4, transparent=(0,))
    with pytest.raises(ValueError) as excinfo:
        geom_ops.trimmed(doc)
    assert str(excinfo.value) == geom_ops.NOTHING_TO_TRIM


def test_trimmed_result_is_contiguous():
    doc = _indexed_blank(8, 8, transparent=(0,))
    doc.layers[0].pixels[2:5, 3:7] = 1
    g = geom_ops.trimmed(doc)
    assert g.layers[0].pixels.flags["C_CONTIGUOUS"]


# ----------------------------------------------------------------------
# canvas_resized
# ----------------------------------------------------------------------


def test_canvas_resized_to_the_current_size_is_a_no_op():
    doc = _indexed_doc(h=4, w=4)
    assert canvas_resized(doc, doc.size) is None


def test_canvas_resized_expand_top_left_keeps_old_content_at_the_origin():
    doc = _indexed_doc(h=2, w=2, fill=3, transparent=(0,))
    original = doc.layers[0].pixels.copy()
    g = canvas_resized(doc, Size(5, 4), anchor=Anchor.TOP_LEFT)

    assert g.size == Size(5, 4)
    assert np.array_equal(g.layers[0].pixels[:2, :2], original)
    assert (g.layers[0].pixels[2:, :] == 0).all()  # transparent index
    assert (g.layers[0].pixels[:, 2:] == 0).all()
    _apply(doc, g).validate()


def test_canvas_resized_expand_centers_old_content_when_anchored_centre():
    doc = _rgba_doc(h=2, w=2)
    original = doc.layers[0].pixels.copy()
    g = canvas_resized(doc, Size(6, 6), anchor=Anchor.CENTER)

    assert g.size == Size(6, 6)
    assert np.array_equal(g.layers[0].pixels[2:4, 2:4], original)
    assert (g.layers[0].pixels[:2, :, 3] == 0).all()  # padded rows transparent
    _apply(doc, g).validate()


def test_canvas_resized_shrink_never_asks_for_a_fill_value():
    """A pure shrink never needs to invent a colour, so it must not raise
    even for an indexed palette with no transparent index."""
    doc = _indexed_doc(h=6, w=6, fill=3, transparent=())
    assert doc.palette.transparent_index is None
    g = canvas_resized(doc, Size(3, 3), anchor=Anchor.TOP_LEFT)
    assert g.size == Size(3, 3)
    assert (g.layers[0].pixels == 3).all()
    _apply(doc, g).validate()


def test_canvas_resized_expand_refuses_an_indexed_palette_with_no_transparent_index():
    doc = _indexed_doc(h=2, w=2, fill=3, transparent=())
    with pytest.raises(ValueError, match="no transparent index"):
        canvas_resized(doc, Size(4, 4))


def test_canvas_resized_an_explicit_fill_overrides_the_default_and_the_refusal():
    """The Fill dropdown's Primary/Secondary/White/Black choices: given an
    explicit RGBA, expansion pads with it directly rather than asking
    `empty_value`, so it works even where the palette-less refusal above
    would otherwise fire (that refusal never runs at all here, on a
    truecolour document, but the point is the same call shape a real
    override takes)."""
    doc = _rgba_doc(h=2, w=2)
    original = doc.layers[0].pixels.copy()
    g = canvas_resized(doc, Size(4, 4), anchor=Anchor.TOP_LEFT, fill=(255, 0, 0, 255))
    assert np.array_equal(g.layers[0].pixels[:2, :2], original)
    assert (g.layers[0].pixels[2:, :] == (255, 0, 0, 255)).all()
    assert (g.layers[0].pixels[:, 2:] == (255, 0, 0, 255)).all()
    _apply(doc, g).validate()


def test_canvas_resized_an_explicit_fill_is_unused_on_a_pure_shrink():
    """Shrinking never needs a fill regardless of whether one was passed -
    the same guarantee `test_canvas_resized_shrink_never_asks_for_a_fill_value`
    pins for the default path. Every destination pixel must trace back to
    the original crop, none of them to the (unused) fill colour."""
    doc = _rgba_doc(h=6, w=6)
    original = doc.layers[0].pixels.copy()
    g = canvas_resized(doc, Size(3, 3), anchor=Anchor.TOP_LEFT, fill=(0, 255, 0, 255))
    assert g.size == Size(3, 3)
    assert np.array_equal(g.layers[0].pixels, original[:3, :3])


def test_canvas_resized_expand_pads_with_a_non_zero_transparent_index():
    """The suite's recorded trap: every indexed fixture elsewhere puts the
    transparent index at 0, which makes a `np.zeros` pad accidentally
    correct. This fixture puts it at 5."""
    doc = _indexed_doc(h=2, w=2, n=8, fill=3, transparent=(5,))
    g = canvas_resized(doc, Size(4, 4), anchor=Anchor.TOP_LEFT)
    assert (g.layers[0].pixels[2:, :] == 5).all()
    assert (g.layers[0].pixels[:, 2:] == 5).all()
    _apply(doc, g).validate()


def test_canvas_resized_moves_offset_and_selection_by_the_placement_delta():
    doc = _indexed_doc(
        h=4, w=4, offsets=Point(1, 1), selection=Selection.from_rect(Rect(0, 0, 2, 2))
    )
    g = canvas_resized(doc, Size(6, 6), anchor=Anchor.TOP_LEFT)
    assert g.offsets == Point(1, 1)  # top-left anchor: no placement shift
    assert g.selection == Selection.from_rect(Rect(0, 0, 2, 2))

    g2 = canvas_resized(doc, Size(6, 6), anchor=Anchor.BOTTOM_RIGHT)
    assert g2.offsets == Point(3, 3)
    assert g2.selection == Selection.from_rect(Rect(2, 2, 2, 2))
    _apply(doc, g2).validate()


# ----------------------------------------------------------------------
# scaled
# ----------------------------------------------------------------------


def test_scaled_to_the_current_size_is_a_no_op():
    doc = _indexed_doc(h=4, w=4)
    assert scaled(doc, doc.size) is None


def test_scaled_up_is_nearest_neighbour_and_moves_offset():
    doc = _indexed_doc(h=2, w=2, fill=None, seed=1, offsets=Point(1, 0))
    g = scaled(doc, Size(4, 4))
    assert g.size == Size(4, 4)
    # Every 2x2 block of the doubled image is one source pixel repeated.
    src = doc.layers[0].pixels
    for y in range(4):
        for x in range(4):
            assert g.layers[0].pixels[y, x] == src[y // 2, x // 2]
    assert g.offsets == Point(2, 0)
    _apply(doc, g).validate()


def test_scaled_selection_never_lands_outside_the_new_document():
    """`transformed_selection`'s bounding box rounds outward, which can put a
    corner a fraction past the new edge; scaling must clip it back in or
    `validate()` fails."""
    doc = _indexed_doc(h=3, w=3, selection=Selection.all_of(Size(3, 3)))
    g = scaled(doc, Size(11, 11))
    assert g.selection is not None
    assert g.selection.bounds.intersect(Rect.from_size(Size(11, 11))) == g.selection.bounds
    _apply(doc, g).validate()


def test_scaled_shrink_can_empty_the_selection():
    doc = _indexed_doc(
        h=10, w=10, selection=Selection.from_rect(Rect(0, 0, 1, 1))
    )
    g = scaled(doc, Size(2, 2))
    # A 1x1 region of a 10x10 image maps to well under a pixel of a 2x2 one;
    # it may or may not survive depending on rounding, but if it does not the
    # result must be None, never an empty Selection.
    if g.selection is not None:
        assert not g.selection.is_empty
    _apply(doc, g).validate()


@pytest.mark.parametrize(
    "old, new",
    [
        (Size(1, 1), Size(50, 37)),
        (Size(50, 37), Size(1, 1)),
        (Size(7, 13), Size(17, 11)),
        (Size(1, 20), Size(30, 1)),
        (Size(30, 1), Size(1, 20)),
    ],
)
def test_scaled_never_zero_fills_a_source_pixel(old, new):
    """The zero-fill control: every destination cell must be sourced from the
    (nonzero) source, never from `resample_pixels`'s zero-fill fallback."""
    doc = _indexed_doc(h=old.h, w=old.w, n=8, fill=3)
    g = scaled(doc, new)
    assert g.size == new
    assert (g.layers[0].pixels != 0).all()


def test_scaled_defaults_to_nearest_and_honours_a_passed_filter():
    """`scaled`'s own new `filter` parameter reaches `resample_pixels`
    rather than being accepted and silently ignored."""
    doc = _rgba_doc(h=1, w=2, seed=2)
    doc.layers[0].pixels[0, 0] = (0, 0, 0, 255)
    doc.layers[0].pixels[0, 1] = (255, 255, 255, 255)

    nearest = scaled(doc, Size(8, 1))
    bilinear = scaled(doc, Size(8, 1), Resample.BILINEAR)
    assert set(nearest.layers[0].pixels[0, :, 0].tolist()) == {0, 255}
    reds = bilinear.layers[0].pixels[0, :, 0].tolist()
    assert any(0 < value < 255 for value in reds), reds
    _apply(doc, bilinear).validate()


@pytest.mark.parametrize(
    "filter",
    [
        Resample.NEAREST,
        Resample.BILINEAR,
        Resample.BICUBIC,
        Resample.LANCZOS3,
        Resample.SUPERSAMPLE,
    ],
    ids=lambda mode: mode.value,
)
def test_a_3x_resize_of_a_sprite_on_transparency_leaves_no_dark_halo(filter):
    """A red blob on a transparent ground: whatever colour sits under alpha 0,
    black or white, every pixel the result shows at all is the same, and is
    the blob's own red."""
    yy, xx = np.mgrid[:8, :8]
    blob = (xx - 3.5) ** 2 + (yy - 3.5) ** 2 < 7
    results = []
    for ground in ((0, 0, 0), (255, 255, 255)):
        doc = _rgba_doc(h=8, w=8)
        pixels = doc.layers[0].pixels
        pixels[...] = (*ground, 0)
        pixels[blob] = (255, 0, 0, 255)
        results.append(scaled(doc, Size(24, 24), filter).layers[0].pixels)

    visible = results[0][..., 3] > 0
    np.testing.assert_array_equal(results[0][..., 3], results[1][..., 3])
    np.testing.assert_array_equal(results[0][visible], results[1][visible])
    shown = results[0][visible][:, :3].astype(int)
    assert (np.abs(shown - (255, 0, 0)) <= 1).all(), shown.min(axis=0).tolist()


def test_scaled_refuses_a_non_nearest_filter_on_an_indexed_document():
    """The refusal is `resample_pixels`'s own, permanent one - for an
    interpolating mode `scaled` adds nothing of its own on top, so the message stays the
    one about labels and colour rather than a second, competing one."""
    doc = _indexed_doc(h=2, w=2)
    with pytest.raises(ValueError, match="transparent index"):
        scaled(doc, Size(4, 4), Resample.BILINEAR)


def _sprite_doc(h=24, w=20) -> Document:
    """Indexed, transparent index 5 (not 0), index 0 an opaque colour: a
    diagonal band of 2 and 3 on a background of 5 and 6, no 0 anywhere."""
    yy, xx = np.mgrid[:h, :w]
    pixels = np.where((xx - yy) % 7 < 2, 2, 5).astype(np.uint8)
    pixels[(xx + 2 * yy) % 11 == 0] = 3
    pixels[:3, :4] = 6
    return Document(
        size=Size(w, h),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=_palette(n=8, transparent=(5,)),
    )


def _sprite_rgba_doc(h=24, w=20) -> Document:
    """`_sprite_doc`'s truecolour twin, through its own palette."""
    indexed = _sprite_doc(h, w)
    rgba = np.ascontiguousarray(indexed.palette.entries[indexed.layers[0].pixels])
    return Document(
        size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=rgba, name="L0")]
    )


# Control: passing no transparent indices from `scaled` raised the
# transparent-indices refusal; red.
@pytest.mark.parametrize("size", [Size(40, 48), Size(10, 12), Size(15, 18), Size(7, 31)])
def test_an_indexed_rotsprite_resize_only_lands_source_indices(size):
    doc = _sprite_doc()
    entries = np.array(doc.palette.entries, copy=True)
    g = scaled(doc, size, Resample.ROTSPRITE)
    out = g.layers[0].pixels
    assert out.shape == (size.h, size.w) and out.dtype == np.uint8
    assert set(np.unique(out).tolist()) <= set(np.unique(doc.layers[0].pixels).tolist())
    np.testing.assert_array_equal(doc.palette.entries, entries)
    _apply(doc, g).validate()
    assert not np.array_equal(out, scaled(doc, size).layers[0].pixels), (
        "RotSprite ran, rather than Nearest standing in for it"
    )


# Control: a 1x ring of a value not in the source, not edge replication, put it in
# the corners at 2x and 1.5x; red. Shrinks never sample a corner's outer sub-cells.
@pytest.mark.parametrize(
    "size", [Size(40, 48), Size(10, 12), Size(30, 36), Size(15, 18)],
    ids=["2x", "0.5x", "1.5x", "0.75x"],
)
def test_a_rotsprite_resize_keeps_the_image_edge(size):
    """Clamp, not outside: an opaque image (transparent index 5 in the palette
    but not in the pixels, no 0 anywhere) gains no 0 and keeps its corners."""
    doc = _sprite_doc()
    source = doc.layers[0].pixels
    source[source == 5] = 7
    assert not (source == 0).any() and not (source == 5).any()
    out = scaled(doc, size, Resample.ROTSPRITE).layers[0].pixels
    assert not (out == 0).any()
    for corner in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
        assert out[corner] == source[corner], corner


# Control: `scaled` falling back to Nearest above `rotsprite.MAX_CELLS` landed
# the Nearest result; red.
@pytest.mark.parametrize("make", [_sprite_doc, _sprite_rgba_doc], ids=["indexed", "rgba"])
def test_a_rotsprite_resize_ignores_the_move_tools_size_ceiling(monkeypatch, make):
    from daubed.core import rotsprite

    monkeypatch.setattr(rotsprite, "MAX_CELLS", 64)
    doc = make(h=32, w=32)
    rotsprite_result = scaled(doc, Size(48, 48), Resample.ROTSPRITE).layers[0].pixels
    nearest = scaled(doc, Size(48, 48)).layers[0].pixels
    assert not np.array_equal(rotsprite_result, nearest)


# ----------------------------------------------------------------------
# flipped
# ----------------------------------------------------------------------


def test_flipped_horizontal_pixels_and_offset():
    doc = _indexed_doc(h=2, w=3, fill=None, seed=2, offsets=Point(0, 1))
    original = doc.layers[0].pixels.copy()
    g = flipped(doc, horizontal=True)
    assert g.size == doc.size
    assert np.array_equal(g.layers[0].pixels, np.flip(original, axis=1))
    assert g.offsets == Point(3, 1)
    _apply(doc, g).validate()


def test_flipped_vertical_pixels_and_offset():
    doc = _indexed_doc(h=3, w=2, fill=None, seed=3, offsets=Point(1, 0))
    original = doc.layers[0].pixels.copy()
    g = flipped(doc, horizontal=False)
    assert np.array_equal(g.layers[0].pixels, np.flip(original, axis=0))
    assert g.offsets == Point(1, 3)
    _apply(doc, g).validate()


def test_flipped_result_is_contiguous():
    doc = _indexed_doc(h=4, w=6)
    assert flipped(doc, horizontal=True).layers[0].pixels.flags["C_CONTIGUOUS"]
    assert flipped(doc, horizontal=False).layers[0].pixels.flags["C_CONTIGUOUS"]


def test_flipped_rectangle_selection_stays_free():
    doc = _indexed_doc(h=6, w=8, selection=Selection.from_rect(Rect(1, 2, 3, 4)))
    g = flipped(doc, horizontal=True)
    assert g.selection.packed is None
    assert g.selection == Selection.from_rect(Rect(4, 2, 3, 4))
    _apply(doc, g).validate()


def test_flipped_masked_selection_round_trips_through_two_flips():
    pattern = np.array([[True, False, False], [True, True, False]])
    doc = _indexed_doc(h=6, w=8, selection=_mask_selection(Rect(1, 1, 3, 2), pattern))
    once = flipped(doc, horizontal=True)
    twice_doc = _apply(doc, once)
    twice = flipped(twice_doc, horizontal=True)
    assert twice.selection == doc.selection
    assert np.array_equal(
        twice.selection.window(twice.selection.bounds),
        doc.selection.window(doc.selection.bounds),
    )


# ----------------------------------------------------------------------
# rotated_quarter
# ----------------------------------------------------------------------


def test_rotated_quarter_swaps_size_and_matches_hand_rotated_pixels():
    doc = _indexed_doc(h=2, w=3, fill=None, seed=4)
    original = doc.layers[0].pixels.copy()
    g = rotated_quarter(doc, clockwise=True)
    assert g.size == Size(2, 3)
    assert np.array_equal(g.layers[0].pixels, np.rot90(original, k=-1))
    _apply(doc, g).validate()

    g_ccw = rotated_quarter(doc, clockwise=False)
    assert g_ccw.size == Size(2, 3)
    assert np.array_equal(g_ccw.layers[0].pixels, np.rot90(original, k=1))
    _apply(doc, g_ccw).validate()


def test_rotated_quarter_result_is_contiguous():
    doc = _indexed_doc(h=4, w=6)
    assert rotated_quarter(doc, clockwise=True).layers[0].pixels.flags["C_CONTIGUOUS"]


def test_rotated_quarter_moves_offset_and_selection():
    doc = _indexed_doc(
        h=3, w=5, offsets=Point(0, 0), selection=Selection.from_rect(Rect(0, 0, 2, 1))
    )
    g = rotated_quarter(doc, clockwise=True)
    assert g.offsets == Point(3, 0)
    assert g.selection == Selection.from_rect(Rect(2, 0, 1, 2))
    _apply(doc, g).validate()


def test_rotated_quarter_clockwise_then_anticlockwise_is_the_identity():
    """Control 3, the rotate_90 half: two independently-stated formulas, one
    applied to pixels, offset and selection alike."""
    pattern = np.array([[True, False], [False, True]])
    doc = _indexed_doc(
        h=5,
        w=7,
        offsets=Point(2, 3),
        selection=_mask_selection(Rect(1, 1, 2, 2), pattern),
    )
    original_pixels = doc.layers[0].pixels.copy()

    once = rotated_quarter(doc, clockwise=True)
    once_doc = _apply(doc, once)
    back = rotated_quarter(once_doc, clockwise=False)

    assert back.size == doc.size
    assert np.array_equal(back.layers[0].pixels, original_pixels)
    assert back.offsets == doc.offsets
    assert back.selection == doc.selection


# ----------------------------------------------------------------------
# rotated_half
# ----------------------------------------------------------------------


def test_rotated_half_matches_flip_h_then_flip_v_pixels_and_the_closed_form_offset():
    """Control 3, the rotate_180 half, in its amended (non-circular) form:
    the pixel comparison is a real cross-check between two different numpy
    paths, and the offset's expected value is the literal closed-form
    expression, not obtained by calling the flip functions."""
    doc = _indexed_doc(h=4, w=5, fill=None, seed=6, offsets=Point(1, 2))

    half = rotated_half(doc)

    once = flipped(doc, horizontal=True)
    once_doc = _apply(doc, once)
    h_then_v = flipped(once_doc, horizontal=False)

    assert np.array_equal(half.layers[0].pixels, h_then_v.layers[0].pixels)

    w, h = doc.size.w, doc.size.h
    x, y = doc.offsets.x, doc.offsets.y
    assert half.offsets == Point(w - x, h - y)
    _apply(doc, half).validate()


def test_rotated_half_result_is_contiguous():
    doc = _indexed_doc(h=4, w=6)
    assert rotated_half(doc).layers[0].pixels.flags["C_CONTIGUOUS"]


def test_rotated_half_twice_is_the_identity():
    pattern = np.array([[True, False], [False, True]])
    doc = _indexed_doc(
        h=5,
        w=7,
        offsets=Point(2, 3),
        selection=_mask_selection(Rect(1, 1, 2, 2), pattern),
    )
    original_pixels = doc.layers[0].pixels.copy()

    once = rotated_half(doc)
    once_doc = _apply(doc, once)
    twice = rotated_half(once_doc)

    assert twice.size == doc.size
    assert np.array_equal(twice.layers[0].pixels, original_pixels)
    assert twice.offsets == doc.offsets
    assert twice.selection == doc.selection


def test_rotated_half_rectangle_selection_stays_free():
    doc = _indexed_doc(h=6, w=8, selection=Selection.from_rect(Rect(1, 2, 3, 4)))
    g = rotated_half(doc)
    assert g.selection.packed is None
    _apply(doc, g).validate()


# ----------------------------------------------------------------------
# empty_value: consulted for canvas expansion only
# ----------------------------------------------------------------------


def test_empty_value_matches_what_canvas_resized_pads_with():
    doc = _indexed_doc(h=2, w=2, n=8, fill=3, transparent=(5,))
    assert empty_value(doc) == 5


# ----------------------------------------------------------------------
# offset_wrapped
# ----------------------------------------------------------------------


def test_offset_wrapped_pixels_match_a_hand_rolled_array():
    doc = _rgba_doc(h=5, w=7, seed=11)
    before = np.array(doc.layers[0].pixels, copy=True)

    geometry = geom_ops.offset_wrapped(doc, 3, 2)

    assert geometry.size == Size(7, 5)
    assert np.array_equal(
        geometry.layers[0].pixels, np.roll(before, (2, 3), axis=(0, 1))
    )


def test_offset_wrapped_result_is_contiguous():
    doc = _rgba_doc(h=5, w=7, seed=11)

    geometry = geom_ops.offset_wrapped(doc, 3, 2)

    assert geometry.layers[0].pixels.flags["C_CONTIGUOUS"]


def test_offset_wrapped_carries_the_offset_round_the_edge():
    """The one-way control. A round-trip assertion cannot serve here, since
    `x + dx - dx == x` holds with the modulo or without it: the offset has to
    start close enough to the edge that `dx` pushes it past."""
    doc = _rgba_doc(h=4, w=6, offsets=Point(5, 0))

    geometry = geom_ops.offset_wrapped(doc, 2, 0)

    assert geometry.offsets == Point(1, 0)


def test_offset_wrapped_carries_the_offset_round_the_other_edge():
    doc = _rgba_doc(h=4, w=6, offsets=Point(0, 1))

    geometry = geom_ops.offset_wrapped(doc, 0, -3)

    assert geometry.offsets == Point(0, 2)


def test_offset_wrapped_leaves_a_document_with_no_offsets_alone():
    doc = _rgba_doc(h=4, w=6, offsets=None)

    assert geom_ops.offset_wrapped(doc, 2, 1).offsets is None


def test_offset_wrapped_and_back_is_the_identity():
    """A different revert from the one-way test above: rolling the pixels
    while leaving the offset alone passes that one's mirror image and fails
    here."""
    doc = _indexed_doc(h=5, w=7, offsets=Point(2, 3), seed=4)
    before_pixels = np.array(doc.layers[0].pixels, copy=True)

    once = _apply(doc, geom_ops.offset_wrapped(doc, 3, 2))
    back = _apply(once, geom_ops.offset_wrapped(once, -3, -2))

    assert np.array_equal(back.layers[0].pixels, before_pixels)
    assert back.offsets == Point(2, 3)


def test_offset_wrapped_selection_straddling_the_wrap_becomes_two_regions():
    """`_translated_and_clipped` cannot express this: it would clip the part
    that ran off the edge away instead of bringing it back at the other side.
    The mask is the assertion, since both answers have the same bounds."""
    doc = _indexed_doc(h=4, w=8, selection=Selection.from_rect(Rect(6, 1, 2, 2)))

    geometry = geom_ops.offset_wrapped(doc, 3, 0)

    mask = geometry.selection.to_mask(Size(8, 4))
    expected = np.zeros((4, 8), dtype=bool)
    # Columns 6 and 7 move to 9 and 10, which wrap to 1 and 2.
    expected[1:3, 1:3] = True
    assert np.array_equal(mask, expected)


def test_offset_wrapped_selection_not_crossing_the_wrap_stays_a_free_rectangle():
    """`from_mask` routes through `_tighten`, so the commonest case costs the
    undo stack nothing rather than carrying a materialised mask."""
    doc = _indexed_doc(h=4, w=8, selection=Selection.from_rect(Rect(1, 1, 2, 2)))

    geometry = geom_ops.offset_wrapped(doc, 3, 0)

    assert geometry.selection.bounds == Rect(4, 1, 2, 2)
    assert geometry.selection.window(geometry.selection.bounds) is None


def test_offset_wrapped_by_a_whole_canvas_is_a_no_op():
    doc = _rgba_doc(h=4, w=6)

    assert geom_ops.offset_wrapped(doc, 6, 0) is None
    assert geom_ops.offset_wrapped(doc, 0, 4) is None
    assert geom_ops.offset_wrapped(doc, 0, 0) is None
    assert geom_ops.offset_wrapped(doc, -12, 8) is None


def test_offset_wrapped_result_validates():
    doc = _indexed_doc(h=5, w=7, offsets=Point(2, 3),
                       selection=Selection.from_rect(Rect(6, 1, 1, 2)), seed=9)

    _apply(doc, geom_ops.offset_wrapped(doc, 3, 2)).validate()


# ----------------------------------------------------------------------
# scaled: progress
# ----------------------------------------------------------------------


def _assert_never_backwards(calls, total):
    dones = [done for done, _total, _note in calls]
    assert all(t == total for _done, t, _note in calls), calls
    assert dones == sorted(dones), dones
    assert calls[-1][:2] == (total, total)


# Control: deleting the per-band `report` in the path a mode runs through
# (the nearest gather, the separable loop, RotSprite's edge-kept loop)
# turned that mode red.
@pytest.mark.parametrize(
    "mode",
    [Resample.NEAREST, Resample.BILINEAR, Resample.LANCZOS3, Resample.ROTSPRITE],
    ids=lambda mode: mode.value,
)
def test_scaled_reports_every_band_up_to_the_whole_run(monkeypatch, mode):
    """`_BAND_BYTES` is every band's budget, so at 1 every path runs a band
    per destination row."""
    from daubed.core import transform as transform_module
    from daubed.core.progress import RecordingProgress

    monkeypatch.setattr(transform_module, "_BAND_BYTES", 1)
    recorder = RecordingProgress()
    doc = _rgba_doc(h=10, w=12, seed=4)

    geom_ops.scaled(doc, Size(18, 15), mode, progress=recorder)

    in_progress = [call for call in recorder.calls if call[0] < 15]
    assert len(in_progress) >= 2, recorder.calls
    _assert_never_backwards(recorder.calls, 15)


# Controls: dropping `progress_offset` from the per-layer call went
# backwards; leaving the selection out of the total stopped short of 4 x 9,
# and resampling it without the progress left nothing in its chunk.
def test_scaled_reports_three_layers_and_the_selection_as_one_run(monkeypatch):
    from daubed.core import transform as transform_module
    from daubed.core.progress import RecordingProgress

    monkeypatch.setattr(transform_module, "_BAND_BYTES", 1)
    recorder = RecordingProgress()
    doc = _rgba_doc(h=6, w=8, selection=Selection.from_rect(Rect(1, 1, 5, 3)), seed=2)
    for name in ("L1", "L2"):
        doc.layers.append(
            Layer(pixels=np.array(doc.layers[0].pixels[::-1], copy=True), name=name)
        )
    size = Size(12, 9)

    geometry = geom_ops.scaled(doc, size, progress=recorder)

    assert geometry.selection is not None
    total = 4 * size.h
    _assert_never_backwards(recorder.calls, total)
    dones = {done for done, _total, _note in recorder.calls}
    assert {size.h, 2 * size.h, 3 * size.h} <= dones
    assert any(3 * size.h < done < total for done in dones), sorted(dones)
