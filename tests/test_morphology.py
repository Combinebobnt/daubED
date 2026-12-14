"""Morphology: `dilate_mask`/`erode_mask` as standalone primitives, and
`MorphologyOperation`'s index-space/alpha-space behaviour on top of them.

Qt-free, like `daubed.ops` itself: every test here builds a plain `Document`
and drives `apply` with a literal `dict`, never a window.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.geometry import Rect
from daubed.core.history.snapshot import SnapshotItem
from daubed.core.selection import Selection
from daubed.ops import kernel as kernel_module
from daubed.ops.base import Availability
from daubed.ops.morphology import (
    DILATE_TILE,
    ERODE_TILE,
    MorphologyOperation,
    dilate_mask,
    dilate_mask_cross,
    erode_mask,
    erode_mask_cross,
)
from tests.ops_fixtures import adversarial_palette, indexed_doc, rgba_doc

# ----------------------------------------------------------------------
# dilate_mask / erode_mask: standalone primitive
# ----------------------------------------------------------------------


def test_dilate_mask_grows_a_single_true_cell_by_the_window():
    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 2] = True
    grown = dilate_mask(mask, width=3, height=3)
    expected = np.zeros((5, 5), dtype=bool)
    expected[1:4, 1:4] = True
    np.testing.assert_array_equal(grown, expected)


def test_erode_mask_shrinks_a_solid_block_by_the_window():
    mask = np.zeros((5, 5), dtype=bool)
    mask[1:4, 1:4] = True
    shrunk = erode_mask(mask, width=3, height=3)
    expected = np.zeros((5, 5), dtype=bool)
    expected[2, 2] = True
    np.testing.assert_array_equal(shrunk, expected)


def test_dilate_and_erode_reject_an_even_sized_window():
    mask = np.zeros((4, 4), dtype=bool)
    with pytest.raises(ValueError, match="odd"):
        dilate_mask(mask, width=4, height=3)
    with pytest.raises(ValueError, match="odd"):
        erode_mask(mask, width=3, height=4)


def test_dilate_and_erode_reject_a_non_boolean_mask():
    mask = np.zeros((4, 4), dtype=np.uint8)
    with pytest.raises(TypeError):
        dilate_mask(mask, width=3, height=3)
    with pytest.raises(TypeError):
        erode_mask(mask, width=3, height=3)


def test_dilate_mask_is_rectangular_not_square_when_width_and_height_differ():
    mask = np.zeros((7, 7), dtype=bool)
    mask[3, 3] = True
    grown = dilate_mask(mask, width=5, height=1)
    expected = np.zeros((7, 7), dtype=bool)
    expected[3, 1:6] = True  # 1 row tall, 5 columns wide
    np.testing.assert_array_equal(grown, expected)


def _cells(*rows: str) -> np.ndarray:
    return np.array([[c == "#" for c in row] for row in rows], dtype=bool)


def test_one_cross_step_grows_a_cell_into_a_plus_with_no_corners():
    """Revert: build the cross from the 3x3 square, and the corners fill."""
    mask = _cells(".....", ".....", "..#..", ".....", ".....")

    np.testing.assert_array_equal(
        dilate_mask_cross(mask, 1),
        _cells(".....", "..#..", ".###.", "..#..", "....."),
    )


def test_two_cross_steps_reach_a_diamond():
    mask = _cells(".....", ".....", "..#..", ".....", ".....")

    np.testing.assert_array_equal(
        dilate_mask_cross(mask, 2),
        _cells("..#..", ".###.", "#####", ".###.", "..#.."),
    )


def test_a_cross_erode_keeps_only_cells_whose_four_neighbours_are_set():
    plus = _cells(".....", "..#..", ".###.", "..#..", ".....")
    block = _cells(".....", ".###.", ".###.", ".###.", ".....")

    np.testing.assert_array_equal(
        erode_mask_cross(plus, 1), _cells(".....", ".....", "..#..", ".....", ".....")
    )
    np.testing.assert_array_equal(
        erode_mask_cross(block, 1), _cells(".....", ".....", "..#..", ".....", ".....")
    )


def test_the_cross_masks_treat_past_the_edge_as_empty():
    """False shifted in, not the edge repeated: a full mask loses its border
    ring to one erode step, and a cell on the edge does not grow past it."""
    full = np.ones((4, 5), dtype=bool)
    eroded = erode_mask_cross(full, 1)
    assert not eroded[0].any() and not eroded[-1].any()
    assert not eroded[:, 0].any() and not eroded[:, -1].any()
    assert eroded[1:3, 1:4].all()

    corner = _cells("#..", "...", "...")
    np.testing.assert_array_equal(dilate_mask_cross(corner, 1), _cells("##.", "#..", "..."))


def test_zero_cross_steps_is_the_identity():
    mask = _cells(".#.", "##.", "...")
    np.testing.assert_array_equal(dilate_mask_cross(mask, 0), mask)
    np.testing.assert_array_equal(erode_mask_cross(mask, 0), mask)


# ----------------------------------------------------------------------
# Availability: index-space effect under a selection is *not* refused
#
# Control: reverted by temporarily adding `refuse_indexed_selection` to
# `MorphologyOperation.availability` (the reflex regression for a pixel
# edit that a selection genuinely narrows) and watching this test, and the
# mask-scoping test below, fail.
# See the module docstring for how it was actually verified.
# ----------------------------------------------------------------------


def test_morphology_is_available_on_an_indexed_document_with_no_selection():
    assert MorphologyOperation().availability(indexed_doc()).enabled is True


def test_morphology_is_available_on_an_indexed_document_with_a_selection():
    doc = indexed_doc()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    availability = MorphologyOperation().availability(doc)
    assert availability == Availability(True)


def test_morphology_is_available_on_a_truecolour_document_with_a_selection():
    doc = rgba_doc()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    assert MorphologyOperation().availability(doc).enabled is True


# ----------------------------------------------------------------------
# Indexed dilate/erode correctness, on `adversarial_palette` (transparent
# index 4, not 0): a bug that hardcoded index 0 as "background" would pass
# every other indexed fixture in this suite and fail only here.
# ----------------------------------------------------------------------


def _solid_indexed_doc(*, w=9, h=9, opaque_index=5, transparent_index=4):
    palette = adversarial_palette()
    assert palette.transparent_index == transparent_index
    doc = indexed_doc(palette, w=w, h=h)
    doc.layers[0].pixels[:, :] = transparent_index
    doc.layers[0].pixels[3:6, 3:6] = opaque_index
    return doc


def test_indexed_dilate_grows_the_opaque_region_with_a_real_existing_index():
    doc = _solid_indexed_doc()
    changed = MorphologyOperation().apply(
        doc, {"mode": "dilate", "width": 3, "height": 3, "linked": False}
    )
    assert changed is True
    pixels = doc.layers[0].pixels
    # Grown by one ring: rows/cols 2..6 now carry the opaque index.
    np.testing.assert_array_equal(pixels[2:7, 2:7], 5)
    # Outside the grown ring: still the transparent index.
    assert pixels[1, 1] == 4
    assert pixels[7, 7] == 4
    # No invented index: every written value is one that was already opaque.
    assert set(np.unique(pixels)) <= {4, 5}


def test_indexed_erode_shrinks_the_opaque_region_to_the_transparent_index():
    doc = _solid_indexed_doc()
    changed = MorphologyOperation().apply(
        doc, {"mode": "erode", "width": 3, "height": 3, "linked": False}
    )
    assert changed is True
    pixels = doc.layers[0].pixels
    # A 3x3 solid block eroded by a 3x3 window leaves only its centre pixel.
    np.testing.assert_array_equal(pixels[4, 4], 5)
    np.testing.assert_array_equal(pixels[3:6, 3:6] != 5, [
        [True, True, True],
        [True, False, True],
        [True, True, True],
    ])
    # Everywhere eroded away is the real transparent index, not index 0.
    assert pixels[3, 3] == 4


def test_indexed_erode_with_no_transparent_index_is_a_no_op():
    entries = np.array(
        [[10, 20, 30, 255], [40, 50, 60, 255]], dtype=np.uint8
    )  # every entry opaque: no transparent_index at all
    from daubed.core.palette import Palette

    palette = Palette(entries=entries)
    assert palette.transparent_index is None
    doc = indexed_doc(palette, w=6, h=6)
    before = doc.layers[0].pixels.copy()
    changed = MorphologyOperation().apply(
        doc, {"mode": "erode", "width": 3, "height": 3, "linked": False}
    )
    assert changed is False
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert doc.history.undo_items() == ()


# ----------------------------------------------------------------------
# Truecolour dilate/erode correctness: operates on alpha.
# ----------------------------------------------------------------------


def _solid_rgba_doc(*, w=9, h=9):
    doc = rgba_doc(w=w, h=h)
    pixels = doc.layers[0].pixels
    pixels[:, :, :] = 0
    pixels[3:6, 3:6] = (10, 20, 30, 200)
    return doc


def test_truecolour_dilate_grows_the_alpha_footprint_copying_a_real_neighbour():
    doc = _solid_rgba_doc()
    changed = MorphologyOperation().apply(
        doc, {"mode": "dilate", "width": 3, "height": 3, "linked": False}
    )
    assert changed is True
    pixels = doc.layers[0].pixels
    expected = np.tile(np.array([10, 20, 30, 200], dtype=np.uint8), (5, 5, 1))
    np.testing.assert_array_equal(pixels[2:7, 2:7], expected)
    np.testing.assert_array_equal(pixels[1, 1], (0, 0, 0, 0))


def test_truecolour_erode_shrinks_the_alpha_footprint_to_zero_alpha():
    doc = _solid_rgba_doc()
    changed = MorphologyOperation().apply(
        doc, {"mode": "erode", "width": 3, "height": 3, "linked": False}
    )
    assert changed is True
    pixels = doc.layers[0].pixels
    assert pixels[4, 4, 3] == 200
    assert pixels[3, 3, 3] == 0
    # RGB left alone even where alpha went to zero: erode never invents a
    # colour, it just stops the pixel being opaque.
    np.testing.assert_array_equal(pixels[3, 3, :3], (10, 20, 30))


# ----------------------------------------------------------------------
# Linked: apply() uses Width for Height too, regardless of Height's own value
# ----------------------------------------------------------------------


def test_linked_uses_width_for_height_regardless_of_the_stored_height():
    doc_linked = _solid_indexed_doc()
    MorphologyOperation().apply(
        doc_linked, {"mode": "dilate", "width": 3, "height": 9, "linked": True}
    )
    doc_square = _solid_indexed_doc()
    MorphologyOperation().apply(
        doc_square, {"mode": "dilate", "width": 3, "height": 3, "linked": False}
    )
    np.testing.assert_array_equal(
        doc_linked.layers[0].pixels, doc_square.layers[0].pixels
    )


def test_unlinked_honours_a_different_width_and_height():
    doc = _solid_indexed_doc(w=11, h=11)
    doc.layers[0].pixels[:, :] = 4
    doc.layers[0].pixels[5, 5] = 5
    MorphologyOperation().apply(
        doc, {"mode": "dilate", "width": 5, "height": 1, "linked": False}
    )
    pixels = doc.layers[0].pixels
    np.testing.assert_array_equal(pixels[5, 3:8], 5)  # 5 wide
    assert pixels[4, 5] == 4  # 1 tall: no vertical growth
    assert pixels[6, 5] == 4


# ----------------------------------------------------------------------
# Width/Height are forced odd
# ----------------------------------------------------------------------


def test_an_even_width_is_rounded_up_to_odd():
    doc_even = _solid_indexed_doc(w=11, h=11)
    doc_even.layers[0].pixels[:, :] = 4
    doc_even.layers[0].pixels[5, 5] = 5
    MorphologyOperation().apply(
        doc_even, {"mode": "dilate", "width": 4, "height": 4, "linked": False}
    )

    doc_odd = _solid_indexed_doc(w=11, h=11)
    doc_odd.layers[0].pixels[:, :] = 4
    doc_odd.layers[0].pixels[5, 5] = 5
    MorphologyOperation().apply(
        doc_odd, {"mode": "dilate", "width": 5, "height": 5, "linked": False}
    )

    np.testing.assert_array_equal(
        doc_even.layers[0].pixels, doc_odd.layers[0].pixels
    )


# ----------------------------------------------------------------------
# Selection scoping: edits stay inside the mask
#
# Uses a non-rectangular mask, the same way `test_kernel.py`'s own selection
# control does, since a rectangular selection never reaches the masked
# `np.where` branch (`Selection.window` answers a rectangle with `None`).
# ----------------------------------------------------------------------


def test_selection_mask_writes_only_the_masked_cells_inside_its_bounds():
    doc_full = _solid_indexed_doc(w=10, h=10)
    MorphologyOperation().apply(
        doc_full, {"mode": "dilate", "width": 3, "height": 3, "linked": False}
    )
    unselected_result = doc_full.layers[0].pixels.copy()

    doc_sel = _solid_indexed_doc(w=10, h=10)
    baseline = doc_sel.layers[0].pixels.copy()
    bounds = Rect(1, 1, 6, 6)
    mask = np.zeros((bounds.h, bounds.w), dtype=bool)
    mask[0, :] = True
    mask[:, -1] = True
    doc_sel.selection = Selection.from_mask(bounds, mask)
    assert doc_sel.selection.bounds == bounds

    changed = MorphologyOperation().apply(
        doc_sel, {"mode": "dilate", "width": 3, "height": 3, "linked": False}
    )
    assert changed is True
    selected_result = doc_sel.layers[0].pixels

    full_mask = np.zeros((10, 10), dtype=bool)
    full_mask[bounds.slices()] = mask

    np.testing.assert_array_equal(
        selected_result[full_mask], unselected_result[full_mask]
    )
    np.testing.assert_array_equal(
        selected_result[~full_mask], baseline[~full_mask]
    )


# ----------------------------------------------------------------------
# Control: leaves an indexed document's palette and save_bit_depth untouched
#
# Verified by temporarily routing `_seam`'s indexed branch through a palette mutation
# and watching this test fail; see the module docstring for the actual run.
# ----------------------------------------------------------------------


def test_indexed_dilate_leaves_the_palette_and_save_bit_depth_untouched():
    doc = _solid_indexed_doc()
    palette_before = doc.palette
    depth_before = doc.save_bit_depth
    changed = MorphologyOperation().apply(
        doc, {"mode": "dilate", "width": 3, "height": 3, "linked": False}
    )
    assert changed is True
    assert doc.palette is palette_before
    assert doc.save_bit_depth == depth_before


def test_indexed_erode_leaves_the_palette_and_save_bit_depth_untouched():
    doc = _solid_indexed_doc()
    palette_before = doc.palette
    depth_before = doc.save_bit_depth
    changed = MorphologyOperation().apply(
        doc, {"mode": "erode", "width": 3, "height": 3, "linked": False}
    )
    assert changed is True
    assert doc.palette is palette_before
    assert doc.save_bit_depth == depth_before


# ----------------------------------------------------------------------
# History
# ----------------------------------------------------------------------


def test_indexed_dilate_records_exactly_one_snapshot_with_touch_before_record():
    doc = _solid_indexed_doc()
    layer = doc.layers[0]
    revision_before = layer.revision
    MorphologyOperation().apply(
        doc, {"mode": "dilate", "width": 3, "height": 3, "linked": False}
    )
    assert layer.revision == revision_before + 1
    items = doc.history.undo_items()
    assert len(items) == 1
    assert isinstance(items[0], SnapshotItem)
    assert items[0].description == "Dilate"


def test_a_true_no_op_records_nothing():
    doc = indexed_doc()
    # 1x1 structuring element changes nothing regardless of mode.
    changed = MorphologyOperation().apply(
        doc, {"mode": "dilate", "width": 1, "height": 1, "linked": False}
    )
    assert changed is False
    assert doc.history.undo_items() == ()


# ----------------------------------------------------------------------
# Control: the result is the same whether or not the work is split into
# tiles, checked against a slow reference built from the document's own
# coordinates rather than from whatever window an implementation reads.
#
# Every other document in this file fits inside one 256-pixel tile, so none
# of them can see a tile-seam defect at all. These use 300x300, which is
# 256 + 44 on both axes, so the final tile is ragged in both directions and
# a dropped halo row has somewhere to show itself.
#
# The reference deliberately does not share code with the implementation:
# it shifts the whole document array per offset, filling from outside the
# canvas with "not opaque", which is the same thing the validity mask means
# and is the one part a sub-window cannot work out for itself.
# ----------------------------------------------------------------------


def _shift_from_document(array: np.ndarray, dy: int, dx: int, fill):
    """`out[y, x] = array[y + dy, x + dx]`, with `fill` outside the canvas."""
    h, w = array.shape[0], array.shape[1]
    out = np.full_like(array, fill)
    src_rows = slice(max(0, dy), min(h, h + dy))
    dst_rows = slice(max(0, -dy), min(h, h - dy))
    src_cols = slice(max(0, dx), min(w, w + dx))
    dst_cols = slice(max(0, -dx), min(w, w - dx))
    out[dst_rows, dst_cols] = array[src_rows, src_cols]
    return out


def _window_offsets(width: int, height: int):
    """The structuring element's cells, nearest first: Chebyshev distance,
    then each axis's own distance, then scan order. The same tie-break the
    dilate fill documents, restated here so the reference does not import it.
    """
    half_w, half_h = width // 2, height // 2
    return sorted(
        (
            (dy, dx)
            for dy in range(-half_h, half_h + 1)
            for dx in range(-half_w, half_w + 1)
        ),
        key=lambda o: (max(abs(o[0]), abs(o[1])), abs(o[0]), abs(o[1]), o[0], o[1]),
    )


def _reference_morphology(pixels, opaque, *, mode, width, height):
    """`(new_pixels, new_opaque)` for `mode` over a `width` x `height`
    element, computed over the whole document in one pass."""
    offsets = _window_offsets(width, height)
    if mode == "dilate":
        new_opaque = np.zeros_like(opaque)
        for dy, dx in offsets:
            new_opaque |= _shift_from_document(opaque, dy, dx, False)
    else:
        new_opaque = np.ones_like(opaque)
        for dy, dx in offsets:
            new_opaque &= _shift_from_document(opaque, dy, dx, False)

    filled = pixels.copy()
    if mode == "dilate":
        done = opaque.copy()
        for dy, dx in offsets:
            available = _shift_from_document(opaque, dy, dx, False) & ~done
            if not available.any():
                continue
            source = _shift_from_document(pixels, dy, dx, 0)
            filled[available] = source[available]
            done |= available
    return filled, new_opaque


def _seam_pattern(seam: int, size: int):
    """The boolean opaque map both fixtures share, drawn around `seam`.

    `seam` is where the tile boundary falls, which is the mode's own tile
    edge: the two modes do not share one. Every feature is placed relative to
    it, so the same pattern discriminates at either.
    """
    yy, xx = np.mgrid[0:size, 0:size]
    distance = (yy - seam) ** 2 + (xx - seam) ** 2
    # A ring centred on the seam corner, plus a bar crossing the vertical seam.
    parts = (distance > 30**2) & (distance < 70**2)
    bar = np.zeros((size, size), dtype=bool)
    bar[seam - 6 : seam + 6, 40 : seam + 34] = True
    # Opaque content hard against all four canvas edges, so a dilate that
    # treated a clamp-repeated edge pixel as a real neighbour, or an erode
    # that treated outside-the-canvas as opaque, both show up here.
    edges = np.zeros((size, size), dtype=bool)
    edges[0, 100:160] = True
    edges[-1, 100:160] = True
    edges[100:160, 0] = True
    edges[100:160, -1] = True
    # Bars ending exactly on the seam, so the only opaque neighbour a dilate
    # can grow the first cell past it from lives in the other tile.
    stubs = np.zeros((size, size), dtype=bool)
    stubs[70:90, seam - 56 : seam] = True
    stubs[seam - 56 : seam, 70:90] = True
    # Isolated single cells at every column across the seam, spaced far
    # enough apart in the other axis that no second opaque cell can stand in
    # for one. The seam does not sit exactly at the tile edge: the halo
    # shifts it by the radius, which differs per element size, so covering a
    # range of columns is what guarantees one cell whose growth is reachable
    # only from the other tile's halo.
    probes = np.zeros((size, size), dtype=bool)
    seam_cols = np.arange(seam - 10, seam + 2)
    far_rows = np.arange(12) * 12 + 40
    probes[far_rows, seam_cols] = True
    probes[seam_cols, far_rows] = True
    scatter = np.zeros((size, size), dtype=bool)
    scatter[::37, ::41] = True
    return parts, bar, edges, stubs, probes, scatter


def _seam_crossing_indexed_doc(*, seam=DILATE_TILE, margin=44):
    """An indexed document whose opaque region straddles both tile seams, on
    the palette whose transparent index is 4 rather than 0.

    `seam + margin` on both axes, so the final tile is ragged in both
    directions and a dropped halo row has somewhere to show itself.
    """
    size = seam + margin
    palette = adversarial_palette()
    doc = indexed_doc(palette, w=size, h=size)
    pixels = doc.layers[0].pixels
    pixels[:, :] = 4
    ring, bar, edges, stubs, probes, scatter = _seam_pattern(seam, size)
    pixels[ring] = 5
    pixels[scatter] = 7
    pixels[bar] = 6
    pixels[edges] = 5
    pixels[stubs] = 6
    pixels[probes] = 5
    return doc


def _seam_crossing_rgba_doc(*, seam=DILATE_TILE, margin=44):
    size = seam + margin
    doc = rgba_doc(w=size, h=size)
    pixels = doc.layers[0].pixels
    pixels[:, :, 3] = 0
    for part in _seam_pattern(seam, size):
        pixels[part, 3] = 255
    return doc


def _seam_for(mode: str) -> int:
    """The tile edge the mode actually uses, so a fixture sized for one mode
    is never a single tile for the other. Reading the constants rather than
    repeating them keeps these tests honest if a measurement moves one."""
    return ERODE_TILE if mode == "erode" else DILATE_TILE


@pytest.mark.parametrize("mode", ["dilate", "erode"])
@pytest.mark.parametrize("width,height", [(3, 3), (5, 9)])
def test_indexed_morphology_across_a_tile_seam_matches_a_document_wide_reference(
    mode, width, height
):
    doc = _seam_crossing_indexed_doc(seam=_seam_for(mode))
    before = doc.layers[0].pixels.copy()
    opaque = before != 4
    filled, new_opaque = _reference_morphology(
        before, opaque, mode=mode, width=width, height=height
    )
    if mode == "dilate":
        expected = np.where(new_opaque & ~opaque, filled, before)
    else:
        expected = np.where(opaque & ~new_opaque, np.uint8(4), before)

    MorphologyOperation().apply(
        doc, {"mode": mode, "width": width, "height": height, "linked": False}
    )
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


@pytest.mark.parametrize("mode", ["dilate", "erode"])
def test_truecolour_morphology_across_a_tile_seam_matches_a_document_wide_reference(mode):
    doc = _seam_crossing_rgba_doc(seam=_seam_for(mode))
    before = doc.layers[0].pixels.copy()
    opaque = before[:, :, 3] != 0
    filled, new_opaque = _reference_morphology(
        before, opaque, mode=mode, width=3, height=3
    )
    expected = before.copy()
    if mode == "dilate":
        grown = new_opaque & ~opaque
        expected[grown] = filled[grown]
    else:
        expected[opaque & ~new_opaque, 3] = 0

    MorphologyOperation().apply(
        doc, {"mode": mode, "width": 3, "height": 3, "linked": False}
    )
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


@pytest.mark.parametrize("mode", ["dilate", "erode"])
def test_indexed_morphology_is_bit_identical_at_one_worker_and_at_the_cap(mode, monkeypatch):
    """The kernel is position-sensitive (the validity mask is a function of
    where a tile is, not of what it contains), so this asks the question a
    bare-array comparison cannot: does splitting the same document across
    threads land the same pixels. The fixture's transparent index is 4, so a
    tile that wrote index 0 instead reads as a defect rather than as a no-op.
    """
    results = []
    for workers in (1, kernel_module._default_workers()):
        monkeypatch.setattr(kernel_module, "_default_workers", lambda w=workers: w)
        doc = _seam_crossing_indexed_doc(seam=_seam_for(mode), margin=_seam_for(mode) + 12)
        MorphologyOperation().apply(
            doc, {"mode": mode, "width": 5, "height": 9, "linked": False}
        )
        results.append(doc.layers[0].pixels.copy())

    assert kernel_module._default_workers() > 1  # or the two runs are the same run
    np.testing.assert_array_equal(results[0], results[1])


def test_truecolour_morphology_is_bit_identical_at_one_worker_and_at_the_cap(monkeypatch):
    results = []
    for workers in (1, kernel_module._default_workers()):
        monkeypatch.setattr(kernel_module, "_default_workers", lambda w=workers: w)
        doc = _seam_crossing_rgba_doc(seam=DILATE_TILE, margin=DILATE_TILE + 12)
        MorphologyOperation().apply(
            doc, {"mode": "dilate", "width": 3, "height": 3, "linked": False}
        )
        results.append(doc.layers[0].pixels.copy())

    np.testing.assert_array_equal(results[0], results[1])


def test_dilate_values_and_its_cross_are_a_brute_force_max():
    from daubed.ops.morphology import dilate_values, dilate_values_cross

    rng = np.random.default_rng(5)
    values = rng.random((9, 11))
    h, w = values.shape
    for size in (1, 3, 5):
        half = size // 2
        expected = np.empty_like(values)
        for y in range(h):
            for x in range(w):
                ys = np.clip(np.arange(y - half, y + half + 1), 0, h - 1)
                xs = np.clip(np.arange(x - half, x + half + 1), 0, w - 1)
                expected[y, x] = values[np.ix_(ys, xs)].max()
        np.testing.assert_array_equal(dilate_values(values, width=size, height=size), expected)
    for steps in (0, 1, 2):
        expected = np.empty_like(values)
        for y in range(h):
            for x in range(w):
                expected[y, x] = max(
                    (values[y + dy, x + dx] if 0 <= y + dy < h and 0 <= x + dx < w else -1.0)
                    for dy in range(-steps, steps + 1)
                    for dx in range(-steps, steps + 1)
                    if abs(dy) + abs(dx) <= steps
                )
        np.testing.assert_array_equal(dilate_values_cross(values, steps, floor=-1.0), expected)


def _disc_brute_force(values, radius):
    h, w = values.shape
    expected = np.empty_like(values)
    for y in range(h):
        for x in range(w):
            expected[y, x] = max(
                values[y + dy, x + dx]
                for dy in range(-radius, radius + 1)
                for dx in range(-radius, radius + 1)
                if dx * dx + dy * dy <= radius * radius and 0 <= y + dy < h and 0 <= x + dx < w
            )
    return expected


@pytest.mark.parametrize("radius", range(7))
@pytest.mark.parametrize("shape", [(9, 11), (3, 14), (12, 2)])
def test_dilate_values_disc_is_a_brute_force_disc_maximum(radius, shape):
    from daubed.ops.morphology import dilate_values_disc

    rng = np.random.default_rng(radius * 100 + shape[0])
    for values in (
        rng.integers(0, 256, shape, dtype=np.uint8),
        rng.random(shape),
    ):
        np.testing.assert_array_equal(
            dilate_values_disc(values, radius), _disc_brute_force(values, radius)
        )


def test_dilate_values_disc_radius_one_is_the_cross_step():
    from daubed.ops.morphology import dilate_values_cross, dilate_values_disc

    values = np.random.default_rng(11).integers(0, 256, (10, 13), dtype=np.uint8)
    np.testing.assert_array_equal(
        dilate_values_disc(values, 1), dilate_values_cross(values, 1, floor=0)
    )


def test_dilate_values_disc_grows_a_dot_into_a_round_disc():
    from daubed.ops.morphology import dilate_values_disc

    values = np.zeros((11, 11), dtype=np.uint8)
    values[5, 5] = 255
    grown = dilate_values_disc(values, 3)
    ys, xs = np.mgrid[-5:6, -5:6]
    np.testing.assert_array_equal(grown == 255, xs * xs + ys * ys <= 9)
    assert dilate_values_disc(values, 3).dtype == np.uint8


def test_dilate_values_disc_refuses_a_negative_radius():
    from daubed.ops.morphology import dilate_values_disc

    with pytest.raises(ValueError):
        dilate_values_disc(np.zeros((3, 3), dtype=np.uint8), -1)
