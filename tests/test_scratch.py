"""Copy-on-first-touch pixel scratch storage: CloneScratch, TileScratch and
the open_scratch() size gate between them.

Modeled on tests/test_history.py's house style: synthetic Layer fixtures
built inline, test_a_<subject>_<verb phrase> names.

The module's own docstring lists four properties this repo has gotten wrong
before (idempotent note(), narrow restore/build on a huge canvas, the
packed-vs-None branch, and restore() not touching untouched tiles). Each of
those four gets a test explicitly designed to catch a plausible regression,
not just to exercise the happy path.
"""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from daubed.core.geometry import Rect, bounding_rect_of_mask
from daubed.core.history.scratch import (
    CLONE_THRESHOLD_BYTES,
    CloneScratch,
    TileScratch,
    open_scratch,
)
from daubed.core.layer import Layer, PixelKind
from daubed.core.selection import pack_mask, unpack_mask


def make_index_layer(w: int, h: int, seed: int = 1, high: int = 200) -> Layer:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, high, size=(h, w), dtype=np.uint8)
    return Layer(pixels=pixels)


def make_rgba_layer(w: int, h: int, seed: int = 1) -> Layer:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    return Layer(pixels=pixels)


# ----------------------------------------------------------------------
# open_scratch: the size gate
# ----------------------------------------------------------------------


def test_open_scratch_below_threshold_clones():
    # 2048 * 2047 = 4192256 bytes, just under CLONE_THRESHOLD_BYTES.
    layer = make_index_layer(2047, 2048)
    assert layer.pixels.nbytes < CLONE_THRESHOLD_BYTES
    scratch = open_scratch(layer)
    assert isinstance(scratch, CloneScratch)


def test_open_scratch_at_threshold_tiles():
    # 2048 * 2048 = 4194304 bytes, exactly CLONE_THRESHOLD_BYTES: "at or
    # above" means this must already be a TileScratch.
    layer = make_index_layer(2048, 2048)
    assert layer.pixels.nbytes == CLONE_THRESHOLD_BYTES
    scratch = open_scratch(layer)
    assert isinstance(scratch, TileScratch)


# ----------------------------------------------------------------------
# CloneScratch
# ----------------------------------------------------------------------


def test_a_clone_scratchs_note_is_a_no_op():
    layer = make_index_layer(6, 6)
    before = layer.pixels.copy()
    scratch = CloneScratch(before=layer.clone_content())
    scratch.note(Rect(1, 1, 2, 2))
    scratch.note(Rect(0, 0, 6, 6))
    np.testing.assert_array_equal(scratch.window(Rect(0, 0, 6, 6)), before)


def test_a_clone_scratchs_window_holds_the_pre_edit_pixels():
    layer = make_index_layer(6, 6)
    before = layer.pixels.copy()
    scratch = CloneScratch(before=layer.clone_content())
    layer.pixels[:] = 99  # dirty the live layer after the clone was taken
    rect = Rect(2, 1, 3, 2)
    np.testing.assert_array_equal(scratch.window(rect), before[rect.slices()])


def test_a_clone_scratchs_restore_copies_the_whole_layer_back():
    layer = make_index_layer(6, 6)
    before = layer.pixels.copy()
    scratch = CloneScratch(before=layer.clone_content())
    layer.pixels[2:4, 1:3] = 250
    bounds = scratch.restore(layer)
    assert bounds == Rect(0, 0, 6, 6)
    np.testing.assert_array_equal(layer.pixels, before)


def test_a_clone_scratchs_touched_bounds_is_the_whole_layer_without_any_note():
    layer = make_index_layer(6, 4)
    scratch = CloneScratch(before=layer.clone_content())
    assert scratch.touched_bounds == Rect(0, 0, 6, 4)


def test_a_clone_scratchs_nbytes_is_the_clones_nbytes():
    layer = make_rgba_layer(5, 3)
    scratch = CloneScratch(before=layer.clone_content())
    assert scratch.nbytes == layer.pixels.nbytes


# ----------------------------------------------------------------------
# TileScratch: basic mechanics
# ----------------------------------------------------------------------


def test_a_tile_scratchs_window_assembles_across_several_tiles():
    layer = make_index_layer(10, 10)
    original = layer.pixels.copy()
    scratch = TileScratch(layer, tile_size=4)
    rect = Rect(2, 2, 5, 5)  # spans tiles (0,0) (0,1) (1,0) (1,1)
    scratch.note(rect)
    layer.pixels[:] = 77
    np.testing.assert_array_equal(scratch.window(rect), original[rect.slices()])


def test_a_tile_scratchs_touched_bounds_is_none_before_any_note():
    layer = make_index_layer(8, 8)
    scratch = TileScratch(layer, tile_size=4)
    assert scratch.touched_bounds is None
    assert scratch.restore(layer) is None


def test_a_tile_scratchs_window_raises_loudly_outside_noted_territory():
    layer = make_index_layer(8, 8)
    scratch = TileScratch(layer, tile_size=4)
    scratch.note(Rect(0, 0, 2, 2))
    with pytest.raises(AssertionError):
        scratch.window(Rect(0, 0, 8, 8))


def test_a_tile_scratchs_nbytes_counts_only_noted_tiles():
    layer = make_index_layer(8, 8)
    scratch = TileScratch(layer, tile_size=4)
    scratch.note(Rect(0, 0, 2, 2))  # one 4x4 tile
    assert scratch.nbytes == 4 * 4


# ----------------------------------------------------------------------
# Control 1: note() idempotency across overlapping calls
# ----------------------------------------------------------------------


def test_a_tile_scratchs_note_does_not_recapture_an_already_noted_tile():
    """note(A), dirty inside A, note(B) overlapping A: window(A) must still
    read what was there before either dirtying, not the mid-stroke state a
    buggy second note() would re-copy."""
    layer = make_index_layer(12, 12)
    original = layer.pixels.copy()
    scratch = TileScratch(layer, tile_size=4)

    rect_a = Rect(0, 0, 6, 6)
    scratch.note(rect_a)
    layer.pixels[rect_a.slices()] = 255

    rect_b = Rect(3, 3, 6, 6)  # overlaps rect_a's tiles, adds new ones too
    scratch.note(rect_b)
    layer.pixels[rect_b.slices()] = 111

    np.testing.assert_array_equal(scratch.window(rect_a), original[rect_a.slices()])


# ----------------------------------------------------------------------
# Control 2: restore()/build() scale with the edited region, not the canvas
# ----------------------------------------------------------------------


def test_a_tile_scratchs_build_and_restore_bounds_are_proportional_to_the_dab():
    layer = make_index_layer(2000, 2000)
    scratch = TileScratch(layer)  # default tile size: production's 128
    dab = Rect(950, 950, 20, 20)
    scratch.note(dab)
    layer.pixels[dab.slices()] = 250

    result = scratch.build(layer)
    assert result is not None
    bounds, _packed, _stored = result
    # A 20x20 dab at this offset sits inside a single 128x128 tile, so the
    # touched area is at most one tile, nowhere close to the 4,000,000-pixel
    # canvas.
    assert bounds.area <= 128 * 128
    assert bounds.area < layer.pixels.size / 100
    # Every dab pixel differs from a value capped at 199, so the tightened
    # bounds are exactly the dab, in absolute layer coordinates, not tile-
    # relative ones: this pins the translate back to the layer's origin.
    assert bounds == dab

    restored_bounds = scratch.restore(layer)
    assert restored_bounds is not None
    assert restored_bounds.area <= 128 * 128
    assert restored_bounds.area < layer.pixels.size / 100


# ----------------------------------------------------------------------
# Control 3: build()'s packed-vs-None branch
# ----------------------------------------------------------------------


def test_build_returns_no_packed_mask_when_every_pixel_in_bounds_changed():
    layer = make_index_layer(10, 10, high=200)
    scratch = TileScratch(layer, tile_size=4)
    rect = Rect(2, 2, 4, 4)
    scratch.note(rect)
    layer.pixels[rect.slices()] = 250  # distinct from every original value

    result = scratch.build(layer)
    assert result is not None
    bounds, packed, stored = result
    assert bounds == rect
    assert packed is None
    assert stored.shape == (rect.area,)
    assert (stored != 250).all()  # holds the ORIGINAL values, not the new ones


def test_build_returns_a_packed_mask_that_round_trips_when_only_some_changed():
    layer = make_index_layer(10, 10, high=200)
    original = layer.pixels.copy()
    scratch = TileScratch(layer, tile_size=4)
    rect = Rect(2, 2, 4, 4)
    scratch.note(rect)

    changed_points = [(3, 3), (5, 4)]  # (x, y), both inside rect
    for x, y in changed_points:
        layer.pixels[y, x] = 250

    result = scratch.build(layer)
    assert result is not None
    bounds, packed, stored = result
    assert packed is not None
    assert bounds == Rect(3, 3, 3, 2)  # tight bounding box of the two points

    mask = unpack_mask(packed, bounds.w)
    actual_local = {
        (c, r) for r in range(mask.shape[0]) for c in range(mask.shape[1]) if mask[r, c]
    }
    expected_local = {(x - bounds.x, y - bounds.y) for x, y in changed_points}
    assert actual_local == expected_local

    expected_stored = np.array(
        [original[y, x] for x, y in sorted(changed_points, key=lambda p: (p[1], p[0]))],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(stored, expected_stored)


def test_build_returns_none_when_nothing_actually_changed():
    layer = make_index_layer(10, 10)
    scratch = TileScratch(layer, tile_size=4)
    scratch.note(Rect(2, 2, 4, 4))
    assert scratch.build(layer) is None


def test_build_handles_a_diagonal_stroke_whose_noted_tiles_are_not_solid():
    """touched_bounds is a bounding box, but a diagonal stroke's noted tiles
    do not fill it: tile (0,1) and (1,0) sit inside the box formed by tiles
    (0,0) and (2,2) without ever being note()'d. build() must not assume the
    box is fully covered the way window() is entitled to for a caller-given
    rect."""
    layer = make_index_layer(20, 20, high=200)
    original = layer.pixels.copy()
    scratch = TileScratch(layer, tile_size=4)

    scratch.note(Rect(0, 0, 2, 2))  # tile (0, 0)
    scratch.note(Rect(8, 8, 2, 2))  # tile (2, 2), diagonal from the first
    layer.pixels[0, 0] = 250
    layer.pixels[9, 9] = 250

    result = scratch.build(layer)
    assert result is not None
    bounds, packed, stored = result
    assert packed is not None

    mask = unpack_mask(packed, bounds.w)
    changed_local = {
        (c, r) for r in range(mask.shape[0]) for c in range(mask.shape[1]) if mask[r, c]
    }
    expected_local = {(0 - bounds.x, 0 - bounds.y), (9 - bounds.x, 9 - bounds.y)}
    assert changed_local == expected_local
    np.testing.assert_array_equal(sorted(stored.tolist()), sorted([original[0, 0], original[9, 9]]))


# ----------------------------------------------------------------------
# Control 4: restore() touches only noted tiles, never neighboring ones
# ----------------------------------------------------------------------


def test_a_tile_scratchs_restore_never_writes_outside_noted_tiles():
    layer = make_index_layer(2000, 2000)
    original = layer.pixels.copy()
    scratch = TileScratch(layer)  # default tile size: production's 128

    dab = Rect(950, 950, 20, 20)  # lands entirely inside tile (7, 7)
    scratch.note(dab)
    layer.pixels[dab.slices()] = 77

    # A probe inside the *adjacent* tile (7, 8), which was never noted.
    neighbor_probe = Rect(1030, 900, 10, 10)
    probe_before = layer.pixels[neighbor_probe.slices()].copy()

    bounds = scratch.restore(layer)
    assert bounds is not None
    assert bounds.area <= 128 * 128

    np.testing.assert_array_equal(layer.pixels[neighbor_probe.slices()], probe_before)
    np.testing.assert_array_equal(layer.pixels[dab.slices()], original[dab.slices()])


# ----------------------------------------------------------------------
# Aliasing: CloneScratch and TileScratch must agree on window() writability
# ----------------------------------------------------------------------


def test_both_scratch_windows_refuse_mutation_the_same_way():
    index_layer = make_index_layer(8, 8)
    clone = CloneScratch(before=index_layer.clone_content())
    clone_window = clone.window(Rect(0, 0, 4, 4))

    tile_layer = make_index_layer(8, 8)
    tiles = TileScratch(tile_layer, tile_size=4)
    tiles.note(Rect(0, 0, 4, 4))
    tile_window = tiles.window(Rect(0, 0, 4, 4))

    with pytest.raises(ValueError):
        clone_window[0, 0] = 1
    with pytest.raises(ValueError):
        tile_window[0, 0] = 1


def test_rgba_layers_use_the_h_w_4_shape_for_window_and_stored():
    layer = make_rgba_layer(8, 8)
    original = layer.pixels.copy()
    scratch = TileScratch(layer, tile_size=4)
    rect = Rect(0, 0, 4, 4)
    scratch.note(rect)
    assert scratch.window(rect).shape == (4, 4, 4)
    layer.pixels[rect.slices()] = np.array([9, 9, 9, 9], dtype=np.uint8)

    result = scratch.build(layer)
    assert result is not None
    bounds, packed, stored = result
    assert packed is None
    assert stored.shape == (bounds.area, 4)
    np.testing.assert_array_equal(stored, original[bounds.slices()].reshape(-1, 4))


def test_build_with_a_partial_rgba_change_uses_the_n4_stored_shape():
    """The masked branch (`stored = sub_original[sub_changed]`) is the only
    path that produces PixelDiffItem's (n, 4) shape; the all-changed rgba
    test above goes through reshape() instead, so this covers it separately."""
    layer = make_rgba_layer(8, 8)
    original = layer.pixels.copy()
    scratch = TileScratch(layer, tile_size=4)
    rect = Rect(0, 0, 4, 4)
    scratch.note(rect)

    changed_points = [(1, 1), (3, 2)]  # (x, y), both inside rect
    new_value = np.array([9, 9, 9, 9], dtype=np.uint8)
    for x, y in changed_points:
        assert not np.array_equal(layer.pixels[y, x], new_value)
        layer.pixels[y, x] = new_value

    result = scratch.build(layer)
    assert result is not None
    bounds, packed, stored = result
    assert packed is not None

    count = int(unpack_mask(packed, bounds.w).sum())
    assert count == len(changed_points)
    assert stored.shape == (count, 4)

    expected_stored = np.array(
        [original[y, x] for x, y in sorted(changed_points, key=lambda p: (p[1], p[0]))],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(stored, expected_stored)


# ----------------------------------------------------------------------
# build(): the per-tile diff against the bounding-box reference
# ----------------------------------------------------------------------


def _bbox_build_reference(scratch: TileScratch, layer: Layer):
    """`TileScratch.build` as it was before the diff went per tile, kept as
    the obviously-correct reference: it copies and compares the whole
    bounding box of the noted tiles, then masks down to what changed."""
    bounds = scratch.touched_bounds
    if bounds is None:
        return None

    original = layer.pixels[bounds.slices()].copy()
    for (row, col), captured in scratch._tiles.items():
        trect = scratch._tile_rect(row, col)
        dy, dx = trect.y - bounds.y, trect.x - bounds.x
        original[dy : dy + trect.h, dx : dx + trect.w] = captured
    current = layer.pixels[bounds.slices()]
    if layer.kind is PixelKind.INDEX8:
        changed = original != current
    else:
        changed = np.any(original != current, axis=-1)

    tight = bounding_rect_of_mask(changed)
    if tight.is_empty:
        return None

    sub_changed = changed[tight.slices()]
    sub_original = original[tight.slices()]
    if sub_changed.all():
        packed = None
        expected = (tight.area,) if layer.kind is PixelKind.INDEX8 else (tight.area, 4)
        stored = sub_original.reshape(expected).copy()
    else:
        packed = pack_mask(sub_changed)
        stored = sub_original[sub_changed]

    return tight.translated(bounds.x, bounds.y), packed, stored


#: The indexed fixtures' stand-in transparent index. Away from 0 on purpose,
#: so a zero-filled buffer leaking into `stored` cannot pass as correct.
TRANSPARENT = 5


def _matrix_layer(kind: str, w: int, h: int) -> Layer:
    if kind == "index8":
        layer = make_index_layer(w, h, seed=7, high=256)
        # A transparent-filled region, as a blank area of a real sprite would be.
        layer.pixels[: h // 2, : w // 3] = TRANSPARENT
        return layer
    return make_rgba_layer(w, h, seed=7)


def _ink(kind: str, step: int):
    """Cycles through values that include 0 and the transparent index, so
    an ink equal to the fixture's own background is exercised too."""
    if kind == "index8":
        return (0, TRANSPARENT, 250, 17)[step % 4]
    return np.array(((0, 0, 0, 0), (9, 200, 31, 255), (5, 5, 5, 0))[step % 3], dtype=np.uint8)


def _dab(scratch: TileScratch, layer: Layer, cx: int, cy: int, r: int, ink) -> None:
    rect = Rect(cx - r, cy - r, 2 * r + 1, 2 * r + 1).intersect(Rect.from_size(layer.size))
    scratch.note(rect)
    yy, xx = np.ogrid[rect.y : rect.bottom, rect.x : rect.right]
    disc = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    layer.pixels[rect.slices()][disc] = ink


def _sparse_diagonal(scratch, layer, kind):
    # Tile size 16 on 96x96: the diagonal notes the (k, k) tiles and their
    # immediate neighbours, leaving far corners of the bounds unnoted.
    for step, t in enumerate(range(4, 92, 3)):
        _dab(scratch, layer, t, t, 3, _ink(kind, step))


def _confined(scratch, layer, kind):
    for step, (x, y) in enumerate([(20, 20), (24, 22), (27, 26), (22, 29), (18, 25)]):
        _dab(scratch, layer, x, y, 4, _ink(kind, step))


def _single_dab(scratch, layer, kind):
    _dab(scratch, layer, 40, 33, 5, _ink(kind, 2))


def _whole_tile_changed(scratch, layer, kind):
    rect = Rect(16, 32, 16, 16)  # exactly tile (2, 1)
    scratch.note(rect)
    layer.pixels[rect.slices()] ^= 1  # every pixel differs from its original


def _no_op(scratch, layer, kind):
    for rect in (Rect(3, 3, 20, 20), Rect(40, 10, 7, 30)):
        scratch.note(rect)
        layer.pixels[rect.slices()] = layer.pixels[rect.slices()].copy()


def _partial_edge_tiles(scratch, layer, kind):
    # 37x29 with tile 16: the last column is 5 wide, the last row 13 tall.
    w, h = layer.size.w, layer.size.h
    for step, (x, y) in enumerate([(w - 1, h - 1), (w - 3, 20), (30, h - 2), (2, h - 1)]):
        _dab(scratch, layer, x, y, 4, _ink(kind, step))


def _noted_but_unchanged(scratch, layer, kind):
    scratch.note(Rect(10, 10, 30, 10))  # tiles (0, 0) (0, 1) (0, 2)
    layer.pixels[12, 20] ^= 3  # only tile (0, 1) changes
    layer.pixels[18, 25] ^= 3


BUILD_CASES = {
    "sparse_diagonal": (96, 96, _sparse_diagonal),
    "confined": (96, 96, _confined),
    "single_dab": (96, 96, _single_dab),
    "whole_tile_changed": (96, 96, _whole_tile_changed),
    "no_op": (96, 96, _no_op),
    "partial_edge_tiles": (37, 29, _partial_edge_tiles),
    "noted_but_unchanged": (96, 96, _noted_but_unchanged),
}


@pytest.mark.parametrize("kind", ["index8", "rgba8"])
@pytest.mark.parametrize("case", sorted(BUILD_CASES))
def test_build_matches_the_bounding_box_reference(kind, case):
    w, h, stroke = BUILD_CASES[case]
    layer = _matrix_layer(kind, w, h)
    scratch = TileScratch(layer, tile_size=16)
    stroke(scratch, layer, kind)

    expected = _bbox_build_reference(scratch, layer)
    actual = scratch.build(layer)

    if case == "no_op":
        assert expected is None
    else:
        assert expected is not None
    if expected is None:
        assert actual is None
        return
    assert actual is not None
    bounds, packed, stored = actual
    ref_bounds, ref_packed, ref_stored = expected
    assert bounds == ref_bounds
    if case == "sparse_diagonal":
        touched = scratch.touched_bounds
        assert len(scratch._tiles) < (touched.w // 16) * (touched.h // 16)
    elif case == "partial_edge_tiles":
        assert (bounds.right, bounds.bottom) == (w, h)
    assert (packed is None) == (ref_packed is None)
    if case == "whole_tile_changed":
        assert packed is None
    elif case in ("sparse_diagonal", "partial_edge_tiles", "noted_but_unchanged"):
        assert packed is not None
    if packed is not None:
        np.testing.assert_array_equal(packed, ref_packed)
    assert stored.dtype == np.uint8
    assert stored.shape == ref_stored.shape
    np.testing.assert_array_equal(stored, ref_stored)


def test_build_on_a_spanning_rgba_stroke_never_allocates_a_copy_of_the_bounds():
    """A canvas-spanning diagonal's bounds are the whole canvas while its ink
    is a thin line. Peak allocation inside build() must stay below one RGBA
    copy of the tightened bounds, which the bounding-box diff made (and then
    compared, allocating more on top)."""
    layer = make_rgba_layer(2000, 2000, seed=3)
    scratch = TileScratch(layer)  # production's tile size
    ink = np.array([1, 2, 3, 4], dtype=np.uint8)
    for t in range(10, 1990, 4):
        _dab(scratch, layer, t, t, 8, ink)

    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        result = scratch.build(layer)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert result is not None
    bounds, _packed, _stored = result
    assert bounds.w > 1900 and bounds.h > 1900
    assert peak < bounds.area * 4
