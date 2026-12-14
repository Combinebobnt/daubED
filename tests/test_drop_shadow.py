"""Drop Shadow: offset silhouette, softened, composited under the original;
the colour-pair `option_state` greying reusing `ops/outline.py`'s own
mechanism; the document-anchored stipple phase and the clip-not-grow write
geometry are Drop Shadow's own new controls.

Qt-free throughout, like `daubed.ops` itself: every test here builds a plain
`Document` and drives `apply`/`option_state`/`availability` with a literal
`dict`/`Document`, never a window.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.geometry import Rect
from daubed.core.history.snapshot import SnapshotItem
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.core.stamp import stipple_mask
from daubed.ops import drop_shadow as drop_shadow_module
from daubed.ops import kernel as kernel_module
from daubed.ops.base import Availability
from daubed.ops.drop_shadow import (
    COLOUR_OPTION_UNAVAILABLE_REASON,
    INDEX_OPTION_UNAVAILABLE_REASON,
    DropShadowOperation,
)
from tests.ops_fixtures import adversarial_palette, indexed_doc, rgba_doc

# ----------------------------------------------------------------------
# Availability: index-space effect under a selection is *not* refused
#
# Control: reverted by temporarily adding `refuse_indexed_selection` to
# `DropShadowOperation.availability` and watching this test, and the
# selection-scoping test below, fail.
# ----------------------------------------------------------------------


def test_drop_shadow_is_available_on_an_indexed_document_with_no_selection():
    assert DropShadowOperation().availability(indexed_doc()).enabled is True


def test_drop_shadow_is_available_on_an_indexed_document_with_a_selection():
    doc = indexed_doc()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    availability = DropShadowOperation().availability(doc)
    assert availability == Availability(True)


def test_drop_shadow_is_available_on_a_truecolour_document_with_a_selection():
    doc = rgba_doc()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    assert DropShadowOperation().availability(doc).enabled is True


# ----------------------------------------------------------------------
# Indexed correctness helpers, on `adversarial_palette` (transparent index 4,
# not 0): a bug that hardcoded index 0 as "background" would pass every other
# indexed fixture in this suite and fail only here.
# ----------------------------------------------------------------------


def _solid_indexed_doc(*, w=20, h=20, opaque_index=5, transparent_index=4):
    palette = adversarial_palette()
    assert palette.transparent_index == transparent_index
    doc = indexed_doc(palette, w=w, h=h)
    doc.layers[0].pixels[:, :] = opaque_index
    return doc


def _solid_rgba_doc(*, w=20, h=20):
    doc = rgba_doc(w=w, h=h)
    pixels = doc.layers[0].pixels
    pixels[:, :, :3] = 10
    pixels[:, :, 3] = 255
    return doc


# ----------------------------------------------------------------------
# Angle convention: 0 shifts right (+x), 90 shifts down (+y)
# ----------------------------------------------------------------------


def test_angle_zero_offsets_the_shadow_to_the_right():
    doc = _solid_indexed_doc()
    doc.layers[0].pixels[:, :] = 4  # all transparent
    doc.layers[0].pixels[9:11, 0:2] = 5  # a small opaque block near the left
    DropShadowOperation().apply(
        doc,
        {
            "distance": 6,
            "angle": 0,
            "shadow_radius": 0,
            "opacity": 100,
            "shadow_index": 6,
        },
    )
    pixels = doc.layers[0].pixels
    # Offset 6px right, still at the same rows.
    np.testing.assert_array_equal(pixels[9:11, 6:8], 6)
    assert pixels[9, 0] == 5  # original block untouched (already opaque)


def test_angle_ninety_offsets_the_shadow_downward():
    doc = _solid_indexed_doc()
    doc.layers[0].pixels[:, :] = 4
    doc.layers[0].pixels[0:2, 9:11] = 5
    DropShadowOperation().apply(
        doc,
        {
            "distance": 6,
            "angle": 90,
            "shadow_radius": 0,
            "opacity": 100,
            "shadow_index": 6,
        },
    )
    pixels = doc.layers[0].pixels
    np.testing.assert_array_equal(pixels[6:8, 9:11], 6)


# ----------------------------------------------------------------------
# Indexed compositing: shadow never overwrites already-opaque pixels
# ----------------------------------------------------------------------


def test_indexed_shadow_never_shows_over_already_opaque_pixels():
    doc = _solid_indexed_doc()  # fully opaque everywhere: nothing to shadow onto
    before = doc.layers[0].pixels.copy()
    changed = DropShadowOperation().apply(
        doc, {"distance": 5, "angle": 0, "shadow_radius": 0, "opacity": 100, "shadow_index": 6}
    )
    assert changed is False
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


def test_indexed_shadow_lands_in_the_transparent_region_it_is_offset_into():
    doc = _solid_indexed_doc()
    doc.layers[0].pixels[:, :] = 5
    doc.layers[0].pixels[:, 10:20] = 4  # a transparent strip the shadow can land in
    changed = DropShadowOperation().apply(
        doc,
        {
            "distance": 10,
            "angle": 0,
            "shadow_radius": 0,
            "opacity": 100,
            "shadow_index": 6,
        },
    )
    assert changed is True
    pixels = doc.layers[0].pixels
    # Opacity 100, no blur: the whole offset silhouette in the strip is solid.
    np.testing.assert_array_equal(pixels[:, 10:20], 6)
    # Original opaque region (cols 0..9) is untouched.
    np.testing.assert_array_equal(pixels[:, 0:10], 5)


# ----------------------------------------------------------------------
# Only Draw Shadow: the original is removed entirely
# ----------------------------------------------------------------------


def test_only_draw_shadow_clears_previously_opaque_pixels_on_indexed():
    doc = _solid_indexed_doc()
    doc.layers[0].pixels[:, :] = 5
    doc.layers[0].pixels[:, 10:20] = 4
    DropShadowOperation().apply(
        doc,
        {
            "distance": 10,
            "angle": 0,
            "shadow_radius": 0,
            "opacity": 100,
            "shadow_index": 6,
            "only_draw_shadow": True,
        },
    )
    pixels = doc.layers[0].pixels
    np.testing.assert_array_equal(pixels[:, 10:20], 6)  # the shadow itself
    np.testing.assert_array_equal(pixels[:, 0:10], 4)  # original opaque region cleared


def test_only_draw_shadow_leaves_original_in_place_with_no_transparent_index():
    """No index means "nothing here" to clear to, so the original stays
    outside the shadow, matching `ops/morphology.py`'s own
    no-transparent-index erode no-op; the shadow itself is still drawn."""
    entries = np.full((8, 4), 255, dtype=np.uint8)  # every entry fully opaque
    palette = Palette(entries=entries, trns_length=None)
    doc = indexed_doc(palette, w=20, h=20)
    assert doc.palette.transparent_index is None
    doc.layers[0].pixels[:, :] = 5
    DropShadowOperation().apply(
        doc,
        {
            "distance": 10,
            "angle": 0,
            "shadow_radius": 0,
            "opacity": 100,
            "shadow_index": 6,
            "only_draw_shadow": True,
        },
    )
    pixels = doc.layers[0].pixels
    np.testing.assert_array_equal(pixels[:, 10:20], 6)  # the offset silhouette
    np.testing.assert_array_equal(pixels[:, 0:10], 5)  # no source reaches here


def test_only_draw_shadow_keeps_the_shadow_under_the_artwork_on_indexed():
    """Distance 0, Radius 0, Opacity 100 with Only Draw Shadow is the
    silhouette: the shadow lying under the removed artwork must survive."""
    doc = _solid_indexed_doc()
    doc.layers[0].pixels[:, :] = 4
    doc.layers[0].pixels[4:16, 3:15] = 5
    silhouette = doc.layers[0].pixels != 4
    DropShadowOperation().apply(
        doc,
        {
            "distance": 0,
            "angle": 0,
            "shadow_radius": 0,
            "opacity": 100,
            "shadow_index": 6,
            "only_draw_shadow": True,
        },
    )
    np.testing.assert_array_equal(doc.layers[0].pixels, np.where(silhouette, 6, 4))


def test_only_draw_shadow_on_truecolour_is_exactly_the_shadow_rgba():
    doc = _solid_rgba_doc()
    doc.layers[0].pixels[:, :, 3] = 0
    doc.layers[0].pixels[:, 10:20, 3] = 0  # transparent strip the shadow lands in
    doc.layers[0].pixels[:, 0:10, 3] = 255  # opaque source region
    changed = DropShadowOperation().apply(
        doc,
        {
            "distance": 10,
            "angle": 0,
            "shadow_radius": 0,
            "opacity": 100,
            "shadow_colour": (200, 100, 50, 255),
            "only_draw_shadow": True,
        },
    )
    assert changed is True
    pixels = doc.layers[0].pixels
    expected = np.array([200, 100, 50, 255], dtype=np.uint8)
    np.testing.assert_array_equal(pixels[:, 10:20], np.tile(expected, (20, 10, 1)))
    # The original's own colour is gone entirely: the source block (which had
    # no shadow silhouette land on it, only the target strip did) is now
    # fully transparent rather than carrying its old opaque colour.
    np.testing.assert_array_equal(pixels[:, 0:10, 3], np.zeros((20, 10), dtype=np.uint8))


# ----------------------------------------------------------------------
# Truecolour compositing: shadow underneath, original wins where opaque
# ----------------------------------------------------------------------


def test_truecolour_shadow_composites_under_a_fully_opaque_original_unchanged():
    doc = _solid_rgba_doc()  # fully opaque everywhere
    before = doc.layers[0].pixels.copy()
    changed = DropShadowOperation().apply(
        doc,
        {
            "distance": 5,
            "angle": 0,
            "shadow_radius": 0,
            "opacity": 100,
            "shadow_colour": (0, 0, 0, 255),
        },
    )
    assert changed is False
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


def test_truecolour_shadow_blends_through_a_partially_transparent_original():
    doc = _solid_rgba_doc()
    doc.layers[0].pixels[:, :, 3] = 0
    doc.layers[0].pixels[:, 10:20, 3] = 128  # half-transparent target region
    doc.layers[0].pixels[:, 10:20, :3] = 200
    doc.layers[0].pixels[:, 0:10, 3] = 255  # opaque source region
    changed = DropShadowOperation().apply(
        doc,
        {
            "distance": 10,
            "angle": 0,
            "shadow_radius": 0,
            # 50, not 100: a fully opaque shadow (Opacity 100 at full colour
            # alpha) always drives the Porter-Duff result to alpha 255
            # regardless of the original, which would make this bound
            # trivially true and prove nothing about blending.
            "opacity": 50,
            "shadow_colour": (0, 0, 0, 255),
        },
    )
    assert changed is True
    pixels = doc.layers[0].pixels
    # The result is neither pure original nor pure shadow: alpha rose above
    # the original's 128 (shadow shows through the gap) and stayed below 255
    # (a fully opaque shadow would fully hide it).
    result_alpha = pixels[0, 15, 3]
    assert 128 < result_alpha < 255
    # The blended colour moved toward black (the shadow colour) from the
    # original's 200.
    assert pixels[0, 15, 0] < 200


# ----------------------------------------------------------------------
# Selection scoping: edits stay inside the mask
# ----------------------------------------------------------------------


def test_selection_mask_writes_only_the_masked_cells_inside_its_bounds():
    def _prepared(w=20, h=20):
        doc = _solid_indexed_doc(w=w, h=h)
        doc.layers[0].pixels[:, :] = 5
        doc.layers[0].pixels[:, 10:20] = 4
        return doc

    values = {
        "distance": 10,
        "angle": 0,
        "shadow_radius": 0,
        "opacity": 100,
        "shadow_index": 6,
    }

    doc_full = _prepared()
    DropShadowOperation().apply(doc_full, values)
    unselected_result = doc_full.layers[0].pixels.copy()

    doc_sel = _prepared()
    baseline = doc_sel.layers[0].pixels.copy()
    bounds = Rect(10, 5, 6, 6)
    mask = np.zeros((bounds.h, bounds.w), dtype=bool)
    mask[0, :] = True
    mask[:, -1] = True
    doc_sel.selection = Selection.from_mask(bounds, mask)
    assert doc_sel.selection.bounds == bounds

    changed = DropShadowOperation().apply(doc_sel, values)
    assert changed is True
    selected_result = doc_sel.layers[0].pixels

    full_mask = np.zeros((20, 20), dtype=bool)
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
# Verified by temporarily routing `_indexed_seam` through a palette mutation
# and watching this test fail; see the report for the actual run.
# ----------------------------------------------------------------------


def test_indexed_drop_shadow_leaves_the_palette_and_save_bit_depth_untouched():
    doc = _solid_indexed_doc()
    doc.layers[0].pixels[:, :] = 5
    doc.layers[0].pixels[:, 10:20] = 4
    palette_before = doc.palette
    depth_before = doc.save_bit_depth
    changed = DropShadowOperation().apply(
        doc, {"distance": 10, "angle": 0, "shadow_radius": 0, "opacity": 100, "shadow_index": 6}
    )
    assert changed is True
    assert doc.palette is palette_before
    assert doc.save_bit_depth == depth_before


# ----------------------------------------------------------------------
# History
# ----------------------------------------------------------------------


def test_indexed_drop_shadow_records_exactly_one_snapshot_with_touch_before_record():
    doc = _solid_indexed_doc()
    doc.layers[0].pixels[:, :] = 5
    doc.layers[0].pixels[:, 10:20] = 4
    layer = doc.layers[0]
    revision_before = layer.revision
    DropShadowOperation().apply(
        doc, {"distance": 10, "angle": 0, "shadow_radius": 0, "opacity": 100, "shadow_index": 6}
    )
    assert layer.revision == revision_before + 1
    items = doc.history.undo_items()
    assert len(items) == 1
    assert isinstance(items[0], SnapshotItem)
    assert items[0].description == "Drop Shadow"


# ----------------------------------------------------------------------
# Control: the stipple phase is anchored to the document, not to the
# shadow's own local origin.
#
# Verified by temporarily anchoring `stipple_mask` at the shadow's local
# `(0, 0)` instead of `write_rect.x`/`write_rect.y` and watching this test
# fail; see the report for the actual run.
# ----------------------------------------------------------------------


def test_dithered_shadow_phase_is_anchored_to_the_documents_own_coordinates():
    doc = _solid_indexed_doc(w=30, h=30)
    doc.layers[0].pixels[:, :] = 5  # opaque everywhere
    doc.layers[0].pixels[10:20, 10:20] = 4  # transparent target region
    # A selection bounds whose (x mod 8, y mod 8) sum is odd: for a uniform
    # 0.5 coverage the Bayer threshold happens to be shift-invariant on an
    # even-sum offset (measured directly against `core/stamp.py`'s own
    # `stipple_mask`), so an odd-sum offset is the one that actually proves
    # phase matters here rather than passing by accident.
    bounds = Rect(11, 10, 8, 10)
    doc.selection = Selection.from_rect(bounds)

    changed = DropShadowOperation().apply(
        doc,
        {
            "distance": 10,
            "angle": 0,  # shifts the opaque region at cols 0..9 into the target
            "shadow_radius": 0,
            "opacity": 50,  # fractional coverage: dithering actually decides pixels
            "shadow_index": 6,
        },
    )
    assert changed is True

    coverage = np.full((bounds.h, bounds.w), 0.5)
    expected_document_anchored = stipple_mask(coverage, bounds.x, bounds.y)
    expected_local_anchored = stipple_mask(coverage, 0, 0)
    # The fixture actually distinguishes phase: otherwise this control proves
    # nothing (the same shape `test_a_half_integer_case_actually_lands_on_x_half`
    # guards for brightness/contrast's own rounding control).
    assert not np.array_equal(expected_document_anchored, expected_local_anchored)

    result = doc.layers[0].pixels[bounds.slices()]
    expected_pixels = np.where(expected_document_anchored, 6, 4)
    np.testing.assert_array_equal(result, expected_pixels)


# ----------------------------------------------------------------------
# Control: the shadow clips to the canvas; it never grows it.
#
# Both scenarios below must actually change pixels (`changed is True`
# asserted directly), not merely leave the shape unexamined: a distance and
# radius large enough to move a shadow's *source* entirely off-canvas makes
# `apply` return `changed=False` before ever reaching the write that could
# grow the array, which would make the shape assertion below pass whether or
# not clipping is implemented at all. Each fixture instead places the opaque
# region so the offset shadow still lands partly within the canvas while the
# read for it reaches past the canvas edge (exercised via `_validity`).
#
# Verified by temporarily padding `layer.pixels` to fit the shadow's full
# extent instead of clipping the write and watching this test fail; see the
# report for the actual run.
# ----------------------------------------------------------------------


def test_a_shadow_reaching_past_the_canvas_clips_instead_of_growing_indexed():
    doc = _solid_indexed_doc(w=20, h=20)
    doc.layers[0].pixels[:, 10:20] = 4  # transparent right half for the shadow to land in
    shape_before = doc.layers[0].pixels.shape
    changed = DropShadowOperation().apply(
        doc,
        {
            "distance": 15,
            "angle": 0,
            "shadow_radius": 5,
            "opacity": 100,
            "shadow_index": 6,
        },
    )
    assert changed is True
    assert doc.layers[0].pixels.shape == shape_before
    assert doc.size.w == 20 and doc.size.h == 20


def test_a_shadow_reaching_past_the_canvas_clips_instead_of_growing_truecolour():
    doc = rgba_doc(w=20, h=20)
    pixels = doc.layers[0].pixels
    pixels[:, :, :3] = 10
    pixels[:, :, 3] = 0
    pixels[:, 0:10, 3] = 255  # opaque left half, transparent right half
    shape_before = pixels.shape
    changed = DropShadowOperation().apply(
        doc,
        {
            "distance": 15,
            "angle": 0,
            "shadow_radius": 5,
            "opacity": 100,
            "shadow_colour": (0, 0, 0, 255),
        },
    )
    assert changed is True
    assert doc.layers[0].pixels.shape == shape_before
    assert doc.size.w == 20 and doc.size.h == 20


# ----------------------------------------------------------------------
# Control: the colour-pair greying, reusing `ops/outline.py`'s own mechanism.
# ----------------------------------------------------------------------


def test_shadow_index_is_live_and_colour_is_greyed_on_an_indexed_document():
    op = DropShadowOperation()
    doc = indexed_doc()

    index_state = op.option_state("shadow_index", doc)
    assert index_state.enabled is True
    assert index_state.value == op.option("shadow_index")

    colour_state = op.option_state("shadow_colour", doc)
    assert colour_state.enabled is False
    assert colour_state.reason == COLOUR_OPTION_UNAVAILABLE_REASON


def test_shadow_colour_is_live_and_index_is_greyed_on_a_truecolour_document():
    op = DropShadowOperation()
    doc = rgba_doc()

    colour_state = op.option_state("shadow_colour", doc)
    assert colour_state.enabled is True
    assert colour_state.value == op.option("shadow_colour")

    index_state = op.option_state("shadow_index", doc)
    assert index_state.enabled is False
    assert index_state.reason == INDEX_OPTION_UNAVAILABLE_REASON


def test_both_colour_options_are_enabled_with_no_document():
    op = DropShadowOperation()
    assert op.option_state("shadow_index", None).enabled is True
    assert op.option_state("shadow_colour", None).enabled is True


def test_option_state_is_unaffected_for_unrelated_option_names():
    op = DropShadowOperation()
    state = op.option_state("distance", indexed_doc())
    assert state.enabled is True
    assert state.value == op.option("distance")


# ----------------------------------------------------------------------
# Controls: splitting the work into tiles changes the schedule and nothing
# else. Every other document in this file fits inside one 256-pixel tile, so
# none of them can see a tile-seam defect at all.
#
# Both reverts these guard are position-plumbing bugs, invisible to a
# bare-array comparison of one kernel against itself: anchoring the dither at
# the tile's own corner, and validating the canvas against the window's rect
# instead of the silhouette's translated one. Each was applied and watched
# turn these red.
# ----------------------------------------------------------------------

SEAM_SIZE = 600  # 256 + 256 + 88, so the final tile is ragged on both axes


def _seam_indexed_doc(*, size=SEAM_SIZE):
    palette = adversarial_palette()
    doc = indexed_doc(palette, w=size, h=size)
    pixels = doc.layers[0].pixels
    pixels[:, :] = 4
    yy, xx = np.mgrid[0:size, 0:size]
    distance = (yy - 256) ** 2 + (xx - 256) ** 2
    pixels[(distance > 40**2) & (distance < 90**2)] = 5
    pixels[240:272, 30:520] = 6
    pixels[30:520, 240:272] = 7
    pixels[0, 100:200] = 5
    pixels[-1, 100:200] = 5
    return doc


def _seam_rgba_doc(*, size=SEAM_SIZE):
    doc = rgba_doc(w=size, h=size)
    pixels = doc.layers[0].pixels
    pixels[:, :, 3] = 0
    indexed = _seam_indexed_doc(size=size).layers[0].pixels
    pixels[indexed != 4, 3] = 255
    return doc


# A dithered shadow at fractional coverage, so the Bayer phase actually
# decides pixels, offset far enough that the halo is wider than the shadow
# radius on its own.
SEAM_VALUES = {
    "distance": 12,
    "angle": 30,
    "shadow_radius": 5,
    "opacity": 45,
    "shadow_index": 6,
}


# 250 is here because 256 cannot see the defect this file most needs to catch.
# The Bayer matrix is 8x8, so a tile whose origin is a multiple of 8 has the
# same dither phase anchored at the document or at its own corner, and the
# shipped tile is 256. Measured: with the anchor moved to the tile's own
# (0, 0), a 250 tile differs from the untiled render in 752 values and a 256
# tile in none.
SEAM_TILES = [256, 250]


@pytest.mark.parametrize("only_draw_shadow", [False, True])
@pytest.mark.parametrize("tile", SEAM_TILES)
def test_indexed_shadow_across_a_tile_seam_matches_the_untiled_result(
    tile, only_draw_shadow, monkeypatch
):
    """A tile edge larger than the document runs the kernel in one pass, which
    is the same code with the split taken away."""
    values = dict(SEAM_VALUES, only_draw_shadow=only_draw_shadow)
    monkeypatch.setattr(drop_shadow_module, "TILE", 4096)
    untiled = _seam_indexed_doc()
    DropShadowOperation().apply(untiled, values)

    monkeypatch.setattr(drop_shadow_module, "TILE", tile)
    tiled_doc = _seam_indexed_doc()
    DropShadowOperation().apply(tiled_doc, values)

    np.testing.assert_array_equal(tiled_doc.layers[0].pixels, untiled.layers[0].pixels)


@pytest.mark.parametrize("tile", SEAM_TILES)
def test_truecolour_shadow_across_a_tile_seam_matches_the_untiled_result(tile, monkeypatch):
    monkeypatch.setattr(drop_shadow_module, "TILE", 4096)
    untiled = _seam_rgba_doc()
    DropShadowOperation().apply(untiled, SEAM_VALUES)

    monkeypatch.setattr(drop_shadow_module, "TILE", tile)
    tiled_doc = _seam_rgba_doc()
    DropShadowOperation().apply(tiled_doc, SEAM_VALUES)

    np.testing.assert_array_equal(tiled_doc.layers[0].pixels, untiled.layers[0].pixels)


@pytest.mark.parametrize("maker", [_seam_indexed_doc, _seam_rgba_doc])
def test_shadow_is_bit_identical_at_one_worker_and_at_the_cap(maker, monkeypatch):
    """The fixture's transparent index is 4, so a tile that wrote index 0
    instead reads as a defect rather than as a no-op."""
    results = []
    for workers in (1, kernel_module._default_workers()):
        monkeypatch.setattr(kernel_module, "_default_workers", lambda w=workers: w)
        doc = maker()
        DropShadowOperation().apply(doc, SEAM_VALUES)
        results.append(doc.layers[0].pixels.copy())

    assert kernel_module._default_workers() > 1  # or the two runs are the same run
    np.testing.assert_array_equal(results[0], results[1])


def _noise_indexed_doc(*, size=SEAM_SIZE):
    """A silhouette that changes at every pixel.

    The smooth fixtures above cannot see a halo one pixel short: the cell that
    would read a clamp-repeated value instead of the real one usually sits in
    a run of identical pixels, so the two agree by luck. Noise removes the
    luck, since almost every neighbour differs.
    """
    palette = adversarial_palette()
    doc = indexed_doc(palette, w=size, h=size)
    rng = np.random.default_rng(5)
    doc.layers[0].pixels[:, :] = np.where(
        rng.integers(0, 2, size=(size, size)).astype(bool), 5, 4
    ).astype(np.uint8)
    return doc


def _noise_rgba_doc(*, size=SEAM_SIZE):
    doc = rgba_doc(w=size, h=size)
    indexed = _noise_indexed_doc(size=size).layers[0].pixels
    doc.layers[0].pixels[:, :, 3] = np.where(indexed != 4, 255, 0).astype(np.uint8)
    return doc


@pytest.mark.parametrize(
    "maker", [_seam_indexed_doc, _seam_rgba_doc, _noise_indexed_doc, _noise_rgba_doc]
)
@pytest.mark.parametrize(
    "values",
    [
        SEAM_VALUES,
        dict(SEAM_VALUES, angle=0, distance=40, shadow_radius=11),
        dict(SEAM_VALUES, angle=225, distance=33, shadow_radius=2),
    ],
)
def test_the_halo_is_wide_enough_that_widening_it_changes_nothing(maker, values, monkeypatch):
    """The seam's halo scalar is exactly tight, with no slack, so nothing else
    in this file can see it being one pixel short: a tiled run and an untiled
    run both use whatever scalar the module computes, so they agree with each
    other while both read clamp-repeated values into kept pixels.

    Growing the halo is the check that does not share the mistake. Clamping is
    idempotent at the real canvas edge, so a wider read must land the same
    pixels if the shipped width was already sufficient, and must not if it was
    not.
    """
    real_radius = drop_shadow_module._radius
    monkeypatch.setattr(drop_shadow_module, "_radius", lambda *a: real_radius(*a) + 32)
    generous = maker()
    DropShadowOperation().apply(generous, values)

    monkeypatch.setattr(drop_shadow_module, "_radius", real_radius)
    shipped = maker()
    DropShadowOperation().apply(shipped, values)

    np.testing.assert_array_equal(shipped.layers[0].pixels, generous.layers[0].pixels)
