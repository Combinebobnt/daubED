"""Pixelate: block-replacement mosaic, index-space and truecolour-space, and
the truecolour-only Average downsample.

Qt-free, like `daubed.ops` itself: every test here builds a plain `Document`
and drives `apply` with a literal `dict`, never a window.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.geometry import Rect
from daubed.core.history.snapshot import SnapshotItem
from daubed.core.selection import Selection
from daubed.ops.base import Availability
from daubed.ops.pixelate import PixelateOperation
from tests.ops_fixtures import (
    adversarial_palette,
    assert_blended_through,
    half_feathered_selection,
    indexed_doc,
    opaque_rgba_doc,
    rgba_doc,
)


def _blocky_indexed_doc(*, w=12, h=12, cell=4):
    """A document whose blocks (aligned to the document origin, per the
    module's own anchoring) each hold exactly two indices, so a test can
    assert the output of every block never carries a third."""
    palette = adversarial_palette()
    doc = indexed_doc(palette, w=w, h=h)
    pixels = doc.layers[0].pixels
    for by in range(0, h, cell):
        for bx in range(0, w, cell):
            pixels[by : by + cell, bx : bx + cell] = 3
            # One distinguishing corner pixel per block.
            pixels[by, bx] = 7
    return doc


def _half_and_half_indexed_doc(*, w=12, h=12, cell=4):
    """A document whose blocks are exactly half index 3, half index 7,
    chosen so a *mean*-based revert lands on 5, an index absent from every
    block: `3 and 7 averaged is 5`, this control's own worked example.
    `_blocky_indexed_doc`'s 15-to-1 split truncates its mean back down to 3,
    an index already in the block, so it cannot discriminate an averaging
    revert on its own; this fixture is the one built to."""
    palette = adversarial_palette()
    doc = indexed_doc(palette, w=w, h=h)
    pixels = doc.layers[0].pixels
    half = cell // 2
    for by in range(0, h, cell):
        for bx in range(0, w, cell):
            pixels[by : by + half, bx : bx + cell] = 3
            pixels[by + half : by + cell, bx : bx + cell] = 7
    return doc


# ----------------------------------------------------------------------
# Availability: index-space effect under a selection is *not* refused
#
# Control: reverted by temporarily returning `refuse_indexed_selection(document)`
# from `PixelateOperation.availability` and watching the selection test below
# fail (`apply` itself does not consult `availability`, so the selection-
# scoping test further down stays green under this particular revert; the
# window layer is what would actually block the run).
# ----------------------------------------------------------------------


def test_pixelate_is_available_on_an_indexed_document_with_no_selection():
    assert PixelateOperation().availability(indexed_doc()).enabled is True


def test_pixelate_is_available_on_an_indexed_document_with_a_selection():
    doc = indexed_doc()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    availability = PixelateOperation().availability(doc)
    assert availability == Availability(True)


def test_pixelate_is_available_on_a_truecolour_document_with_a_selection():
    doc = rgba_doc()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    assert PixelateOperation().availability(doc).enabled is True


# ----------------------------------------------------------------------
# Index safety: a block's output never carries an index the block itself
# did not already contain.
#
# Control: reverted by temporarily averaging (blending) each block's values
# instead of picking one representative pixel, and watching this test and
# `test_pixelate_picks_a_real_pixel_within_each_block_not_a_blend` below
# fail. Uses `_half_and_half_indexed_doc` rather than the plainer
# `_blocky_indexed_doc`, per that fixture's own docstring, for exactly this
# reason: a lopsided block's mean can truncate back down to a value already
# in the block and prove nothing.
# ----------------------------------------------------------------------


def test_pixelate_never_writes_an_index_absent_from_its_own_block():
    doc = _half_and_half_indexed_doc(w=12, h=12, cell=4)
    changed = PixelateOperation().apply(doc, {"cell_size": 4, "downsample": "nearest"})
    assert changed is True
    pixels = doc.layers[0].pixels
    for by in range(0, 12, 4):
        for bx in range(0, 12, 4):
            block = pixels[by : by + 4, bx : bx + 4]
            # Each source block held only indices 3 and 7 (half and half; see
            # _half_and_half_indexed_doc), so a real block-replacement result
            # can only ever be one of those two, and every cell of the output
            # block is that single picked value (the whole point of
            # replacing a block with one representative colour). 5, the two
            # indices' average, must never appear: that would be this
            # control's own worked example of an invented value.
            values = set(np.unique(block))
            assert 5 not in values
            assert values <= {3, 7}
            assert len(values) == 1


def test_pixelate_picks_a_real_pixel_within_each_block_not_a_blend():
    """A stronger version of the index-safety control: the representative is
    provably a specific pixel's value, not merely a value that happens to be
    a valid index (which an unlucky blend could also produce)."""
    palette = adversarial_palette()
    doc = indexed_doc(palette, w=8, h=8)
    pixels = doc.layers[0].pixels
    pixels[:, :] = 1
    # Distinct, non-adjacent indices per corner of one 4x4 block, so no
    # averaging path could coincidentally reproduce a single picked value.
    pixels[0, 0] = 5
    pixels[0, 3] = 6
    pixels[3, 0] = 2
    pixels[3, 3] = 0
    changed = PixelateOperation().apply(doc, {"cell_size": 4, "downsample": "nearest"})
    assert changed is True
    block = doc.layers[0].pixels[0:4, 0:4]
    # Every cell in the block is the single value at the block's own
    # top-left corner: index 5, one of the four real pixels, not an average.
    np.testing.assert_array_equal(block, 5)


# ----------------------------------------------------------------------
# Truecolour: block replacement over RGBA, same shape.
# ----------------------------------------------------------------------


def test_pixelate_truecolour_replaces_each_block_with_its_own_corner_pixel():
    doc = rgba_doc(w=8, h=8)
    pixels = doc.layers[0].pixels
    pixels[:, :, :] = (0, 0, 0, 0)
    pixels[0, 0] = (10, 20, 30, 255)
    changed = PixelateOperation().apply(doc, {"cell_size": 4, "downsample": "nearest"})
    assert changed is True
    block = doc.layers[0].pixels[0:4, 0:4]
    expected = np.tile(np.array([10, 20, 30, 255], dtype=np.uint8), (4, 4, 1))
    np.testing.assert_array_equal(block, expected)


# ----------------------------------------------------------------------
# Canvas-edge truncated blocks: the module docstring's own load-bearing claim
# for why it bypasses `resample_pixels` (a block cut short by the canvas
# edge still fills from its own real pixels, never `resample_pixels`'s zero
# fill for a nominal-centre sample that would fall outside the canvas).
# ----------------------------------------------------------------------


def test_a_canvas_edge_truncated_block_fills_from_its_own_pixel_not_zero():
    """10x10 with cell 4: the last column/row of blocks is only 2 pixels
    wide/tall, not a full 4. A composed-through-`resample_pixels` two-leg
    approach would sample that block's representative at the nominal
    full-cell centre, which for this block falls outside the canvas
    entirely and would be answered with `resample_pixels`'s zero fill."""
    palette = adversarial_palette()
    doc = indexed_doc(palette, w=10, h=10)
    pixels = doc.layers[0].pixels
    pixels[:, :] = 1
    # The truncated bottom-right block is rows/cols 8..9 (2x2). Only its own
    # top-left corner, (8, 8), carries this distinct index; the block's other
    # three cells stay at 1, so replacing the block actually changes them.
    pixels[8, 8] = 6
    changed = PixelateOperation().apply(doc, {"cell_size": 4, "downsample": "nearest"})
    assert changed is True
    truncated_block = doc.layers[0].pixels[8:10, 8:10]
    # Filled from the block's own corner pixel (index 6), never index 0 (a
    # zero fill would be indistinguishable from a real index 0 here if the
    # fixture used it, so this checks the real value the block's corner
    # pixel carries instead).
    np.testing.assert_array_equal(truncated_block, 6)


# ----------------------------------------------------------------------
# Selection scoping: edits stay inside the mask
#
# Uses a non-rectangular mask, the same way `test_morphology.py`'s own
# selection control does, since a rectangular selection never reaches the
# masked `np.where` branch (`Selection.window` answers a rectangle with
# `None`).
# ----------------------------------------------------------------------


def test_selection_mask_writes_only_the_masked_cells_inside_its_bounds():
    doc_full = _blocky_indexed_doc(w=12, h=12, cell=4)
    PixelateOperation().apply(doc_full, {"cell_size": 4, "downsample": "nearest"})
    unselected_result = doc_full.layers[0].pixels.copy()

    doc_sel = _blocky_indexed_doc(w=12, h=12, cell=4)
    baseline = doc_sel.layers[0].pixels.copy()
    bounds = Rect(1, 1, 8, 8)
    mask = np.zeros((bounds.h, bounds.w), dtype=bool)
    mask[0, :] = True
    mask[:, -1] = True
    doc_sel.selection = Selection.from_mask(bounds, mask)
    assert doc_sel.selection.bounds == bounds

    changed = PixelateOperation().apply(doc_sel, {"cell_size": 4, "downsample": "nearest"})
    assert changed is True
    selected_result = doc_sel.layers[0].pixels

    full_mask = np.zeros((12, 12), dtype=bool)
    full_mask[bounds.slices()] = mask

    np.testing.assert_array_equal(
        selected_result[full_mask], unselected_result[full_mask]
    )
    np.testing.assert_array_equal(
        selected_result[~full_mask], baseline[~full_mask]
    )


def test_a_selection_cutting_through_a_block_still_reads_the_whole_block_for_its_pick():
    """A block whose top-left corner lies outside the selection must still
    supply that corner's value to the selected cells inside the same block:
    the grid is anchored to the document origin, not to the write region."""
    doc = indexed_doc(adversarial_palette(), w=8, h=8)
    pixels = doc.layers[0].pixels
    pixels[:, :] = 1
    pixels[0, 0] = 6  # the whole first 4x4 block's corner pick
    # Select only the bottom-right quadrant of that same block: (2, 2) to
    # (4, 4), which does not include the block's own top-left corner.
    doc.selection = Selection.from_rect(Rect(2, 2, 2, 2))
    changed = PixelateOperation().apply(doc, {"cell_size": 4, "downsample": "nearest"})
    assert changed is True
    # The selected cells still receive the block's real corner pick, 6, not
    # something derived only from the selected sub-region (which held only
    # index 1 and could not have produced 6 on its own).
    np.testing.assert_array_equal(doc.layers[0].pixels[2:4, 2:4], 6)


# ----------------------------------------------------------------------
# Control: leaves an indexed document's palette and save_bit_depth untouched
#
# Verified by temporarily reassigning `document.palette` to a different
# `Palette` object at the end of `PixelateOperation.apply` and watching this
# test fail.
# ----------------------------------------------------------------------


def test_pixelate_leaves_the_palette_and_save_bit_depth_untouched():
    doc = _blocky_indexed_doc()
    palette_before = doc.palette
    depth_before = doc.save_bit_depth
    changed = PixelateOperation().apply(doc, {"cell_size": 4, "downsample": "nearest"})
    assert changed is True
    assert doc.palette is palette_before
    assert doc.save_bit_depth == depth_before


# ----------------------------------------------------------------------
# Average: the alpha-weighted block mean, truecolour only
# ----------------------------------------------------------------------


def _rgba_pixels(doc, pixels) -> None:
    doc.layers[0].pixels[...] = np.asarray(pixels, dtype=np.uint8)


# Control: an unweighted mean over straight RGBA gave (128, 0, 0, 128); red.
def test_average_weights_each_colour_by_its_alpha():
    """Two opaque red and two transparent black: the black is invisible, so
    it contributes no colour, only its share of the alpha."""
    doc = rgba_doc(w=2, h=2)
    red, clear = (255, 0, 0, 255), (0, 0, 0, 0)
    _rgba_pixels(doc, [[red, red], [clear, clear]])
    assert PixelateOperation().apply(doc, {"cell_size": 2, "downsample": "average"})
    assert (doc.layers[0].pixels == (255, 0, 0, 128)).all()


def _reference_block_means(pixels: np.ndarray, cell: int) -> np.ndarray:
    """One block at a time, slicing (which truncates at the canvas edge on
    its own), the slow obviously-correct counterpart of the reduceat path."""
    out = np.zeros_like(pixels)
    for top in range(0, pixels.shape[0], cell):
        for left in range(0, pixels.shape[1], cell):
            block = pixels[top : top + cell, left : left + cell].astype(np.float64)
            alpha = block[..., 3]
            mean = np.zeros(4)
            if alpha.sum() > 0:
                mean[:3] = (block[..., :3] * alpha[..., None]).sum((0, 1)) / alpha.sum()
            mean[3] = alpha.mean()
            out[top : top + cell, left : left + cell] = np.clip(np.rint(mean), 0, 255)
    return out


# Control: averaging over the nominal 4x4 block with zero padding put the
# truncated edge blocks' alpha at half or a quarter; red.
def test_a_canvas_truncated_block_averages_only_its_own_pixels():
    doc = rgba_doc(w=10, h=10)
    expected = _reference_block_means(doc.layers[0].pixels.copy(), 4)
    assert PixelateOperation().apply(doc, {"cell_size": 4, "downsample": "average"})
    diff = np.abs(doc.layers[0].pixels.astype(int) - expected.astype(int))
    assert diff.max() <= 1


# Control: averaging only the part of each block inside `rect` changed the
# cut blocks; red.
def test_rendering_a_rect_through_blocks_gives_the_crop_of_the_whole():
    doc = rgba_doc(w=13, h=11)
    render = PixelateOperation().preview_window({"cell_size": 4, "downsample": "average"}, doc)
    whole = render(doc.rect)
    rect = Rect(3, 2, 6, 5)
    assert np.array_equal(render(rect), whole[rect.slices()])


# Control: running the stored value on indexed (no Nearest override) broke
# the indexed apply; red. Reverting `option_state` left it enabled; red.
def test_an_indexed_document_runs_nearest_whatever_is_stored():
    operation = PixelateOperation()
    operation.set_option("downsample", "average")
    stored, nearest = indexed_doc(), indexed_doc()
    operation.apply(stored, operation.options)
    PixelateOperation().apply(nearest, {"cell_size": 8, "downsample": "nearest"})
    assert np.array_equal(stored.layers[0].pixels, nearest.layers[0].pixels)

    state = operation.option_state("downsample", indexed_doc())
    assert state.enabled is False
    assert state.value == "nearest"
    assert "indexed" in state.reason
    assert operation.option_state("downsample", rgba_doc()).enabled is True


# Control: `ChoiceOption.clamp` handing back the raw value kept "bilinear"; red.
def test_a_stored_choice_pixelate_no_longer_offers_loads_as_nearest():
    """Bilinear and Bicubic were listed once. A value like that reaching the
    operation through `set_option` (the window's path) falls back to the
    default rather than raising; a macro naming it refuses instead."""
    operation = PixelateOperation()
    operation.set_option("downsample", "bilinear")
    assert operation.option("downsample") == "nearest"


# Control: dropping `_build`'s choice check ran "bilinear" as Nearest; red.
def test_a_removed_choice_handed_straight_to_apply_is_refused_not_run():
    with pytest.raises(ValueError, match="bilinear"):
        PixelateOperation().apply(rgba_doc(), {"cell_size": 4, "downsample": "bilinear"})


# ----------------------------------------------------------------------
# History
# ----------------------------------------------------------------------


def test_pixelate_records_exactly_one_snapshot_with_touch_before_record():
    doc = _blocky_indexed_doc()
    layer = doc.layers[0]
    revision_before = layer.revision
    PixelateOperation().apply(doc, {"cell_size": 4, "downsample": "nearest"})
    assert layer.revision == revision_before + 1
    items = doc.history.undo_items()
    assert len(items) == 1
    assert isinstance(items[0], SnapshotItem)
    assert items[0].description == "Pixelate"


def test_a_true_no_op_records_nothing():
    doc = indexed_doc(w=8, h=6)
    doc.layers[0].pixels[:, :] = 3
    changed = PixelateOperation().apply(doc, {"cell_size": 4, "downsample": "nearest"})
    assert changed is False
    assert doc.history.undo_items() == ()


def test_pixelate_under_a_feathered_selection_blends_by_coverage():
    """Revert: restore this file's own `np.where` over `window()`."""
    values = {"cell_size": 4, "downsample": "nearest"}
    doc_full = opaque_rgba_doc(w=16, h=12)
    before = doc_full.layers[0].pixels.copy()
    PixelateOperation().apply(doc_full, values)
    full = doc_full.layers[0].pixels.copy()

    doc_sel = opaque_rgba_doc(w=16, h=12)
    selection = half_feathered_selection(Rect(1, 1, 12, 10))
    doc_sel.selection = selection
    assert PixelateOperation().apply(doc_sel, values) is True

    assert_blended_through(doc_sel.layers[0].pixels, before, full, selection)
