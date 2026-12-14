"""Outline: dilate-minus-original filled with one chosen colour, and the
colour-pair `option_state` greying that is Outline's own new mechanism.

Qt-free throughout, like `daubed.ops` itself: every test here builds a plain
`Document` and drives `apply`/`option_state` with a literal `dict`/`Document`,
never a window.
"""

from __future__ import annotations

import numpy as np

from daubed.core.document import Document
from daubed.core.geometry import Rect
from daubed.core.history.snapshot import SnapshotItem
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.ops.base import Availability
from daubed.ops.outline import (
    COLOUR_OPTION_UNAVAILABLE_REASON,
    INDEX_OPTION_UNAVAILABLE_REASON,
    OutlineOperation,
)
from tests.ops_fixtures import adversarial_palette, indexed_doc, rgba_doc

# ----------------------------------------------------------------------
# Availability: index-space effect under a selection is *not* refused
#
# Control: reverted by temporarily adding `refuse_indexed_selection` to
# `OutlineOperation.availability` and watching this test, and the
# selection-scoping test below, fail.
# ----------------------------------------------------------------------


def test_outline_is_available_on_an_indexed_document_with_no_selection():
    assert OutlineOperation().availability(indexed_doc()).enabled is True


def test_outline_is_available_on_an_indexed_document_with_a_selection():
    doc = indexed_doc()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    availability = OutlineOperation().availability(doc)
    assert availability == Availability(True)


def test_outline_is_available_on_a_truecolour_document_with_a_selection():
    doc = rgba_doc()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    assert OutlineOperation().availability(doc).enabled is True


# ----------------------------------------------------------------------
# Indexed outline correctness, on `adversarial_palette` (transparent index 4,
# not 0): a bug that hardcoded index 0 as "background" would pass every other
# indexed fixture in this suite and fail only here.
# ----------------------------------------------------------------------


def _solid_indexed_doc(*, w=11, h=11, opaque_index=5, transparent_index=4):
    palette = adversarial_palette()
    assert palette.transparent_index == transparent_index
    doc = indexed_doc(palette, w=w, h=h)
    doc.layers[0].pixels[:, :] = transparent_index
    doc.layers[0].pixels[4:7, 4:7] = opaque_index
    return doc


def test_indexed_outline_rings_the_opaque_region_with_the_chosen_index():
    doc = _solid_indexed_doc()
    changed = OutlineOperation().apply(
        doc, {"thickness": 1, "outline_index": 6}
    )
    assert changed is True
    pixels = doc.layers[0].pixels
    # Original 3x3 block (rows/cols 4..6) is grown by one ring to 5x5
    # (rows/cols 3..7): the ring is the difference, filled with index 6.
    ring = np.ones((11, 11), dtype=bool)
    ring[:] = False
    ring[3:8, 3:8] = True
    ring[4:7, 4:7] = False
    np.testing.assert_array_equal(pixels[ring], 6)
    # The original opaque block is untouched: the ring goes around it.
    np.testing.assert_array_equal(pixels[4:7, 4:7], 5)
    # Everywhere else: still the transparent index.
    assert pixels[0, 0] == 4
    assert pixels[10, 10] == 4


def test_indexed_outline_thickness_two_rings_two_pixels_wide():
    doc = _solid_indexed_doc()
    OutlineOperation().apply(doc, {"thickness": 2, "outline_index": 6})
    pixels = doc.layers[0].pixels
    # Grown by two rings: rows/cols 2..8 now carry the outline index outside
    # the untouched original block (rows/cols 4..6).
    np.testing.assert_array_equal(pixels[2, 2:9], 6)
    assert pixels[1, 1] == 4  # one pixel further out: untouched
    np.testing.assert_array_equal(pixels[4:7, 4:7], 5)  # original block intact


def test_indexed_outline_does_not_touch_already_opaque_pixels():
    doc = _solid_indexed_doc()
    before_block = doc.layers[0].pixels[4:7, 4:7].copy()
    OutlineOperation().apply(doc, {"thickness": 1, "outline_index": 6})
    np.testing.assert_array_equal(doc.layers[0].pixels[4:7, 4:7], before_block)


def test_indexed_outline_index_is_clamped_to_the_palette_length():
    doc = _solid_indexed_doc()  # 8-entry palette: valid indices 0..7
    OutlineOperation().apply(doc, {"thickness": 1, "outline_index": 999})
    pixels = doc.layers[0].pixels
    assert pixels[3, 3] == 7  # clamped to the last real palette entry


def test_a_fully_opaque_canvas_has_no_ring_and_is_a_no_op():
    doc = _solid_indexed_doc()
    doc.layers[0].pixels[:, :] = 5  # nothing transparent anywhere to ring
    changed = OutlineOperation().apply(doc, {"thickness": 1, "outline_index": 6})
    assert changed is False
    assert doc.history.undo_items() == ()


# ----------------------------------------------------------------------
# Truecolour outline correctness: direct set, not composited.
# ----------------------------------------------------------------------


def _solid_rgba_doc(*, w=11, h=11):
    doc = rgba_doc(w=w, h=h)
    pixels = doc.layers[0].pixels
    pixels[:, :, :] = 0
    pixels[4:7, 4:7] = (10, 20, 30, 200)
    return doc


def test_truecolour_outline_rings_the_alpha_footprint_with_a_direct_set():
    doc = _solid_rgba_doc()
    changed = OutlineOperation().apply(
        doc, {"thickness": 1, "outline_colour": (1, 2, 3, 4)}
    )
    assert changed is True
    pixels = doc.layers[0].pixels
    ring = np.zeros((11, 11), dtype=bool)
    ring[3:8, 3:8] = True
    ring[4:7, 4:7] = False
    expected = np.array([1, 2, 3, 4], dtype=np.uint8)
    np.testing.assert_array_equal(pixels[ring], np.tile(expected, (ring.sum(), 1)))
    # A direct set, not a composite: the fill colour lands exactly, with no
    # blending against the fully-transparent pixels it replaces.
    np.testing.assert_array_equal(pixels[3, 3], expected)


def test_truecolour_outline_does_not_touch_already_opaque_pixels():
    doc = _solid_rgba_doc()
    before_block = doc.layers[0].pixels[4:7, 4:7].copy()
    OutlineOperation().apply(doc, {"thickness": 1, "outline_colour": (1, 2, 3, 4)})
    np.testing.assert_array_equal(doc.layers[0].pixels[4:7, 4:7], before_block)


# ----------------------------------------------------------------------
# Selection scoping: edits stay inside the mask
# ----------------------------------------------------------------------


def test_selection_mask_writes_only_the_masked_cells_inside_its_bounds():
    doc_full = _solid_indexed_doc(w=10, h=10)
    OutlineOperation().apply(doc_full, {"thickness": 1, "outline_index": 6})
    unselected_result = doc_full.layers[0].pixels.copy()

    doc_sel = _solid_indexed_doc(w=10, h=10)
    baseline = doc_sel.layers[0].pixels.copy()
    bounds = Rect(1, 1, 6, 6)
    mask = np.zeros((bounds.h, bounds.w), dtype=bool)
    mask[0, :] = True
    mask[:, -1] = True
    doc_sel.selection = Selection.from_mask(bounds, mask)
    assert doc_sel.selection.bounds == bounds

    changed = OutlineOperation().apply(
        doc_sel, {"thickness": 1, "outline_index": 6}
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
# Verified by temporarily reassigning `document.palette` to a different
# `Palette` object at the end of `OutlineOperation.apply` and watching this
# test fail.
# ----------------------------------------------------------------------


def test_indexed_outline_leaves_the_palette_and_save_bit_depth_untouched():
    doc = _solid_indexed_doc()
    palette_before = doc.palette
    depth_before = doc.save_bit_depth
    changed = OutlineOperation().apply(doc, {"thickness": 1, "outline_index": 6})
    assert changed is True
    assert doc.palette is palette_before
    assert doc.save_bit_depth == depth_before


# ----------------------------------------------------------------------
# History
# ----------------------------------------------------------------------


def test_indexed_outline_records_exactly_one_snapshot_with_touch_before_record():
    doc = _solid_indexed_doc()
    layer = doc.layers[0]
    revision_before = layer.revision
    OutlineOperation().apply(doc, {"thickness": 1, "outline_index": 6})
    assert layer.revision == revision_before + 1
    items = doc.history.undo_items()
    assert len(items) == 1
    assert isinstance(items[0], SnapshotItem)
    assert items[0].description == "Outline"


# ----------------------------------------------------------------------
# Control: the colour-pair greying.
#
# `outline_index` is live and reads the stored value on an indexed document,
# `outline_colour` is greyed with a reason there, and the reverse on a
# truecolour one. Verified by reverting `option_state` to fall back to the
# base `OptionHolder.option_state` for these two names (unconditionally
# `enabled=True`, no reason) and watching this test fail; see the module
# docstring for the reasoning this control pins.
# ----------------------------------------------------------------------


def test_outline_index_is_live_and_colour_is_greyed_on_an_indexed_document():
    op = OutlineOperation()
    doc = indexed_doc()

    index_state = op.option_state("outline_index", doc)
    assert index_state.enabled is True
    assert index_state.value == op.option("outline_index")

    colour_state = op.option_state("outline_colour", doc)
    assert colour_state.enabled is False
    assert colour_state.reason == COLOUR_OPTION_UNAVAILABLE_REASON


def test_outline_colour_is_live_and_index_is_greyed_on_a_truecolour_document():
    op = OutlineOperation()
    doc = rgba_doc()

    colour_state = op.option_state("outline_colour", doc)
    assert colour_state.enabled is True
    assert colour_state.value == op.option("outline_colour")

    index_state = op.option_state("outline_index", doc)
    assert index_state.enabled is False
    assert index_state.reason == INDEX_OPTION_UNAVAILABLE_REASON


def test_both_colour_options_are_enabled_with_no_document():
    """The zero-document construction path (`_Stub`-style dialog tests):
    neither half can be said to be wrong yet, so both defer to the base
    behaviour rather than guessing a document kind."""
    op = OutlineOperation()
    assert op.option_state("outline_index", None).enabled is True
    assert op.option_state("outline_colour", None).enabled is True


def test_option_state_is_unaffected_for_unrelated_option_names():
    op = OutlineOperation()
    state = op.option_state("thickness", indexed_doc())
    assert state.enabled is True
    assert state.value == op.option("thickness")


# ----------------------------------------------------------------------
# Position, corners, thickness 0 and fill interior
# ----------------------------------------------------------------------


def test_a_thickness_one_cut_ring_has_no_diagonal_only_pixel():
    """Every Cut ring pixel shares an edge with the shape. Revert: grow the
    Cut branch with the square `dilate_mask`, and the four corners fill."""
    doc = _solid_indexed_doc()
    OutlineOperation().apply(doc, {"thickness": 1, "outline_index": 6, "corners": "cut"})

    ring = doc.layers[0].pixels == 6
    expected = np.zeros((11, 11), dtype=bool)
    expected[3, 4:7] = expected[7, 4:7] = True
    expected[4:7, 3] = expected[4:7, 7] = True
    np.testing.assert_array_equal(ring, expected)


def test_a_thicker_cut_ring_is_a_diamond_out_from_the_corners():
    doc = _solid_indexed_doc()
    OutlineOperation().apply(doc, {"thickness": 2, "outline_index": 6, "corners": "cut"})
    pixels = doc.layers[0].pixels

    assert pixels[3, 3] == 6  # one step out diagonally is two city-block steps
    assert pixels[2, 3] == 4 and pixels[2, 2] == 4  # three and four steps: not reached
    assert pixels[2, 4] == 6


def test_an_inside_ring_is_thickness_pixels_wide_and_stays_on_the_shape():
    """A 7x7 block at thickness 2 keeps its middle 3x3 and rings the rest.
    Revert: replace the shrink with the identity, and nothing is ringed."""
    doc = _solid_indexed_doc()
    doc.layers[0].pixels[2:9, 2:9] = 5
    OutlineOperation().apply(doc, {"thickness": 2, "outline_index": 6, "position": "inside"})
    pixels = doc.layers[0].pixels

    expected = np.full((11, 11), 4, dtype=np.uint8)
    expected[2:9, 2:9] = 6
    expected[4:7, 4:7] = 5
    np.testing.assert_array_equal(pixels, expected)


def test_an_inside_ring_touches_no_transparent_pixel():
    doc = _solid_rgba_doc()
    before = doc.layers[0].pixels.copy()
    OutlineOperation().apply(
        doc, {"thickness": 1, "outline_colour": (1, 2, 3, 255), "position": "inside"}
    )
    changed = (doc.layers[0].pixels != before).any(axis=2)
    assert changed.any()
    assert (before[:, :, 3][changed] != 0).all()


def test_an_inside_ring_rings_a_fully_opaque_canvas_at_its_border():
    """Past the canvas counts as transparent. Revert: force every cell
    valid, and the canvas edge stops being an edge."""
    doc = _solid_indexed_doc()
    doc.layers[0].pixels[:, :] = 5
    assert OutlineOperation().apply(
        doc, {"thickness": 1, "outline_index": 6, "position": "inside"}
    )
    pixels = doc.layers[0].pixels

    border = np.ones((11, 11), dtype=bool)
    border[1:-1, 1:-1] = False
    assert (pixels[border] == 6).all()
    assert (pixels[~border] == 5).all()


def test_thickness_zero_with_fill_interior_is_the_silhouette():
    """Revert: force the band empty at thickness 0, and nothing is filled."""
    doc = _solid_indexed_doc()
    before = doc.layers[0].pixels.copy()
    assert OutlineOperation().apply(
        doc, {"thickness": 0, "outline_index": 6, "fill_interior": True}
    )
    pixels = doc.layers[0].pixels

    np.testing.assert_array_equal(pixels == 6, before == 5)


def test_thickness_zero_without_fill_interior_changes_nothing_and_records_nothing():
    doc = _solid_indexed_doc()
    assert OutlineOperation().apply(doc, {"thickness": 0, "outline_index": 6}) is False
    assert doc.history.undo_items() == ()


def test_fill_interior_outside_is_the_ring_and_the_shape_together():
    doc = _solid_rgba_doc()
    OutlineOperation().apply(
        doc, {"thickness": 1, "outline_colour": (1, 2, 3, 255), "fill_interior": True}
    )
    filled = (doc.layers[0].pixels == (1, 2, 3, 255)).all(axis=2)

    expected = np.zeros((11, 11), dtype=bool)
    expected[3:8, 3:8] = True
    np.testing.assert_array_equal(filled, expected)


def test_fill_interior_inside_fills_exactly_the_shape_whatever_the_thickness():
    for thickness in (1, 4):
        doc = _solid_indexed_doc()
        before = doc.layers[0].pixels.copy()
        OutlineOperation().apply(
            doc,
            {
                "thickness": thickness,
                "outline_index": 6,
                "position": "inside",
                "fill_interior": True,
            },
        )
        np.testing.assert_array_equal(doc.layers[0].pixels == 6, before == 5)


def test_thickness_stays_live_while_inside_with_fill_interior():
    op = OutlineOperation()
    doc = rgba_doc()

    assert op.option_state_at("thickness", {"position": "inside"}, doc).enabled is True
    assert op.option_state_at("thickness", {"fill_interior": True}, doc).enabled is True
    state = op.option_state_at(
        "thickness", {"position": "inside", "fill_interior": True}, doc
    )
    assert (state.enabled, state.reason) == (True, "")
    assert state.value == op.option("thickness")


# ----------------------------------------------------------------------
# Shape from a threshold
# ----------------------------------------------------------------------


def test_a_luminance_shape_never_takes_a_transparent_pixel_whatever_it_hides():
    """A bright colour stored under alpha 0 is not shape. Revert: drop the
    `& opaque` term, and it grows a ring of its own."""
    doc = _solid_rgba_doc()
    pixels = doc.layers[0].pixels
    pixels[4:7, 4:7] = (240, 240, 240, 255)
    pixels[9, 1] = (250, 250, 250, 0)
    before = pixels.copy()

    OutlineOperation().apply(
        doc,
        {"thickness": 1, "outline_colour": (1, 2, 3, 255), "shape": "luma_above", "threshold": 128},
    )

    after = doc.layers[0].pixels
    np.testing.assert_array_equal(after[8:11, 0:3], before[8:11, 0:3])
    assert (after[3, 3:8] == (1, 2, 3, 255)).all()


def test_an_indexed_alpha_shape_reads_each_entrys_alpha_against_the_threshold():
    """Index 1 has alpha 64 and index 3 alpha 192, so at 128 only the index-3
    block is shape. Revert: test the entry's alpha for `!= 0` instead, and the
    faint block is ringed too."""
    doc = _solid_indexed_doc()
    pixels = doc.layers[0].pixels
    pixels[:, :] = 4
    pixels[1:3, 1:3] = 1
    pixels[7:9, 7:9] = 3

    OutlineOperation().apply(
        doc, {"thickness": 1, "outline_index": 6, "shape": "alpha", "threshold": 128}
    )

    after = doc.layers[0].pixels
    ring = np.zeros((11, 11), dtype=bool)
    ring[6:10, 6:10] = True
    ring[7:9, 7:9] = False
    np.testing.assert_array_equal(after == 6, ring)


def test_an_outside_ring_around_a_bright_shape_may_cover_dark_opaque_pixels():
    """The invariant is on the shape, not on the opaque region: under a
    luminance shape the ring is drawn over opaque pixels outside it."""
    doc = _solid_rgba_doc()
    pixels = doc.layers[0].pixels
    pixels[:, :] = (20, 20, 20, 255)
    pixels[4:7, 4:7] = (230, 230, 230, 255)

    OutlineOperation().apply(
        doc,
        {
            "thickness": 1,
            "outline_colour": (200, 0, 0, 255),
            "shape": "luma_above",
            "threshold": 128,
        },
    )

    after = doc.layers[0].pixels
    assert (after[3, 3:8] == (200, 0, 0, 255)).all()
    assert (after[4:7, 4:7] == (230, 230, 230, 255)).all()
    assert (after[0, 0] == (20, 20, 20, 255)).all()


def test_a_luminance_below_shape_rings_the_dark_pixels_on_an_indexed_document():
    doc = _solid_indexed_doc()  # entry 5 is (130, 140, 150): luma about 138
    pixels = doc.layers[0].pixels
    pixels[1:3, 1:3] = 0  # entry 0 is (10, 20, 30): luma about 18

    OutlineOperation().apply(
        doc, {"thickness": 1, "outline_index": 6, "shape": "luma_below", "threshold": 100}
    )

    after = doc.layers[0].pixels
    assert after[0, 0] == 6 and after[3, 3] == 6
    np.testing.assert_array_equal(after[4:7, 4:7], 5)
    assert after[3, 5] == 4  # beside the bright block, which is not shape


def test_the_threshold_stays_live_for_opaque_pixels():
    op = OutlineOperation()
    doc = rgba_doc()

    state = op.option_state_at("threshold", {}, doc)
    assert (state.enabled, state.value, state.reason) == (True, op.option("threshold"), "")
    for shape in ("alpha", "luma_above", "luma_below"):
        state = op.option_state_at("threshold", {"shape": shape, "threshold": 40}, doc)
        assert (state.enabled, state.value, state.reason) == (True, 40, "")


# ----------------------------------------------------------------------
# Darkened neighbour
# ----------------------------------------------------------------------


def _duplicated_black_palette() -> Palette:
    """Transparent index 2 (not 0) stores black, the same RGB as the opaque
    entry 5, and sits below it, so a search that let transparent entries in
    would pick it on the tie."""
    entries = np.array(
        [
            [200, 200, 200, 255],  # 0
            [100, 100, 100, 255],  # 1
            [0, 0, 0, 0],  # 2: transparent, black
            [150, 30, 30, 255],  # 3
            [60, 60, 60, 255],  # 4
            [0, 0, 0, 255],  # 5: opaque black
            [10, 10, 10, 255],  # 6
        ],
        dtype=np.uint8,
    )
    return Palette(entries=entries, trns_length=3)


def _darkened_indexed_doc() -> Document:
    doc = indexed_doc(_duplicated_black_palette(), w=9, h=9)
    doc.layers[0].pixels[:, :] = 2
    doc.layers[0].pixels[3:6, 3:6] = 6
    return doc


def test_a_darkened_indexed_ring_never_lands_on_the_transparent_index():
    """Entry 6 darkened fully is black, which transparent 2 and opaque 5 both
    store. Revert: let the nearest search include transparent entries, and
    the ring is drawn in the transparent index: holes, not an outline."""
    doc = _darkened_indexed_doc()
    OutlineOperation().apply(doc, {"colour_mode": "darkened", "darken": 100})

    ring = np.zeros((9, 9), dtype=bool)
    ring[2:7, 2:7] = True
    ring[3:6, 3:6] = False
    np.testing.assert_array_equal(doc.layers[0].pixels == 5, ring)


def test_a_darkened_indexed_ring_takes_the_nearest_darker_entry_of_its_neighbour():
    doc = _darkened_indexed_doc()
    doc.layers[0].pixels[3:6, 3:6] = 0  # (200, 200, 200) at 50 % is (100, 100, 100): entry 1

    OutlineOperation().apply(doc, {"colour_mode": "darkened", "darken": 50})

    assert doc.layers[0].pixels[2, 2] == 1 and doc.layers[0].pixels[4, 6] == 1
    np.testing.assert_array_equal(doc.layers[0].pixels[3:6, 3:6], 0)


def test_darkened_ignores_fill_interior_even_when_a_macro_step_sends_it():
    """Revert: drop the rule that Darkened turns Fill interior off, and the
    shape is darkened too."""
    doc = _solid_rgba_doc()
    before = doc.layers[0].pixels.copy()

    OutlineOperation().apply(
        doc, {"colour_mode": "darkened", "darken": 50, "fill_interior": True}
    )

    np.testing.assert_array_equal(doc.layers[0].pixels[4:7, 4:7], before[4:7, 4:7])
    assert (doc.layers[0].pixels[3, 3] == (5, 10, 15, 200)).all()


def test_an_all_transparent_palette_under_darkened_previews_and_applies_nothing():
    """No entry is eligible for the darker-shade search. Revert: drop the
    guard, and building the preview raises."""
    entries = np.zeros((4, 4), dtype=np.uint8)
    entries[:, 0] = (10, 20, 30, 40)
    doc = indexed_doc(Palette(entries=entries, trns_length=4), w=5, h=5)
    values = {"colour_mode": "darkened"}

    render = OutlineOperation().preview_window(values, doc)

    np.testing.assert_array_equal(render(doc.rect), doc.layers[0].pixels)
    assert OutlineOperation().apply(doc, values) is False


def test_a_darkened_truecolour_ring_keeps_its_neighbours_partial_alpha():
    """The ring pixel is that shape pixel, darker. Revert: write alpha 255
    instead of the source's own."""
    doc = _solid_rgba_doc()  # the block is (10, 20, 30, 200)

    OutlineOperation().apply(doc, {"colour_mode": "darkened", "darken": 50})

    ring = np.zeros((11, 11), dtype=bool)
    ring[3:8, 3:8] = True
    ring[4:7, 4:7] = False
    assert (doc.layers[0].pixels[ring] == (5, 10, 15, 200)).all()


def test_an_inside_darkened_ring_darkens_the_shapes_own_edge():
    doc = _solid_rgba_doc()
    doc.layers[0].pixels[4:7, 4:7] = (100, 60, 20, 255)

    OutlineOperation().apply(
        doc, {"colour_mode": "darkened", "darken": 25, "position": "inside"}
    )

    pixels = doc.layers[0].pixels
    assert (pixels[4, 4] == (75, 45, 15, 255)).all()
    assert (pixels[5, 5] == (100, 60, 20, 255)).all()
    assert (pixels[3, 3] == (0, 0, 0, 0)).all()


def test_darken_zero_rings_in_the_neighbours_own_colour():
    doc = _solid_rgba_doc()
    OutlineOperation().apply(doc, {"colour_mode": "darkened", "darken": 0})
    assert (doc.layers[0].pixels[3, 5] == (10, 20, 30, 200)).all()


def test_colour_mode_keeps_stored_values_live_except_the_documents_colour_half():
    op = OutlineOperation()
    indexed, truecolour = indexed_doc(), rgba_doc()
    for doc in (indexed, truecolour):
        for mode in ("flat", "darkened"):
            values = {
                "colour_mode": mode, "outline_index": 3, "outline_colour": (1, 2, 3, 255),
                "fill_interior": True, "darken": 75,
            }
            for name in ("outline_index", "outline_colour", "fill_interior", "darken"):
                state = op.option_state_at(name, values, doc)
                reason = ""
                if name == "outline_index" and doc.palette is None:
                    reason = INDEX_OPTION_UNAVAILABLE_REASON
                elif name == "outline_colour" and doc.palette is not None:
                    reason = COLOUR_OPTION_UNAVAILABLE_REASON
                assert (state.enabled, state.value, state.reason) == (
                    not reason, values[name], reason
                ), name


def test_thickness_is_live_under_darkened_even_with_fill_interior_ticked_inside():
    """Fill interior does not apply under Darkened, so the ring width matters."""
    values = {"colour_mode": "darkened", "position": "inside", "fill_interior": True}
    assert OutlineOperation().option_state_at("thickness", values, rgba_doc()).enabled is True


def test_the_darken_bar_stays_live_and_painted_in_both_colour_modes(qapp):
    from daubed.ui.gradient_bars import ramp_stops, slider_gradient_css
    from daubed.ui.operation_dialog import OperationDialog

    schema = {option.name: option for option in OutlineOperation().options_schema()}
    assert schema["darken"].gradient == "darken"
    dialog = OperationDialog(OutlineOperation())
    darken = dialog._resettable["darken"][1]
    assert darken.isEnabled()
    from daubed.ui.dialog_help import option_tooltip

    darken_tip = schema["darken"].tip
    assert darken.toolTip() == option_tooltip(darken_tip) and darken.statusTip() == darken_tip
    assert darken.slider.styleSheet() == slider_gradient_css(ramp_stops("darken", 0, 100))
    darken.setValue(75)
    assert dialog.values()["darken"] == 75
    combo = dialog._resettable["colour_mode"][1]
    combo.setCurrentIndex(combo.findData("darkened"))
    assert darken.isEnabled()
    assert darken.slider.styleSheet() == slider_gradient_css(ramp_stops("darken", 0, 100))
    dialog.deleteLater()


# ----------------------------------------------------------------------
# Inner lines: a line on the darker side of each boundary between colours
#
# Controls, each reverted and watched red: dropping the outline-colour
# exclusion from `eligible` (the rule-4 fixture), `>` to `>=` in `_inner`
# (the equal-luma fixture), and luma taken from rounded `luma_rgb` (the
# near-tie fixture).
# ----------------------------------------------------------------------

INNER_RECIPE = {
    "position": "inside",
    "thickness": 1,
    "corners": "cut",
    "colour_mode": "flat",
    "inner_lines": True,
}


def _two_rule_reference(rgba: np.ndarray, colour) -> np.ndarray:
    """Per-pixel, literally: a transparent pixel stays; a pixel already the
    outline colour stays; a pixel with a neighbour (up, down, left, right)
    past the image edge takes the colour; neighbours already the outline
    colour are ignored; otherwise it takes the colour when some neighbour is
    transparent, or has a different RGB and a strictly greater Rec.601 luma
    computed in double precision."""
    colour = tuple(int(c) for c in colour)
    h, w = rgba.shape[:2]
    out = rgba.copy()

    def luma(p):
        return 0.299 * int(p[0]) + 0.587 * int(p[1]) + 0.114 * int(p[2])

    for y in range(h):
        for x in range(w):
            p = rgba[y, x]
            if p[3] == 0 or tuple(int(c) for c in p) == colour:
                continue
            replace = False
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if not (0 <= ny < h and 0 <= nx < w):
                    replace = True
                    break
                n = rgba[ny, nx]
                if tuple(int(c) for c in n) == colour:
                    continue
                if n[3] == 0:
                    replace = True
                    break
                if tuple(n[:3]) != tuple(p[:3]) and luma(p) < luma(n):
                    replace = True
                    break
            if replace:
                out[y, x] = colour
    return out


def _rgba(pixels) -> Document:
    pixels = np.asarray(pixels, dtype=np.uint8)
    doc = rgba_doc(w=pixels.shape[1], h=pixels.shape[0])
    doc.layers[0].pixels[...] = pixels
    return doc


def _inner_matches_reference(pixels, colour=(0, 0, 0, 255), **extra):
    doc = _rgba(pixels)
    expected = _two_rule_reference(doc.layers[0].pixels.copy(), colour)
    OutlineOperation().apply(doc, {**INNER_RECIPE, "outline_colour": colour, **extra})
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)
    return doc


CLEAR = (0, 0, 0, 0)
RED = (200, 30, 30, 255)
GREEN = (40, 180, 40, 255)
BLUE = (30, 30, 200, 255)
YELLOW = (230, 220, 40, 255)
INK = (0, 0, 0, 255)


def _regions(*rows):
    return np.array(rows, dtype=np.uint8)


def test_inner_lines_match_the_reference_on_two_regions_on_transparent():
    grid = np.zeros((8, 10, 4), dtype=np.uint8)
    grid[1:7, 1:5] = RED
    grid[1:7, 5:9] = YELLOW
    doc = _inner_matches_reference(grid)
    # The darker side (red) carries the line, the lighter side does not.
    assert tuple(doc.layers[0].pixels[3, 4]) == INK
    assert tuple(doc.layers[0].pixels[3, 5]) == YELLOW


def test_inner_lines_draw_on_neither_side_of_an_equal_luma_boundary():
    # Different RGB, bit-identical double luma (39.096).
    a, b = (0, 60, 34, 255), (11, 61, 0, 255)
    assert 0.299 * 0 + 0.587 * 60 + 0.114 * 34 == 0.299 * 11 + 0.587 * 61 + 0.114 * 0
    grid = np.zeros((6, 8, 4), dtype=np.uint8)
    grid[:, :] = RED
    grid[1:5, 1:4] = a
    grid[1:5, 4:7] = b
    doc = _inner_matches_reference(grid, colour=(255, 255, 255, 255))
    assert tuple(doc.layers[0].pixels[2, 3]) == a
    assert tuple(doc.layers[0].pixels[2, 4]) == b


def test_inner_lines_on_a_fully_opaque_canvas_draw_the_border_and_the_lines():
    grid = np.zeros((7, 7, 4), dtype=np.uint8)
    grid[:, :] = YELLOW
    grid[2:5, 2:5] = BLUE
    doc = _inner_matches_reference(grid)
    pixels = doc.layers[0].pixels
    assert (pixels[0, :] == INK).all() and (pixels[:, -1] == INK).all()
    assert (pixels[2, 2:5] == INK).all()


def test_inner_lines_count_partial_alpha_pixels_by_their_rgb():
    grid = np.zeros((6, 8, 4), dtype=np.uint8)
    grid[1:5, 1:4] = (200, 30, 30, 90)
    grid[1:5, 4:7] = (230, 220, 40, 140)
    grid[2, 2] = (40, 180, 40, 1)
    _inner_matches_reference(grid)


def test_inner_lines_ignore_a_neighbour_already_in_the_outline_colour():
    # A finished line in a light outline colour must not line the darker
    # region beside it as if it were a lighter colour.
    white = (255, 255, 255, 255)
    grid = np.zeros((5, 9, 4), dtype=np.uint8)
    grid[:, :] = BLUE
    grid[:, 4] = white
    doc = _inner_matches_reference(grid, colour=white)
    assert tuple(doc.layers[0].pixels[2, 3]) == BLUE


def test_inner_lines_compare_luma_as_floats_not_rounded():
    # Lumas 0.3 apart that both round to 59: the darker one still gets a line.
    darker = (1, 100, 0, 255)  # 58.999
    lighter = (2, 100, 0, 255)  # 59.298
    assert round(0.299 * 1 + 58.7) == round(0.299 * 2 + 58.7)
    grid = np.zeros((4, 6, 4), dtype=np.uint8)
    grid[:, :3] = darker
    grid[:, 3:] = lighter
    doc = _inner_matches_reference(grid, colour=(255, 255, 255, 255))
    assert tuple(doc.layers[0].pixels[1, 2]) == (255, 255, 255, 255)


def test_inner_lines_match_the_reference_on_random_images():
    rng = np.random.default_rng(371)
    palette = np.array([CLEAR, RED, GREEN, BLUE, YELLOW, (90, 90, 90, 255), INK], dtype=np.uint8)
    for seed in range(30):
        cells = rng.integers(0, len(palette), size=(12, 12))
        try:
            # A mid-luma outline colour, so excluding it is not a no-op.
            _inner_matches_reference(palette[cells], colour=(90, 90, 90, 255))
        except AssertionError as error:
            raise AssertionError(f"random image {seed}") from error


def test_inner_lines_missing_from_values_is_off():
    grid = np.zeros((6, 8, 4), dtype=np.uint8)
    grid[1:5, 1:4] = RED
    grid[1:5, 4:7] = YELLOW
    base = {key: value for key, value in INNER_RECIPE.items() if key != "inner_lines"}
    without, off = _rgba(grid), _rgba(grid)
    OutlineOperation().apply(without, base)
    OutlineOperation().apply(off, {**base, "inner_lines": False})
    np.testing.assert_array_equal(without.layers[0].pixels, off.layers[0].pixels)
    # And off really is the plain inside ring: no line at the boundary.
    assert tuple(off.layers[0].pixels[2, 3]) == RED


def _inner_indexed_palette() -> Palette:
    entries = np.array(
        [
            [200, 30, 30, 255],  # 0: red
            [230, 220, 40, 255],  # 1: yellow
            [230, 220, 40, 255],  # 2: yellow again, same RGB as 1
            [255, 255, 255, 255],  # 3: white, the outline index
            [255, 255, 255, 255],  # 4: white's RGB at another index
            [0, 0, 0, 0],  # 5: transparent
            [30, 30, 200, 255],  # 6: blue
            [15, 15, 100, 255],  # 7: blue at half, for Darkened neighbour
        ],
        dtype=np.uint8,
    )
    palette = Palette(entries=entries, trns_length=6)
    assert palette.transparent_index == 5
    return palette


def _inner_indexed(pixels) -> Document:
    pixels = np.asarray(pixels, dtype=np.uint8)
    doc = indexed_doc(_inner_indexed_palette(), w=pixels.shape[1], h=pixels.shape[0])
    doc.layers[0].pixels[...] = pixels
    return doc


INDEXED_RECIPE = {**INNER_RECIPE, "outline_index": 3}


def test_indexed_inner_lines_draw_on_the_darker_index_with_transparent_at_5():
    doc = _inner_indexed(np.full((6, 8), 5))
    doc.layers[0].pixels[1:5, 1:4] = 0
    doc.layers[0].pixels[1:5, 4:7] = 1
    OutlineOperation().apply(doc, INDEXED_RECIPE)
    pixels = doc.layers[0].pixels
    assert pixels[2, 3] == 3 and pixels[2, 4] == 1
    assert pixels[0, 0] == 5


def test_indexed_inner_lines_skip_two_indices_with_the_same_rgb():
    doc = _inner_indexed(np.full((5, 6), 1))
    doc.layers[0].pixels[:, 3:] = 2
    OutlineOperation().apply(doc, INDEXED_RECIPE)
    np.testing.assert_array_equal(doc.layers[0].pixels[1:4, 1:5], [[1, 1, 2, 2]] * 3)


def test_indexed_inner_lines_exclude_the_outline_index_but_not_its_rgb_twin():
    # Index 3 is the outline, so blue beside it is not lined; index 4 only
    # shares its white RGB, so it is a real, lighter neighbour and blue is.
    doc = _inner_indexed(np.full((5, 9), 6))
    doc.layers[0].pixels[:, 2] = 3
    doc.layers[0].pixels[:, 6] = 4
    OutlineOperation().apply(doc, INDEXED_RECIPE)
    pixels = doc.layers[0].pixels
    assert pixels[2, 1] == 6 and pixels[2, 3] == 6
    assert pixels[2, 5] == 3 and pixels[2, 7] == 3
    assert pixels[2, 6] == 4


def test_outside_with_inner_lines_keeps_the_ring_and_adds_only_the_lines():
    grid = np.zeros((8, 10, 4), dtype=np.uint8)
    grid[2:6, 2:5] = RED
    grid[2:6, 5:8] = YELLOW
    values = {"position": "outside", "thickness": 1, "corners": "cut", "outline_colour": INK}
    plain, lined = _rgba(grid), _rgba(grid)
    OutlineOperation().apply(plain, values)
    OutlineOperation().apply(lined, {**values, "inner_lines": True})
    shape = grid[:, :, 3] != 0
    np.testing.assert_array_equal(lined.layers[0].pixels[~shape], plain.layers[0].pixels[~shape])
    changed = (lined.layers[0].pixels != grid).any(axis=2) & shape
    expected = np.zeros_like(shape)
    expected[2:6, 4] = True
    np.testing.assert_array_equal(changed, expected)


def _boundary_grid():
    grid = np.zeros((9, 9, 4), dtype=np.uint8)
    grid[:, :] = RED
    grid[4:, 4:] = YELLOW
    return grid


def _inner_cells(values):
    """Which red cells next to the yellow corner block an Inside run lines,
    with the border ring masked out."""
    doc = _rgba(_boundary_grid())
    OutlineOperation().apply(doc, {**INNER_RECIPE, "outline_colour": INK, **values})
    lined = (doc.layers[0].pixels == INK).all(axis=2)
    return lined[2:7, 2:7]


def test_inner_lines_follow_thickness_and_corners():
    cut2 = _inner_cells({"thickness": 2, "corners": "cut"})
    square1 = _inner_cells({"thickness": 1, "corners": "square"})
    cut1 = _inner_cells({"thickness": 1, "corners": "cut"})
    # Rows/cols 2..6 of the window; yellow starts at window index 2.
    assert cut1[1, 1] == False and square1[1, 1] == True  # noqa: E712 diagonal contact
    assert cut1[0, 2] == False and cut2[0, 2] == True  # noqa: E712 two deep
    assert cut2[0, 1] == False  # noqa: E712 diamond, not square
    assert not _inner_cells({"thickness": 0, "corners": "cut"}).any()


def test_darkened_inner_lines_take_a_darker_shade_of_themselves():
    grid = np.zeros((6, 8, 4), dtype=np.uint8)
    grid[1:5, 1:4] = (200, 30, 30, 120)
    grid[1:5, 4:7] = YELLOW
    values = {
        "position": "outside",
        "thickness": 1,
        "corners": "cut",
        "colour_mode": "darkened",
        "darken": 50,
    }
    plain, lined = _rgba(grid), _rgba(grid)
    OutlineOperation().apply(plain, values)
    OutlineOperation().apply(lined, {**values, "inner_lines": True})
    shape = grid[:, :, 3] != 0
    np.testing.assert_array_equal(lined.layers[0].pixels[~shape], plain.layers[0].pixels[~shape])
    assert tuple(lined.layers[0].pixels[2, 3]) == (100, 15, 15, 120)


def test_darkened_indexed_inner_lines_take_an_existing_darker_index():
    doc = _inner_indexed(np.full((5, 6), 5))
    doc.layers[0].pixels[1:4, 1:3] = 6
    doc.layers[0].pixels[1:4, 3:5] = 1
    values = {
        "position": "outside",
        "thickness": 1,
        "corners": "cut",
        "colour_mode": "darkened",
        "darken": 50,
        "inner_lines": True,
    }
    OutlineOperation().apply(doc, values)
    from daubed.ops.outline import darker_indices

    darker = darker_indices(_inner_indexed_palette(), 50)
    assert darker[6] != 6
    assert doc.layers[0].pixels[2, 2] == darker[6]
    assert doc.layers[0].pixels[2, 3] == 1


def test_inner_lines_under_a_selection_read_neighbours_outside_it():
    grid = np.zeros((6, 8, 4), dtype=np.uint8)
    grid[:, :4] = RED
    grid[:, 4:] = YELLOW
    doc = _rgba(grid)
    doc.selection = Selection.from_rect(Rect(0, 0, 4, 6))
    OutlineOperation().apply(doc, {**INNER_RECIPE, "outline_colour": INK})
    pixels = doc.layers[0].pixels
    assert (pixels[1:5, 3] == INK).all()
    assert (pixels[:, 4:] == grid[:, 4:]).all()


def test_inner_lines_are_seamless_across_tiles():
    from daubed.ops.kernel import tiled

    rng = np.random.default_rng(9)
    palette = np.array([CLEAR, RED, GREEN, BLUE, YELLOW], dtype=np.uint8)
    for values in (INNER_RECIPE, {**INNER_RECIPE, "thickness": 3, "corners": "square"}):
        doc = _rgba(palette[rng.integers(0, len(palette), size=(37, 41))])
        kernel, radius, edge = OutlineOperation()._kernel({**values, "outline_colour": INK}, doc)
        source = doc.layers[0].pixels
        rect = Rect(0, 0, source.shape[1], source.shape[0])
        whole = tiled(kernel, radius=radius, edge=edge, tile=1024)(source, rect)
        split = tiled(kernel, radius=radius, edge=edge, tile=8, workers=1)(source, rect)
        np.testing.assert_array_equal(split, whole)
    # And the operation, run through `apply`, matches the reference there too.
    _inner_matches_reference(palette[rng.integers(0, len(palette), size=(37, 41))])


def test_inside_still_rings_beside_a_transparent_twin_of_a_clear_outline_colour():
    """The one deliberate difference from ignoring outline-coloured
    neighbours outright: with a fully transparent outline colour, Inside's
    edge ring still forms beside a transparent pixel of exactly that RGBA."""
    grid = np.zeros((5, 5, 4), dtype=np.uint8)
    grid[1:4, 1:4] = RED
    doc = _rgba(grid)
    OutlineOperation().apply(doc, {**INNER_RECIPE, "outline_colour": CLEAR})
    assert tuple(doc.layers[0].pixels[1, 1]) == CLEAR
    assert tuple(_two_rule_reference(grid, CLEAR)[1, 1]) == RED


def test_inner_lines_stay_live_under_every_other_value():
    op = OutlineOperation()
    for values in (
        {"position": "outside"},
        {"thickness": 0},
        {"fill_interior": True},
        {"colour_mode": "darkened"},
        {"shape": "luma_above"},
    ):
        for name, value in values.items():
            op.set_option(name, value)
        for doc in (None, indexed_doc(), rgba_doc()):
            assert op.option_state("inner_lines", doc).enabled is True
