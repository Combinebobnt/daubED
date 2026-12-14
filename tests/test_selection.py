"""The selection model: a rectangle stays a rectangle, and a raster is charged for.

The two things worth guarding here are both about *storage*, not about
geometry. A rectangle must cost zero bytes, because the whole reason the model
has an optional mask is that the history stack budgets pixel bytes and a
document-sized raster would fill it with rectangles. And `window()` must return
None for the wholly-inside case, because that is the branch that makes clipping
the pencil free: a version that returned an all-True array would pass every
correctness test here and quietly undo the design's one performance argument.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.geometry import Point, Rect, Size
from daubed.core.selection import (
    Selection,
    SelectionMode,
    clip_window,
    combined,
    pack_mask,
    unpack_mask,
)


def rect_selection() -> Selection:
    return Selection.from_rect(Rect(2, 3, 4, 5))


def mask_selection() -> Selection:
    mask = np.zeros((5, 4), dtype=bool)
    mask[1:4, 1:3] = True
    # The bare constructor rather than `from_mask`, which would trim the bounds
    # to the content and destroy what this fixture is for.
    return Selection(bounds=Rect(2, 3, 4, 5), packed=pack_mask(mask))


def ragged_mask_selection() -> Selection:
    """An L, which no axis-aligned clip can turn back into a rectangle.

    `mask_selection`'s True cells form a solid block, so every clip of it
    normalises to a bare rect, which is the right answer and the wrong
    fixture for asserting anything about a surviving mask.
    """
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, :] = True
    mask[:, 0] = True
    return Selection.from_mask(Rect(2, 3, 4, 4), mask)


# ----------------------------------------------------------------------
# Storage, which is the whole reason for the model's shape
# ----------------------------------------------------------------------


def test_a_rectangle_costs_the_history_stack_nothing():
    """The load-bearing property. A document-sized boolean raster is 25 MB on a
    5000x5000 image and the stack's whole budget is 512 MiB, so a rectangle
    that rasterised itself would evict real pixel history to store a rect."""
    assert Selection.all_of(Size(5000, 5000)).nbytes == 0


def test_a_masked_selection_reports_its_real_cost():
    assert mask_selection().nbytes == 5  # 5 rows of 4 cells, one byte each


def test_a_mask_of_the_wrong_shape_is_refused():
    with pytest.raises(ValueError, match="packed selection mask is"):
        Selection(bounds=Rect(0, 0, 4, 5), packed=np.zeros((2, 2), dtype=np.uint8))


def test_an_unpacked_mask_handed_straight_to_the_constructor_is_refused():
    """The rename is what makes this reachable at all, and the check is what
    stops it silently succeeding: a bool array of the right row count would
    otherwise be stored as though it were packed bytes."""
    with pytest.raises(TypeError, match="must be uint8"):
        Selection(bounds=Rect(0, 0, 8, 2), packed=np.zeros((2, 8), dtype=bool))


def test_a_non_boolean_mask_is_refused():
    with pytest.raises(TypeError, match="must be boolean"):
        pack_mask(np.zeros((2, 2), dtype=np.uint8))


def test_a_packed_mask_with_dirty_padding_bits_is_refused():
    """`__eq__` compares packed bytes directly, which is sound only while the
    bits past the width are zero. A hand-built array that left them set would
    make two selections covering the same cells compare unequal, with nothing
    on screen to show why."""
    dirty = np.full((2, 1), 0xFF, dtype=np.uint8)
    with pytest.raises(ValueError, match="padding"):
        Selection(bounds=Rect(0, 0, 5, 2), packed=dirty)


def test_the_stored_mask_cannot_be_mutated_afterwards():
    """Frozen for the reason the brush's disc cache is: the object is handed
    to a history item, and a mutation there would rewrite the past."""
    selection = mask_selection()
    with pytest.raises(ValueError):
        selection.packed[0, 0] = 0xFF


# ----------------------------------------------------------------------
# Pixel count: what the status bar readout shows
# ----------------------------------------------------------------------


def test_pixel_count_of_a_rectangle_is_width_times_height():
    assert rect_selection().pixel_count == 4 * 5


def test_pixel_count_of_a_solid_mask_matches_its_set_cells():
    assert mask_selection().pixel_count == 3 * 2  # the True block is 3x2


def test_pixel_count_of_an_empty_selection_is_zero():
    assert Selection(bounds=Rect(0, 0, 0, 0)).pixel_count == 0


def test_pixel_count_of_a_shape_with_a_hole_excludes_it():
    """A ring, not a solid block: the hole must not be counted, which a
    formula that fell back to `w * h` would get wrong."""
    mask = np.ones((6, 6), dtype=bool)
    mask[2:4, 2:4] = False
    selection = Selection.from_mask(Rect(0, 0, 6, 6), mask)
    assert selection.pixel_count == 6 * 6 - 4


def test_pixel_count_of_a_full_mask_matches_its_rectangle():
    """Weak on its own: a popcount that ignored the tail byte would still
    pass here, since a full mask's own padding is the only zero part.
    Paired with the final-byte test below, which is not full."""
    mask = np.ones((3, 12), dtype=bool)
    selection = Selection(bounds=Rect(0, 0, 12, 3), packed=pack_mask(mask))
    assert selection.pixel_count == 12 * 3


def test_pixel_count_counts_bits_set_only_in_a_rows_final_byte():
    """12 columns needs two packed bytes per row, with every set bit in the
    second one: a popcount that only read the first byte per row would
    silently undercount rather than raise."""
    mask = np.zeros((2, 12), dtype=bool)
    mask[:, 8:12] = True
    selection = Selection(bounds=Rect(0, 0, 12, 2), packed=pack_mask(mask))
    assert selection.pixel_count == 2 * 4


# ----------------------------------------------------------------------
# Value semantics: what stops a no-op landing in the undo stack
# ----------------------------------------------------------------------


def test_two_equal_rectangles_compare_equal():
    """Not incidental: `set_document_field` uses == to decide whether anything
    changed, so identity comparison would record a Select All over a Select All
    as an undo step that does nothing when taken."""
    assert Selection.from_rect(Rect(1, 2, 3, 4)) == Selection.from_rect(
        Rect(1, 2, 3, 4)
    )


def test_a_full_mask_equals_the_plain_rectangle_it_covers():
    """A lasso that happens to cover its whole bounding box selects the same
    pixels as the rectangle, and the model should say so."""
    bounds = Rect(1, 2, 3, 4)
    full = Selection(bounds=bounds, packed=pack_mask(np.ones((4, 3), dtype=bool)))
    assert full == Selection.from_rect(bounds)


def test_a_partial_mask_does_not_equal_its_bounding_rectangle():
    assert mask_selection() != Selection.from_rect(Rect(2, 3, 4, 5))


@pytest.mark.parametrize("swap", [False, True])
def test_the_rect_and_mask_comparison_works_from_either_side(swap):
    """Both orderings, because only one of them takes the branch that reads
    the other object's mask, and a comparison that is asymmetric would make
    equality depend on which selection happened to be stored first."""
    bounds = Rect(1, 2, 3, 4)
    plain = Selection.from_rect(bounds)
    full = Selection(bounds=bounds, packed=pack_mask(np.ones((4, 3), dtype=bool)))
    partial = Selection(bounds=bounds, packed=pack_mask(np.zeros((4, 3), dtype=bool)))

    left, right = (full, plain) if swap else (plain, full)
    assert left == right
    left, right = (partial, plain) if swap else (plain, partial)
    assert left != right


def test_equal_selections_hash_together():
    a = Selection.from_rect(Rect(1, 2, 3, 4))
    b = Selection.from_rect(Rect(1, 2, 3, 4))
    assert hash(a) == hash(b)


def test_comparing_against_a_non_selection_is_not_an_error():
    assert Selection.from_rect(Rect(0, 0, 1, 1)) != "not a selection"


# ----------------------------------------------------------------------
# Emptiness
# ----------------------------------------------------------------------


def test_a_zero_extent_selection_is_empty():
    assert Selection.from_rect(Rect(4, 4, 0, 0)).is_empty


def test_an_all_false_mask_is_empty_despite_non_zero_bounds():
    selection = Selection(
        bounds=Rect(0, 0, 3, 3), packed=pack_mask(np.zeros((3, 3), dtype=bool))
    )
    assert selection.is_empty


def test_a_rectangle_with_extent_is_not_empty():
    assert not rect_selection().is_empty


# ----------------------------------------------------------------------
# contains / to_mask
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "point, expected",
    [
        (Point(2, 3), True),  # top-left, inclusive
        (Point(5, 7), True),  # bottom-right, inclusive
        (Point(6, 7), False),  # one past the right edge, which is exclusive
        (Point(1, 3), False),
        (Point(2, 2), False),
    ],
)
def test_contains_uses_the_half_open_rect_convention(point, expected):
    assert rect_selection().contains(point) is expected


def test_contains_consults_the_mask_inside_the_bounds():
    selection = mask_selection()
    assert selection.contains(Point(3, 4)) is True
    assert selection.contains(Point(2, 3)) is False  # inside bounds, masked off


def test_to_mask_matches_contains_everywhere():
    """The oracle test: two independent ways of asking the same question."""
    size = Size(9, 9)
    for selection in (rect_selection(), mask_selection()):
        raster = selection.to_mask(size)
        expected = np.array(
            [
                [selection.contains(Point(x, y)) for x in range(size.w)]
                for y in range(size.h)
            ]
        )
        assert np.array_equal(raster, expected)


def test_to_mask_clips_bounds_that_escape_the_document():
    """Tools clamp, so this should not arise, but a mask that indexed out of
    range would raise deep inside a paint loop rather than here."""
    selection = Selection.from_rect(Rect(-2, -2, 6, 6))
    raster = selection.to_mask(Size(3, 3))
    assert raster.all()


# ----------------------------------------------------------------------
# window(): the fast path
# ----------------------------------------------------------------------


def test_window_returns_none_when_the_rect_is_wholly_inside_a_rectangle():
    """This is the branch that makes clipping the pencil free. An
    implementation returning an all-True array would be correct and would
    silently cost an allocation per dab."""
    assert rect_selection().window(Rect(3, 4, 2, 2)) is None


def test_window_returns_an_array_when_the_rect_straddles_the_edge():
    window = rect_selection().window(Rect(1, 3, 3, 2))
    assert window is not None
    # Column 0 is x=1, outside the selection which starts at x=2.
    assert not window[:, 0].any()
    assert window[:, 1:].all()


def test_window_of_a_disjoint_rect_is_all_false_not_none():
    """None already means "no clipping needed", so the wholly-excluded case
    cannot reuse it. Inverting those two would paint everywhere the
    selection excludes."""
    window = rect_selection().window(Rect(50, 50, 2, 2))
    assert window is not None and not window.any()


def test_window_of_a_masked_selection_carries_the_mask_through():
    window = mask_selection().window(Rect(2, 3, 4, 5))
    assert window is not None
    assert np.array_equal(window, unpack_mask(mask_selection().packed, 4))


def test_window_agrees_with_to_mask():
    size = Size(9, 9)
    probe = Rect(1, 2, 6, 6)
    for selection in (rect_selection(), mask_selection()):
        window = selection.window(probe)
        if window is None:
            window = np.ones((probe.h, probe.w), dtype=bool)
        assert np.array_equal(window, selection.to_mask(size)[probe.slices()])


# ----------------------------------------------------------------------
# clipped_to
# ----------------------------------------------------------------------


def test_clipped_to_narrows_a_rectangle_without_making_a_mask():
    clipped = rect_selection().clipped_to(Rect(0, 0, 4, 4))
    assert clipped.bounds == Rect(2, 3, 2, 1)
    assert clipped.packed is None


def test_clipped_to_narrows_a_mask_and_keeps_the_right_cells():
    clipped = ragged_mask_selection().clipped_to(Rect(2, 3, 3, 3))
    assert clipped.bounds == Rect(2, 3, 3, 3)
    expected = np.zeros((3, 3), dtype=bool)
    expected[0, :] = True
    expected[:, 0] = True
    assert np.array_equal(unpack_mask(clipped.packed, 3), expected)


def test_clipping_a_mask_flush_with_its_content_gives_a_free_rectangle():
    """The edge case the bounds tool hits on every commit near a border.

    Cutting a mask against an edge can leave one that is entirely True, and an
    all-True mask is the *same region* as the bare rectangle while costing the
    history stack's budget real bytes: 3.1 MB on a 5000x5000 document, against
    a 512 MiB ceiling, for a selection that compares equal to the free version
    of itself. Nothing on screen would show the difference, so only this pins it.
    """
    clipped = mask_selection().clipped_to(Rect(3, 4, 2, 2))
    assert clipped.bounds == Rect(3, 4, 2, 2)
    assert clipped.packed is None
    assert clipped.nbytes == 0
    assert clipped == Selection.from_rect(Rect(3, 4, 2, 2))


def test_clipping_something_already_inside_allocates_nothing():
    """The bounds tool clips on every mouse-move, so a no-op clip that copied
    the mask would allocate a lasso-sized raster per frame of a drag."""
    source = ragged_mask_selection()
    assert source.clipped_to(Rect(0, 0, 20, 20)) is source


def test_clipping_away_everything_gives_an_empty_selection():
    assert rect_selection().clipped_to(Rect(50, 50, 2, 2)).is_empty


def test_clipped_to_copies_rather_than_viewing_the_original_mask():
    """A view would share the frozen buffer, so a later in-place edit of the
    clip would reach back into a selection already stored in history."""
    clipped = ragged_mask_selection().clipped_to(Rect(2, 3, 3, 3))
    assert clipped.packed.base is None


# ----------------------------------------------------------------------
# Combine modes
#
# These replace a parametrized test that asserted the three non-REPLACE modes
# raised. That refusal was the storage decision showing through the model, and
# building the modes is what settled it, so the pin is rewritten into what the
# modes now do rather than deleted as the test that started failing.
# ----------------------------------------------------------------------


def test_replace_returns_the_new_selection():
    old, new = rect_selection(), Selection.from_rect(Rect(0, 0, 1, 1))
    assert old.combine(new, SelectionMode.REPLACE) is new


def test_union_of_two_overlapping_rectangles_covers_both():
    left = Selection.from_rect(Rect(0, 0, 4, 4))
    right = Selection.from_rect(Rect(2, 0, 4, 4))
    union = left.combine(right, SelectionMode.UNION)
    assert union.bounds == Rect(0, 0, 6, 4)
    assert union.contains(Point(0, 0))
    assert union.contains(Point(5, 3))


def test_union_of_two_disjoint_rectangles_is_not_a_rectangle():
    """The fact the whole storage decision rests on, asserted rather than
    assumed: the result spans both and is a raster, with the gap between them
    genuinely unselected."""
    left = Selection.from_rect(Rect(0, 0, 2, 2))
    right = Selection.from_rect(Rect(5, 0, 2, 2))
    union = left.combine(right, SelectionMode.UNION)
    assert union.bounds == Rect(0, 0, 7, 2)
    assert union.packed is not None
    assert union.contains(Point(1, 1))
    assert union.contains(Point(5, 1))
    assert not union.contains(Point(3, 1))


def test_subtracting_the_left_half_shrinks_the_bounds():
    """The trim invariant. Without it the result keeps four empty columns and
    every later operation pays for them."""
    whole = Selection.from_rect(Rect(0, 0, 8, 4))
    left = Selection.from_rect(Rect(0, 0, 4, 4))
    rest = whole.combine(left, SelectionMode.SUBTRACT)
    assert rest.bounds == Rect(4, 0, 4, 4)
    assert rest.packed is None


def test_subtracting_a_bite_out_of_the_middle_leaves_a_mask():
    whole = Selection.from_rect(Rect(0, 0, 6, 6))
    bite = Selection.from_rect(Rect(2, 2, 2, 2))
    rest = whole.combine(bite, SelectionMode.SUBTRACT)
    assert rest.bounds == Rect(0, 0, 6, 6)
    assert not rest.contains(Point(2, 2))
    assert rest.contains(Point(0, 0))


def test_subtracting_everything_gives_an_empty_selection():
    whole = Selection.from_rect(Rect(0, 0, 4, 4))
    assert whole.combine(whole, SelectionMode.SUBTRACT).is_empty


def test_intersect_keeps_only_the_overlap():
    left = Selection.from_rect(Rect(0, 0, 4, 4))
    right = Selection.from_rect(Rect(2, 2, 4, 4))
    both = left.combine(right, SelectionMode.INTERSECT)
    assert both.bounds == Rect(2, 2, 2, 2)
    assert both.packed is None


def test_intersecting_disjoint_rectangles_gives_an_empty_selection():
    left = Selection.from_rect(Rect(0, 0, 2, 2))
    right = Selection.from_rect(Rect(9, 9, 2, 2))
    assert left.combine(right, SelectionMode.INTERSECT).is_empty


def test_a_union_that_happens_to_be_a_rectangle_costs_nothing():
    """The normalisation invariant, and the one that would go unnoticed: a
    selection carrying a redundant all-True mask compares *equal* to the free
    version of itself, so only its byte cost gives it away."""
    left = Selection.from_rect(Rect(0, 0, 4, 4))
    right = Selection.from_rect(Rect(4, 0, 4, 4))
    union = left.combine(right, SelectionMode.UNION)
    assert union == Selection.from_rect(Rect(0, 0, 8, 4))
    assert union.packed is None
    assert union.nbytes == 0


def test_combining_two_masks_works_on_the_cells_not_the_bounds():
    """Both operands are non-rectangular, which is the case a rect-only
    implementation would get right by accident.

    Compared as *regions* rather than as objects: `mask_selection()`'s bounds
    are deliberately looser than its content, so a correct combine trims them
    and the result is the same selection under a tighter rect.
    """
    size = Size(10, 10)
    a = mask_selection()
    b = mask_selection()
    region = a.to_mask(size)
    assert np.array_equal(a.combine(b, SelectionMode.INTERSECT).to_mask(size), region)
    assert np.array_equal(a.combine(b, SelectionMode.UNION).to_mask(size), region)
    assert a.combine(b, SelectionMode.SUBTRACT).is_empty


def test_combining_trims_bounds_that_were_already_loose():
    """The trim is unconditional, not only applied where the operation itself
    removed cells: `mask_selection()` carries four rows and two columns its
    mask never uses, and a combine is where that gets normalised."""
    a = mask_selection()
    assert a.combine(a, SelectionMode.UNION).bounds == Rect(3, 4, 2, 3)


def test_a_combine_result_owns_its_mask():
    """The constructor freezes what it is handed, so a result viewing an
    operand's buffer would freeze an array another selection still holds."""
    whole = Selection.from_rect(Rect(0, 0, 6, 6))
    bite = Selection.from_rect(Rect(2, 2, 2, 2))
    rest = whole.combine(bite, SelectionMode.SUBTRACT)
    assert rest.packed.base is None


def test_combine_rejects_a_mode_it_does_not_know():
    with pytest.raises(ValueError, match="unknown selection mode"):
        rect_selection().combine(rect_selection(), "union")


# ----------------------------------------------------------------------
# combined(): the free function, for when nothing is selected yet
# ----------------------------------------------------------------------


@pytest.mark.parametrize("mode", [SelectionMode.REPLACE, SelectionMode.UNION])
def test_with_nothing_selected_replace_and_union_give_the_new_region(mode):
    new = rect_selection()
    assert combined(None, new, mode) is new


@pytest.mark.parametrize(
    "mode", [SelectionMode.SUBTRACT, SelectionMode.INTERSECT]
)
def test_with_nothing_selected_subtract_and_intersect_give_nothing(mode):
    """Removing from nothing and overlapping with nothing are both empty,
    not "everything", which is the reading that would make a stray Alt-drag
    select the whole document."""
    assert combined(None, rect_selection(), mode) is None


def test_combined_reports_an_empty_result_as_no_selection():
    """`Selection(Rect(0, 0, 0, 0))` is not a state the rest of the program
    expects: Deselect's enabled state and the paint tools' fast path are both
    the None branch."""
    whole = Selection.from_rect(Rect(0, 0, 4, 4))
    assert combined(whole, whole, SelectionMode.SUBTRACT) is None


def test_combined_passes_a_real_result_through():
    whole = Selection.from_rect(Rect(0, 0, 8, 4))
    left = Selection.from_rect(Rect(0, 0, 4, 4))
    assert combined(whole, left, SelectionMode.SUBTRACT) == Selection.from_rect(
        Rect(4, 0, 4, 4)
    )


# ----------------------------------------------------------------------
# clip_window
# ----------------------------------------------------------------------


def test_clip_window_passes_the_window_straight_through_with_no_selection():
    """The fast path that keeps the pencil bit-exact with nothing selected."""
    window = np.ones((3, 3), dtype=bool)
    assert clip_window(window, None, Rect(0, 0, 3, 3)) is window


def test_clip_window_passes_through_when_wholly_inside_a_rectangle():
    window = np.ones((2, 2), dtype=bool)
    assert clip_window(window, rect_selection(), Rect(3, 4, 2, 2)) is window


def test_clip_window_narrows_at_the_selection_edge():
    window = np.ones((2, 3), dtype=bool)
    narrowed = clip_window(window, rect_selection(), Rect(1, 3, 3, 2))
    assert narrowed is not None
    assert not narrowed[:, 0].any()
    assert narrowed[:, 1:].all()


def test_clip_window_returns_none_when_nothing_survives():
    """Every caller already branches on None for the wholly-off-image dab, so
    a fully clipped one takes the same path rather than a second one."""
    window = np.ones((2, 2), dtype=bool)
    assert clip_window(window, rect_selection(), Rect(50, 50, 2, 2)) is None


def test_clip_window_does_not_mutate_the_window_it_was_given():
    window = np.ones((2, 3), dtype=bool)
    clip_window(window, rect_selection(), Rect(1, 3, 3, 2))
    assert window.all()


# ----------------------------------------------------------------------
# Packing, where every bug lives at a byte boundary
#
# A mask is stored as bits, so a width that does not land on a multiple of
# eight leaves padding in the tail byte of every row, and reading a sub-window
# starts partway into a byte. Neither shows up at a width of 8, 16 or 32, which
# is what an unparametrised test would reach for.
# ----------------------------------------------------------------------

STRADDLING_WIDTHS = [1, 7, 8, 9, 13, 255, 256, 257]


def speckled(h: int, w: int) -> np.ndarray:
    """A ragged but deterministic mask whose first row and column are set, so
    its bounding rect is the whole of it and nothing here has to allow for a
    trim it did not ask for."""
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    mask = ((x * 7 + y * 3) % 3) != 0
    mask[0, :] = True
    mask[:, 0] = True
    return mask


def speckled_selection(bounds: Rect) -> Selection:
    """`speckled` under `bounds`, through the bare constructor so the bounds
    stay exactly as given."""
    return Selection(
        bounds=bounds, packed=pack_mask(speckled(bounds.h, bounds.w))
    )


@pytest.mark.parametrize("width", STRADDLING_WIDTHS)
def test_packing_round_trips_at_every_byte_boundary(width):
    mask = speckled(4, width)
    assert np.array_equal(unpack_mask(pack_mask(mask), width), mask)


@pytest.mark.parametrize("width", STRADDLING_WIDTHS)
def test_a_full_mask_still_equals_its_rectangle_at_every_width(width):
    """The all-True test reads the bytes, and the tail byte of a partly-used
    row has a different expected value from a whole one, while a width that
    *is* a multiple of eight has no tail byte at all. Treating that second case
    as a tail reports a full mask as ragged, and the visible consequence is a
    Select All over a Select All landing in the undo stack as a step that does
    nothing when it is taken."""
    bounds = Rect(0, 0, width, 3)
    full = Selection(
        bounds=bounds, packed=pack_mask(np.ones((3, width), dtype=bool))
    )
    assert full == Selection.from_rect(bounds)
    assert Selection.from_rect(bounds) == full


@pytest.mark.parametrize("width", STRADDLING_WIDTHS)
def test_a_sub_window_reads_the_right_columns_at_every_width(width):
    """A window starting partway into a byte has to drop the leading columns of
    the byte it starts in, which a full-width round trip never exercises."""
    mask = speckled(4, width)
    selection = speckled_selection(Rect(0, 0, width, 4))
    for x0 in sorted({0, 1, 7, 8, 9, width - 1}):
        if x0 >= width:
            continue
        window = selection.window(Rect(x0, 1, width - x0, 2))
        assert window is not None
        assert np.array_equal(window, mask[1:3, x0:width]), (width, x0)


@pytest.mark.parametrize("width", STRADDLING_WIDTHS)
def test_a_sub_window_owns_its_array_at_every_width(width):
    """`clipboard.lift` stores this in a block that outlives the call and
    fancy-indexes it while resampling, so a strided view into the frozen packed
    buffer would corrupt silently instead of raising anywhere near the cause."""
    selection = speckled_selection(Rect(0, 0, width, 4))
    window = selection.window(Rect(1, 0, max(1, width - 1), 4))
    assert window is not None
    assert window.base is None
    assert window.flags.writeable and window.flags.c_contiguous


@pytest.mark.parametrize("width", STRADDLING_WIDTHS)
def test_to_mask_agrees_with_the_unpacked_raster_at_every_width(width):
    mask = speckled(4, width)
    selection = speckled_selection(Rect(1, 1, width, 4))
    full = selection.to_mask(Size(width + 3, 7))
    assert np.array_equal(full[1:5, 1 : width + 1], mask)
    assert not full[0].any()
    assert not full[:, 0].any()


@pytest.mark.parametrize("width", STRADDLING_WIDTHS)
def test_clipped_to_keeps_the_right_cells_at_every_width(width):
    """The clip unpacks a sub-window and then packs the trimmed result back, so
    it is the one operation that crosses the seam in both directions."""
    size = Size(width + 2, 6)
    selection = speckled_selection(Rect(1, 1, width, 4))
    cut = Rect(2, 2, width, 2)
    keep = np.zeros((size.h, size.w), dtype=bool)
    keep[cut.slices()] = True
    assert np.array_equal(
        selection.clipped_to(cut).to_mask(size), selection.to_mask(size) & keep
    )


@pytest.mark.parametrize("width", STRADDLING_WIDTHS)
def test_contains_tests_the_right_bit_at_every_width(width):
    """`contains` reads one bit rather than unpacking the row around it, so its
    shift is arithmetic nothing else in the file shares."""
    mask = speckled(3, width)
    selection = speckled_selection(Rect(4, 5, width, 3))
    for x in sorted({0, 1, 6, 7, 8, 9, width - 1}):
        if x >= width:
            continue
        for y in range(3):
            assert selection.contains(Point(4 + x, 5 + y)) == bool(mask[y, x])


def test_a_translation_shares_the_packed_mask_rather_than_copying_it():
    """The bounds tool moves a selection on every mouse-move, so copying here
    would allocate a lasso-sized buffer per frame of a drag."""
    source = ragged_mask_selection()
    moved = source.translated(3, -2)
    assert moved.packed is source.packed
    assert moved.bounds == source.bounds.translated(3, -2)
    assert moved.contains(Point(source.bounds.x + 3, source.bounds.y - 2))


def test_a_packed_mask_costs_an_eighth_of_the_raster_it_stands_for():
    """The whole point of the representation, at a size where the difference
    matters: a wand mask over a large document is what fills the history
    stack's budget, and an item holds two of them."""
    width, height = 5000, 5000
    selection = Selection(
        bounds=Rect(0, 0, width, height),
        packed=np.zeros((height, -(-width // 8)), dtype=np.uint8),
    )
    assert selection.nbytes == height * 625
    assert selection.nbytes * 8 == width * height


# ----------------------------------------------------------------------
# Coverage: a feathered selection
# ----------------------------------------------------------------------

FEATHER_BOUNDS = Rect(2, 3, 6, 4)


def hard_and_feathered() -> tuple[Selection, Selection]:
    """A hard mask and a feather with the same bounds and the same 50% shape,
    so the two differ in coverage and nothing else."""
    mask = speckled(FEATHER_BOUNDS.h, FEATHER_BOUNDS.w)
    coverage = np.where(mask, 200, 60).astype(np.uint8)
    hard = Selection(bounds=FEATHER_BOUNDS, packed=pack_mask(mask))
    feathered = Selection.from_coverage(FEATHER_BOUNDS, coverage)
    assert feathered.bounds == hard.bounds
    assert feathered.packed is not None
    assert np.array_equal(feathered.packed, hard.packed)
    return hard, feathered


def feathered_rectangle() -> Selection:
    """Every cell at least half covered, so `packed` is None, but the rim is
    soft: the shape a `window() is None` shortcut would write hard."""
    coverage = np.full((6, 6), 255, dtype=np.uint8)
    coverage[0, :] = coverage[-1, :] = coverage[:, 0] = coverage[:, -1] = 200
    selection = Selection.from_coverage(Rect(10, 10, 6, 6), coverage)
    assert selection.packed is None and selection.coverage is not None
    return selection


def test_a_feathered_rectangles_window_is_an_array_even_well_inside():
    selection = feathered_rectangle()
    window = selection.window(Rect(12, 12, 2, 2))
    assert window is not None
    assert window.all()


def test_a_feathered_rectangles_coverage_window_carries_the_soft_rim():
    selection = feathered_rectangle()
    window = selection.coverage_window(Rect(9, 10, 3, 1))
    assert window is not None
    assert window.tolist() == [[0, 200, 200]]


def test_selections_differing_only_in_coverage_compare_unequal():
    """`set_document_field` records nothing and the canvas never repaints
    for a change `__eq__` calls no change."""
    hard, feathered = hard_and_feathered()
    assert feathered != hard
    assert hard != feathered
    assert hash(feathered) != hash(hard)
    softer = Selection.from_coverage(
        FEATHER_BOUNDS, np.where(feathered.coverage == 60, 61, 200).astype(np.uint8)
    )
    assert np.array_equal(softer.packed, feathered.packed)
    assert softer != feathered
    assert hash(softer) != hash(feathered)


def test_equal_feathers_compare_and_hash_equal():
    _, feathered = hard_and_feathered()
    again = Selection.from_coverage(FEATHER_BOUNDS, feathered.coverage.copy())
    assert again == feathered
    assert hash(again) == hash(feathered)


def test_an_all_255_coverage_normalises_to_the_rectangle():
    bounds = Rect(1, 2, 5, 3)
    selection = Selection.from_coverage(bounds, np.full((3, 5), 255, dtype=np.uint8))
    assert selection.coverage is None and selection.packed is None
    assert selection == Selection.from_rect(bounds)
    assert selection.nbytes == 0


def test_a_coverage_of_only_0_and_255_normalises_to_the_plain_mask():
    mask = speckled(4, 6)
    selection = Selection.from_coverage(
        FEATHER_BOUNDS, np.where(mask, 255, 0).astype(np.uint8)
    )
    assert selection.coverage is None
    assert selection == Selection.from_mask(FEATHER_BOUNDS, mask)


def test_from_coverage_trims_on_any_non_zero_coverage():
    coverage = np.zeros((6, 8), dtype=np.uint8)
    coverage[1:5, 2:7] = 255
    coverage[1, 2] = 3
    selection = Selection.from_coverage(Rect(0, 0, 8, 6), coverage)
    assert selection.bounds == Rect(2, 1, 5, 4)
    assert np.array_equal(selection.coverage, coverage[1:5, 2:7])


def test_from_coverage_copies_rather_than_freezing_a_view_of_the_caller():
    coverage = np.full((3, 3), 90, dtype=np.uint8)
    selection = Selection.from_coverage(Rect(0, 0, 3, 3), coverage)
    coverage[1, 1] = 7
    assert selection.coverage[1, 1] == 90
    with pytest.raises(ValueError):
        selection.coverage[0, 0] = 1


def test_nothing_at_half_coverage_is_still_a_selection():
    """A large feather on a small shape: no ants, nothing counted, but still
    selected faintly, so it must not collapse to empty or to None."""
    selection = Selection.from_coverage(
        Rect(0, 0, 3, 2), np.array([[10, 60, 10], [5, 127, 5]], dtype=np.uint8)
    )
    assert selection.packed is not None and not selection.packed.any()
    assert selection.pixel_count == 0
    assert not selection.is_empty
    assert combined(None, selection, SelectionMode.REPLACE) is selection


@pytest.mark.parametrize(
    ("coverage", "packed", "error", "match"),
    [
        (np.full((2, 2), 90, dtype=np.int16), None, TypeError, "uint8"),
        (np.full((3, 2), 90, dtype=np.uint8), None, ValueError, "bounds need"),
        (np.zeros((2, 2), dtype=np.uint8), None, ValueError, "all zero"),
        (np.array([[255, 0], [255, 255]], dtype=np.uint8), None, ValueError, "0 and 255"),
        (np.array([[90, 90], [0, 0]], dtype=np.uint8), None, ValueError, "trimmed"),
        (np.full((2, 2), 200, dtype=np.uint8), "full", ValueError, "packed=None"),
        (np.array([[200, 90], [90, 90]], dtype=np.uint8), None, ValueError, ">= 128"),
        (np.array([[200, 90], [90, 90]], dtype=np.uint8), "wrong", ValueError, ">= 128"),
    ],
)
def test_the_constructor_refuses_a_non_canonical_coverage(coverage, packed, error, match):
    if packed == "full":
        packed = pack_mask(np.ones((2, 2), dtype=bool))
    elif packed == "wrong":
        packed = pack_mask(np.array([[False, True], [False, False]]))
    with pytest.raises(error, match=match):
        Selection(bounds=Rect(0, 0, 2, 2), packed=packed, coverage=coverage)


def test_a_feather_costs_a_byte_a_cell_on_top_of_its_mask():
    hard, feathered = hard_and_feathered()
    assert feathered.nbytes == hard.nbytes + FEATHER_BOUNDS.area


def test_a_feathered_selections_boolean_readers_answer_its_50_percent_shape():
    hard, feathered = hard_and_feathered()
    size = Size(10, 9)
    assert np.array_equal(feathered.to_mask(size), hard.to_mask(size))
    assert feathered.pixel_count == hard.pixel_count
    assert np.array_equal(
        feathered.window(Rect(0, 0, 10, 9)), hard.window(Rect(0, 0, 10, 9))
    )
    for y in range(9):
        for x in range(10):
            assert feathered.contains(Point(x, y)) == hard.contains(Point(x, y))
    assert "feathered" in repr(feathered)


def test_a_hard_selections_coverage_window_is_its_window_times_255():
    hard, _ = hard_and_feathered()
    rect = Rect(1, 2, 8, 6)
    window = hard.coverage_window(rect)
    assert window is not None and window.dtype == np.uint8
    assert np.array_equal(window, hard.window(rect).astype(np.uint8) * 255)
    assert rect_selection().coverage_window(Rect(3, 4, 2, 2)) is None


def test_a_translation_shares_the_coverage():
    _, feathered = hard_and_feathered()
    moved = feathered.translated(4, -1)
    assert moved.coverage is feathered.coverage
    assert moved.bounds == FEATHER_BOUNDS.translated(4, -1)


def test_clipping_a_feathered_rectangle_keeps_its_feather():
    selection = feathered_rectangle()
    cut = selection.clipped_to(Rect(0, 0, 13, 30))
    assert cut.bounds == Rect(10, 10, 3, 6)
    assert cut.coverage is not None
    assert np.array_equal(cut.coverage, selection.coverage[:, :3])


def test_subtracting_a_feather_leaves_a_soft_edge_not_a_hard_hole():
    minuend = Selection.from_rect(Rect(0, 0, 10, 10))
    ramp = np.tile(np.array([64, 128, 192, 255, 255], dtype=np.uint8), (10, 1))
    subtrahend = Selection.from_coverage(Rect(5, 0, 5, 10), ramp)
    result = minuend.combine(subtrahend, SelectionMode.SUBTRACT)
    assert result.coverage is not None
    assert result.bounds == Rect(0, 0, 8, 10)
    assert result.coverage[0].tolist() == [255] * 5 + [191, 127, 63]


def test_union_and_intersect_of_feathers_are_the_max_and_the_min():
    a = Selection.from_coverage(Rect(0, 0, 3, 1), np.array([[40, 200, 90]], dtype=np.uint8))
    b = Selection.from_coverage(Rect(1, 0, 3, 1), np.array([[100, 30, 70]], dtype=np.uint8))
    union = a.combine(b, SelectionMode.UNION)
    assert union.bounds == Rect(0, 0, 4, 1)
    assert union.coverage.tolist() == [[40, 200, 90, 70]]
    intersect = a.combine(b, SelectionMode.INTERSECT)
    assert intersect.bounds == Rect(1, 0, 2, 1)
    assert intersect.coverage.tolist() == [[100, 30]]


def test_a_hard_selection_combined_with_a_feather_keeps_the_feather():
    hard = Selection.from_rect(Rect(0, 0, 3, 10))
    ramp = np.tile(np.array([64, 128, 192, 255, 255], dtype=np.uint8), (10, 1))
    feather = Selection.from_coverage(Rect(5, 0, 5, 10), ramp)
    union = hard.combine(feather, SelectionMode.UNION)
    assert union.bounds == Rect(0, 0, 10, 10)
    assert union.coverage[0].tolist() == [255, 255, 255, 0, 0, 64, 128, 192, 255, 255]
