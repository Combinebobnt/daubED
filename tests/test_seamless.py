"""Make Seamless: bring a rolled copy of the image into the border band.

The discriminating measurement is the *wrap mismatch*, and the metric differs
by document kind on purpose. Truecolour sums absolute channel differences
across the two wrapping seams. **Indexed counts mismatching pixels instead**,
never an index difference: subtracting palette indices is arithmetic on
labels, which this codebase refuses everywhere else, and on a palette with
duplicate colours it gives a different verdict from counting.

Every "before" figure is taken in the test rather than hardcoded.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.selection import Selection
from daubed.ops.seamless import (
    AXIS_BOTH,
    AXIS_HORIZONTAL,
    AXIS_VERTICAL,
    BLEND_CUT,
    BLEND_DITHER,
    BLEND_SMOOTH,
    DEFAULT_BLEND,
    INDEXED_SMOOTH_UNAVAILABLE_REASON,
    SOURCE_BEST,
    SOURCE_CENTRE,
    TOO_SMALL_REASON,
    SeamlessOperation,
    allowed_shifts,
    best_shift,
    max_band,
)
from tests.ops_fixtures import (
    adversarial_palette,
    assert_blended_through,
    half_feathered_selection,
)

ALL_BLENDS = (BLEND_CUT, BLEND_DITHER, BLEND_SMOOTH)

#: The blends that take one source or the other per pixel, so the ones an
#: indexed document can run.
PICKING_BLENDS = (BLEND_CUT, BLEND_DITHER)

ALL_SOURCES = (SOURCE_CENTRE, SOURCE_BEST)


def _gradient_rgba(w: int = 64, h: int = 64) -> Document:
    """A left-to-right ramp, so the left and right edges are as far apart as
    the image gets: a deliberately hard seam."""
    pixels = np.zeros((h, w, 4), dtype=np.uint8)
    ramp = np.linspace(0, 255, w, dtype=np.uint8)
    pixels[:, :, 0] = ramp[None, :]
    pixels[:, :, 1] = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
    pixels[:, :, 2] = 128
    pixels[:, :, 3] = 255
    return Document(
        size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def _gradient_indexed(w: int = 64, h: int = 64) -> Document:
    """The same hard seam in index space, on `adversarial_palette`, whose
    transparent index is 4 rather than 0."""
    palette = adversarial_palette()
    n = len(palette)
    cols = (np.linspace(0, n - 1, w)).astype(np.uint8)
    pixels = np.repeat(cols[None, :], h, axis=0).copy()
    return Document(
        size=Size(w, h),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=palette,
    )


def _noise_rgba(w: int, h: int, seed: int = 414) -> Document:
    """Seeded random pixels, alpha included: no two positions agree by
    accident, so a pixel's source can be told from its value."""
    pixels = np.random.default_rng(seed).integers(0, 256, (h, w, 4), dtype=np.uint8)
    return Document(
        size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def _noise_indexed(w: int, h: int, seed: int = 414) -> Document:
    palette = adversarial_palette()
    pixels = np.random.default_rng(seed).integers(0, len(palette), (h, w), dtype=np.uint8)
    return Document(
        size=Size(w, h),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=palette,
    )


def _two_axis_ramp(w: int = 64, h: int = 48) -> Document:
    """`x + y` in every colour channel: each interior step is 1 on either
    axis, and only the two wraps jump."""
    pixels = np.zeros((h, w, 4), dtype=np.uint8)
    pixels[:, :, :3] = (np.arange(w)[None, :] + np.arange(h)[:, None])[:, :, None]
    pixels[:, :, 3] = 255
    return Document(
        size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def _applied(document, values) -> np.ndarray:
    assert SeamlessOperation().apply(document, values) is True
    return np.array(document.layers[0].pixels, copy=True)


def _rgba_mismatch(document) -> int:
    p = document.layers[0].pixels.astype(np.int64)
    return int(np.abs(p[0] - p[-1]).sum() + np.abs(p[:, 0] - p[:, -1]).sum())


def _indexed_mismatch(document) -> int:
    p = document.layers[0].pixels
    return int((p[0] != p[-1]).sum() + (p[:, 0] != p[:, -1]).sum())


@pytest.mark.parametrize("blend", ALL_BLENDS)
def test_the_wrap_mismatch_falls_on_truecolour(blend):
    document = _gradient_rgba()
    before = _rgba_mismatch(document)
    assert before > 0, "the fixture has to have a seam to fix"

    assert SeamlessOperation().apply(document, {"band": 16, "blend": blend}) is True

    assert _rgba_mismatch(document) < before


@pytest.mark.parametrize("blend", PICKING_BLENDS)
def test_the_wrap_mismatch_falls_on_an_indexed_document(blend):
    document = _gradient_indexed()
    before = _indexed_mismatch(document)
    assert before > 0

    assert SeamlessOperation().apply(document, {"band": 16, "blend": blend}) is True

    assert _indexed_mismatch(document) < before


@pytest.mark.parametrize("blend", ALL_BLENDS)
def test_interior_pixels_deeper_than_the_band_are_bit_identical(blend):
    document = _gradient_rgba()
    before = np.array(document.layers[0].pixels, copy=True)

    SeamlessOperation().apply(document, {"band": 8, "blend": blend})

    after = document.layers[0].pixels
    assert np.array_equal(after[8:-8, 8:-8], before[8:-8, 8:-8])
    assert not np.array_equal(after, before)


@pytest.mark.parametrize("blend", ALL_BLENDS)
def test_the_clamped_band_leaves_the_half_offset_copys_own_seam_alone(blend):
    """One short of `min(w, h) // 2`, not at it. At the full half-depth the
    two central columns get a non-zero weight and a faint copy of the border
    seam is stamped into the middle.

    **Measured over the rows away from the vertical band, not every row.**
    Both runs the vertical pass too, and at a row near the top or bottom
    edge that pass legitimately replaces the centre columns. The claim being
    pinned is about the horizontal ramp reaching the centre, and asserting
    it over every row would be false on correct code.
    """
    document = _gradient_rgba(w=32, h=32)
    limit = max_band(Size(32, 32))
    rows = slice(limit, 32 - limit)
    before = document.layers[0].pixels.astype(np.int64)
    centre_before = int(np.abs(before[rows, 15] - before[rows, 16]).sum())

    SeamlessOperation().apply(document, {"band": 256, "blend": blend})

    after = document.layers[0].pixels.astype(np.int64)
    assert int(np.abs(after[rows, 15] - after[rows, 16]).sum()) == centre_before


def test_max_band_is_one_short_of_the_half_depth():
    assert max_band(Size(32, 32)) == 15
    assert max_band(Size(64, 32)) == 15
    assert max_band(Size(4, 4)) == 1


def test_dither_on_an_indexed_document_invents_no_index():
    """The fixture's transparent index is 4 rather than 0, the recurring
    trap: with every transparent index at 0, "wrote index 0" and "wrote the
    transparent index" are indistinguishable."""
    document = _gradient_indexed()
    a = np.array(document.layers[0].pixels, copy=True)
    b = np.roll(a, (32, 32), axis=(0, 1))
    before_indices = set(np.unique(a).tolist())
    before_len = len(document.palette)
    before_trns = document.palette.trns_length

    SeamlessOperation().apply(document, {"band": 16, "blend": BLEND_DITHER})

    after = document.layers[0].pixels
    # Per pixel, not just as a set. "The output indices are a subset of the
    # input ones" is far too weak on a contiguous ramp: an index lerp between
    # 0 and 7 lands inside 0..7, so it would pass on exactly the
    # invent-a-value implementation this is meant to catch. Measured.
    assert ((after == a) | (after == b)).all()
    assert set(np.unique(after).tolist()) <= before_indices
    assert len(document.palette) == before_len
    assert document.palette.trns_length == before_trns


def _four_positions(a: np.ndarray) -> tuple:
    """`A` where Both can take a pixel from: itself, and rolled by half on
    x, on y and on both."""
    h, w = a.shape[0], a.shape[1]
    return (
        a,
        np.roll(a, w // 2, axis=1),
        np.roll(a, h // 2, axis=0),
        np.roll(a, (h // 2, w // 2), axis=(0, 1)),
    )


def test_dither_on_truecolour_picks_one_of_four_positions_never_a_third_value():
    """Both runs the axes in turn, so a corner pixel can be the layer rolled
    on x, on y or on both. Random pixels, so no two positions agree by
    accident and a mixed value cannot pass as one of them."""
    document = _noise_rgba(40, 36)
    a = np.array(document.layers[0].pixels, copy=True)

    SeamlessOperation().apply(document, {"band": 8, "blend": BLEND_DITHER})

    after = document.layers[0].pixels
    taken = [(after == source).all(axis=2) for source in _four_positions(a)]
    assert np.logical_or.reduce(taken).all()
    assert all(one.any() for one in taken), "every position supplies some pixel"


def test_dither_on_indexed_picks_one_of_four_positions_and_edits_no_palette():
    document = _noise_indexed(40, 36)
    a = np.array(document.layers[0].pixels, copy=True)
    before_len = len(document.palette)
    before_trns = document.palette.trns_length

    SeamlessOperation().apply(document, {"band": 8, "blend": BLEND_DITHER})

    after = document.layers[0].pixels
    assert np.logical_or.reduce([after == source for source in _four_positions(a)]).all()
    assert len(document.palette) == before_len
    assert document.palette.trns_length == before_trns


@pytest.mark.parametrize("blend", ALL_BLENDS)
def test_horizontal_axis_leaves_columns_past_the_band_alone(blend):
    """Rows 0 and h-1 *are* rewritten for `x < band`, so an "untouched row"
    assertion would be false on correct code. The claim is per column."""
    document = _gradient_rgba()
    before = np.array(document.layers[0].pixels, copy=True)

    SeamlessOperation().apply(
        document, {"band": 8, "blend": blend, "axis": AXIS_HORIZONTAL}
    )

    after = document.layers[0].pixels
    assert np.array_equal(after[:, 8:-8], before[:, 8:-8])


@pytest.mark.parametrize("blend", ALL_BLENDS)
def test_horizontal_axis_leaves_the_vertical_wrap_mismatch_unchanged(blend):
    """Measured over the columns outside the horizontal band. Rows 0 and h-1
    *are* rewritten for `x < band`, which changes the vertical mismatch
    there, so an every-column assertion would be false on correct code."""
    document = _gradient_rgba()
    p = document.layers[0].pixels.astype(np.int64)
    vertical_before = int(np.abs(p[0, 8:-8] - p[-1, 8:-8]).sum())

    SeamlessOperation().apply(
        document, {"band": 8, "blend": blend, "axis": AXIS_HORIZONTAL}
    )

    q = document.layers[0].pixels.astype(np.int64)
    assert int(np.abs(q[0, 8:-8] - q[-1, 8:-8]).sum()) == vertical_before


@pytest.mark.parametrize("blend", PICKING_BLENDS)
def test_horizontal_axis_rolls_on_that_axis_only(blend):
    """The easy mistake, and a visible one: with `B` still rolled on both
    axes the band would carry centre content scrolled half a document down,
    so brick courses in the band would sit half a height off the interior."""
    document = _gradient_rgba()
    a = np.array(document.layers[0].pixels, copy=True)
    b_correct = np.roll(a, (0, 32), axis=(0, 1))

    SeamlessOperation().apply(
        document, {"band": 8, "blend": blend, "axis": AXIS_HORIZONTAL}
    )

    after = document.layers[0].pixels
    is_a = (after == a).all(axis=2)
    is_b = (after == b_correct).all(axis=2)
    assert (is_a | is_b).all()
    assert is_b.any(), "some pixel really did come from the rolled copy"


def test_smooth_is_a_greyed_choice_on_an_indexed_document_and_not_the_shown_one():
    operation = SeamlessOperation()
    operation.set_option("blend", BLEND_SMOOTH)

    state = operation.option_state("blend", _gradient_indexed())

    assert state.enabled is True
    assert state.value == DEFAULT_BLEND
    assert state.disabled_choices == ((BLEND_SMOOTH, INDEXED_SMOOTH_UNAVAILABLE_REASON),)
    # The stored preference is left alone: a user who chose Smooth on a
    # truecolour image still has it when they go back to one.
    assert operation.option("blend") == BLEND_SMOOTH
    truecolour = operation.option_state("blend", _gradient_rgba())
    assert (truecolour.value, truecolour.disabled_choices) == (BLEND_SMOOTH, ())

    operation.set_option("blend", BLEND_DITHER)
    assert operation.option_state("blend", _gradient_indexed()).value == BLEND_DITHER


def test_a_stored_smooth_applies_as_the_default_blend_on_an_indexed_document():
    """Not only the dialog: a headless apply holding Smooth (a macro step, a
    preset) has to write what the dialog showed it would."""
    smooth = _applied(_noise_indexed(40, 36), {"band": 8, "blend": BLEND_SMOOTH})
    default = _applied(_noise_indexed(40, 36), {"band": 8, "blend": DEFAULT_BLEND})

    assert np.array_equal(smooth, default)


@pytest.mark.parametrize("blend", ALL_BLENDS)
def test_a_selection_narrows_the_write_without_refusing(blend):
    operation = SeamlessOperation()
    document = _gradient_rgba()
    document.selection = Selection.from_rect(Rect(0, 0, 32, 64))
    before = np.array(document.layers[0].pixels, copy=True)

    assert operation.availability(document).enabled is True
    assert operation.apply(document, {"band": 8, "blend": blend}) is True

    after = document.layers[0].pixels
    assert np.array_equal(after[:, 32:], before[:, 32:])
    assert not np.array_equal(after[:, :32], before[:, :32])


def test_a_document_too_small_for_any_band_refuses_rather_than_dividing_by_zero():
    operation = SeamlessOperation()
    pixels = np.zeros((2, 2, 4), dtype=np.uint8)
    pixels[:, :, 3] = 255
    document = Document(
        size=Size(2, 2), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )

    refusal = operation.availability(document)

    assert refusal.enabled is False
    assert refusal.reason == TOO_SMALL_REASON
    assert operation.apply(document, {"band": 16}) is False


@pytest.mark.parametrize("blend", ALL_BLENDS)
def test_an_already_seamless_image_records_no_history_item(blend):
    """A flat image is already seamless, so every candidate pixel equals the
    one it would replace and nothing should be recorded."""
    pixels = np.zeros((32, 32, 4), dtype=np.uint8)
    pixels[:, :, :3] = (90, 120, 40)
    pixels[:, :, 3] = 255
    document = Document(
        size=Size(32, 32),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="L0")],
    )

    values = {"band": 8, "blend": blend, "axis": AXIS_BOTH}
    assert SeamlessOperation().apply(document, values) is False
    assert document.history.undo_items() == ()


@pytest.mark.parametrize("blend", ALL_BLENDS)
def test_a_non_rectangular_selection_writes_only_inside_its_mask(blend):
    """A free *rectangle* selection needs no mask at all (`window()` returns
    `None`), so a rectangular fixture cannot exercise the mask branch and
    stays green with it deleted. Measured, which is why this test exists
    beside the rectangular one rather than instead of it."""
    document = _gradient_rgba()
    mask = np.zeros((64, 32), dtype=bool)
    mask[::2, :] = True  # every other row: a shape, not a rectangle
    document.selection = Selection.from_mask(Rect(0, 0, 32, 64), mask)
    before = np.array(document.layers[0].pixels, copy=True)

    assert SeamlessOperation().apply(document, {"band": 8, "blend": blend}) is True

    after = document.layers[0].pixels
    assert np.array_equal(after[1::2, :32], before[1::2, :32]), "unselected rows moved"
    assert not np.array_equal(after[0:16:2, :8], before[0:16:2, :8])


@pytest.mark.parametrize("blend", ALL_BLENDS)
def test_a_feathered_selection_blends_by_coverage(blend):
    """Revert: restore this file's own `np.where` over `window()`."""
    values = {"band": 8, "blend": blend}
    doc_full = _gradient_rgba()
    before = np.array(doc_full.layers[0].pixels, copy=True)
    SeamlessOperation().apply(doc_full, values)
    full = np.array(doc_full.layers[0].pixels, copy=True)

    document = _gradient_rgba()
    selection = half_feathered_selection(Rect(0, 0, 32, 64))
    document.selection = selection
    assert SeamlessOperation().apply(document, values) is True

    assert_blended_through(document.layers[0].pixels, before, full, selection)


def test_both_leaves_no_seam_of_the_rolled_copy_in_the_band():
    """The defect this pins: rolled on both axes at once, the copy's own
    horizontal seam (row `h // 2`) crosses the left and right bands and its
    vertical seam the top and bottom ones, exactly where the copy is taken.
    Band 8 on 64x48 keeps every Smooth lerp on a whole number, so rounding
    cannot stand in for a seam."""
    stubs = []
    for blend in ALL_BLENDS:
        after = _applied(_two_axis_ramp(), {"band": 8, "blend": blend})[:, :, 0].astype(int)
        h, w = after.shape
        for column in (0, w - 1):
            if after[h // 2, column] - after[h // 2 - 1, column] != 1:
                stubs.append((blend, "column", column))
        for row in (0, h - 1):
            if after[row, w // 2] - after[row, w // 2 - 1] != 1:
                stubs.append((blend, "row", row))
    assert stubs == []


@pytest.mark.parametrize("blend", (BLEND_CUT, BLEND_SMOOTH))
def test_both_carries_the_ramp_across_both_wraps(blend):
    """Dither is left out on purpose: its stipple meets the far side in
    phase only where that side is a multiple of 8."""
    after = _applied(_two_axis_ramp(), {"band": 8, "blend": blend})[:, :, 0].astype(int)
    assert (after[:, 0] - after[:, -1] == 1).all()
    assert (after[0, :] - after[-1, :] == 1).all()


def test_both_is_horizontal_then_vertical():
    """30x50 so that neither half-side (15, 25) is a multiple of 8: where
    both are, the stipple phases coincide and Dither reads the same in
    either order. With Best match the second run searches the first's
    result, as pass 2 does."""
    differing = []
    for source in ALL_SOURCES:
        for blend in ALL_BLENDS:
            values = {"band": 8, "blend": blend, "source": source}
            both = _applied(_noise_rgba(30, 50), values)

            in_turn = _noise_rgba(30, 50)
            for axis in (AXIS_HORIZONTAL, AXIS_VERTICAL):
                SeamlessOperation().apply(in_turn, {**values, "axis": axis})

            if not np.array_equal(both, in_turn.layers[0].pixels):
                differing.append((source, blend))
    assert differing == []


def test_a_selection_masks_both_once_over_the_two_passes():
    """The selection is the top band, so the vertical pass reads the
    horizontal pass's result at rows half the image away, outside the
    selection. Those rows must hold the horizontal pass, not the layer."""
    wrong = []
    for blend in ALL_BLENDS:
        values = {"band": 8, "blend": blend}
        before = np.array(_noise_rgba(40, 36).layers[0].pixels, copy=True)
        unselected = _applied(_noise_rgba(40, 36), values)

        document = _noise_rgba(40, 36)
        document.selection = Selection.from_rect(Rect(0, 0, 40, 8))
        after = _applied(document, values)

        if not np.array_equal(after[:8], unselected[:8]):
            wrong.append((blend, "inside"))
        if not np.array_equal(after[8:], before[8:]):
            wrong.append((blend, "outside"))
    assert wrong == []


def test_any_rect_renders_the_matching_crop_of_the_whole():
    """Several of these straddle the rolls (row 18, column 20), where a
    render that rolled inside its own window would wrap at the wrong place."""
    rects = (
        Rect(0, 0, 40, 36),
        Rect(0, 0, 12, 9),
        Rect(3, 14, 30, 9),
        Rect(17, 0, 8, 36),
        Rect(31, 27, 9, 9),
        Rect(5, 5, 1, 1),
        Rect(0, 17, 40, 2),
    )
    wrong = []
    for make in (_noise_rgba, _noise_indexed):
        for axis in (AXIS_BOTH, AXIS_HORIZONTAL, AXIS_VERTICAL):
            for blend in ALL_BLENDS:
                for source in ALL_SOURCES:
                    document = make(40, 36)
                    values = {"band": 8, "blend": blend, "axis": axis, "source": source}
                    render = SeamlessOperation().preview_window(values, document)
                    whole = render(rects[0])
                    wrong.extend(
                        (make.__name__, axis, blend, source, rect)
                        for rect in rects
                        if not np.array_equal(render(rect), whole[rect.slices()])
                    )
    assert wrong == []


def _planted(near: list, far: list, w: int = 40, shift: int | None = None):
    """Opaque noise whose horizontal copy rolled by `shift` (half, unless
    given) differs from it by one level along a line through each side band
    and by far more everywhere else there: `near[y]` and `far[y]` are the
    line's depth from the left and the right edge on row `y`. Returns the
    document, with the cheapest cuts known to be exactly those lines."""
    h = len(near)
    shift = w // 2 if shift is None else shift
    pixels = np.random.default_rng(99).integers(0, 256, (h, w, 4), dtype=np.uint8)
    pixels[:, :, 3] = 255
    on_line = np.zeros((h, w), dtype=bool)
    for y in range(h):
        for x in (near[y], w - 1 - far[y]):
            pixels[y, x] = pixels[y, (x - shift) % w]
            pixels[y, x, 0] ^= 1
            on_line[y, x] = True
    rolled = np.roll(pixels, shift, axis=1).astype(np.int64)
    cost = ((pixels - rolled) ** 2).sum(axis=2)
    in_band = np.zeros((h, w), dtype=bool)
    in_band[:, :8] = in_band[:, -8:] = True
    assert (cost[on_line] == 1).all()
    assert cost[in_band & ~on_line].min() > h, "leaving the line has to cost more than it"
    return Document(
        size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def _took_the_copy(after: np.ndarray, a: np.ndarray, shift: int | None = None) -> np.ndarray:
    """Where a horizontal pass wrote the copy rolled by `shift` (half,
    unless given), as `(h, w)`. The fixtures here never have the two equal,
    so this is exact."""
    b = np.roll(a, a.shape[1] // 2 if shift is None else shift, axis=1)
    assert (a != b).any(axis=2).all()
    took = (after == b).all(axis=2)
    assert (took | (after == a).all(axis=2)).all(), "a pixel is neither source"
    return took


CUT_ACROSS = {"band": 8, "blend": BLEND_CUT, "axis": AXIS_HORIZONTAL}


@pytest.mark.parametrize(("source", "shift"), ((SOURCE_CENTRE, 20), (SOURCE_BEST, 17)))
def test_cut_follows_the_line_where_the_two_sources_agree(source, shift):
    """The Best match case plants the line against a copy rolled by 17, so
    it also needs the search to land there and the cut to be costed against
    that copy, not the half-offset one."""
    near = [3, 3, 4, 5, 5, 4, 3, 2, 1, 1, 0, 0, 1, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 3]
    far = [5, 4, 3, 2, 2, 2, 3, 4, 5, 6, 6, 6, 5, 5, 5, 4, 4, 4, 4, 5, 5, 5, 5, 5]
    document = _planted(near, far, shift=shift)
    a = np.array(document.layers[0].pixels, copy=True)
    columns = np.arange(40)[None, :]
    expected = (columns <= np.array(near)[:, None]) | (39 - columns <= np.array(far)[:, None])

    took = _took_the_copy(_applied(document, {**CUT_ACROSS, "source": source}), a, shift)

    assert np.array_equal(took, expected)


def test_cut_always_takes_the_border_pixel_from_the_copy():
    """The cheapest line here *is* the border column, and the border still
    comes from the copy: that is what makes the result tile."""
    document = _planted([0] * 24, [0] * 24)
    a = np.array(document.layers[0].pixels, copy=True)

    took = _took_the_copy(_applied(document, CUT_ACROSS), a)

    assert took[:, 0].all() and took[:, -1].all()
    assert not took[:, 1:-1].any()


def test_cut_on_both_takes_each_border_from_that_passes_copy():
    across = _applied(_noise_rgba(40, 36), CUT_ACROSS)
    both = _applied(_noise_rgba(40, 36), {"band": 8, "blend": BLEND_CUT})

    rolled_down = np.roll(across, 18, axis=0)
    assert np.array_equal(both[0], rolled_down[0])
    assert np.array_equal(both[-1], rolled_down[-1])


def test_a_cut_ends_at_the_depth_it_starts_at():
    """The cheapest line runs from depth 1 on the first row to depth 6 on
    the last, and those rows are neighbours across the vertical wrap: cut at
    different depths they take different sources in the same column."""
    near = [1] * 4 + [2] * 4 + [3] * 4 + [4] * 4 + [5] * 4 + [6] * 4
    document = _planted(near, [3] * 24)
    a = np.array(document.layers[0].pixels, copy=True)

    took = _took_the_copy(_applied(document, CUT_ACROSS), a)

    assert np.array_equal(took[0], took[-1])


def test_cut_picks_one_source_or_the_other_on_either_kind():
    third = []
    for make in (_noise_rgba, _noise_indexed):
        for axis, roll_axis in ((AXIS_HORIZONTAL, 1), (AXIS_VERTICAL, 0)):
            document = make(40, 36)
            a = np.array(document.layers[0].pixels, copy=True)
            b = np.roll(a, a.shape[roll_axis] // 2, axis=roll_axis)
            after = _applied(document, {"band": 8, "blend": BLEND_CUT, "axis": axis})
            either = (after == a) | (after == b)
            if not (either.all(axis=2) if after.ndim == 3 else either).all():
                third.append((make.__name__, axis))
    assert third == []


_NEAR_LINE = [3, 3, 4, 5, 5, 4, 3, 2, 1, 1, 0, 0, 1, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 3]
_FAR_LINE = [5, 4, 3, 2, 2, 2, 3, 4, 5, 6, 6, 6, 5, 5, 5, 4, 4, 4, 4, 5, 5, 5, 5, 5]


def _lined(band, copy, line) -> tuple:
    """`(pixels, took)`: a 40-wide image of the value `band`, whose
    half-offset copy holds `copy` across both side bands except along
    `_NEAR_LINE` and `_FAR_LINE`, where it holds `line`. `took` is the cut
    that follows those two lines."""
    w, h = 40, len(_NEAR_LINE)
    pixels = np.empty((h, w) + np.shape(band), dtype=np.uint8)
    pixels[:] = band
    pixels[:, 12:28] = copy
    for y in range(h):
        for x in (_NEAR_LINE[y], w - 1 - _FAR_LINE[y]):
            pixels[y, (x - w // 2) % w] = line
    columns = np.arange(w)[None, :]
    took = (columns <= np.array(_NEAR_LINE)[:, None]) | (
        w - 1 - columns <= np.array(_FAR_LINE)[:, None]
    )
    return pixels, took


def _cut_across(pixels: np.ndarray, palette=None) -> np.ndarray:
    document = Document(
        size=Size(pixels.shape[1], pixels.shape[0]),
        kind=PixelKind.RGBA8 if palette is None else PixelKind.INDEX8,
        layers=[Layer(pixels=pixels.copy(), name="L0")],
        palette=palette,
    )
    return _applied(document, CUT_ACROSS)


def test_cut_on_indexed_scores_colours_not_indices():
    """Two transparent entries four indices apart: equal as colours (both
    show nothing, whatever RGB they carry), far apart as numbers. The band
    is entry 0 and the copy is opaque white, except along one line where the
    copy is entry 4. Scored on colour the line costs nothing and the cut
    follows it; scored on indices it is the dearest place in the band."""
    from daubed.core.palette import Palette

    palette = Palette(
        entries=np.array(
            [
                [200, 10, 10, 0],
                [255, 255, 255, 255],
                [0, 0, 0, 255],
                [90, 90, 90, 255],
                [5, 5, 250, 0],
            ],
            dtype=np.uint8,
        ),
        trns_length=5,
    )
    pixels, took = _lined(0, 1, 4)

    after = _cut_across(pixels, palette)

    assert np.array_equal(after, np.where(took, np.roll(pixels, 20, axis=1), pixels))


def test_cut_on_truecolour_scores_premultiplied_colour():
    """The band is a clear red and the copy the same red made opaque, except
    along one line where it is a clear blue. Premultiplied, two clear pixels
    are the same nothing and the line costs nothing. On straight RGBA the
    hidden colours differ by more than the alpha does, and the line is the
    dearest place in the band."""
    pixels, took = _lined((200, 10, 10, 0), (200, 10, 10, 255), (5, 5, 250, 0))

    after = _cut_across(pixels)

    expected = np.where(took[:, :, None], np.roll(pixels, 20, axis=1), pixels)
    assert np.array_equal(after, expected)


@pytest.mark.parametrize("blend", (BLEND_CUT, BLEND_SMOOTH))
def test_a_vertical_pass_is_the_horizontal_pass_of_the_transposed_image(blend):
    document = _noise_rgba(40, 36)
    turned = Document(
        size=Size(36, 40),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=document.layers[0].pixels.transpose(1, 0, 2).copy(), name="L0")],
    )

    across = _applied(document, {"band": 8, "blend": blend, "axis": AXIS_HORIZONTAL})
    down = _applied(turned, {"band": 8, "blend": blend, "axis": AXIS_VERTICAL})

    assert np.array_equal(down, across.transpose(1, 0, 2))


@pytest.mark.parametrize(
    "values",
    (
        {"band": 8, "blend": BLEND_CUT},
        {"band": 8, "blend": BLEND_DITHER, "source": SOURCE_BEST},
    ),
    ids=("cut", "best match"),
)
def test_a_cancelled_search_is_worked_out_again_rather_than_left_half_made(values):
    from daubed.core.progress import Cancelled, CancelToken, cancel_scope

    document = _noise_rgba(40, 36)
    render = SeamlessOperation().preview_window(values, document)
    whole = Rect(0, 0, 40, 36)
    token = CancelToken()
    token.cancel()
    with cancel_scope(token), pytest.raises(Cancelled):
        render(whole)

    assert np.array_equal(render(whole), _applied(_noise_rgba(40, 36), values))


def test_the_search_and_the_cuts_are_worked_out_once_per_pass(monkeypatch):
    """Every window after the first crops what the first worked out. Redone
    per window, a preview would pay the whole-image search for every tile
    and still show the right pixels."""
    from daubed.ops import seamless

    calls = {"cuts": 0, "rolls": 0}
    real_path, real_shift = seamless.cheapest_path, seamless.best_shift

    def counted_path(*args, **kwargs):
        calls["cuts"] += 1
        return real_path(*args, **kwargs)

    def counted_shift(*args, **kwargs):
        calls["rolls"] += 1
        return real_shift(*args, **kwargs)

    monkeypatch.setattr(seamless, "cheapest_path", counted_path)
    monkeypatch.setattr(seamless, "best_shift", counted_shift)
    values = {"band": 8, "blend": BLEND_CUT, "source": SOURCE_BEST}
    render = SeamlessOperation().preview_window(values, _noise_rgba(40, 36))

    for rect in (Rect(0, 0, 12, 9), Rect(17, 0, 8, 36), Rect(0, 0, 40, 36)):
        render(rect)

    # Both: two passes, each with one roll and a cut at either edge.
    assert calls == {"cuts": 4, "rolls": 2}


@pytest.mark.parametrize("axis", (AXIS_BOTH, AXIS_HORIZONTAL, AXIS_VERTICAL))
def test_smooth_leaves_pixels_past_the_band_alone_under_partial_alpha(axis):
    """Random alpha, where the lerp's premultiplied round trip is lossy: it
    rounds a partly clear pixel and blanks the colour under a clear one. On
    an opaque fixture a lerp run over the whole image at weight 0 passes."""
    document = _noise_rgba(40, 36)
    before = np.array(document.layers[0].pixels, copy=True)

    after = _applied(document, {"band": 8, "blend": BLEND_SMOOTH, "axis": axis})

    rows = slice(None) if axis == AXIS_HORIZONTAL else slice(8, -8)
    columns = slice(None) if axis == AXIS_VERTICAL else slice(8, -8)
    assert np.array_equal(after[rows, columns], before[rows, columns])


def _scores(document) -> np.ndarray:
    """What a search compares, as `(h, w, 4)` int64: premultiplied RGBA, or
    an indexed layer's palette colours with every clear entry alike."""
    from daubed.core.inpaint import indexed_scoring
    from daubed.ops.blur import premultiply

    pixels = document.layers[0].pixels
    if document.palette is None:
        return premultiply(pixels).astype(np.int64)
    return indexed_scoring(pixels, document.palette).astype(np.int64)


def _brute_shift(scores: np.ndarray, band: int, axis: str) -> int:
    """The roll a search should find, the slow way: every roll from
    `band + 1` to `length - 1 - band`, scored in integers by the ramp
    weighted squared difference over the band. Ties go to the roll nearest
    half, then to the smaller."""
    if axis == AXIS_VERTICAL:
        scores = scores.transpose(1, 0, 2)
    length = scores.shape[1]
    at = np.arange(length)
    weights = np.maximum(band - np.minimum(at, length - 1 - at), 0)
    scored = []
    for shift in range(band + 1, length - band):
        apart = ((scores - np.roll(scores, shift, axis=1)) ** 2).sum(axis=(0, 2))
        scored.append((int((apart * weights).sum()), abs(shift - length // 2), shift))
    return min(scored)[2]


def _roll_taken(a: np.ndarray, after: np.ndarray, axis: str) -> int:
    """The roll a single Cut pass used, read off its result: the border line
    always comes from the copy, and on noise only one line of `a` equals it."""
    if axis == AXIS_VERTICAL:
        a, after = np.swapaxes(a, 0, 1), np.swapaxes(after, 0, 1)
    length = a.shape[1]
    rolls = [d for d in range(length) if np.array_equal(after[:, 0], a[:, -d % length])]
    assert len(rolls) == 1, rolls
    return rolls[0]


def test_best_match_takes_the_roll_a_brute_force_search_finds():
    """Through `apply`, so the option, the scoring and the allowed range are
    all in the path. 33 square at band 15 is the clamped band on an odd
    side, where two rolls are allowed and one more either way is not."""
    wrong = []
    for make in (_noise_rgba, _noise_indexed):
        for w, h, band in ((40, 36, 8), (50, 30, 8), (33, 33, 15)):
            for seed in range(4):
                for axis in (AXIS_HORIZONTAL, AXIS_VERTICAL):
                    document = make(w, h, seed)
                    a = np.array(document.layers[0].pixels, copy=True)
                    expected = _brute_shift(_scores(document), band, axis)
                    values = {"band": band, "blend": BLEND_CUT, "axis": axis, "source": SOURCE_BEST}
                    taken = _roll_taken(a, _applied(document, values), axis)
                    if taken != expected:
                        wrong.append((make.__name__, w, h, seed, axis, taken, expected))
    assert wrong == []


def _reader(document):
    pixels = document.layers[0].pixels
    return lambda rect: pixels[rect.slices()]


def _search(document, band: int = 8, axis: str = AXIS_HORIZONTAL) -> int:
    from daubed.ops.blur import premultiply

    return best_shift(_reader(document), document.size, premultiply, band=band, axis=axis)


def _striped(w: int = 50, h: int = 18, period: int = 10) -> Document:
    """Vertical stripes, opaque, a different level at each of `period`
    columns: equal to its own copy at every roll that is a whole number of
    periods and nowhere else."""
    pixels = np.zeros((h, w, 4), dtype=np.uint8)
    pixels[:, :, :3] = ((np.arange(w) % period) * 20)[None, :, None]
    pixels[:, :, 3] = 255
    return Document(size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


def test_best_match_keeps_a_regular_pattern_in_step():
    """Stripes of period 10 on a 50 wide image already tile. Half (25) puts
    them half a period out across the band; 20 and 30 match exactly, and the
    smaller wins the tie."""
    assert _search(_striped()) == 20

    values = {"band": 8, "blend": BLEND_CUT, "axis": AXIS_HORIZONTAL}
    assert SeamlessOperation().apply(_striped(), {**values, "source": SOURCE_BEST}) is False
    assert SeamlessOperation().apply(_striped(), {**values, "source": SOURCE_CENTRE}) is True


def test_best_match_on_a_flat_image_is_half():
    document = _gradient_rgba(40, 36)
    document.layers[0].pixels[:] = (90, 120, 40, 255)

    assert _search(document) == 20
    assert _search(document, axis=AXIS_VERTICAL) == 18


def test_the_allowed_rolls_keep_the_copys_own_seam_out_of_the_band():
    """A copy rolled by `d` has its seam between `d - 1` and `d`: both must
    sit `band` or more from their nearest edge."""
    assert allowed_shifts(40, 8).tolist() == list(range(9, 32))
    assert allowed_shifts(32, 15).tolist() == [16]
    assert allowed_shifts(33, 15).tolist() == [16, 17]


@pytest.mark.parametrize("cells", (None, 50 * 4 * 7), ids=("one chunk", "chunks of 7 lines"))
def test_the_fast_scores_are_the_exact_ones_at_a_size_floats_hold(cells, monkeypatch):
    """The exact rescoring hides a wrong fast score at these sizes (the
    shortlist is most of the rolls), so the fast scorer is pinned on its
    own: every roll, both axes, and in chunks that do not divide the lines."""
    from daubed.ops import seamless
    from daubed.ops.blur import premultiply

    if cells is not None:
        monkeypatch.setattr(seamless, "_SEARCH_CELLS", cells)
    document = _noise_rgba(50, 30)
    read, size = _reader(document), document.size
    wrong = []
    for axis, length in ((AXIS_HORIZONTAL, 50), (AXIS_VERTICAL, 30)):
        fast = seamless._fast_scores(read, size, premultiply, band=8, axis=axis)
        exact = seamless._exact_scores(
            read, size, premultiply, band=8, axis=axis, shifts=range(length)
        )
        wrong.extend(
            (axis, shift, fast[shift], exact[shift])
            for shift in range(length)
            if round(fast[shift]) != exact[shift]
        )
    assert wrong == []


def test_the_fast_search_only_shortlists_and_the_exact_score_decides(monkeypatch):
    """Float error is far below a whole unit at test sizes, so the fast
    scorer is given some: enough to rank the right roll second among exact
    ties, and then enough to rank half out of the shortlist altogether."""
    from daubed.ops import seamless

    real = seamless._fast_scores

    def nudged(*args, **kwargs):
        scores = real(*args, **kwargs)
        scores[20] += 0.6
        return scores

    monkeypatch.setattr(seamless, "_fast_scores", nudged)
    assert _search(_striped()) == 20

    def far_from_half_first(read, size, scoring, *, band, axis):
        return -np.abs(np.arange(size.w) - size.w // 2).astype(np.float64)

    monkeypatch.setattr(seamless, "_fast_scores", far_from_half_first)
    flat = _gradient_rgba(60, 20)
    flat.layers[0].pixels[:] = (90, 120, 40, 255)
    assert _search(flat) == 30


def test_a_preset_saved_before_take_from_existed_applies_centre(tmp_path):
    """A preset holds only the keys it was saved with, and a missing one
    leaves the dialog's value alone: without the fill, an old preset applied
    over Best match would keep Best match."""
    import json

    from daubed import preset_store

    folder = tmp_path / "seamless"
    folder.mkdir()
    old = {
        "format": preset_store.FORMAT,
        "version": preset_store.VERSION,
        "operation": "seamless",
        "name": "Wide",
        "values": {"band": 32, "blend": BLEND_DITHER, "axis": AXIS_BOTH},
    }
    (folder / "wide.json").write_text(json.dumps(old), encoding="utf-8")

    presets, failures = preset_store.load_all(tmp_path, "seamless")

    assert failures == []
    assert presets[0].values["source"] == SOURCE_CENTRE
