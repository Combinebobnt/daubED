"""Gradient, Fill and Recolour under a feathered selection.

Each tool computes what it would write with no feather, then moves each pixel
from its original toward that by the selection's coverage. Every test compares
against the same gesture run with no selection at all, an independent result,
and checks the three bands a hard gate at the 50% edge would get wrong: the
partial pixels at or above 50% (a hard gate writes them fully), the faint
tail below 50% (a hard gate skips it), and everything at coverage 0.

The fixture's fully transparent pixels carry non-zero RGB, so a blend done in
straight alpha rather than premultiplied shows up as a colour change.
"""

from __future__ import annotations

import numpy as np

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.selection import Selection
from daubed.tools.base import MOD_SHIFT, ToolContext
from daubed.tools.fill import FillTool
from daubed.tools.gradient import GradientTool
from daubed.tools.recolour import RecolourTool

SIZE = Size(16, 12)
FEATHER = Rect(2, 2, 10, 7)

BACKGROUND = (120, 40, 160, 255)
NEAR = (120, 40, 161, 255)
CLEAR = (77, 150, 200, 0)
START_COLOR = (0, 0, 0, 255)
END_COLOR = (255, 255, 255, 255)
PAINT = (12, 200, 90, 255)

#: The transparent row, inside the feather.
CLEAR_ROW = 5


def feathered() -> Selection:
    """Four partial columns (40, 100, 128, 190) and a bottom row at 64: a faint
    tail below 50% and a partial band at or above it, both inside `bounds`."""
    coverage = np.full((FEATHER.h, FEATHER.w), 255, dtype=np.uint8)
    for column, level in enumerate((40, 100, 128, 190)):
        coverage[:, column] = level
    coverage[-1, :] = 64
    selection = Selection.from_coverage(FEATHER, coverage)
    assert selection.bounds == FEATHER and selection.packed is not None
    return selection


def document_coverage(selection: Selection) -> np.ndarray:
    coverage = selection.coverage_window(Rect(0, 0, SIZE.w, SIZE.h))
    assert coverage is not None
    return coverage


def tail(selection: Selection) -> np.ndarray:
    coverage = document_coverage(selection)
    return (coverage > 0) & (coverage < 128)


def make_doc(*, clear_row: bool = True, column=None) -> Document:
    pixels = np.empty((SIZE.h, SIZE.w, 4), dtype=np.uint8)
    pixels[...] = BACKGROUND
    if clear_row:
        pixels[CLEAR_ROW] = CLEAR
    if column is not None:
        pixels[:, column] = NEAR
    return Document(size=SIZE, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)])


class Recorder:
    def __init__(self) -> None:
        self.calls = []

    def __call__(self, rect, layer=None) -> None:
        self.calls.append((rect, layer))


def context_for(doc: Document) -> ToolContext:
    return ToolContext(
        document=doc,
        invalidate=Recorder(),
        show_handles=lambda handles: None,
        primary_color=START_COLOR,
        secondary_color=END_COLOR,
    )


def assert_feathered(after, before, full, coverage) -> None:
    """`after` is `before` moved toward `full` by `coverage / 255`.

    Opaque pixels lerp within one level. A pixel transparent before takes
    `full`'s colour exactly and `coverage` of its alpha, the premultiplied
    answer. Coverage 255 is `full` exactly and coverage 0 is `before` exactly.
    """
    t = coverage.astype(np.float64) / 255.0
    partial = (coverage > 0) & (coverage < 255)
    moved = (np.abs(full.astype(np.int64) - before).max(axis=2) > 2) & partial
    assert (moved & (coverage >= 128)).sum() >= 4, "too few partial pixels at 50% or above"
    assert (moved & (coverage < 128)).sum() >= 4, "too few partial pixels in the tail"

    opaque = partial & (before[:, :, 3] == 255) & (full[:, :, 3] == 255)
    expected = before + (full.astype(np.float64) - before) * t[:, :, None]
    np.testing.assert_allclose(after[opaque], expected[opaque], atol=1.0)

    clear = partial & (before[:, :, 3] == 0) & (full[:, :, 3] > 0)
    np.testing.assert_array_equal(after[clear][:, :3], full[clear][:, :3])
    np.testing.assert_allclose(
        after[clear][:, 3], full[clear][:, 3] * t[clear], atol=1.0
    )
    np.testing.assert_array_equal(after[coverage == 255], full[coverage == 255])
    np.testing.assert_array_equal(after[coverage == 0], before[coverage == 0])


def test_the_fixture_is_not_hollow():
    selection = feathered()
    coverage = document_coverage(selection)
    assert tail(selection).any()
    assert ((coverage >= 128) & (coverage < 255)).any()
    assert (coverage == 0).any() and (coverage == 255).any()
    doc = make_doc()
    clear = doc.layers[0].pixels[CLEAR_ROW]
    assert (clear[:, 3] == 0).all() and (clear[:, :3] != 0).all()
    assert ((coverage[CLEAR_ROW] > 0) & (coverage[CLEAR_ROW] < 255)).any()


# ----------------------------------------------------------------------
# Gradient
# ----------------------------------------------------------------------


def gradient(doc: Document, *, commit: bool) -> None:
    ctx = context_for(doc)
    tool = GradientTool()
    tool.on_press(ctx, 0, 0)
    tool.on_move(ctx, SIZE.w - 1, 3)
    tool.on_release(ctx, SIZE.w - 1, 3)
    if commit:
        tool.commit(ctx)


def test_a_gradient_blends_through_the_feather():
    unselected = make_doc()
    gradient(unselected, commit=False)
    full = unselected.layers[0].pixels.copy()

    doc = make_doc()
    doc.selection = feathered()
    before = doc.layers[0].pixels.copy()
    gradient(doc, commit=False)

    assert_feathered(doc.layers[0].pixels, before, full, document_coverage(doc.selection))


def test_a_committed_gradient_is_one_item_and_undo_restores_the_faint_tail():
    doc = make_doc()
    selection = feathered()
    doc.selection = selection
    before = doc.layers[0].pixels.copy()
    gradient(doc, commit=True)
    after = doc.layers[0].pixels.copy()
    assert ((after != before).any(axis=2) & tail(selection)).any()
    assert len(doc.history.undo_items()) == 1

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after)


def test_cancelling_a_feathered_gradient_restores_exactly():
    doc = make_doc()
    doc.selection = feathered()
    before = doc.layers[0].pixels.copy()
    ctx = context_for(doc)
    tool = GradientTool()
    tool.on_press(ctx, 0, 0)
    tool.on_release(ctx, SIZE.w - 1, 3)
    assert not np.array_equal(doc.layers[0].pixels, before)
    tool.on_cancel(ctx)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert not doc.history.can_undo


# ----------------------------------------------------------------------
# Fill
# ----------------------------------------------------------------------


def fill(doc: Document, x: int, y: int, modifiers=0, **options) -> None:
    ctx = context_for(doc)
    ctx.primary_color = PAINT
    tool = FillTool()
    for name, value in options.items():
        tool.set_option(name, value)
    tool.on_press(ctx, x, y, modifiers)


def test_a_fill_blends_through_the_feather_and_reaches_the_faint_tail():
    unselected = make_doc(clear_row=False)
    fill(unselected, 6, 3)
    full = unselected.layers[0].pixels.copy()

    doc = make_doc(clear_row=False)
    doc.selection = feathered()
    before = doc.layers[0].pixels.copy()
    fill(doc, 6, 3)

    assert_feathered(doc.layers[0].pixels, before, full, document_coverage(doc.selection))


def test_a_fill_of_transparent_pixels_keeps_the_paint_colour_under_a_feather():
    unselected = make_doc()
    fill(unselected, 6, CLEAR_ROW)
    full = unselected.layers[0].pixels.copy()

    doc = make_doc()
    doc.selection = feathered()
    before = doc.layers[0].pixels.copy()
    fill(doc, 6, CLEAR_ROW)
    after = doc.layers[0].pixels
    coverage = document_coverage(doc.selection)

    row = coverage[CLEAR_ROW]
    partial = (row > 0) & (row < 255)
    np.testing.assert_array_equal(after[CLEAR_ROW, partial, :3], full[CLEAR_ROW, partial, :3])
    # An opaque paint value, so the blended alpha is the coverage itself.
    np.testing.assert_allclose(after[CLEAR_ROW, partial, 3], row[partial], atol=1.0)
    np.testing.assert_array_equal(after[coverage == 0], before[coverage == 0])
    np.testing.assert_array_equal(after[coverage == 255], full[coverage == 255])


def test_a_fill_seeded_in_the_faint_tail_fills():
    doc = make_doc(clear_row=False)
    selection = feathered()
    doc.selection = selection
    before = doc.layers[0].pixels.copy()
    x, y = FEATHER.x, FEATHER.y  # coverage 40
    assert tail(selection)[y, x]
    fill(doc, x, y)
    assert (doc.layers[0].pixels[y, x] != before[y, x]).any()


def test_a_feathered_fill_is_one_item_and_undo_restores_the_faint_tail():
    doc = make_doc(clear_row=False)
    selection = feathered()
    doc.selection = selection
    before = doc.layers[0].pixels.copy()
    fill(doc, 6, 3)
    after = doc.layers[0].pixels.copy()
    assert ((after != before).any(axis=2) & tail(selection)).any()
    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_description == "Fill"

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after)


def test_a_feathered_fill_that_changes_nothing_records_nothing():
    doc = make_doc(clear_row=False)
    doc.selection = feathered()
    ctx = context_for(doc)
    ctx.primary_color = BACKGROUND
    FillTool().on_press(ctx, 6, 3)
    assert not doc.history.can_undo


#: The `NEAR` column, one blue step off the background, inside the feather
#: at full coverage.
NEAR_COLUMN = 7


def test_a_tolerant_fill_blends_through_the_feather_over_the_widened_region():
    """At 0 the `NEAR` column is a wall; at 1 % the fill crosses it and blends
    through the feather beyond, against the same tolerant fill with no
    selection. The transparent row stays as it was: Premultiplied keeps an
    opaque seed out of it at any tolerance. Revert: drop the spec from the
    press."""
    unselected = make_doc(column=NEAR_COLUMN)
    fill(unselected, 4, 3, tolerance=1)
    full = unselected.layers[0].pixels.copy()

    doc = make_doc(column=NEAR_COLUMN)
    doc.selection = feathered()
    before = doc.layers[0].pixels.copy()
    fill(doc, 4, 3, tolerance=1)
    after = doc.layers[0].pixels
    assert_feathered(after, before, full, document_coverage(doc.selection))

    moved = (after != before).any(axis=2)
    assert moved[:, NEAR_COLUMN].any()
    assert moved[:, NEAR_COLUMN + 1 :].any(), "the fill did not cross the near column"
    clear = before[:, :, 3] == 0
    assert clear.any() and not (moved & clear).any()

    exact = make_doc(column=NEAR_COLUMN)
    exact.selection = feathered()
    fill(exact, 4, 3)
    assert not (exact.layers[0].pixels != before)[:, NEAR_COLUMN:].any()


def test_a_shift_fill_blends_through_the_feather_on_both_sides_of_a_wall():
    """The `NEAR` column walls the background in two at 0 %. A Shift fill
    reaches both halves and blends through the feather there, against the
    same Shift fill with no selection, the faint tail included; the wall and
    the transparent row stay as they were."""
    unselected = make_doc(column=NEAR_COLUMN)
    fill(unselected, 4, 3, modifiers=MOD_SHIFT)
    full = unselected.layers[0].pixels.copy()

    doc = make_doc(column=NEAR_COLUMN)
    selection = feathered()
    doc.selection = selection
    before = doc.layers[0].pixels.copy()
    fill(doc, 4, 3, modifiers=MOD_SHIFT)
    after = doc.layers[0].pixels
    assert_feathered(after, before, full, document_coverage(selection))

    moved = (after != before).any(axis=2)
    assert moved[:, NEAR_COLUMN + 1 :].any(), "the fill did not reach past the wall"
    assert (moved & tail(selection))[:, : NEAR_COLUMN].any()
    assert not moved[:, NEAR_COLUMN].any()
    assert not (moved & (before[:, :, 3] == 0)).any()
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


def test_a_feathered_re_tune_is_the_fresh_fill_and_one_undo_restores_the_faint_tail():
    """Widening across the `NEAR` column gives the bytes a fill made at the
    new tolerance gives, and the press and the re-tune undo together."""
    expected = make_doc(column=NEAR_COLUMN)
    expected.selection = feathered()
    fill(expected, 4, 3, tolerance=1)

    doc = make_doc(column=NEAR_COLUMN)
    selection = feathered()
    doc.selection = selection
    before = doc.layers[0].pixels.copy()
    ctx = context_for(doc)
    ctx.primary_color = PAINT
    tool = FillTool()
    tool.on_press(ctx, 4, 3)
    tool.set_option("tolerance", 1)
    assert tool.rerun_last(ctx) is True
    after = doc.layers[0].pixels
    np.testing.assert_array_equal(after, expected.layers[0].pixels)
    assert ((after != before).any(axis=2) & tail(selection)).any()

    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


# Control: not keeping the flood on the unchanged-result return left the
# `NEAR` column out of the re-colour; red.
def test_a_re_tune_onto_cells_already_holding_the_colour_still_reaches_them_later():
    """Filled with `NEAR` itself, the column is a wall at 0 and already holds
    the value at 1 %, so widening onto it changes no byte. A later colour
    change still has to cover it: the region grew even though the result
    did not."""

    def walled_by_clear() -> Document:
        doc = make_doc(clear_row=False, column=NEAR_COLUMN)
        doc.layers[0].pixels[:, NEAR_COLUMN + 1 :] = CLEAR
        doc.selection = feathered()
        return doc

    doc = walled_by_clear()
    ctx = context_for(doc)
    ctx.primary_color = NEAR
    tool = FillTool()
    tool.on_press(ctx, 4, 3)
    assert doc.history.can_undo
    pixels = doc.layers[0].pixels.copy()

    tool.set_option("tolerance", 1)
    assert tool.rerun_last(ctx) is False
    np.testing.assert_array_equal(doc.layers[0].pixels, pixels)

    ctx.primary_color = PAINT
    assert tool.rerun_last(ctx) is True
    expected = walled_by_clear()
    fill(expected, 4, 3, tolerance=1)
    np.testing.assert_array_equal(doc.layers[0].pixels, expected.layers[0].pixels)
    assert (doc.layers[0].pixels[FEATHER.y + 1, NEAR_COLUMN] == PAINT).all()


# ----------------------------------------------------------------------
# Recolour
# ----------------------------------------------------------------------

#: A reference column the recolour must skip, inside the feather.
SKIPPED_COLUMN = 8
STROKE = [(0, 3), (SIZE.w - 1, 3), (SIZE.w - 1, 7), (0, 7)]


def recolour(doc: Document, paint=PAINT, modifiers=0, **options) -> RecolourTool:
    """`STROKE` with `modifiers` held for the press alone."""
    ctx = context_for(doc)
    ctx.primary_color = paint
    tool = RecolourTool()
    tool.set_option("size", 7)
    for name, value in options.items():
        tool.set_option(name, value)
    first, *rest = STROKE
    tool.on_press(ctx, *first, modifiers)
    for point in rest:
        tool.on_move(ctx, *point)
    tool.on_release(ctx, *STROKE[-1])
    return tool


def test_a_soft_recolour_blends_through_the_feather():
    unselected = make_doc(clear_row=False, column=SKIPPED_COLUMN)
    recolour(unselected, hardness=40)
    full = unselected.layers[0].pixels.copy()

    doc = make_doc(clear_row=False, column=SKIPPED_COLUMN)
    doc.selection = feathered()
    before = doc.layers[0].pixels.copy()
    recolour(doc, hardness=40)
    after = doc.layers[0].pixels

    assert_feathered(after, before, full, document_coverage(doc.selection))
    np.testing.assert_array_equal(after[:, SKIPPED_COLUMN], before[:, SKIPPED_COLUMN])


def test_a_hard_recolour_blends_through_the_feather():
    """Hardness 100 takes the Pencil's disc write, not the Brush's coverage
    path, so this is the stroke base's blend reached through the clip."""
    unselected = make_doc(clear_row=False, column=SKIPPED_COLUMN)
    recolour(unselected)
    full = unselected.layers[0].pixels.copy()

    doc = make_doc(clear_row=False, column=SKIPPED_COLUMN)
    doc.selection = feathered()
    before = doc.layers[0].pixels.copy()
    tool = recolour(doc)
    assert not tool._needs_coverage(doc.layers[0], PAINT), "not the hard path"
    after = doc.layers[0].pixels

    assert_feathered(after, before, full, document_coverage(doc.selection))
    np.testing.assert_array_equal(after[:, SKIPPED_COLUMN], before[:, SKIPPED_COLUMN])


def test_a_translucent_hard_recolour_blends_through_the_feather():
    """Hardness 100 with a translucent colour takes the Brush's coverage
    path, so the feather multiplies a blend rather than a replacement."""
    translucent = (12, 200, 90, 128)
    unselected = make_doc(clear_row=False, column=SKIPPED_COLUMN)
    recolour(unselected, paint=translucent)
    full = unselected.layers[0].pixels.copy()
    untouched = make_doc(clear_row=False, column=SKIPPED_COLUMN).layers[0].pixels
    changed = (full != untouched).any(axis=2)
    assert changed.any()
    # Blended over the opaque background, not replaced by the paint's alpha.
    assert (full[changed][:, 3] == 255).all()

    doc = make_doc(clear_row=False, column=SKIPPED_COLUMN)
    doc.selection = feathered()
    before = doc.layers[0].pixels.copy()
    tool = recolour(doc, paint=translucent)
    assert tool._needs_coverage(doc.layers[0], translucent), "not the coverage path"
    after = doc.layers[0].pixels

    assert_feathered(after, before, full, document_coverage(doc.selection))
    np.testing.assert_array_equal(after[:, SKIPPED_COLUMN], before[:, SKIPPED_COLUMN])


def test_a_feathered_recolour_is_one_item_and_undo_restores_the_faint_tail():
    doc = make_doc(clear_row=False)
    selection = feathered()
    doc.selection = selection
    before = doc.layers[0].pixels.copy()
    recolour(doc, hardness=40)
    after = doc.layers[0].pixels.copy()
    assert ((after != before).any(axis=2) & tail(selection)).any()
    assert len(doc.history.undo_items()) == 1

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, after)


def test_the_recolour_clip_carries_the_feather_only_where_the_match_holds():
    doc = make_doc(clear_row=False, column=SKIPPED_COLUMN)
    selection = feathered()
    doc.selection = selection
    ctx = context_for(doc)
    ctx.primary_color = PAINT
    tool = RecolourTool()
    tool.on_press(ctx, 6, 3)
    clip = tool._clip
    assert clip is not None and clip.coverage is not None
    expected = document_coverage(selection).copy()
    expected[:, SKIPPED_COLUMN] = 0
    np.testing.assert_array_equal(clip.coverage_window(Rect(0, 0, SIZE.w, SIZE.h)), expected)
    tool.on_release(ctx, 6, 3)


def test_a_shift_contiguous_recolour_blends_through_the_feather_past_the_wall():
    """Flood on Contiguous, pressed outside the feather, where a plain stroke
    floods nothing: with Shift the stroke recolours on both sides of the
    skipped column through the feather, against a plain Global stroke with
    no selection."""
    unselected = make_doc(clear_row=False, column=SKIPPED_COLUMN)
    recolour(unselected, flood="global")
    full = unselected.layers[0].pixels.copy()

    doc = make_doc(clear_row=False, column=SKIPPED_COLUMN)
    selection = feathered()
    doc.selection = selection
    before = doc.layers[0].pixels.copy()
    recolour(doc, modifiers=MOD_SHIFT, flood="contiguous")
    after = doc.layers[0].pixels
    assert_feathered(after, before, full, document_coverage(selection))
    moved = (after != before).any(axis=2)
    assert moved[:, SKIPPED_COLUMN + 1 :].any()
    np.testing.assert_array_equal(after[:, SKIPPED_COLUMN], before[:, SKIPPED_COLUMN])

    plain = make_doc(clear_row=False, column=SKIPPED_COLUMN)
    plain.selection = feathered()
    recolour(plain, flood="contiguous")
    assert not (plain.layers[0].pixels != before)[:, SKIPPED_COLUMN:].any()


def test_a_tolerant_recolour_blends_through_the_feather_over_the_widened_match():
    """At 1 % the `NEAR` column joins the match, so the clip carries the
    selection's coverage over it, and the dab blends there through the
    feather, against the same tolerant stroke with no selection. The
    transparent row stays out of both: Premultiplied keeps the opaque
    reference out of it. At 0 the column is left alone. Revert: drop the
    spec from `_begin_stroke`."""
    unselected = make_doc(column=SKIPPED_COLUMN)
    recolour(unselected, tolerance=1)
    full = unselected.layers[0].pixels.copy()

    doc = make_doc(column=SKIPPED_COLUMN)
    doc.selection = feathered()
    before = doc.layers[0].pixels.copy()
    clear = before[:, :, 3] == 0
    coverage = document_coverage(doc.selection)
    ctx = context_for(doc)
    ctx.primary_color = PAINT
    tool = RecolourTool()
    tool.set_option("tolerance", 1)
    tool.on_press(ctx, 6, 3)
    expected = np.where(clear, np.uint8(0), coverage)
    np.testing.assert_array_equal(
        tool._clip.coverage_window(Rect(0, 0, SIZE.w, SIZE.h)), expected
    )
    tool.on_release(ctx, 6, 3)

    doc = make_doc(column=SKIPPED_COLUMN)
    doc.selection = feathered()
    recolour(doc, tolerance=1)
    after = doc.layers[0].pixels
    assert_feathered(after, before, full, coverage)
    moved = (after != before).any(axis=2)
    assert (moved[:, SKIPPED_COLUMN] & (coverage[:, SKIPPED_COLUMN] < 255)).any()
    assert clear.any() and not (moved & clear).any()

    exact = make_doc(column=SKIPPED_COLUMN)
    exact.selection = feathered()
    recolour(exact)
    np.testing.assert_array_equal(
        exact.layers[0].pixels[:, SKIPPED_COLUMN], before[:, SKIPPED_COLUMN]
    )
