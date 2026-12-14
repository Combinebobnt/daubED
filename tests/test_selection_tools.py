"""The ellipse, lasso and wand tools, and the combine modes all four share.

Qt-free like the tools themselves, so press/move/release are driven directly
and the modifier flags are plain integers.

**The combine mode is class-level state**, shared deliberately across the four
tools, so it outlives an instance and would leak from one test into the next.
`conftest.py`'s autouse `reset_shared_mode` puts it back, and that is a property
of the design rather than a tidiness habit: a test that passed only because the
previous one left Subtract selected would be indistinguishable from one that
passed. It lives in `conftest.py` rather than here because the window applies a
stored combine default at construction, so every file that builds one can now
leave the attribute set.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.colour_match import MODE_PER_CHANNEL, MatchSpec
from daubed.core.document import Document
from daubed.core.geometry import Point, Rect, Size, Symmetry, rect_between
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.rasterise import ellipse_mask
from daubed.core.selection import Selection, SelectionMode
from daubed.tools.base import (
    MOD_ALT,
    MOD_CONSTRAIN,
    MOD_CTRL,
    MOD_DRAGGED,
    MOD_SHIFT,
    ToolContext,
)
from daubed.tools.fill import (
    ALPHA_MODE_OPTION,
    ALPHA_MODE_STRAIGHT,
    ALPHA_TOLERANCE_TIP,
    HUE_TOLERANCE_TIP,
    PER_CHANNEL_TIP,
    SATURATION_TOLERANCE_TIP,
    VALUE_TOLERANCE_TIP,
    tolerance_tip,
)
from daubed.tools.select import (
    CHANNEL_LIMIT_OPTIONS,
    COMBINE_OPTION,
    HUE_TOLERANCE_OPTION,
    MATCH_CONTIGUOUS,
    MATCH_GLOBAL,
    PER_CHANNEL_OPTION,
    SATURATION_TOLERANCE_OPTION,
    TOLERANCE_OPTION,
    EllipseSelectTool,
    LassoSelectTool,
    RectSelectTool,
    WandSelectTool,
)
from tests.test_fill_tool import (
    ISLAND_NEAR,
    ISLAND_NEAR_PERCENT,
    ISLAND_PRESS,
    ISLANDS_SIZE,
    SLOT_A,
    SLOT_B,
    SLOT_C,
    island_cells,
    islands_ctx,
    islands_doc,
)

SIZE = Size(16, 12)

#: What the canvas sends for Shift under the default Constrain binding.
SHIFT_DEFAULT = MOD_SHIFT | MOD_CONSTRAIN

BACKGROUND = 1
BLOB = 2
FAR_BLOB = 3


# The autouse `reset_shared_mode` fixture this file used to carry now lives in
# `conftest.py`: the window applies a stored combine default at construction,
# so the class attribute can be left set by any test file that builds one, not
# just by this one.


def make_palette() -> Palette:
    entries = np.zeros((8, 4), dtype=np.uint8)
    for index in range(8):
        entries[index] = (index * 30, 255 - index * 20, index * 7, 255)
    entries[0, 3] = 0
    return Palette(entries=entries, trns_length=8)


def make_doc() -> Document:
    """Two separate regions of the *same* value, plus a background.

    Two of them, disjoint, because that is the only fixture on which the wand's
    contiguous and global modes give different answers: with one region they
    agree and either could be wired to the other.
    """
    pixels = np.full((SIZE.h, SIZE.w), BACKGROUND, dtype=np.uint8)
    pixels[2:5, 2:5] = BLOB
    pixels[8:11, 11:14] = BLOB
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=make_palette(),
    )


class PreviewRecorder:
    def __init__(self) -> None:
        self.shown: list[object] = []
        self.hidden: list[bool] = []

    def __call__(self, selection, *, hide_existing=False) -> None:
        self.shown.append(selection)
        self.hidden.append(hide_existing)

    @property
    def last(self):
        return self.shown[-1] if self.shown else None


def context_for(doc: Document) -> tuple[ToolContext, PreviewRecorder]:
    preview = PreviewRecorder()
    return ToolContext(document=doc, show_selection_preview=preview), preview


@pytest.mark.parametrize(
    "tool_class", [RectSelectTool, EllipseSelectTool, LassoSelectTool, WandSelectTool]
)
@pytest.mark.parametrize(
    ("stored", "modifiers", "hidden"),
    [
        ("replace", 0, True),
        ("replace", MOD_CTRL, False),
        ("replace", MOD_ALT, False),
        ("replace", MOD_CTRL | MOD_ALT, False),
        ("union", 0, False),
        ("subtract", 0, False),
        ("intersect", 0, False),
    ],
)
def test_preview_hiding_uses_the_effective_mode_latched_at_press(
    tool_class, stored, modifiers, hidden
):
    """Revert: omit hide_existing, or derive it from the current strip mode."""
    doc = make_doc()
    original = Selection.from_rect(Rect(10, 7, 4, 4))
    doc.selection = original
    ctx, preview = context_for(doc)
    tool = tool_class()
    tool.set_option(COMBINE_OPTION, stored)
    tool.on_press(ctx, 2, 2, modifiers)
    assert preview.hidden[-1] is hidden, "even a press with no band hides Replace"
    assert doc.selection is original
    assert not doc.history.can_undo

    tool.set_option(COMBINE_OPTION, "union" if hidden else "replace")
    tool.on_move(ctx, 5, 2, MOD_ALT | MOD_CTRL)
    tool.on_move(ctx, 5, 5, 0)
    assert all(value is hidden for value in preview.hidden)
    assert doc.selection is original
    assert not doc.history.can_undo

    tool.on_cancel(ctx)
    assert preview.last is None and preview.hidden[-1] is False
    assert doc.selection is original
    assert not doc.history.can_undo


def drag(tool, ctx, points, modifiers=0) -> None:
    tool.on_press(ctx, *points[0], modifiers)
    for point in points[1:]:
        tool.on_move(ctx, *point, modifiers)
    tool.on_release(ctx, *points[-1], modifiers)


def click(tool, ctx, x, y, modifiers=0) -> None:
    """Press and release on one pixel: a whole wand gesture."""
    tool.on_press(ctx, x, y, modifiers)
    tool.on_release(ctx, x, y, modifiers)


def selected_cells(doc) -> set[tuple[int, int]]:
    """Every selected pixel as (x, y), independent of how it is stored."""
    if doc.selection is None:
        return set()
    mask = doc.selection.to_mask(doc.size)
    return {(int(x), int(y)) for y, x in np.argwhere(mask)}


# ----------------------------------------------------------------------
# Single-pixel drags, distinct from a click
# ----------------------------------------------------------------------


@pytest.mark.parametrize("builder", [RectSelectTool, EllipseSelectTool, LassoSelectTool])
def test_a_drag_within_one_pixel_previews_and_selects_it_in_one_undo_step(builder):
    """Control: restore the 1x1 guard, or drop the lasso's single-pixel branch."""
    doc = make_doc()
    before = Selection.from_rect(Rect(1, 1, 3, 3))
    doc.selection = before
    ctx, preview = context_for(doc)
    tool = builder()
    tool.on_press(ctx, 7, 6)
    assert preview.last is None
    tool.on_move(ctx, 7, 6, MOD_DRAGGED)
    pixel = Selection.from_rect(Rect(7, 6, 1, 1))
    assert preview.last == pixel
    assert doc.selection is before
    assert not doc.history.can_undo
    tool.on_release(ctx, 7, 6, MOD_DRAGGED)
    assert doc.selection == pixel
    assert preview.last is None
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    assert doc.selection == before
    doc.history.redo(doc)
    assert doc.selection == pixel


@pytest.mark.parametrize("builder", [RectSelectTool, EllipseSelectTool, LassoSelectTool])
@pytest.mark.parametrize("flag_on_move", [False, True])
def test_single_pixel_travel_can_arrive_only_on_release_or_latch_from_a_move(
    builder, flag_on_move
):
    doc = make_doc()
    ctx, _ = context_for(doc)
    tool = builder()
    tool.on_press(ctx, 7, 6)
    if flag_on_move:
        tool.on_move(ctx, 7, 6, MOD_DRAGGED)
    tool.on_release(ctx, 7, 6, 0 if flag_on_move else MOD_DRAGGED)
    assert doc.selection == Selection.from_rect(Rect(7, 6, 1, 1))


@pytest.mark.parametrize("builder", [RectSelectTool, EllipseSelectTool, LassoSelectTool])
def test_a_plain_single_pixel_click_still_deselects_after_a_drag_or_cancel(builder):
    doc = make_doc()
    ctx, _ = context_for(doc)
    tool = builder()
    for cancel in (False, True):
        tool.on_press(ctx, 7, 6)
        tool.on_move(ctx, 7, 6, MOD_DRAGGED)
        if cancel:
            tool.on_cancel(ctx)
        else:
            tool.on_release(ctx, 7, 6, MOD_DRAGGED)
        doc.selection = Selection.from_rect(Rect(1, 1, 3, 3))
        click(tool, ctx, 7, 6)
        assert doc.selection is None
        assert doc.history.undo_description == "Deselect"


@pytest.mark.parametrize("builder", [RectSelectTool, EllipseSelectTool, LassoSelectTool])
@pytest.mark.parametrize("modifiers", [MOD_CTRL, MOD_ALT])
def test_a_single_pixel_drag_adds_or_subtracts_but_a_plain_click_does_nothing(
    builder, modifiers
):
    doc = make_doc()
    before = Selection.from_rect(Rect(1, 1, 3, 3))
    doc.selection = before
    ctx, _ = context_for(doc)
    tool = builder()
    x, y = (7, 6) if modifiers == MOD_CTRL else (2, 2)
    click(tool, ctx, x, y, modifiers)
    assert doc.selection is before
    assert not doc.history.can_undo
    tool.on_press(ctx, x, y, modifiers)
    tool.on_move(ctx, x, y, modifiers | MOD_DRAGGED)
    tool.on_release(ctx, x, y, modifiers | MOD_DRAGGED)
    expected = {(cx, cy) for cx in range(1, 4) for cy in range(1, 4)}
    if modifiers == MOD_CTRL:
        expected.add((x, y))
    else:
        expected.remove((x, y))
    assert selected_cells(doc) == expected
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    assert doc.selection == before


@pytest.mark.parametrize("builder", [RectSelectTool, EllipseSelectTool, LassoSelectTool])
def test_a_dragged_single_pixel_outside_the_document_still_clears(builder):
    doc = make_doc()
    doc.selection = Selection.from_rect(Rect(1, 1, 3, 3))
    ctx, _ = context_for(doc)
    tool = builder()
    tool.on_press(ctx, -5, -5)
    tool.on_release(ctx, -5, -5, MOD_DRAGGED)
    assert doc.selection is None
    assert doc.history.undo_description == "Deselect"


@pytest.mark.parametrize("builder", [RectSelectTool, EllipseSelectTool])
def test_a_drag_out_and_back_selects_its_start_pixel(builder):
    doc = make_doc()
    ctx, _ = context_for(doc)
    tool = builder()
    tool.on_press(ctx, 7, 6)
    tool.on_move(ctx, 8, 6, MOD_DRAGGED)
    tool.on_release(ctx, 7, 6, MOD_DRAGGED)
    assert doc.selection == Selection.from_rect(Rect(7, 6, 1, 1))


@pytest.mark.parametrize("points", [[(7, 6), (8, 6)], [(7, 6), (8, 6), (7, 6)]])
def test_a_dragged_lasso_visiting_two_pixels_still_encloses_nothing(points):
    doc = make_doc()
    doc.selection = Selection.from_rect(Rect(1, 1, 3, 3))
    ctx, _ = context_for(doc)
    tool = LassoSelectTool()
    tool.on_press(ctx, *points[0])
    for point in points[1:]:
        tool.on_move(ctx, *point, MOD_DRAGGED)
    tool.on_release(ctx, *points[-1], MOD_DRAGGED)
    assert doc.selection is None


# ----------------------------------------------------------------------
# Ellipse
# ----------------------------------------------------------------------


def test_an_ellipse_drag_selects_a_round_region_inside_its_box():
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(EllipseSelectTool(), ctx, [(2, 2), (11, 11)])

    selection = doc.selection
    assert selection.bounds == Rect(2, 2, 10, 10)
    assert selection.packed is not None, "an ellipse is not a rectangle"
    # The corners of the box are outside the ellipse; the middle of each edge
    # is inside. That is the shape, stated without re-deriving the maths.
    assert not selection.contains(Point(2, 2))
    assert not selection.contains(Point(11, 11))
    assert selection.contains(Point(6, 2))
    assert selection.contains(Point(2, 6))


def test_shift_constrains_an_ellipse_to_a_circle():
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(EllipseSelectTool(), ctx, [(1, 1), (10, 5)], modifiers=SHIFT_DEFAULT)
    bounds = doc.selection.bounds
    assert bounds.w == bounds.h


def test_shift_constrains_a_rectangle_to_a_square():
    """Constrained to the *larger* extent, so Shift grows the shape the way
    the hand is already moving rather than snapping it back to the anchor."""
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(RectSelectTool(), ctx, [(1, 1), (10, 5)], modifiers=SHIFT_DEFAULT)
    assert doc.selection == Selection.from_rect(Rect(1, 1, 10, 10))


@pytest.mark.parametrize("tool_class", [RectSelectTool, EllipseSelectTool])
def test_the_constrain_key_is_read_live_mid_drag(tool_class):
    """Pressed mid-drag it squares the band at once, with no pointer move;
    let go before the release, the selection lands unsquared."""
    doc = make_doc()
    ctx, preview = context_for(doc)
    tool = tool_class()
    tool.on_press(ctx, 1, 1, 0)
    tool.on_move(ctx, 10, 5, MOD_DRAGGED)
    assert preview.last.bounds == Rect(1, 1, 10, 5)
    tool.on_modifiers_changed(ctx, 10, 5, MOD_DRAGGED | SHIFT_DEFAULT)
    assert preview.last.bounds == Rect(1, 1, 10, 10)
    tool.on_modifiers_changed(ctx, 10, 5, MOD_DRAGGED)
    assert preview.last.bounds == Rect(1, 1, 10, 5)
    tool.on_release(ctx, 10, 5, MOD_DRAGGED)
    assert doc.selection.bounds == Rect(1, 1, 10, 5)


def test_a_constrain_key_let_go_before_the_release_unsquares_what_lands():
    doc = make_doc()
    ctx, _ = context_for(doc)
    tool = RectSelectTool()
    tool.on_press(ctx, 1, 1, SHIFT_DEFAULT)
    tool.on_move(ctx, 10, 5, SHIFT_DEFAULT)
    tool.on_release(ctx, 10, 5, 0)
    assert doc.selection == Selection.from_rect(Rect(1, 1, 10, 5))


def test_plain_shift_without_the_constrain_flag_does_not_square():
    """The tools read the binding's flag, not Shift: rebound to Ctrl, a Shift
    drag must stay a free rectangle."""
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(RectSelectTool(), ctx, [(1, 1), (10, 5)], modifiers=MOD_SHIFT)
    assert doc.selection == Selection.from_rect(Rect(1, 1, 10, 5))


def test_a_constrained_drag_keeps_the_direction_the_hand_was_going():
    """Up and to the left has to stay up and to the left. Taking the larger
    extent without the sign would flip the square across the anchor."""
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(RectSelectTool(), ctx, [(10, 10), (1, 6)], modifiers=SHIFT_DEFAULT)
    assert doc.selection == Selection.from_rect(Rect(1, 1, 10, 10))


def test_a_drag_from_outside_the_canvas_is_clipped_here_and_not_in_core():
    """Where the clip lives, in both directions.

    A drag legitimately starts in the overscroll margin, so these tools clip
    what they commit. The shared convention underneath must not: a shape gets
    inscribed in the rect the hand dragged, and clipping before inscribing
    squashes an ellipse instead of cropping it.
    """
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(RectSelectTool(), ctx, [(-3, -3), (5, 5)])
    assert doc.selection == Selection.from_rect(Rect(0, 0, 6, 6))
    assert rect_between((-3, -3), 5, 5) == Rect(-3, -3, 9, 9), "unclipped in core"


def test_an_ellipse_dragged_off_the_canvas_is_cropped_not_squashed():
    """The ellipse is inscribed in the rect the hand dragged and then cut at
    the edge, and the rubber band shows that same region before release."""
    doc = make_doc()
    ctx, preview = context_for(doc)
    drag(EllipseSelectTool(), ctx, [(8, 2), (30, 9)])

    dragged = Rect(8, 2, 23, 8)
    window = dragged.intersect(doc.rect)
    assert window == Rect(8, 2, 8, 8)
    expected = ellipse_mask(dragged)[:, : window.w]
    assert not np.array_equal(expected, ellipse_mask(window)), "fixture is hollow"
    full = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    full[window.slices()] = expected
    np.testing.assert_array_equal(doc.selection.to_mask(doc.size), full)
    assert preview.shown[-2] == doc.selection
    assert preview.last is None


def test_a_shift_ellipse_dragged_off_the_canvas_is_a_cropped_circle():
    """Shift squares the rect the hand dragged before the edge cuts it, so the
    visible part is an arc of a circle, not a smaller whole circle."""
    doc = make_doc()
    ctx, preview = context_for(doc)
    drag(EllipseSelectTool(), ctx, [(8, 2), (30, 5)], modifiers=SHIFT_DEFAULT)

    dragged = Rect(8, 2, 23, 23)
    window = dragged.intersect(doc.rect)
    assert window == Rect(8, 2, 8, 10)
    expected = ellipse_mask(dragged)[: window.h, : window.w]
    assert not np.array_equal(expected, ellipse_mask(window)), "fixture is hollow"
    full = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    full[window.slices()] = expected
    np.testing.assert_array_equal(doc.selection.to_mask(doc.size), full)
    assert preview.shown[-2] == doc.selection


def test_an_ellipse_dragged_past_the_top_left_corner_is_cropped_from_its_far_side():
    """Off the top-left, the visible part is the ellipse's lower-right piece, so
    the sampled window starts partway into the dragged rect rather than at it."""
    doc = make_doc()
    ctx, preview = context_for(doc)
    drag(EllipseSelectTool(), ctx, [(-9, -7), (6, 5)])

    dragged = Rect(-9, -7, 16, 13)
    window = dragged.intersect(doc.rect)
    assert window == Rect(0, 0, 7, 6)
    expected = ellipse_mask(dragged)[-dragged.y :, -dragged.x :]
    assert expected.shape == (window.h, window.w)
    assert not np.array_equal(expected, ellipse_mask(dragged)[: window.h, : window.w])
    full = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    full[window.slices()] = expected
    np.testing.assert_array_equal(doc.selection.to_mask(doc.size), full)
    assert preview.shown[-2] == doc.selection


def test_an_ellipse_clipping_to_the_corner_pixel_still_misses_it():
    doc = make_doc()
    doc.selection = Selection.from_rect(Rect(1, 1, 3, 3))
    ctx, _ = context_for(doc)
    tool = EllipseSelectTool()
    tool.on_press(ctx, -4, -3)
    tool.on_move(ctx, 0, 0, MOD_DRAGGED)
    tool.on_release(ctx, 0, 0, MOD_DRAGGED)
    assert doc.selection is None
    assert doc.history.undo_description == "Deselect"


# ----------------------------------------------------------------------
# Lasso
# ----------------------------------------------------------------------


def test_a_lasso_selects_the_shape_it_encloses():
    doc = make_doc()
    ctx, _ = context_for(doc)
    # A triangle, drawn as a path the release closes.
    drag(LassoSelectTool(), ctx, [(2, 2), (10, 2), (10, 10)])

    selection = doc.selection
    assert selection.packed is not None
    # Inside the lower-right half, outside the upper-left one.
    assert selection.contains(Point(9, 8))
    assert not selection.contains(Point(3, 8))


def test_a_lasso_is_closed_by_a_straight_segment_back_to_its_start():
    """The user lets go wherever they let go; the shape still has to be a
    closed region, not an open path."""
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(LassoSelectTool(), ctx, [(2, 2), (12, 2), (12, 9), (2, 9), (2, 6)])
    assert doc.selection.contains(Point(7, 5))


def test_a_lasso_that_encloses_nothing_clears_the_selection_in_replace_mode():
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(RectSelectTool(), ctx, [(1, 1), (6, 6)])
    drag(LassoSelectTool(), ctx, [(9, 9), (9, 9)])
    assert doc.selection is None


def test_a_lasso_drag_previews_its_shape_without_committing_it():
    doc = make_doc()
    ctx, preview = context_for(doc)
    tool = LassoSelectTool()
    tool.on_press(ctx, 2, 2)
    tool.on_move(ctx, 10, 2)
    tool.on_move(ctx, 10, 10)

    assert isinstance(preview.last, Selection)
    assert preview.last.packed is not None, "the preview is the real shape"
    assert doc.selection is None
    assert not doc.history.can_undo


def test_a_lasso_reaching_outside_the_document_clips_and_still_validates():
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(LassoSelectTool(), ctx, [(-8, -8), (8, -8), (8, 8), (-8, 8)])
    doc.validate()
    assert doc.selection.bounds.x >= 0
    assert doc.selection.bounds.y >= 0


def test_a_lasso_gesture_costs_exactly_one_undo_step():
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(
        LassoSelectTool(),
        ctx,
        [(2, 2), (4, 2), (6, 3), (8, 5), (8, 8), (4, 8)],
    )
    assert len(doc.history.undo_items()) == 1


# ----------------------------------------------------------------------
# Wand
# ----------------------------------------------------------------------


def test_the_wand_selects_the_region_it_is_pressed_on():
    doc = make_doc()
    ctx, _ = context_for(doc)
    click(WandSelectTool(), ctx, 3, 3)
    assert doc.selection.bounds == Rect(2, 2, 3, 3)


def test_a_contiguous_wand_leaves_a_matching_region_it_cannot_reach():
    doc = make_doc()
    ctx, _ = context_for(doc)
    click(WandSelectTool(), ctx, 3, 3)
    assert not doc.selection.contains(Point(12, 9))


def test_a_global_wand_takes_every_matching_pixel_in_the_layer():
    doc = make_doc()
    ctx, _ = context_for(doc)
    tool = WandSelectTool()
    tool.set_option("match", "global")
    click(tool, ctx, 3, 3)

    assert doc.selection.contains(Point(3, 3))
    assert doc.selection.contains(Point(12, 9))
    # And it is a mask, not the bounding box of the two: the gap between them
    # is background and must not come along.
    assert not doc.selection.contains(Point(7, 6))


def _island_selection(doc) -> np.ndarray:
    if doc.selection is None:
        return np.zeros((doc.size.h, doc.size.w), dtype=bool)
    return doc.selection.to_mask(doc.size)


# Control: dropping the Shift condition from the wand's on_press selected A
# alone; red.
@pytest.mark.parametrize("kind", ["indexed", "rgba"])
def test_a_shift_wand_click_selects_every_matching_island_and_match_still_reads_contiguous(
    kind,
):
    """Plain: island A. Shift: A and B, not the near C or the far D, as one
    history item that undo clears and redo restores; the stored Match and
    the strip's reading of it stay Contiguous, painting toggles or not."""
    for modifiers, region in (
        (0, island_cells(SLOT_A)),
        (MOD_SHIFT, island_cells(SLOT_A, SLOT_B)),
    ):
        doc = islands_doc(kind)
        ctx, _ = islands_ctx(doc, symmetry=Symmetry(horizontal=True, tile_vertical=True))
        tool = WandSelectTool()
        click(tool, ctx, *ISLAND_PRESS, modifiers)
        np.testing.assert_array_equal(_island_selection(doc), region)
        assert len(doc.history.undo_items()) == 1
        assert tool.option("match") == MATCH_CONTIGUOUS
        assert tool.option_state("match").value == MATCH_CONTIGUOUS
        selected = doc.selection
        doc.history.undo(doc)
        assert doc.selection is None
        doc.history.redo(doc)
        assert doc.selection == selected


def test_shift_on_a_global_wand_is_still_global():
    """One way: Shift never turns a stored Global into Contiguous."""
    doc = islands_doc("indexed")
    ctx, _ = islands_ctx(doc)
    tool = WandSelectTool()
    tool.set_option("match", MATCH_GLOBAL)
    click(tool, ctx, *ISLAND_PRESS, MOD_SHIFT)
    np.testing.assert_array_equal(_island_selection(doc), island_cells(SLOT_A, SLOT_B))


def test_the_wand_reads_shift_at_the_press_alone():
    """Let go before the release: still global. The next plain click is
    local, and so is one after a cancelled or off-image Shift press. Shift
    arriving only for the move and release changes nothing."""
    doc = islands_doc("indexed")
    ctx, _ = islands_ctx(doc)
    tool = WandSelectTool()
    tool.on_press(ctx, *ISLAND_PRESS, MOD_SHIFT)
    tool.on_release(ctx, *ISLAND_PRESS, 0)
    np.testing.assert_array_equal(_island_selection(doc), island_cells(SLOT_A, SLOT_B))

    click(tool, ctx, *ISLAND_PRESS)
    np.testing.assert_array_equal(_island_selection(doc), island_cells(SLOT_A))

    tool.on_press(ctx, *ISLAND_PRESS, MOD_SHIFT)
    tool.on_cancel(ctx)
    click(tool, ctx, -3, -3, MOD_SHIFT)
    tool.on_press(ctx, *ISLAND_PRESS, 0)
    tool.on_move(ctx, 4, 4, MOD_SHIFT)
    tool.on_release(ctx, 4, 4, MOD_SHIFT)
    np.testing.assert_array_equal(_island_selection(doc), island_cells(SLOT_A))
    assert tool.option("match") == MATCH_CONTIGUOUS


def test_the_wand_samples_the_active_layer_not_the_composite():
    """Matching the eyedropper. What is under the pointer on screen may belong
    to a layer the user is not working on."""
    doc = make_doc()
    top = Layer(pixels=np.full((SIZE.h, SIZE.w), FAR_BLOB, dtype=np.uint8), name="top")
    doc.layers.append(top)
    doc.active_index = 1
    ctx, _ = context_for(doc)

    click(WandSelectTool(), ctx, 3, 3)
    # The top layer is one flat value, so its region is the whole document:
    # sampling the layer below would have given the 3x3 blob instead.
    assert doc.selection.bounds == doc.rect


def test_the_wand_does_not_clip_itself_to_the_existing_selection():
    """The difference from the fill.

    `fill.py` intersects its reachable array with the selection before
    searching, which is right for a fill and wrong here: the combine mode is
    what relates the new region to the old one, so a wand pre-clipped to the
    old selection could only ever shrink it. Union it outward and the result
    has to extend past where the selection started.
    """
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(RectSelectTool(), ctx, [(2, 2), (4, 4)])
    assert doc.selection.bounds == Rect(2, 2, 3, 3)

    click(WandSelectTool(), ctx, 12, 9, MOD_CTRL)
    assert doc.selection.contains(Point(12, 9))
    assert doc.selection.contains(Point(3, 3))


def test_a_wand_press_off_the_image_is_a_no_op_rather_than_a_clear():
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(RectSelectTool(), ctx, [(2, 2), (6, 6)])
    before = doc.selection

    click(WandSelectTool(), ctx, -5, -5, MOD_CTRL)
    assert doc.selection == before


def test_the_wand_ignores_a_drag_after_its_press():
    """One press is the whole operation. A wand that re-sampled on release
    would move its own result if the hand drifted a pixel."""
    doc = make_doc()
    ctx, _ = context_for(doc)
    tool = WandSelectTool()
    tool.on_press(ctx, 3, 3)
    tool.on_move(ctx, 12, 9)
    tool.on_release(ctx, 12, 9)
    assert doc.selection.bounds == Rect(2, 2, 3, 3)
    assert len(doc.history.undo_items()) == 1


# ----------------------------------------------------------------------
# alpha_mode reaches the wand's own call site
# ----------------------------------------------------------------------
#
# `make_doc`'s palette carries only one transparent index, which is exactly
# the blind spot `test_fill_tool.py`'s own module docstring warns about: with
# one transparent index premultiplied and straight are indistinguishable. A
# local fixture with two, mirroring that file's `CLEAR_A`/`CLEAR_B`, is what
# it takes to prove `_region_at` actually reads its own tool's option rather
# than, say, a copy-pasted `self.option("match")` that would degrade silently
# to premultiplied for every value that is not "straight".

_ALPHA_CLEAR_A = 4
_ALPHA_CLEAR_B = 5


def _make_two_clear_indices_doc() -> Document:
    entries = np.zeros((8, 4), dtype=np.uint8)
    for index in range(8):
        entries[index] = (index * 30, 255 - index * 20, index * 7, 255)
    entries[_ALPHA_CLEAR_A, 3] = 0
    entries[_ALPHA_CLEAR_B, 3] = 0
    pixels = np.full((SIZE.h, SIZE.w), _ALPHA_CLEAR_A, dtype=np.uint8)
    pixels[:, SIZE.w // 2 :] = _ALPHA_CLEAR_B
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=Palette(entries=entries, trns_length=8),
    )


def test_premultiplied_wand_reaches_across_two_transparent_indices():
    """The default: matches the fill's own decision, from the wand's side."""
    doc = _make_two_clear_indices_doc()
    ctx, _ = context_for(doc)

    click(WandSelectTool(), ctx, 1, 1)
    assert doc.selection.contains(Point(SIZE.w - 1, 1))


def test_straight_wand_does_not_reach_across_two_transparent_indices():
    """The discriminating case, on the tool whose own call site had to be
    wired up separately from the fill's."""
    doc = _make_two_clear_indices_doc()
    ctx, _ = context_for(doc)
    tool = WandSelectTool()
    tool.set_option(ALPHA_MODE_OPTION, ALPHA_MODE_STRAIGHT)

    click(tool, ctx, 1, 1)
    assert not doc.selection.contains(Point(SIZE.w - 1, 1))


# ----------------------------------------------------------------------
# Tolerance and the per-channel limits
# ----------------------------------------------------------------------


def _rgba_doc(pixels) -> Document:
    pixels = np.asarray(pixels, dtype=np.uint8)
    h, w = pixels.shape[:2]
    return Document(
        size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def _red_ramp_and_greys() -> Document:
    """Columns 0..5 a red ramp (dark to light, all hue 0), 6..9 greys, one
    row each so Global and Contiguous agree on which pixels are reachable."""
    row = [(40 * (i + 1), 10 * i, 10 * i, 255) for i in range(6)]
    row += [(v, v, v, 255) for v in (30, 90, 160, 230)]
    return _rgba_doc([row, row])


def test_the_wand_tolerance_defaults_leave_it_exact():
    tool = WandSelectTool()
    assert tool.option(TOLERANCE_OPTION) == 0
    assert tool.option(PER_CHANNEL_OPTION) is False
    assert tool.match_spec().is_exact
    assert [tool.option(name) for name in CHANNEL_LIMIT_OPTIONS] == [10, 100, 100, 0]


def test_a_hue_only_select_takes_the_ramp_and_no_greys():
    """Per-channel at its defaults is "select by hue": every shade of the red
    is in, and no grey is, although `rgb_to_hsv` gives a grey hue 0 as well."""
    doc = _red_ramp_and_greys()
    ctx, _ = context_for(doc)
    tool = WandSelectTool()
    tool.set_option("match", "global")
    tool.set_option(PER_CHANNEL_OPTION, True)
    click(tool, ctx, 2, 0)
    assert selected_cells(doc) == {(x, y) for x in range(6) for y in range(2)}


def test_the_same_click_at_tolerance_zero_takes_one_column():
    doc = _red_ramp_and_greys()
    ctx, _ = context_for(doc)
    tool = WandSelectTool()
    tool.set_option("match", "global")
    click(tool, ctx, 2, 0)
    assert selected_cells(doc) == {(2, 0), (2, 1)}


def test_tolerance_is_measured_from_the_seed_so_a_gradient_cannot_carry_it():
    """Ten steps per column, Tolerance 10 % (26 steps): a seed-relative match
    stops two columns out, where a neighbour-relative one would walk the row."""
    row = [(10 * i, 0, 0, 255) for i in range(20)]
    doc = _rgba_doc([row])
    ctx, _ = context_for(doc)
    tool = WandSelectTool()
    tool.set_option(TOLERANCE_OPTION, 10)
    click(tool, ctx, 0, 0)
    assert selected_cells(doc) == {(0, 0), (1, 0), (2, 0)}


def test_tolerance_keeps_an_antialiased_edge_apart_from_the_body():
    """Same RGB, alpha 255 against 128: alpha takes part in the match."""
    doc = _rgba_doc([[(200, 0, 0, 255), (200, 0, 0, 255), (200, 0, 0, 128)]])
    ctx, _ = context_for(doc)
    tool = WandSelectTool()
    tool.set_option(TOLERANCE_OPTION, 20)
    click(tool, ctx, 0, 0)
    assert selected_cells(doc) == {(0, 0), (1, 0)}


def test_tolerance_on_an_indexed_image_joins_a_duplicate_entry():
    """Index 6 is made a literal duplicate of `BLOB`: apart at 0, together
    at 1 %, which is the indexed amendment working through the tool."""
    doc = make_doc()
    entries = doc.palette.entries.copy()
    entries[6] = entries[BLOB]
    doc.palette = Palette(entries=entries, trns_length=8)
    doc.active_layer.pixels[2:5, 5] = 6
    ctx, _ = context_for(doc)
    tool = WandSelectTool()

    click(tool, ctx, 3, 3)
    assert (5, 3) not in selected_cells(doc)

    tool.set_option(TOLERANCE_OPTION, 1)
    click(tool, ctx, 3, 3)
    assert (5, 3) in selected_cells(doc)


def test_tolerance_and_the_limits_stay_live_whichever_way_per_channel_is_set():
    """The half Per channel leaves unread shows its stored value, live, so it
    can be set before switching; `match_spec` decides what is used."""
    tool = WandSelectTool()
    tool.set_option(TOLERANCE_OPTION, 30)
    tool.set_option(HUE_TOLERANCE_OPTION, 25)
    for per_channel in (False, True):
        tool.set_option(PER_CHANNEL_OPTION, per_channel)
        state = tool.option_state(TOLERANCE_OPTION)
        assert (state.enabled, state.value, state.reason) == (True, 30, "")
        state = tool.option_state(HUE_TOLERANCE_OPTION)
        assert (state.enabled, state.value, state.reason) == (True, 25, "")
        for name in CHANNEL_LIMIT_OPTIONS:
            assert tool.option_state(name).enabled is True, name
        assert tool.option_state(PER_CHANNEL_OPTION).enabled is True


def test_the_match_spec_follows_the_switch():
    tool = WandSelectTool()
    tool.set_option(TOLERANCE_OPTION, 40)
    tool.set_option(SATURATION_TOLERANCE_OPTION, 60)
    assert tool.match_spec() == MatchSpec(tolerance=40)
    tool.set_option(PER_CHANNEL_OPTION, True)
    assert tool.match_spec() == MatchSpec(
        mode=MODE_PER_CHANNEL, hue=10, saturation=60, value=100, alpha=0
    )


#: The wand's tolerance group: (name, label, default, group, tip). Tips come
#: from their constants, so a rewording never reddens this; what it pins is
#: that the wand keeps its own verb and none of the fill's note.
WAND_TOLERANCE_GROUP = (
    ("tolerance", "Tolerance", 0, "tolerance", tolerance_tip("selected")),
    ("per_channel", "Per channel", False, "tolerance", PER_CHANNEL_TIP),
    ("hue_tolerance", "Hue", 10, "tolerance", HUE_TOLERANCE_TIP),
    ("saturation_tolerance", "Saturation", 100, "tolerance", SATURATION_TOLERANCE_TIP),
    ("value_tolerance", "Value", 100, "tolerance", VALUE_TOLERANCE_TIP),
    ("alpha_tolerance", "Alpha", 0, "tolerance", ALPHA_TOLERANCE_TIP),
)


def test_the_wands_schema_is_what_it_was_before_the_group_was_shared():
    """Order, and the group's every field, so sharing the declarations with
    the fill cannot give the wand the fill's verb or note. Revert: give the
    wand the fill's verb."""
    schema = WandSelectTool().options_schema()
    assert [option.name for option in schema] == [
        COMBINE_OPTION, "match", ALPHA_MODE_OPTION, *(row[0] for row in WAND_TOLERANCE_GROUP)
    ]
    group = tuple(
        (option.name, option.label, option.default, option.group, option.tip)
        for option in schema[3:]
    )
    assert group == WAND_TOLERANCE_GROUP
    for option in schema[3:]:
        if option.name != PER_CHANNEL_OPTION:
            assert (option.minimum, option.maximum, option.suffix, option.slider) == (
                0, 100, " %", True
            ), option.name


# ----------------------------------------------------------------------
# Re-tuning the last click
# ----------------------------------------------------------------------
#
# On `_red_ramp_and_greys` from a seed in column 2, the ramp's neighbours sit
# 40 steps away per column, so 16 % (41 steps) takes columns 1..3 and 32 %
# (82 steps) takes 0..4; 1 % (3 steps) adds nothing.

SEED = (2, 0)
THREE_COLUMNS = 16
FIVE_COLUMNS = 32
NO_NEW_PIXEL = 1


def _columns(*xs) -> set[tuple[int, int]]:
    return {(x, y) for x in xs for y in (0, 1)}


def _clicked_ramp(modifiers=0, before=None):
    """A wand click at `SEED` on the ramp at 0 %, after `before(doc, ctx)`."""
    doc = _red_ramp_and_greys()
    ctx, _ = context_for(doc)
    if before is not None:
        before(doc, ctx)
    tool = WandSelectTool()
    click(tool, ctx, *SEED, modifiers)
    return tool, doc, ctx


# Control: passing merge_into=None from rerun_last made it two items; red.
def test_raising_tolerance_after_a_click_widens_it_in_the_same_undo_step():
    tool, doc, ctx = _clicked_ramp()
    assert selected_cells(doc) == _columns(2)

    tool.set_option(TOLERANCE_OPTION, THREE_COLUMNS)
    assert tool.rerun_last(ctx) is True
    assert selected_cells(doc) == _columns(1, 2, 3)
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    assert doc.selection is None


def test_turning_per_channel_on_after_a_click_takes_the_hue_ramp_and_no_greys():
    tool, doc, ctx = _clicked_ramp()
    tool.set_option(PER_CHANNEL_OPTION, True)
    assert tool.rerun_last(ctx) is True
    assert selected_cells(doc) == _columns(*range(6))


# Control: putting the raw Tolerance and Hue options into `_match_inputs`
# made each ignored edit re-run; red.
def test_an_edit_to_the_half_per_channel_leaves_unread_re_runs_nothing():
    """Tolerance and the channel limits stay live whichever way Per channel
    is set, so an edit to the unread half reaches `rerun_last`, which must
    find nothing changed and touch nothing."""
    for per_channel, ignored in (
        (False, HUE_TOLERANCE_OPTION),
        (True, TOLERANCE_OPTION),
    ):
        tool, doc, ctx = _clicked_ramp()
        if per_channel:
            tool.set_option(PER_CHANNEL_OPTION, True)
            assert tool.rerun_last(ctx) is True
        doc.history.mark_clean()
        cells = selected_cells(doc)
        depth = len(doc.history.undo_items())

        tool.set_option(ignored, THREE_COLUMNS)
        assert tool.rerun_last(ctx) is False, ignored
        assert selected_cells(doc) == cells
        assert len(doc.history.undo_items()) == depth
        assert doc.history.is_clean


def test_changing_match_or_alpha_mode_after_a_click_re_runs_it():
    doc = make_doc()
    ctx, _ = context_for(doc)
    tool = WandSelectTool()
    click(tool, ctx, 3, 3)
    assert not doc.selection.contains(Point(12, 9))
    tool.set_option("match", "global")
    assert tool.rerun_last(ctx) is True
    assert doc.selection.contains(Point(12, 9))

    doc = _make_two_clear_indices_doc()
    ctx, _ = context_for(doc)
    click(tool, ctx, 1, 1)
    assert doc.selection.contains(Point(SIZE.w - 1, 1))
    tool.set_option(ALPHA_MODE_OPTION, ALPHA_MODE_STRAIGHT)
    assert tool.rerun_last(ctx) is True
    assert not doc.selection.contains(Point(SIZE.w - 1, 1))


# Control: re-running with `_match_inputs()`, dropping the recorded Shift,
# narrowed the first tolerance re-tune to A; red.
@pytest.mark.parametrize("kind", ["indexed", "rgba"])
def test_a_shift_clicks_re_tunes_stay_global_and_a_match_edit_re_runs_nothing(
    kind, monkeypatch
):
    """Released without Shift: Tolerance and Per channel re-tunes take every
    match, in the click's one undo step. Match edits re-run nothing while the
    click is forced Global. A plain click does re-run on the same edit."""
    from daubed.tools import select as select_module

    doc = islands_doc(kind)
    ctx, _ = islands_ctx(doc)
    tool = WandSelectTool()
    tool.on_press(ctx, *ISLAND_PRESS, MOD_SHIFT)
    tool.on_release(ctx, *ISLAND_PRESS, 0)
    a_b, a_b_c = island_cells(SLOT_A, SLOT_B), island_cells(SLOT_A, SLOT_B, SLOT_C)
    for name, value, region in (
        (TOLERANCE_OPTION, ISLAND_NEAR_PERCENT, a_b_c),
        (TOLERANCE_OPTION, 0, a_b),
        (PER_CHANNEL_OPTION, True, a_b_c),
        (PER_CHANNEL_OPTION, False, a_b),
    ):
        tool.set_option(name, value)
        assert tool.rerun_last(ctx) is True, name
        np.testing.assert_array_equal(_island_selection(doc), region)
    assert len(doc.history.undo_items()) == 1

    real = select_module.matching_pixels
    calls = []

    def counting(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(select_module, "matching_pixels", counting)
    for match in (MATCH_GLOBAL, MATCH_CONTIGUOUS):
        tool.set_option("match", match)
        assert tool.rerun_last(ctx) is False
    assert calls == []
    np.testing.assert_array_equal(_island_selection(doc), a_b)
    doc.history.undo(doc)
    assert doc.selection is None

    doc = islands_doc(kind)
    ctx, _ = islands_ctx(doc)
    click(tool, ctx, *ISLAND_PRESS)
    np.testing.assert_array_equal(_island_selection(doc), island_cells(SLOT_A))
    tool.set_option("match", MATCH_GLOBAL)
    assert tool.rerun_last(ctx) is True
    np.testing.assert_array_equal(_island_selection(doc), a_b)


def test_a_shift_clicks_re_tune_samples_its_own_layer_and_a_save_splits_the_step():
    doc = islands_doc("indexed", layers=2)
    doc.layers[1].pixels[:] = ISLAND_NEAR
    ctx, _ = islands_ctx(doc)
    tool = WandSelectTool()
    click(tool, ctx, *ISLAND_PRESS, MOD_SHIFT)
    doc.history.mark_clean()
    saved = doc.selection
    doc.active_index = 1

    tool.set_option(TOLERANCE_OPTION, ISLAND_NEAR_PERCENT)
    assert tool.rerun_last(ctx) is True
    np.testing.assert_array_equal(
        _island_selection(doc), island_cells(SLOT_A, SLOT_B, SLOT_C)
    )
    assert len(doc.history.undo_items()) == 2
    doc.history.undo(doc)
    assert doc.history.is_clean and doc.selection == saved
    doc.history.undo(doc)
    assert doc.selection is None


def _select_greys_8_and_9(doc, ctx) -> None:
    drag(RectSelectTool(), ctx, [(8, 0), (9, 1)])


# Control: combining under the strip's mode instead lost the rectangle; red.
def test_a_re_run_keeps_the_mode_its_press_latched():
    """A Ctrl-click with the strip on Replace: the re-run still adds."""
    tool, doc, ctx = _clicked_ramp(MOD_CTRL, before=_select_greys_8_and_9)
    assert selected_cells(doc) == _columns(2, 8, 9)

    tool.set_option(TOLERANCE_OPTION, THREE_COLUMNS)
    assert tool.rerun_last(ctx) is True
    assert selected_cells(doc) == _columns(1, 2, 3, 8, 9)


# Control: deleting the inputs comparison made both calls flood; red.
def test_neither_a_mode_change_nor_unchanged_inputs_floods(monkeypatch):
    from daubed.tools import select as select_module

    tool, doc, ctx = _clicked_ramp()
    real = select_module.matching_pixels
    calls = []

    def counting(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(select_module, "matching_pixels", counting)
    tool.set_option(COMBINE_OPTION, SelectionMode.UNION.value)
    assert tool.rerun_last(ctx) is False
    tool.set_option(TOLERANCE_OPTION, 0)
    assert tool.rerun_last(ctx) is False
    assert calls == []


def _press_again(tool, doc, ctx):
    tool.on_press(ctx, *SEED)


def _undo(tool, doc, ctx):
    doc.history.undo(doc)


def _select_elsewhere(tool, doc, ctx):
    from daubed.core.history import commands

    commands.set_selection(doc, Selection.from_rect(Rect(8, 0, 2, 2)))


def _stand_down(tool, doc, ctx):
    tool.stand_down(ctx)


def _swap_and_return(tool, doc, ctx):
    tool.forget_step_history()


def _deselect_then_undo(tool, doc, ctx):
    from daubed.core.history import commands

    commands.set_selection(doc, None, description="Deselect")
    doc.history.undo(doc)


# Control: dropping `not can_redo` from `is_current` re-ran deselect-undo; red.
@pytest.mark.parametrize(
    "ending",
    [
        _press_again,
        _undo,
        _select_elsewhere,
        _stand_down,
        _swap_and_return,
        _deselect_then_undo,
    ],
    ids=lambda ending: ending.__name__.strip("_"),
)
def test_each_way_the_re_tune_window_ends_leaves_the_selection_alone(ending):
    tool, doc, ctx = _clicked_ramp()
    ending(tool, doc, ctx)
    selection = doc.selection
    items = doc.history.undo_items()

    tool.set_option(TOLERANCE_OPTION, THREE_COLUMNS)
    # A fresh context for the same document: the swap-and-return case.
    assert tool.rerun_last(context_for(doc)[0]) is False
    assert doc.selection is selection
    assert doc.history.undo_items() == items
    tool.on_release(ctx, *SEED)


def test_undo_then_redo_reopens_the_re_tune_window():
    """Consistent rather than accidental: the document holds the click's
    result again and nothing is left to redo."""
    tool, doc, ctx = _clicked_ramp()
    doc.history.undo(doc)
    doc.history.redo(doc)

    tool.set_option(TOLERANCE_OPTION, THREE_COLUMNS)
    assert tool.rerun_last(ctx) is True
    assert selected_cells(doc) == _columns(1, 2, 3)
    assert len(doc.history.undo_items()) == 1


def _select_columns_1_to_3(doc, ctx) -> None:
    drag(RectSelectTool(), ctx, [(1, 0), (3, 1)])


def test_an_add_click_that_recorded_nothing_pushes_on_its_first_re_run():
    """Then a re-run back to what it added to drops that item again."""
    tool, doc, ctx = _clicked_ramp(MOD_CTRL, before=_select_columns_1_to_3)
    assert len(doc.history.undo_items()) == 1

    tool.set_option(TOLERANCE_OPTION, FIVE_COLUMNS)
    assert tool.rerun_last(ctx) is True
    assert selected_cells(doc) == _columns(0, 1, 2, 3, 4)
    assert len(doc.history.undo_items()) == 2

    tool.set_option(TOLERANCE_OPTION, THREE_COLUMNS)
    assert tool.rerun_last(ctx) is True
    assert selected_cells(doc) == _columns(1, 2, 3)
    assert len(doc.history.undo_items()) == 1


def test_a_replace_click_re_run_back_to_its_old_selection_drops_its_item():
    def select_column_2(doc, ctx):
        drag(RectSelectTool(), ctx, [(2, 0), (2, 1)])

    doc = _red_ramp_and_greys()
    ctx, _ = context_for(doc)
    select_column_2(doc, ctx)
    tool = WandSelectTool()
    tool.set_option(TOLERANCE_OPTION, THREE_COLUMNS)
    click(tool, ctx, *SEED)
    assert len(doc.history.undo_items()) == 2

    tool.set_option(TOLERANCE_OPTION, 0)
    assert tool.rerun_last(ctx) is True
    assert selected_cells(doc) == _columns(2)
    assert len(doc.history.undo_items()) == 1


def test_a_re_run_after_a_save_is_its_own_step_so_undo_finds_the_saved_state():
    tool, doc, ctx = _clicked_ramp()
    doc.history.mark_clean()

    tool.set_option(TOLERANCE_OPTION, THREE_COLUMNS)
    assert tool.rerun_last(ctx) is True
    assert len(doc.history.undo_items()) == 2
    doc.history.undo(doc)
    assert doc.history.is_clean
    assert selected_cells(doc) == _columns(2)
    doc.history.undo(doc)
    assert doc.selection is None


# Control: keeping the computed selection, not the document's, made the
# second call decline; red.
def test_a_re_run_that_changed_nothing_leaves_the_window_open():
    tool, doc, ctx = _clicked_ramp()
    tool.set_option(TOLERANCE_OPTION, NO_NEW_PIXEL)
    assert tool.rerun_last(ctx) is False

    tool.set_option(TOLERANCE_OPTION, THREE_COLUMNS)
    assert tool.rerun_last(ctx) is True
    assert selected_cells(doc) == _columns(1, 2, 3)
    assert len(doc.history.undo_items()) == 1


def test_the_press_measures_the_re_run_cost_and_a_skipped_flood_keeps_it():
    tool, doc, ctx = _clicked_ramp()
    cost = tool.rerun_cost_ms
    assert cost > 0
    assert tool.rerun_last(ctx) is False
    assert tool.rerun_cost_ms == cost


# ----------------------------------------------------------------------
# Combine modes: the strip control
# ----------------------------------------------------------------------


TOOL_CLASSES_UNDER_TEST = [
    RectSelectTool,
    EllipseSelectTool,
    LassoSelectTool,
    WandSelectTool,
]


@pytest.mark.parametrize("builder", TOOL_CLASSES_UNDER_TEST)
def test_every_selection_tool_offers_the_combine_control(builder):
    names = [option.name for option in builder().options_schema()]
    assert COMBINE_OPTION in names


def test_the_combine_mode_is_shared_across_the_four_tools():
    """A rectangle set to Union while the lasso is on Replace is a state
    nobody wants and the strip cannot show."""
    rect, lasso = RectSelectTool(), LassoSelectTool()
    rect.set_option(COMBINE_OPTION, SelectionMode.SUBTRACT.value)
    assert lasso.option(COMBINE_OPTION) == SelectionMode.SUBTRACT.value
    assert WandSelectTool().option(COMBINE_OPTION) == SelectionMode.SUBTRACT.value


@pytest.mark.parametrize("builder", TOOL_CLASSES_UNDER_TEST)
def test_the_combine_mode_is_not_among_the_options_that_get_stored(builder):
    """`options` is what the window persists, so a shared value appearing
    there would be four copies of one truth in the settings file, and the
    one that got restored last would win at startup."""
    tool = builder()
    tool.set_option(COMBINE_OPTION, SelectionMode.UNION.value)
    assert COMBINE_OPTION not in tool.options


def test_the_wands_own_option_is_stored_normally():
    """The counterpart, so the exclusion above is specific rather than a whole
    class of options quietly going missing."""
    tool = WandSelectTool()
    tool.set_option("match", "global")
    assert tool.options["match"] == "global"


def test_an_unknown_combine_value_falls_back_to_the_default():
    tool = RectSelectTool()
    tool.set_option(COMBINE_OPTION, "sideways")
    assert tool.option(COMBINE_OPTION) == SelectionMode.REPLACE.value


def test_the_strip_mode_governs_a_gesture_with_no_modifier_held():
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(RectSelectTool(), ctx, [(2, 2), (6, 6)])

    tool = RectSelectTool()
    tool.set_option(COMBINE_OPTION, SelectionMode.UNION.value)
    drag(tool, ctx, [(8, 2), (12, 6)])

    assert doc.selection.contains(Point(3, 3))
    assert doc.selection.contains(Point(9, 3))


# ----------------------------------------------------------------------
# Combine modes: the modifiers
# ----------------------------------------------------------------------


def select_base(doc, ctx) -> None:
    drag(RectSelectTool(), ctx, [(2, 2), (9, 9)])


def test_ctrl_adds_to_the_selection():
    doc = make_doc()
    ctx, _ = context_for(doc)
    select_base(doc, ctx)
    drag(RectSelectTool(), ctx, [(11, 2), (14, 5)], modifiers=MOD_CTRL)

    assert doc.selection.contains(Point(3, 3))
    assert doc.selection.contains(Point(12, 3))
    assert not doc.selection.contains(Point(12, 8))


def test_alt_subtracts_from_the_selection():
    doc = make_doc()
    ctx, _ = context_for(doc)
    select_base(doc, ctx)
    drag(RectSelectTool(), ctx, [(2, 2), (5, 9)], modifiers=MOD_ALT)

    assert not doc.selection.contains(Point(3, 3))
    assert doc.selection.contains(Point(8, 3))


def test_ctrl_and_alt_together_intersect():
    doc = make_doc()
    ctx, _ = context_for(doc)
    select_base(doc, ctx)
    drag(RectSelectTool(), ctx, [(6, 6), (14, 11)], modifiers=MOD_CTRL | MOD_ALT)

    assert doc.selection.bounds == Rect(6, 6, 4, 4)
    assert not doc.selection.contains(Point(3, 3))
    assert not doc.selection.contains(Point(12, 10))


def test_the_modifier_is_read_at_press_and_governs_the_whole_gesture():
    """Releasing Ctrl halfway through a drag must not change what the release
    commits: the hand left that decision behind when the button went down."""
    doc = make_doc()
    ctx, _ = context_for(doc)
    select_base(doc, ctx)

    tool = RectSelectTool()
    tool.on_press(ctx, 11, 2, MOD_CTRL)
    tool.on_move(ctx, 13, 4, 0)
    tool.on_release(ctx, 14, 5, 0)

    assert doc.selection.contains(Point(3, 3)), "the union survived the release"


def test_a_modifier_does_not_write_back_to_the_strip():
    """It overrides for one gesture. A control that silently changed itself
    because of how the last drag was held would be a second place the mode
    lives."""
    doc = make_doc()
    ctx, _ = context_for(doc)
    tool = RectSelectTool()
    drag(tool, ctx, [(2, 2), (6, 6)], modifiers=MOD_CTRL)
    assert tool.option(COMBINE_OPTION) == SelectionMode.REPLACE.value


def test_shift_alone_does_not_change_the_combine_mode():
    """Shift constrains the shape; it is not one of the three combine keys."""
    doc = make_doc()
    ctx, _ = context_for(doc)
    select_base(doc, ctx)
    drag(RectSelectTool(), ctx, [(11, 2), (14, 5)], modifiers=SHIFT_DEFAULT)
    assert not doc.selection.contains(Point(3, 3)), "Shift still replaces"


#: `(modifiers, strip Mode, the mode the gesture combines under)`.
SHIFT_COMBINES = [
    (MOD_SHIFT, SelectionMode.REPLACE, SelectionMode.REPLACE),
    (MOD_SHIFT | MOD_CTRL, SelectionMode.REPLACE, SelectionMode.UNION),
    (MOD_SHIFT | MOD_ALT, SelectionMode.REPLACE, SelectionMode.SUBTRACT),
    (MOD_SHIFT | MOD_CTRL | MOD_ALT, SelectionMode.REPLACE, SelectionMode.INTERSECT),
    (MOD_SHIFT, SelectionMode.UNION, SelectionMode.UNION),
    (MOD_SHIFT, SelectionMode.SUBTRACT, SelectionMode.SUBTRACT),
    (MOD_SHIFT, SelectionMode.INTERSECT, SelectionMode.INTERSECT),
    (MOD_SHIFT | MOD_ALT, SelectionMode.UNION, SelectionMode.SUBTRACT),
]


# Control: making a Shift wand click combine under Replace, ignoring Ctrl,
# Alt and the strip, lost the base everywhere but the first case; red.
@pytest.mark.parametrize("modifiers, strip, mode", SHIFT_COMBINES)
def test_a_shift_wand_click_combines_by_ctrl_alt_and_the_strip(modifiers, strip, mode):
    """A base over the left half holds A but not B, so each mode gives a
    different answer, computed here from plain masks. The strip keeps its
    value, and one undo returns to the base."""
    doc = islands_doc("indexed")
    base = island_cells(Rect(0, 0, 10, ISLANDS_SIZE.h))
    doc.selection = Selection.from_rect(Rect(0, 0, 10, ISLANDS_SIZE.h))
    ctx, _ = islands_ctx(doc)
    tool = WandSelectTool()
    tool.set_option(COMBINE_OPTION, strip.value)
    click(tool, ctx, *ISLAND_PRESS, modifiers)

    found = island_cells(SLOT_A, SLOT_B)
    expected = {
        SelectionMode.REPLACE: found,
        SelectionMode.UNION: base | found,
        SelectionMode.SUBTRACT: base & ~found,
        SelectionMode.INTERSECT: base & found,
    }[mode]
    np.testing.assert_array_equal(_island_selection(doc), expected)
    assert tool.option(COMBINE_OPTION) == strip.value
    doc.history.undo(doc)
    np.testing.assert_array_equal(_island_selection(doc), base)


def test_shift_keeps_the_rectangle_square_and_the_lasso_geometric():
    """The shape tools' Shift is unchanged, on the islands too: a square
    that reaches no island beyond it, and a lasso that Shift does not touch."""
    doc = islands_doc("indexed")
    ctx, _ = islands_ctx(doc)
    drag(RectSelectTool(), ctx, [(1, 1), (6, 3)], modifiers=SHIFT_DEFAULT)
    assert doc.selection.bounds == Rect(1, 1, 6, 6)

    points = [(1, 1), (6, 1), (6, 6), (1, 6)]
    drag(LassoSelectTool(), ctx, points)
    plain = doc.selection
    drag(LassoSelectTool(), ctx, points, modifiers=SHIFT_DEFAULT)
    assert doc.selection == plain


@pytest.mark.parametrize("modifiers", [MOD_CTRL, MOD_ALT, MOD_CTRL | MOD_ALT])
def test_an_empty_gesture_in_a_combine_mode_is_a_no_op_not_a_clear(modifiers):
    """Unioning nothing must not throw the selection away. The click-clears
    rule belongs to Replace alone."""
    doc = make_doc()
    ctx, _ = context_for(doc)
    select_base(doc, ctx)
    before = doc.selection

    tool = RectSelectTool()
    tool.on_press(ctx, 13, 11, modifiers)
    tool.on_release(ctx, 13, 11, modifiers)

    assert doc.selection == before
    assert doc.history.undo_description != "Deselect"


def test_subtracting_everything_leaves_no_selection_rather_than_an_empty_one():
    """`Selection(Rect(0, 0, 0, 0))` is not a state the rest of the program
    expects: Deselect's enabled state and the paint tools' fast path are both
    the None branch."""
    doc = make_doc()
    ctx, _ = context_for(doc)
    select_base(doc, ctx)
    drag(RectSelectTool(), ctx, [(0, 0), (15, 11)], modifiers=MOD_ALT)
    assert doc.selection is None


def test_subtracting_with_nothing_selected_selects_nothing():
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(RectSelectTool(), ctx, [(2, 2), (6, 6)], modifiers=MOD_ALT)
    assert doc.selection is None


def test_three_combine_gestures_each_undo_one_step():
    """The parametric tier under the first real pressure 6a's "a selection is
    undoable document state" decision has had."""
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(RectSelectTool(), ctx, [(2, 2), (6, 6)])
    first = selected_cells(doc)
    drag(RectSelectTool(), ctx, [(8, 2), (12, 6)], modifiers=MOD_CTRL)
    second = selected_cells(doc)
    drag(RectSelectTool(), ctx, [(4, 4), (10, 6)], modifiers=MOD_ALT)
    third = selected_cells(doc)

    assert first != second != third
    doc.history.undo(doc)
    assert selected_cells(doc) == second
    doc.history.undo(doc)
    assert selected_cells(doc) == first
    doc.history.undo(doc)
    assert doc.selection is None


# ----------------------------------------------------------------------
# Protocol
# ----------------------------------------------------------------------


@pytest.mark.parametrize("builder", TOOL_CLASSES_UNDER_TEST)
def test_no_selection_tool_is_live(builder):
    """A band commits on release like any other stroke; it is the result that
    persists. Pinned so this stays a decision rather than an oversight, see
    the module docstring in `tools/select.py` for why Paint.NET's
    live wand does not apply here."""
    assert builder.is_live is False


@pytest.mark.parametrize("builder", TOOL_CLASSES_UNDER_TEST)
def test_a_cancel_keeps_the_selection_that_was_already_there(builder):
    """The canvas cancels a stroke on focus loss as well as on Escape, so
    alt-tabbing away mid-drag must not destroy what was already selected.
    The wand included: its press holds the region until the release too."""
    doc = make_doc()
    ctx, _ = context_for(doc)
    select_base(doc, ctx)
    committed = doc.selection

    tool = builder()
    tool.on_press(ctx, 11, 2)
    tool.on_cancel(ctx)
    assert doc.selection == committed


def test_a_cancelled_wand_press_records_nothing_even_when_released():
    """**Named control.** Press, cancel, release: the release after a cancel
    must not land the region the cancel dropped."""
    doc = make_doc()
    ctx, preview = context_for(doc)
    select_base(doc, ctx)
    committed = doc.selection
    items = len(doc.history.undo_items())

    tool = WandSelectTool()
    tool.on_press(ctx, 3, 3)
    tool.on_cancel(ctx)
    tool.on_release(ctx, 3, 3)
    assert doc.selection == committed
    assert len(doc.history.undo_items()) == items
    assert preview.last is None


def test_a_wand_press_holds_its_region_uncommitted_until_the_release():
    """**Named control.** Shown through the band preview, recorded by nothing
    until the release, which records it once."""
    doc = make_doc()
    ctx, preview = context_for(doc)
    tool = WandSelectTool()

    tool.on_press(ctx, 3, 3)
    assert doc.selection is None
    assert not doc.history.can_undo
    assert preview.last.bounds == Rect(2, 2, 3, 3)

    tool.on_release(ctx, 3, 3)
    assert preview.last is None
    assert doc.selection.bounds == Rect(2, 2, 3, 3)
    assert len(doc.history.undo_items()) == 1


@pytest.mark.parametrize(
    ("modifiers", "x", "y", "inside", "outside"),
    [
        # Replace: the blob alone, the base rect gone.
        (0, 12, 9, {(12, 9), (11, 8)}, {(3, 3), (7, 7)}),
        # Add: the far blob joins the base rect.
        (MOD_CTRL, 12, 9, {(12, 9), (3, 3), (7, 7)}, {(12, 3)}),
        # Subtract: the near blob leaves the base rect.
        (MOD_ALT, 3, 3, {(7, 7), (2, 8)}, {(3, 3), (2, 2)}),
    ],
)
def test_a_wand_click_lands_what_a_press_used_to_under_each_mode(
    modifiers, x, y, inside, outside
):
    """**Named control.** The region the press sampled, combined under the
    press's mode, in exactly one history item: what commit-on-press gave."""
    doc = make_doc()
    ctx, _ = context_for(doc)
    select_base(doc, ctx)
    items = len(doc.history.undo_items())

    tool = WandSelectTool()
    tool.on_press(ctx, x, y, modifiers)
    tool.on_release(ctx, x, y, 0)
    cells = selected_cells(doc)
    assert inside <= cells
    assert not (outside & cells)
    assert len(doc.history.undo_items()) == items + 1


def test_a_cancelled_lasso_does_not_carry_its_points_into_the_next_gesture():
    doc = make_doc()
    ctx, _ = context_for(doc)
    tool = LassoSelectTool()
    tool.on_press(ctx, 2, 2)
    tool.on_move(ctx, 12, 2)
    tool.on_move(ctx, 12, 10)
    tool.on_cancel(ctx)

    drag(tool, ctx, [(13, 10), (13, 10)])
    assert doc.selection is None, "the abandoned triangle did not come back"


@pytest.mark.parametrize("builder", TOOL_CLASSES_UNDER_TEST)
def test_every_selection_tool_commits_something_that_validates(builder):
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(builder(), ctx, [(-6, -6), (30, 30)])
    doc.validate()


# ----------------------------------------------------------------------
# The machinery 6b built, on a mask for the first time
#
# Cut, Copy, Paste, Move and the paint tools' clipping were all built against
# a selection that could only ever be a rectangle, and written to handle a
# mask that did not yet exist. This is the first build that can actually make
# one, so these are the tests that turn "should work" into "does", driven
# through a real lasso rather than a hand-built mask, since a hand-built one
# is the same guess the implementation already made.
# ----------------------------------------------------------------------


def lasso_a_triangle(doc, ctx) -> None:
    drag(LassoSelectTool(), ctx, [(2, 2), (10, 2), (10, 10)])


def test_copy_takes_the_masked_pixels_and_not_the_bounding_box():
    from daubed.core import clipboard

    doc = make_doc()
    ctx, _ = context_for(doc)
    lasso_a_triangle(doc, ctx)

    block = clipboard.lift(doc, doc.selection)
    assert block.mask is not None, "a lasso's block carries its shape"
    assert block.mask.shape == (block.rect.h, block.rect.w)
    # The corner the triangle excludes is inside the block's rectangle and
    # outside its mask, which is the whole point of the block having one.
    assert not block.mask[block.rect.h - 1, 0]


def test_cut_erases_the_shape_and_leaves_the_rest_of_the_box_alone():
    from daubed.core import clipboard

    doc = make_doc()
    ctx, _ = context_for(doc)
    lasso_a_triangle(doc, ctx)
    layer = doc.active_layer
    before = layer.pixels.copy()

    block = clipboard.lift(doc, doc.selection)
    clipboard.erase(layer, block, clipboard.empty_value(doc))

    assert layer.pixels[8, 9] != before[8, 9], "inside the triangle: erased"
    assert layer.pixels[8, 3] == before[8, 3], "in the box, outside it: kept"


def test_paste_lands_only_the_masked_pixels():
    from daubed.core import clipboard

    source = make_doc()
    ctx, _ = context_for(source)
    lasso_a_triangle(source, ctx)
    block = clipboard.lift(source, source.selection)

    target = make_doc()
    target.active_layer.pixels[...] = FAR_BLOB
    clipboard.stamp(target.active_layer, block)

    pixels = target.active_layer.pixels
    assert pixels[8, 9] != FAR_BLOB, "inside the shape: landed"
    assert pixels[8, 3] == FAR_BLOB, "outside it, inside the box: untouched"


def test_a_selection_rebuilt_from_a_masked_block_keeps_the_shape():
    """The round trip a Paste does: block back to selection, so what lands is
    what stays selected."""
    from daubed.core import clipboard

    doc = make_doc()
    ctx, _ = context_for(doc)
    lasso_a_triangle(doc, ctx)
    original = doc.selection

    block = clipboard.lift(doc, original)
    rebuilt = clipboard.selection_for(block, doc)
    assert rebuilt.to_mask(doc.size).sum() == original.to_mask(doc.size).sum()
    assert rebuilt.contains(Point(9, 8))
    assert not rebuilt.contains(Point(3, 8))


def test_moving_a_lasso_selection_carries_the_shape_not_the_box():
    from daubed.tools.move import MoveTool

    doc = make_doc()
    ctx, _ = context_for(doc)
    lasso_a_triangle(doc, ctx)
    before = doc.active_layer.pixels.copy()

    move = MoveTool()
    move.on_press(ctx, 9, 8)
    move.on_move(ctx, 8, 8)
    move.on_release(ctx, 8, 8)
    move.commit(ctx)

    pixels = doc.active_layer.pixels
    assert not np.array_equal(pixels, before), "the piece moved"
    assert pixels[8, 3] == before[8, 3], "outside the shape: never touched"
    doc.validate()


@pytest.mark.parametrize("reference", ["pencil", "hard-stroke"])
def test_a_hard_stroke_is_clipped_to_a_lasso_shape(reference):
    from daubed.tools.pencil import PencilTool
    from tests.hard_stroke_reference import HardStrokeReference

    doc = make_doc()
    ctx, _ = context_for(doc)
    ctx.palette_index = FAR_BLOB
    lasso_a_triangle(doc, ctx)

    tool = PencilTool() if reference == "pencil" else HardStrokeReference()
    if reference == "pencil":
        tool.on_press(ctx, 3, 7)
        tool.on_move(ctx, 8, 7)
    else:
        tool.set_option("size", 13)
        tool.on_press(ctx, 8, 7)
    tool.on_release(ctx, 8, 7)

    pixels = doc.active_layer.pixels
    assert pixels[7, 8] == FAR_BLOB, "inside the shape: painted"
    assert pixels[7, 3] != FAR_BLOB, "outside the shape but within the stroke: clipped"


def test_the_fill_cannot_escape_a_lasso_shape():
    from daubed.tools.fill import FillTool

    doc = make_doc()
    ctx, _ = context_for(doc)
    ctx.palette_index = FAR_BLOB
    lasso_a_triangle(doc, ctx)

    FillTool().on_press(ctx, 9, 8)

    pixels = doc.active_layer.pixels
    assert pixels[8, 9] == FAR_BLOB, "the seeded region filled"
    assert pixels[8, 3] != FAR_BLOB, "the background outside the shape did not"
