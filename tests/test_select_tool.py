"""The rectangle select tool.

Qt-free like the tool it tests, so press/move/release are driven directly. The
three things worth guarding are the ones a look at a running window would not
settle either way: that a band mid-drag never reaches the document, that a
cancel keeps the committed selection while dropping the band, and that a whole
gesture costs exactly one undo step.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.tools.base import MOD_DRAGGED, ToolContext
from daubed.tools.select import RectSelectTool

SIZE = Size(10, 8)


def make_doc() -> Document:
    entries = np.zeros((4, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[0, 3] = 0
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((SIZE.h, SIZE.w), dtype=np.uint8))],
        palette=Palette(entries=entries, trns_length=4),
    )


class PreviewRecorder:
    """Stands in for the canvas overlay."""

    def __init__(self) -> None:
        self.shown: list[object] = []

    def __call__(self, selection, *, hide_existing=False) -> None:
        self.shown.append(selection)

    @property
    def last(self):
        return self.shown[-1] if self.shown else None


def context_for(doc: Document) -> tuple[ToolContext, PreviewRecorder]:
    preview = PreviewRecorder()
    return (
        ToolContext(document=doc, show_selection_preview=preview),
        preview,
    )


def drag(tool, ctx, points, modifiers=0) -> None:
    tool.on_press(ctx, *points[0])
    for point in points[1:]:
        tool.on_move(ctx, *point, modifiers)
    tool.on_release(ctx, *points[-1], modifiers)


# ----------------------------------------------------------------------
# What a completed drag selects
# ----------------------------------------------------------------------


def test_a_drag_selects_the_rectangle_between_its_two_pixels_inclusive():
    """Inclusive because the endpoints are pixels, not corners: dragging from
    one pixel to the one beside it selects both."""
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(RectSelectTool(), ctx, [(2, 1), (5, 4)])
    assert doc.selection == Selection.from_rect(Rect(2, 1, 4, 4))


@pytest.mark.parametrize(
    "points",
    [
        [(5, 4), (2, 1)],  # up and left
        [(2, 4), (5, 1)],  # up and right
        [(5, 1), (2, 4)],  # down and left
    ],
)
def test_dragging_in_any_direction_gives_the_same_rectangle(points):
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(RectSelectTool(), ctx, points)
    assert doc.selection == Selection.from_rect(Rect(2, 1, 4, 4))


def test_a_drag_starting_in_the_overscroll_margin_clips_into_the_document():
    """Negative coordinates are an ordinary gesture (the canvas has an
    overscroll margin), so they clamp rather than raise or select nothing."""
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(RectSelectTool(), ctx, [(-4, -3), (3, 2)])
    assert doc.selection == Selection.from_rect(Rect(0, 0, 4, 3))


def test_a_drag_running_off_the_far_edge_clips_to_the_document():
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(RectSelectTool(), ctx, [(6, 5), (40, 40)])
    assert doc.selection == Selection.from_rect(Rect(6, 5, SIZE.w - 6, SIZE.h - 5))


def test_the_committed_selection_passes_validation():
    """The document's invariant is that a selection lies inside it, and this
    tool is the only thing that makes one from user input."""
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(RectSelectTool(), ctx, [(-5, -5), (50, 50)])
    doc.validate()


# ----------------------------------------------------------------------
# The click gesture
# ----------------------------------------------------------------------


def test_a_click_clears_an_existing_selection():
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(RectSelectTool(), ctx, [(2, 1), (5, 4)])

    tool = RectSelectTool()
    tool.on_press(ctx, 7, 6)
    tool.on_release(ctx, 7, 6)
    assert doc.selection is None


def test_a_click_deselect_is_labelled_as_one_in_the_undo_stack():
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(RectSelectTool(), ctx, [(2, 1), (5, 4)])
    tool = RectSelectTool()
    tool.on_press(ctx, 7, 6)
    tool.on_release(ctx, 7, 6)
    assert doc.history.undo_description == "Deselect"


def test_a_click_with_nothing_selected_records_nothing():
    doc = make_doc()
    ctx, _ = context_for(doc)
    tool = RectSelectTool()
    tool.on_press(ctx, 3, 3)
    tool.on_release(ctx, 3, 3)
    assert doc.selection is None
    assert not doc.history.can_undo


@pytest.mark.parametrize("modifiers", [0, MOD_DRAGGED])
def test_a_drag_that_clips_away_entirely_clears_the_selection(modifiers):
    """Wholly outside the document is the same outcome as a click: there is
    nothing to select, and leaving the old selection in place would make the
    gesture look like it was ignored."""
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(RectSelectTool(), ctx, [(2, 1), (5, 4)])
    drag(RectSelectTool(), ctx, [(-30, -30), (-20, -20)], modifiers)
    assert doc.selection is None


def test_a_drag_clipping_to_the_corner_pixel_selects_it():
    doc = make_doc()
    ctx, preview = context_for(doc)
    drag(RectSelectTool(), ctx, [(-4, -3), (0, 0)], MOD_DRAGGED)
    assert doc.selection == Selection.from_rect(Rect(0, 0, 1, 1))
    assert preview.shown[-2] == doc.selection


# ----------------------------------------------------------------------
# The preview never reaches the document
# ----------------------------------------------------------------------


def test_the_band_is_previewed_during_the_drag_and_not_committed():
    """The property the callback exists for. A preview written into the
    document would be an unrecorded edit, and one per mouse-move at that."""
    doc = make_doc()
    ctx, preview = context_for(doc)
    tool = RectSelectTool()
    tool.on_press(ctx, 2, 1)
    tool.on_move(ctx, 4, 3)

    assert preview.last == Selection.from_rect(Rect(2, 1, 3, 3))
    assert doc.selection is None
    assert not doc.history.can_undo


def test_the_preview_is_cleared_on_release():
    doc = make_doc()
    ctx, preview = context_for(doc)
    drag(RectSelectTool(), ctx, [(2, 1), (5, 4)])
    assert preview.last is None


def test_a_whole_gesture_costs_exactly_one_undo_step():
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(RectSelectTool(), ctx, [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5)])
    assert len(doc.history.undo_items()) == 1


# ----------------------------------------------------------------------
# Cancel: distinct from deselect
# ----------------------------------------------------------------------


def test_cancelling_a_drag_keeps_the_selection_that_was_already_there():
    """The canvas cancels a stroke on focus loss as well as on Escape, so
    alt-tabbing away mid-drag must not destroy what was already selected."""
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(RectSelectTool(), ctx, [(2, 1), (5, 4)])
    committed = doc.selection

    tool = RectSelectTool()
    tool.on_press(ctx, 7, 6)
    tool.on_move(ctx, 9, 7)
    tool.on_cancel(ctx)

    assert doc.selection == committed


def test_cancelling_a_drag_drops_the_band():
    doc = make_doc()
    ctx, preview = context_for(doc)
    tool = RectSelectTool()
    tool.on_press(ctx, 2, 1)
    tool.on_move(ctx, 5, 4)
    tool.on_cancel(ctx)
    assert preview.last is None


def test_a_release_after_a_cancel_does_nothing():
    """The canvas can deliver one: Escape mid-drag cancels, and the button
    still comes up afterwards."""
    doc = make_doc()
    ctx, _ = context_for(doc)
    tool = RectSelectTool()
    tool.on_press(ctx, 2, 1)
    tool.on_cancel(ctx)
    tool.on_release(ctx, 5, 4)
    assert doc.selection is None
    assert not doc.history.can_undo


def test_a_move_without_a_press_is_ignored():
    doc = make_doc()
    ctx, preview = context_for(doc)
    RectSelectTool().on_move(ctx, 4, 4)
    assert preview.shown == []


# ----------------------------------------------------------------------
# Undo
# ----------------------------------------------------------------------


def test_undo_walks_back_through_two_selections():
    doc = make_doc()
    ctx, _ = context_for(doc)
    drag(RectSelectTool(), ctx, [(1, 1), (3, 3)])
    first = doc.selection
    drag(RectSelectTool(), ctx, [(5, 4), (8, 6)])

    doc.history.undo(doc)
    assert doc.selection == first
    doc.history.undo(doc)
    assert doc.selection is None


def test_the_tool_is_not_live():
    """A band commits on release like any other stroke; it is the result that
    persists, not the stroke. Pinned so `is_live` staying false is a decision
    rather than something nobody got round to."""
    assert RectSelectTool.is_live is False
