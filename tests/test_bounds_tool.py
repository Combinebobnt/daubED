"""The Move Selection Bounds tool: the outline moves and the pixels do not.

Qt-free like the tool, so press/move/release are driven directly. What is worth
guarding is almost all of it invisible in a running window until it is wrong:
that not one pixel is written, that the frame is up before any press so the
arrow keys work, that a commit with nothing changed leaves the undo stack alone,
and above all that a region dragged wholly off the canvas *keeps* the selection
rather than silently deselecting: the one failure here that destroys something
the user cannot get back with an undo.

**Bounds-and-clipping cases get their own tests rather than one combined one.**
A region whose bounding box still overlaps the document while none of its
selected cells do is a real state once rotation lands, and it is the state where
"guard on the bbox" and "guard on the clipped result" first disagree.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.render.viewport import ZOOM_STEPS
from daubed.tools.base import ToolContext
from daubed.tools.select_bounds import MoveBoundsTool

SIZE = Size(10, 8)
PATCH = Rect(2, 2, 3, 3)


def make_palette() -> Palette:
    entries = np.zeros((4, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[0] = (10, 20, 30, 255)
    entries[1] = (200, 30, 30, 255)
    # Index 2 rather than 0, matching tests/test_move_tool.py: a transparent
    # index at 0 makes a zero fill accidentally correct. Nothing here fills
    # anything, which is exactly the claim, so the trap stays worth avoiding.
    entries[2] = (0, 0, 0, 0)
    entries[3] = (30, 30, 200, 255)
    return Palette(entries=entries, trns_length=4)


def make_doc(selection: Selection | None = Selection.from_rect(PATCH)) -> Document:
    pixels = np.zeros((SIZE.h, SIZE.w), dtype=np.uint8)
    pixels[PATCH.slices()] = 1
    doc = Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Base")],
        palette=make_palette(),
    )
    doc.selection = selection
    return doc


class Recorder:
    def __init__(self) -> None:
        self.shown: list[object] = []

    def __call__(self, value) -> None:
        self.shown.append(value)

    @property
    def last(self):
        return self.shown[-1] if self.shown else None


def context_for(doc: Document) -> tuple[ToolContext, Recorder, Recorder]:
    band, frame = Recorder(), Recorder()
    ctx = ToolContext(
        document=doc, show_selection_preview=band, show_transform_frame=frame
    )
    return ctx, band, frame


def adopted(doc: Document) -> tuple[MoveBoundsTool, ToolContext, Recorder, Recorder]:
    """A tool that has just become active, which is where every gesture starts."""
    tool = MoveBoundsTool()
    ctx, band, frame = context_for(doc)
    tool.adopt_selection(ctx)
    return tool, ctx, band, frame


# ----------------------------------------------------------------------
# The frame is up on selection, not on the first press
# ----------------------------------------------------------------------


def test_adopting_raises_the_frame_with_no_press_at_all():
    """The interaction the whole design turns on. Without it the arrow keys
    below are dead until the user has already dragged."""
    _tool, _ctx, band, frame = adopted(make_doc())
    assert frame.last is not None
    assert band.last == Selection.from_rect(PATCH)


def test_the_tool_is_live_the_moment_it_adopts():
    tool, _ctx, _band, _frame = adopted(make_doc())
    assert tool.is_live


def test_nothing_selected_means_no_frame_and_nothing_live():
    tool, _ctx, band, frame = adopted(make_doc(selection=None))
    assert not tool.is_live
    assert frame.last is None
    assert band.last is None


def test_arrow_nudging_works_before_any_drag():
    """The case that justified adopting on tool selection rather than on press:
    moving a region one pixel without otherwise disturbing it."""
    doc = make_doc()
    tool, ctx, band, _frame = adopted(doc)
    assert tool.nudge(ctx, 1, -1) is True
    assert band.last == Selection.from_rect(PATCH.translated(1, -1))


def test_nudging_with_nothing_selected_moves_the_whole_image():
    """**Inverted from the tool's earlier behaviour.** No selection now
    stands for "everything", as if Ctrl+A had run first, so an arrow key
    starts the gesture rather than being passed on to scrolling."""
    tool, ctx, band, _frame = adopted(make_doc(selection=None))

    assert tool.nudge(ctx, 1, 0) is True

    assert tool.is_live is True
    assert band.last == Selection.from_rect(Rect(1, 0, SIZE.w - 1, SIZE.h))


def test_adopting_follows_a_selection_that_changed_underneath():
    doc = make_doc()
    tool, ctx, band, _frame = adopted(doc)
    doc.selection = Selection.from_rect(Rect(6, 1, 2, 2))
    tool.adopt_selection(ctx)
    assert band.last == Selection.from_rect(Rect(6, 1, 2, 2))


def test_adopting_declines_while_a_move_is_outstanding():
    """Hung off every selection change, so it has to refuse to clobber a drag
    the user is still in the middle of."""
    doc = make_doc()
    tool, ctx, band, _frame = adopted(doc)
    tool.nudge(ctx, 3, 0)
    doc.selection = Selection.from_rect(Rect(6, 1, 2, 2))
    tool.adopt_selection(ctx)
    assert band.last == Selection.from_rect(PATCH.translated(3, 0))


# ----------------------------------------------------------------------
# Dragging
# ----------------------------------------------------------------------


def test_dragging_the_frame_moves_the_band_by_the_pointer_delta():
    doc = make_doc()
    tool, ctx, band, _frame = adopted(doc)
    tool.on_press(ctx, 3, 3)
    tool.on_move(ctx, 6, 5)
    assert band.last == Selection.from_rect(PATCH.translated(3, 2))


def test_a_press_outside_the_frame_does_nothing_at_all():
    """The Move tool's convention: not "must be finished with it", the frame
    simply stays where it is waiting for a press that lands on it."""
    doc = make_doc()
    tool, ctx, band, _frame = adopted(doc)
    before = band.last
    tool.on_press(ctx, 9, 7)
    tool.on_move(ctx, 0, 0)
    assert band.last == before


def test_a_press_on_the_canvas_with_nothing_selected_moves_the_whole_image():
    """No selection stands for "everything", as if Ctrl+A had run first."""
    tool, ctx, band, frame = adopted(make_doc(selection=None))

    tool.on_press(ctx, 3, 3)
    tool.on_move(ctx, 4, 3)

    assert tool.is_live is True
    assert band.last == Selection.from_rect(Rect(1, 0, SIZE.w - 1, SIZE.h))
    assert frame.last is not None


def test_a_press_in_the_grey_area_with_nothing_selected_stays_not_live():
    """**The control for storing the implicit region only after a grip is
    taken, not before.** `FrameGesture.press` returns `None` outside the
    frame: trying the whole-image fallback first and keeping it only when a
    grip lands means a press in the grey margin around the canvas, with
    nothing selected, must not make this tool live with a frame nobody asked
    for."""
    tool, ctx, band, frame = adopted(make_doc(selection=None))

    tool.on_press(ctx, 50, 50)

    assert tool.is_live is False
    assert band.last is None
    assert frame.last is None


def test_a_release_ends_the_drag_but_not_the_operation():
    doc = make_doc()
    tool, ctx, band, _frame = adopted(doc)
    tool.on_press(ctx, 3, 3)
    tool.on_move(ctx, 5, 3)
    tool.on_release(ctx, 5, 3)
    assert tool.is_live
    # A move with no button held must not drag anything.
    tool.on_move(ctx, 9, 7)
    assert band.last == Selection.from_rect(PATCH.translated(2, 0))


def test_the_document_selection_is_untouched_until_a_commit():
    """A band mid-drag is not document state. Writing one per mouse-move would
    be an unrecorded edit, and one undo step per pixel of travel."""
    doc = make_doc()
    tool, ctx, _band, _frame = adopted(doc)
    tool.on_press(ctx, 3, 3)
    tool.on_move(ctx, 7, 6)
    assert doc.selection == Selection.from_rect(PATCH)
    assert len(doc.history.undo_items()) == 0


def test_not_one_pixel_is_written_by_a_whole_gesture():
    """The tool's entire reason for existing, stated as an assertion."""
    doc = make_doc()
    before = doc.layers[0].pixels.copy()
    tool, ctx, _band, _frame = adopted(doc)
    tool.on_press(ctx, 3, 3)
    tool.on_move(ctx, 7, 6)
    tool.on_release(ctx, 7, 6)
    tool.commit(ctx)
    assert np.array_equal(doc.layers[0].pixels, before)


# ----------------------------------------------------------------------
# Landing
# ----------------------------------------------------------------------


def test_a_real_move_costs_exactly_one_history_item():
    doc = make_doc()
    tool, ctx, _band, _frame = adopted(doc)
    tool.on_press(ctx, 3, 3)
    tool.on_move(ctx, 5, 3)
    tool.on_move(ctx, 6, 4)
    tool.nudge(ctx, 1, 0)
    tool.commit(ctx)
    assert doc.selection == Selection.from_rect(PATCH.translated(4, 1))
    assert len(doc.history.undo_items()) == 1


def test_undo_after_a_whole_image_bounds_move_restores_no_selection_in_one_press():
    """The control for the claim that `None` and `Selection.all_of` stay
    distinguishable at rest, `MoveBoundsTool`'s side: undoing the implicit
    whole-image move has to put the document back to having *no* selection,
    not to a whole-image one, in a single press."""
    doc = make_doc(selection=None)
    tool, ctx, _band, _frame = adopted(doc)

    assert tool.nudge(ctx, 1, 0) is True
    tool.commit(ctx)
    assert len(doc.history.undo_items()) == 1
    assert doc.selection is not None

    doc.history.undo(doc)

    assert doc.selection is None


def test_committing_at_the_identity_records_nothing():
    """Why it is defensible for this tool to be live while it holds an identity
    transform: every unconditional commit path (a tool switch, Enter, a
    Deselect) reaches this, and `set_selection` compares old against new and
    declines, so the spurious commit is a genuine no-op rather than an empty
    undo step the user has to press through."""
    doc = make_doc()
    tool, ctx, _band, _frame = adopted(doc)
    tool.commit(ctx)
    assert len(doc.history.undo_items()) == 0
    assert doc.selection == Selection.from_rect(PATCH)


def test_committing_with_nothing_selected_is_safe():
    tool, ctx, _band, _frame = adopted(make_doc(selection=None))
    tool.commit(ctx)
    assert ctx.document.selection is None
    assert len(ctx.document.history.undo_items()) == 0


def test_the_frame_stays_up_on_what_was_just_committed():
    """So a second move carries on from where the first landed, rather than
    needing the tool picked again."""
    doc = make_doc()
    tool, ctx, band, frame = adopted(doc)
    tool.nudge(ctx, 2, 0)
    tool.commit(ctx)
    assert tool.is_live
    assert frame.last is not None
    tool.nudge(ctx, 1, 0)
    assert band.last == Selection.from_rect(PATCH.translated(3, 0))


def test_a_region_dragged_past_the_edge_is_clipped_when_it_lands():
    """Lossless while floating, clipped on commit: `Document.validate` refuses
    a selection whose bounds escape the document, so an off-canvas region
    cannot be stored even though it can be dragged."""
    doc = make_doc()
    tool, ctx, _band, _frame = adopted(doc)
    tool.nudge(ctx, -3, 0)
    tool.commit(ctx)
    assert doc.selection == Selection.from_rect(Rect(0, 2, 2, 3))
    doc.validate()


def test_dragging_out_and_back_within_one_gesture_loses_nothing():
    """The reason the tool holds the untransformed source plus a transform
    rather than writing a clipped region into its own state each frame."""
    doc = make_doc()
    tool, ctx, _band, _frame = adopted(doc)
    tool.nudge(ctx, -20, -20)
    tool.nudge(ctx, 20, 20)
    tool.commit(ctx)
    assert doc.selection == Selection.from_rect(PATCH)
    assert len(doc.history.undo_items()) == 0


def test_a_region_moved_wholly_off_canvas_keeps_the_selection():
    """The failure this guard exists for: an empty region reaching
    `set_selection` arrives as `None`, which *deselects* rather than declining,
    throwing the user's region away in the one gesture whose entire purpose
    is to keep it."""
    doc = make_doc()
    tool, ctx, _band, _frame = adopted(doc)
    tool.nudge(ctx, 50, 50)
    tool.commit(ctx)
    assert doc.selection == Selection.from_rect(PATCH)
    assert len(doc.history.undo_items()) == 0
    assert tool.is_live


# ----------------------------------------------------------------------
# Backing out
# ----------------------------------------------------------------------


def test_undo_step_reverses_the_whole_drag_in_one_press():
    doc = make_doc()
    tool, ctx, band, _frame = adopted(doc)
    tool.on_press(ctx, 3, 3)
    tool.on_move(ctx, 5, 3)
    tool.on_move(ctx, 7, 5)
    tool.on_release(ctx, 7, 5)
    assert tool.undo_step(ctx) is True
    assert band.last == Selection.from_rect(PATCH)
    assert tool.is_live


def test_undo_step_declines_when_there_is_nothing_in_flight():
    """Returning False is what hands the press on to the real undo stack."""
    doc = make_doc()
    tool, ctx, _band, _frame = adopted(doc)
    assert tool.undo_step(ctx) is False


def test_undo_step_goes_back_to_the_last_commit_not_to_the_start():
    doc = make_doc()
    tool, ctx, band, _frame = adopted(doc)
    tool.nudge(ctx, 2, 0)
    tool.commit(ctx)
    tool.nudge(ctx, 3, 0)
    assert tool.undo_step(ctx) is True
    assert band.last == Selection.from_rect(PATCH.translated(2, 0))


def test_undo_step_mid_resize_reverts_without_stranding_the_anchor():
    """Ctrl+Z with the button still held is the one path that reaches
    `undo_step` while a grip is outstanding, so it is the one place the pinned
    anchor could be left describing a frame that no longer exists.

    It is not, and the reason is the anchor's own rule: it is read once at the
    press and held, so it already describes the frame as it stood *before* any
    of the drag being reverted. Carrying on dragging therefore resumes cleanly
    rather than from a stale pin, which is what this pins, since the bug it
    guards against would look like a small jump rather than like an error."""
    doc = big_doc()
    tool, ctx, band, _frame = zoomed(doc)
    tool.on_press(ctx, 10, 8)
    tool.on_move(ctx, 6, 5)
    partway = band.last.bounds

    assert tool.undo_step(ctx) is True
    assert band.last.bounds == BIG

    # Still held, so the drag carries on, and lands where the pointer says,
    # not offset by however far the undo moved the frame back.
    tool.on_move(ctx, 6, 5)
    assert band.last.bounds == partway


def test_undo_step_mid_rotation_reverts_the_angle():
    doc = big_doc()
    tool, ctx, _band, _frame = zoomed(doc)
    grip = spin_grip(tool, ctx)
    tool.on_press(ctx, round(grip.x), round(grip.y))
    tool.on_move(ctx, 20, 5)
    turned = tool._gesture.transform.angle
    assert turned != 0.0

    assert tool.undo_step(ctx) is True
    assert tool._gesture.transform.angle == 0.0

    tool.on_move(ctx, 20, 5)
    assert tool._gesture.transform.angle == pytest.approx(turned)


def test_cancelling_leaves_the_document_selection_exactly_as_it_was():
    """Nothing to restore (the document was never written), so the only
    thing cancel has to get right is not writing anything on the way out."""
    doc = make_doc()
    tool, ctx, band, frame = adopted(doc)
    tool.on_press(ctx, 3, 3)
    tool.on_move(ctx, 7, 6)
    tool.on_cancel(ctx)
    assert doc.selection == Selection.from_rect(PATCH)
    assert len(doc.history.undo_items()) == 0
    assert not tool.is_live
    assert band.last is None
    assert frame.last is None


def test_standing_down_takes_the_frame_away():
    """What the window calls when another tool takes over. The commit that
    lands an outstanding move has already run by then: the canvas commits an
    outgoing tool before installing the incoming one."""
    doc = make_doc()
    tool, ctx, band, frame = adopted(doc)
    tool.stand_down(ctx)
    assert not tool.is_live
    assert frame.last is None
    assert band.last is None
    assert doc.selection == Selection.from_rect(PATCH)


# ----------------------------------------------------------------------
# Resizing
#
# Driven at a zoom where a handle is reachable. At `scale=1.0` the grab radius
# is capped to a quarter of the frame, which on the 3x3 fixture is under a
# pixel. That cap is itself asserted below, since it is what leaves a small
# region draggable at all.
# ----------------------------------------------------------------------

BIG = Rect(2, 2, 8, 6)


def big_doc(selection: Selection | None = None) -> Document:
    doc = make_doc(selection=selection or Selection.from_rect(BIG))
    return doc


def zoomed(doc: Document, scale: float = 8.0):
    band, frame = Recorder(), Recorder()
    ctx = ToolContext(
        document=doc,
        show_selection_preview=band,
        show_transform_frame=frame,
        scale=scale,
    )
    tool = MoveBoundsTool()
    tool.adopt_selection(ctx)
    return tool, ctx, band, frame


def test_dragging_a_corner_moves_that_corner_and_pins_the_opposite_one():
    doc = big_doc()
    tool, ctx, band, _frame = zoomed(doc)
    # Bottom-right corner of Rect(2, 2, 8, 6) sits at (10, 8).
    tool.on_press(ctx, 10, 8)
    tool.on_move(ctx, 5, 4)
    tool.on_release(ctx, 5, 4)
    tool.commit(ctx)
    assert doc.selection.bounds.x == 2
    assert doc.selection.bounds.y == 2
    assert doc.selection.bounds.right < BIG.right
    assert doc.selection.bounds.bottom < BIG.bottom


def test_dragging_an_edge_handle_changes_one_axis_only():
    doc = big_doc()
    tool, ctx, _band, _frame = zoomed(doc)
    # Right edge midpoint of Rect(2, 2, 8, 6) sits at (10, 5).
    tool.on_press(ctx, 10, 5)
    tool.on_move(ctx, 6, 5)
    tool.commit(ctx)
    assert doc.selection.bounds.h == BIG.h
    assert doc.selection.bounds.w < BIG.w


def test_holding_shift_on_a_corner_locks_the_aspect_ratio():
    from daubed.tools.base import MOD_CONSTRAIN

    doc = big_doc()
    tool, ctx, _band, frame = zoomed(doc)
    tool.on_press(ctx, 10, 8)
    # Pulled much further on x than on y; the lock takes the larger of the two,
    # so the region grows to cover the pointer rather than stopping short.
    # Read off the frame: the selection band only moves on a commit.
    tool.on_move(ctx, 26, 9, MOD_CONSTRAIN)
    w, h = frame_extent(frame.last)
    assert w / BIG.w == pytest.approx(h / BIG.h)
    assert w > BIG.w


def frame_extent(quad) -> tuple[float, float]:
    """Signed width and height of an unrotated frame, by its named corners."""
    return (quad.top_right.x - quad.top_left.x, quad.bottom_left.y - quad.top_left.y)


#: Each edge of Rect(2, 2, 8, 6): where its handle sits, where the drag goes,
#: and the pinned opposite side as (corner, axis, coordinate).
EDGE_DRAGS = {
    "right": ((10, 5), (13, 5), ("top_left", "x", 2.0)),
    "left": ((2, 5), (0, 5), ("top_right", "x", 10.0)),
    "bottom": ((6, 8), (6, 11), ("top_left", "y", 2.0)),
    "top": ((6, 2), (6, 0), ("bottom_left", "y", 8.0)),
}


@pytest.mark.parametrize("edge", sorted(EDGE_DRAGS))
def test_holding_shift_on_an_edge_scales_both_axes_keeping_proportions(edge):
    """The user's report: Shift on a side handle did nothing. It now carries
    the other axis by the same factor, about that axis's centre line, so a
    4:3 frame stays 4:3 and the opposite edge stays pinned. The other axis's
    near edge lands on the pixel grid; growing, it is nudged down or right of
    exact centre by under a pixel, never up or left."""
    from daubed.tools.base import MOD_CONSTRAIN

    doc = big_doc()
    tool, ctx, _band, frame = zoomed(doc)
    (hx, hy), (mx, my), (corner, axis, pinned) = EDGE_DRAGS[edge]
    tool.on_press(ctx, hx, hy)
    tool.on_move(ctx, mx, my, MOD_CONSTRAIN)

    quad = frame.last
    w, h = frame_extent(quad)
    assert w / h == pytest.approx(BIG.w / BIG.h)
    assert w > BIG.w and h > BIG.h
    assert getattr(getattr(quad, corner), axis) == pytest.approx(pinned)
    if axis == "x":
        near, centre, ideal = quad.top_left.y, quad.centre.y, BIG.y + BIG.h / 2
    else:
        near, centre, ideal = quad.top_left.x, quad.centre.x, BIG.x + BIG.w / 2
    assert near == pytest.approx(round(near)), "the near edge is on the grid"
    assert ideal <= centre + 1e-9 and centre < ideal + 1.0


#: Pointer offsets from the right edge, each a shrink. BIG is flush with this
#: document's bottom and right, so a grown region, or a shrunk one nudged down
#: past where it was, would be clipped.
SHRINKS = (-6, -5, -4, -3, -2, -1)


@pytest.mark.parametrize("offset", SHRINKS)
def test_a_shift_edge_resize_selects_what_a_shift_corner_resize_does(offset):
    """The pixel count, not just the frame. Centred exactly, the other axis has
    two fractional edges and rounds differently from a corner drag at the same
    factor; with its near edge on the grid the two select the same size."""
    from daubed.tools.base import MOD_CONSTRAIN

    doc = big_doc()
    tool, ctx, band, _frame = zoomed(doc)
    tool.on_press(ctx, 10, 5)
    tool.on_move(ctx, 10 + offset, 5, MOD_CONSTRAIN)
    by_edge = band.last.bounds

    doc = big_doc()
    tool, ctx, band, _frame = zoomed(doc)
    # The bottom-right corner, pulled up near the top so the width's factor is
    # the larger one the corner lock takes.
    tool.on_press(ctx, 10, 8)
    tool.on_move(ctx, 10 + offset, 3, MOD_CONSTRAIN)
    by_corner = band.last.bounds

    assert (by_edge.w, by_edge.h) == (by_corner.w, by_corner.h)


@pytest.mark.parametrize("offset", (-1, -2, -3))
@pytest.mark.parametrize("edge", ("right", "bottom"))
def test_a_shift_edge_shrink_on_select_all_keeps_the_corner_size(edge, offset):
    """A selection flush with the document's bottom and right: shrinking from an
    edge settles up or left, so nothing is clipped and no row is lost that a
    corner drag at the same factor keeps."""
    from daubed.tools.base import MOD_CONSTRAIN

    everything = Rect(0, 0, SIZE.w, SIZE.h)
    if edge == "right":
        press, to = (SIZE.w, SIZE.h // 2), (SIZE.w + offset, SIZE.h // 2)
        corner_to = (SIZE.w + offset, 1)
    else:
        press, to = (SIZE.w // 2, SIZE.h), (SIZE.w // 2, SIZE.h + offset)
        corner_to = (1, SIZE.h + offset)

    doc = big_doc(Selection.from_rect(everything))
    tool, ctx, band, _frame = zoomed(doc)
    tool.on_press(ctx, *press)
    tool.on_move(ctx, *to, MOD_CONSTRAIN)
    by_edge = band.last.bounds

    doc = big_doc(Selection.from_rect(everything))
    tool, ctx, band, _frame = zoomed(doc)
    tool.on_press(ctx, SIZE.w, SIZE.h)
    tool.on_move(ctx, *corner_to, MOD_CONSTRAIN)
    by_corner = band.last.bounds

    assert (by_edge.w, by_edge.h) == (by_corner.w, by_corner.h)


#: A region well inside a larger document, so a quarter-turned frame is not
#: clipped by the document's edges.
ROOMY_SIZE = Size(40, 40)
ROOMY = Rect(16, 16, 8, 6)


def roomy_shift_edge(degrees: float, reach: float):
    """Shift-drag the region's right edge of ROOMY turned by `degrees`, the
    pointer's pixel centre `reach` pixels from the pinned left edge along the
    region's own x axis. Returns the preview's bounds and the frame."""
    from dataclasses import replace

    from daubed.core.transform import PointF
    from daubed.tools.base import MOD_CONSTRAIN

    doc = Document(
        size=ROOMY_SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((ROOMY_SIZE.h, ROOMY_SIZE.w), np.uint8))],
        palette=make_palette(),
    )
    doc.selection = Selection.from_rect(ROOMY)
    tool, ctx, band, frame = zoomed(doc)
    angle = math.radians(degrees)
    tool._gesture.transform = replace(
        tool._gesture.transform,
        angle=angle,
        pivot=PointF(ROOMY.x + ROOMY.w / 2.0, ROOMY.y + ROOMY.h / 2.0),
    )
    quad = tool._frame()
    handle, pinned = quad.edge_midpoints[1], quad.edge_midpoints[3]
    tool.on_press(ctx, round(handle.x - 0.5), round(handle.y - 0.5))
    assert tool._gesture.grip == "right"
    tx = pinned.x + reach * math.cos(angle)
    ty = pinned.y + reach * math.sin(angle)
    tool.on_move(ctx, round(tx - 0.5), round(ty - 0.5), MOD_CONSTRAIN)
    return band.last.bounds, frame.last


@pytest.mark.parametrize("reach", (11.5, 5.5), ids=["grow", "shrink"])
@pytest.mark.parametrize("degrees", (90.0, 180.0, 270.0))
def test_a_shift_edge_on_a_quarter_turned_frame_still_lands_on_the_grid(
    degrees, reach
):
    """A quarter or half turn (Shift-rotate reaches both) is still axis-aligned,
    so the other axis's near edge snaps as it does unturned and selects the
    unturned one's pixel count, on the document's other axis at an odd quarter
    turn. Only the other axis: the dragged edge lands exactly on a pixel centre,
    and which side takes that tie depends on the direction it faces."""
    straight, _ = roomy_shift_edge(0.0, reach)
    bounds, quad = roomy_shift_edge(degrees, reach)
    odd = degrees in (90.0, 270.0)
    xs = [corner.x for corner in quad.corners]
    ys = [corner.y for corner in quad.corners]
    near = min(xs) if odd else min(ys)
    assert near == pytest.approx(round(near)), "the other axis's near edge is on the grid"
    assert (bounds.w if odd else bounds.h) == straight.h


def test_a_shift_edge_on_a_turned_frame_stays_centred():
    """A rotated frame has no pixel grid to land on, so the near-edge nudge is
    skipped and the pinned side's midpoint stays exactly where it was."""
    from daubed.tools.base import MOD_CONSTRAIN

    doc = big_doc()
    tool, ctx, _band, frame = zoomed(doc)
    turned(tool, 30.0)
    before = tool._frame()
    handle = before.edge_midpoints[1]
    tool.on_press(ctx, int(handle.x), int(handle.y))
    assert tool._gesture.grip == "right"
    tool.on_move(ctx, int(handle.x) + 3, int(handle.y) + 2, MOD_CONSTRAIN)
    after = frame.last
    assert tool._gesture.transform.sy == pytest.approx(tool._gesture.transform.sx)
    assert tool._gesture.transform.sx != pytest.approx(1.0)
    assert after.edge_midpoints[3].x == pytest.approx(before.edge_midpoints[3].x)
    assert after.edge_midpoints[3].y == pytest.approx(before.edge_midpoints[3].y)


@pytest.mark.parametrize(
    "press, to",
    [((2, 5), (18, 5)), ((6, 2), (6, 14))],
    ids=["left-past-right", "top-past-bottom"],
)
def test_shift_on_an_edge_dragged_past_its_anchor_flips_that_axis_only(press, to):
    """The dragged axis mirrors as it does without Shift; the other one only
    scales, so the region is not turned upside down (or round) as well."""
    from daubed.tools.base import MOD_CONSTRAIN

    doc = big_doc()
    tool, ctx, _band, frame = zoomed(doc)
    tool.on_press(ctx, *press)
    tool.on_move(ctx, *to, MOD_CONSTRAIN)
    w, h = frame_extent(frame.last)
    dragged, other = (w, h) if press[1] == to[1] else (h, w)
    assert dragged < 0, "the dragged axis flipped"
    assert other > 0, "the other axis did not"
    assert abs(w) / abs(h) == pytest.approx(BIG.w / BIG.h)


def test_shift_pressed_and_released_mid_edge_drag_is_read_live():
    """Like the corner lock, Shift is read on every move: pressing it part way
    through scales the other axis, and letting go puts that axis back exactly."""
    from daubed.tools.base import MOD_CONSTRAIN

    doc = big_doc()
    tool, ctx, _band, frame = zoomed(doc)
    tool.on_press(ctx, 10, 5)
    tool.on_move(ctx, 13, 5)
    assert frame_extent(frame.last)[1] == BIG.h
    tool.on_move(ctx, 13, 5, MOD_CONSTRAIN)
    assert frame_extent(frame.last)[1] > BIG.h
    tool.on_move(ctx, 14, 5, MOD_CONSTRAIN)
    tool.on_move(ctx, 13, 5)
    assert frame_extent(frame.last)[1] == BIG.h


def test_shift_on_an_edge_returns_a_stretched_frame_to_the_original_aspect():
    """As the corner lock does: a frame already stretched by an earlier drag
    comes back to the selection's own proportions, not the stretched ones."""
    from daubed.tools.base import MOD_CONSTRAIN

    doc = big_doc()
    tool, ctx, _band, frame = zoomed(doc)
    # Stretch the width first, plain, and let go.
    tool.on_press(ctx, 10, 5)
    tool.on_move(ctx, 17, 5)
    tool.on_release(ctx, 17, 5)
    before_w, before_h = frame_extent(frame.last)
    assert before_w / before_h != pytest.approx(BIG.w / BIG.h)
    # Then Shift-drag the bottom edge, whose handle sits at the new midpoint.
    bottom = frame.last.edge_midpoints[2]
    tool.on_press(ctx, int(bottom.x), int(bottom.y))
    tool.on_move(ctx, int(bottom.x), int(bottom.y) + 3, MOD_CONSTRAIN)
    w, h = frame_extent(frame.last)
    assert h > before_h
    assert w / h == pytest.approx(BIG.w / BIG.h)


@pytest.mark.parametrize("grip", ["corner", "edge"])
@pytest.mark.parametrize(
    "aspect", [None, "original", "current"], ids=["default", "original", "current"]
)
def test_shift_after_a_stretch_keeps_the_proportions_the_preference_names(aspect, grip):
    """The Shift resize preference: the selection's own 4:3 (the default, and
    what corners always did), or the shape an earlier drag in the same edit
    stretched it to. Corners and edges alike."""
    from daubed.tools.base import MOD_CONSTRAIN

    doc = big_doc()
    tool, ctx, _band, frame = zoomed(doc)
    ctx.shift_aspect = aspect
    tool.on_press(ctx, 10, 5)
    tool.on_move(ctx, 17, 5)
    tool.on_release(ctx, 17, 5)
    stretched_w, stretched_h = frame_extent(frame.last)

    handle = frame.last.corners[2] if grip == "corner" else frame.last.edge_midpoints[2]
    tool.on_press(ctx, int(handle.x), int(handle.y))
    assert tool._gesture.grip == ("bottom-right" if grip == "corner" else "bottom")
    tool.on_move(ctx, int(handle.x), int(handle.y) + 3, MOD_CONSTRAIN)

    w, h = frame_extent(frame.last)
    assert h > stretched_h
    kept = stretched_w / stretched_h if aspect == "current" else BIG.w / BIG.h
    assert w / h == pytest.approx(kept)


def test_a_resize_toward_nothing_stops_at_one_pixel():
    """The floor that keeps `AffineTransform.inverse` from being handed a
    singular transform: at a zero extent there is no source pixel any
    destination pixel came from, and it raises rather than guessing."""
    doc = big_doc()
    tool, ctx, band, _frame = zoomed(doc)
    tool.on_press(ctx, 10, 8)
    tool.on_move(ctx, 2, 2)
    assert band.last.bounds.w >= 1
    assert band.last.bounds.h >= 1


def test_a_handle_dragged_past_its_anchor_flips_rather_than_sticking():
    """Asserted on the frame rather than on the band, deliberately: the flipped
    region lands beyond this small document's right edge, so the band is
    clipped to nothing while the frame (which is never clipped, so that
    dragging out and back loses nothing) still says where the region is."""
    doc = big_doc()
    tool, ctx, _band, frame = zoomed(doc)
    # Left edge dragged well past the right one.
    tool.on_press(ctx, 2, 5)
    tool.on_move(ctx, 18, 5)
    assert frame.last.bounding_rect().x >= BIG.right


def test_a_resize_still_writes_no_pixels():
    doc = big_doc()
    before = doc.layers[0].pixels.copy()
    tool, ctx, _band, _frame = zoomed(doc)
    tool.on_press(ctx, 10, 8)
    tool.on_move(ctx, 6, 5)
    tool.on_release(ctx, 6, 5)
    tool.commit(ctx)
    assert np.array_equal(doc.layers[0].pixels, before)


def test_a_resize_costs_exactly_one_history_item():
    doc = big_doc()
    tool, ctx, _band, _frame = zoomed(doc)
    tool.on_press(ctx, 10, 8)
    tool.on_move(ctx, 8, 7)
    tool.on_move(ctx, 6, 5)
    tool.commit(ctx)
    assert len(doc.history.undo_items()) == 1


def test_a_handle_never_claims_more_than_a_quarter_of_the_frame():
    """Without the cap a screen-sized grab radius reaches clear across a small
    region at 100%, and every press inside it lands on a corner, so the
    region could not be dragged at all, exactly when it is hardest to aim at."""
    doc = make_doc()
    tool, ctx, _band, _frame = adopted(doc)
    # Dead centre of the 3x3 fixture at scale 1.0, where the uncapped radius of
    # six screen pixels would reach every corner of it.
    assert tool._grip_at(ctx, 3, 3) == "move"


def test_a_corner_is_grabbable_once_there_is_room_for_the_handle():
    doc = big_doc()
    tool, ctx, _band, _frame = zoomed(doc)
    assert tool._grip_at(ctx, 10, 8) == "bottom-right"
    assert tool._grip_at(ctx, 6, 5) == "move"


# ----------------------------------------------------------------------
# Rotating
# ----------------------------------------------------------------------


def spin_grip(tool, ctx):
    """Where the rotation grip currently sits, in image pixels.

    Through `stalk_length`, so the helper agrees with the tool and the canvas by
    construction. That also makes it useless as a control: a probe placed this
    way moves with the grip when the grip drifts. `grip_targets` places from the
    constant for that reason.
    """
    from daubed.core.transform import rotation_handle, stalk_length

    return rotation_handle(tool._frame(), stalk_length(ctx.scale))


def test_the_rotation_grip_sits_out_past_the_top_edge():
    doc = big_doc()
    tool, ctx, _band, _frame = zoomed(doc)
    grip = spin_grip(tool, ctx)
    assert grip.y < BIG.y, "above the region, not inside it"
    assert grip.x == pytest.approx(BIG.x + BIG.w / 2.0)
    assert tool._grip_at(ctx, round(grip.x), round(grip.y)) == "rotate"


def test_dragging_the_grip_turns_the_frame_about_its_centre():
    doc = big_doc()
    tool, ctx, _band, frame = zoomed(doc)
    centre_before = tool._frame().centre
    grip = spin_grip(tool, ctx)

    tool.on_press(ctx, round(grip.x), round(grip.y))
    # Pull the grip round to the region's right-hand side.
    tool.on_move(ctx, 20, 5)
    turned = frame.last

    assert turned.centre.x == pytest.approx(centre_before.x, abs=1.0)
    assert turned.centre.y == pytest.approx(centre_before.y, abs=1.0)
    assert turned.top_left != tool._gesture.transform.applied_to_rect(BIG).bottom_right
    assert tool._gesture.transform.angle != 0.0


def point_at(ctx, x: float, y: float) -> tuple[int, int]:
    """Set the exact pointer on `ctx` and return the whole pixel it floors to.

    Both together, as the canvas builds them: a pointer and an `x, y` that
    disagree would silently exercise the pixel-centre fallback instead.
    """
    from daubed.core.transform import PointF

    ctx.pointer = PointF(x, y)
    return math.floor(x), math.floor(y)


def test_a_rotation_follows_the_pointer_inside_one_image_pixel():
    """**The real control for sub-pixel rotation.** At 64x two pointers a few
    tenths of a pixel apart floor to the same integer, so a rotation driven by
    whole pixels turns the frame to the same angle for both; driven by the
    exact pointer it does not."""
    doc = big_doc()
    tool, ctx, _band, _frame = zoomed(doc, scale=64.0)
    grip = spin_grip(tool, ctx)
    tool.on_press(ctx, *point_at(ctx, grip.x, grip.y))

    angles = []
    for px in (20.1, 20.9):
        tool.on_move(ctx, *point_at(ctx, px, 4.1))
        angles.append(tool._gesture.transform.angle)

    assert math.floor(20.1) == math.floor(20.9)
    assert angles[0] != pytest.approx(angles[1])


def test_a_rotation_from_the_pointer_starts_without_a_jump():
    """The press records the exact bearing, so the first move to the same
    place changes nothing: the grip stays under the pointer."""
    doc = big_doc()
    tool, ctx, _band, _frame = zoomed(doc, scale=64.0)
    grip = spin_grip(tool, ctx)
    tool.on_press(ctx, *point_at(ctx, grip.x + 0.3, grip.y))
    tool.on_move(ctx, *point_at(ctx, grip.x + 0.3, grip.y))

    assert tool._gesture.transform.angle == pytest.approx(0.0, abs=1e-9)


def test_a_rotation_does_not_also_drift_the_region():
    """The pivot goes to the centre and the translation pins it there, so
    turning cannot double as a move: dragging the frame is for that."""
    doc = big_doc()
    tool, ctx, _band, frame = zoomed(doc)
    before = tool._frame().centre
    grip = spin_grip(tool, ctx)
    tool.on_press(ctx, round(grip.x), round(grip.y))
    for point in ((20, 5), (12, 14), (0, 6)):
        tool.on_move(ctx, *point)
        assert frame.last.centre.x == pytest.approx(before.x, abs=1.0)
        assert frame.last.centre.y == pytest.approx(before.y, abs=1.0)


def test_holding_shift_snaps_the_angle_to_fifteen_degree_steps():
    from daubed.tools.base import MOD_CONSTRAIN
    from daubed.tools.frame import ROTATE_SNAP_DEGREES

    doc = big_doc()
    tool, ctx, _band, _frame = zoomed(doc)
    grip = spin_grip(tool, ctx)
    tool.on_press(ctx, round(grip.x), round(grip.y))
    tool.on_move(ctx, 19, 4, MOD_CONSTRAIN)
    # `remainder`, not `%`: the snapped angle lands a few ulps either side of
    # its step, and a modulo of a hair-under value returns nearly a whole step
    # rather than nearly zero.
    step = math.radians(ROTATE_SNAP_DEGREES)
    angle = tool._gesture.transform.angle
    assert math.remainder(angle, step) == pytest.approx(0.0, abs=1e-9)


def test_the_constrain_key_reshapes_a_resize_and_a_rotation_with_the_pointer_still():
    """Pressed and let go with no pointer move: the aspect lock and the angle
    snap each follow the key at once."""
    from daubed.tools.base import MOD_CONSTRAIN
    from daubed.tools.frame import ROTATE_SNAP_DEGREES

    doc = big_doc()
    tool, ctx, _band, frame = zoomed(doc)
    tool.on_press(ctx, 10, 8)
    tool.on_move(ctx, 26, 9, 0)
    free_w, free_h = frame_extent(frame.last)
    assert free_w / BIG.w != pytest.approx(free_h / BIG.h)
    tool.on_modifiers_changed(ctx, 26, 9, MOD_CONSTRAIN)
    locked_w, locked_h = frame_extent(frame.last)
    assert locked_w / BIG.w == pytest.approx(locked_h / BIG.h)
    tool.on_modifiers_changed(ctx, 26, 9, 0)
    assert frame_extent(frame.last) == (free_w, free_h)
    tool.on_release(ctx, 26, 9, 0)
    tool.commit(ctx)

    tool, ctx, _band, _frame = zoomed(big_doc())
    grip = spin_grip(tool, ctx)
    tool.on_press(ctx, round(grip.x), round(grip.y))
    tool.on_move(ctx, 19, 4, 0)
    free_angle = tool._gesture.transform.angle
    step = math.radians(ROTATE_SNAP_DEGREES)
    assert math.remainder(free_angle, step) != pytest.approx(0.0, abs=1e-9)
    tool.on_modifiers_changed(ctx, 19, 4, MOD_CONSTRAIN)
    assert math.remainder(tool._gesture.transform.angle, step) == pytest.approx(0.0, abs=1e-9)
    tool.on_modifiers_changed(ctx, 19, 4, 0)
    assert tool._gesture.transform.angle == pytest.approx(free_angle)


def test_the_snap_is_on_the_absolute_angle_not_on_the_change():
    """A snap exists to reach a *stated* orientation. Snapping the delta would
    only quantise the drag while leaving wherever it began as the zero."""
    from daubed.tools.base import MOD_CONSTRAIN

    doc = big_doc()
    tool, ctx, _band, _frame = zoomed(doc)
    grip = spin_grip(tool, ctx)
    tool.on_press(ctx, round(grip.x) + 1, round(grip.y) + 1)
    tool.on_move(ctx, 19, 4, MOD_CONSTRAIN)
    step = math.radians(15.0)
    angle = tool._gesture.transform.angle
    assert math.remainder(angle, step) == pytest.approx(0.0, abs=1e-9)


def test_a_quarter_turn_of_a_rectangle_comes_back_a_free_rectangle():
    """The one rotation that costs the history stack nothing, driven through
    the tool rather than only through the resampler."""
    from dataclasses import replace

    from daubed.core.transform import AffineTransform, PointF

    doc = big_doc()
    tool, ctx, _band, _frame = zoomed(doc)
    tool._gesture.transform = replace(
        AffineTransform(),
        angle=math.pi / 2.0,
        pivot=PointF(BIG.x + BIG.w / 2.0, BIG.y + BIG.h / 2.0),
    )
    tool.commit(ctx)
    assert doc.selection.packed is None
    assert doc.selection.nbytes == 0


def test_a_rotation_still_writes_no_pixels():
    doc = big_doc()
    before = doc.layers[0].pixels.copy()
    tool, ctx, _band, _frame = zoomed(doc)
    grip = spin_grip(tool, ctx)
    tool.on_press(ctx, round(grip.x), round(grip.y))
    tool.on_move(ctx, 16, 8)
    tool.on_release(ctx, 16, 8)
    tool.commit(ctx)
    assert np.array_equal(doc.layers[0].pixels, before)
    doc.validate()


def test_a_resize_after_a_rotation_scales_along_the_regions_own_axes():
    """A handle on a turned frame has to move along the region's axes, not the
    screen's, which is why the resize undoes the rotation before reading the
    pointer instead of dividing screen offsets."""
    from dataclasses import replace

    from daubed.core.transform import PointF

    doc = big_doc()
    tool, ctx, _band, _frame = zoomed(doc)
    tool._gesture.transform = replace(
        tool._gesture.transform,
        angle=math.pi / 2.0,
        pivot=PointF(BIG.x + BIG.w / 2.0, BIG.y + BIG.h / 2.0),
    )
    corner = tool._frame().bottom_right
    at_x, at_y = round(corner.x), round(corner.y)

    tool.on_press(ctx, at_x, at_y)
    # A zero-delta move first, so the comparison is against what this grip
    # implies at rest rather than against 1.0: the press lands on the pixel
    # containing the corner, not on the corner itself, so the scale it implies
    # is already a fraction off unity before anything is dragged.
    tool.on_move(ctx, at_x, at_y)
    resting = tool._gesture.transform

    tool.on_move(ctx, at_x + 3, at_y)
    # Turned a quarter, the region's own x axis runs down the screen, so a
    # purely horizontal pointer move must change the *height*, not the width.
    assert tool._gesture.transform.sx == pytest.approx(resting.sx)
    assert tool._gesture.transform.sy != pytest.approx(resting.sy)


# ----------------------------------------------------------------------
# Reachability: screen-sized chrome, hit-tested from the exact pointer
# ----------------------------------------------------------------------

#: Every step the zoom ladder offers, fractional ones included. At 1/32 the
#: grip sits some 512 image pixels above the frame, a place a sweep of whole
#: pixels around the document could never have found and exact probing reaches
#: directly.
LADDER = tuple(ZOOM_STEPS)
SOME_ANGLES = (0.0, 7.0, 15.0, 30.0, 45.0)


def turned(tool, degrees: float) -> None:
    """Rotate the tool's frame about the region's centre."""
    from dataclasses import replace

    from daubed.core.transform import PointF

    tool._gesture.transform = replace(
        tool._gesture.transform,
        angle=math.radians(degrees),
        pivot=PointF(BIG.x + BIG.w / 2.0, BIG.y + BIG.h / 2.0),
    )


def grip_targets(tool, scale: float) -> dict[str, tuple[float, float, float]]:
    """Each grip's exact position and its own grab reach, in image pixels.

    **The grip is placed from `ROTATION_STALK_PX / scale`, not from
    `stalk_length`.** `spin_grip` routes through `stalk_length` so that it
    tracks whatever the tool does, which is exactly wrong for a control: a
    probe that moves with the grip stays green when the grip drifts. Placed
    from the constant, a change that pushes the grip away from its constant
    screen distance leaves the probe behind on the wrong pixel.
    """
    from daubed.core.transform import ROTATION_STALK_PX, handle_extent, rotation_handle
    from daubed.tools.frame import HANDLE_RADIUS_PX

    frame = tool._frame()
    reach = handle_extent(frame, HANDLE_RADIUS_PX / scale)
    targets = {
        name: (at.x, at.y, reach) for name, at in tool._gesture.handle_points(frame)
    }
    spin = rotation_handle(frame, ROTATION_STALK_PX / scale)
    targets["rotate"] = (spin.x, spin.y, HANDLE_RADIUS_PX / scale)
    return targets


def answer(tool, ctx, x: float, y: float):
    """What the tool says is under the exact position `(x, y)`."""
    return tool._grip_at(ctx, *point_at(ctx, x, y))


@pytest.mark.parametrize("scale", LADDER)
@pytest.mark.parametrize("degrees", SOME_ANGLES)
def test_every_grip_answers_at_its_own_position_at_every_zoom_and_angle(scale, degrees):
    """A probe on the grip, one just inside its reach and (for the corners and
    the grip, which nothing else sits beyond) one just outside it.

    The old form swept whole pixels and asked whether any of them reached the
    grip. Under exact hit-testing the question is whether the grip's own
    screen position is within the grab radius, at every zoom, so it is asked
    directly."""
    doc = big_doc()
    tool, ctx, _band, _frame = zoomed(doc, scale=scale)
    turned(tool, degrees)
    centre = tool._frame().centre
    targets = grip_targets(tool, scale)

    for grip in ("top-left", "bottom-right", "top", "right", "rotate"):
        x, y, reach = targets[grip]
        crowded = grip in ("top", "right") and any(
            abs(x - cx) <= reach and abs(y - cy) <= reach
            for name, (cx, cy, _) in targets.items()
            if name in ("top-left", "top-right", "bottom-right", "bottom-left")
        )
        if crowded:
            # A small frame on screen: a corner's box reaches this midpoint and
            # corners are tested first by design, so there is nothing to ask.
            continue
        assert answer(tool, ctx, x, y) == grip, (
            f"{grip} does not answer on its own position at {scale}x, {degrees} degrees"
        )

        # Outward from the frame's centre, sized so the offset's larger
        # component is `k * reach`: the grab box is square, so that is where
        # its edge sits along that direction.
        ux, uy = x - centre.x, y - centre.y
        norm = max(abs(ux), abs(uy))
        ux, uy = ux / norm, uy / norm
        inside = (x + ux * 0.9 * reach, y + uy * 0.9 * reach)
        assert answer(tool, ctx, *inside) == grip, (
            f"{grip} does not reach its own radius at {scale}x, {degrees} degrees"
        )
        if grip in ("top", "right"):
            # The stalk lies along this line for "top", and a probe beyond it
            # lands on the grip, which is correct and not what this asks.
            continue
        outside = (x + ux * 1.5 * reach, y + uy * 1.5 * reach)
        assert answer(tool, ctx, *outside) != grip, (
            f"{grip} reaches past its own radius at {scale}x, {degrees} degrees"
        )


@pytest.mark.parametrize("scale", LADDER)
def test_the_stalk_is_the_same_length_on_screen_at_every_zoom(scale):
    """**The named positive control for the whole change.** Reverting to a
    floored stalk (1.5 image pixels at the shortest) makes this red from about
    10x up, where the grip used to drift 18 screen pixels away at 12x, 48 at
    32x and 96 at 64x."""
    from daubed.core.transform import ROTATION_STALK_PX, stalk_length

    assert stalk_length(scale) * scale == pytest.approx(ROTATION_STALK_PX)


@pytest.mark.parametrize("scale", LADDER)
def test_the_rotation_grip_and_the_top_handle_each_answer_for_themselves(scale):
    """Neither answers for the other at any zoom, including the ones where a
    whole-pixel pointer put them in the same pixel and the resize handle,
    tested first, won for both."""
    doc = big_doc()
    tool, ctx, _band, _frame = zoomed(doc, scale=scale)
    targets = grip_targets(tool, scale)

    top_x, top_y, _ = targets["top"]
    spin_x, spin_y, _ = targets["rotate"]
    assert answer(tool, ctx, top_x, top_y) == "top"
    assert answer(tool, ctx, spin_x, spin_y) == "rotate"


# ----------------------------------------------------------------------
# The secondary button
# ----------------------------------------------------------------------


def test_the_secondary_button_rotates_from_anywhere_on_the_frame():
    """The gesture that does not depend on hitting a target at all, which is
    what makes rotation usable at deep zoom regardless of where the grip is."""
    from daubed.tools.base import MOD_SECONDARY

    doc = big_doc()
    tool, ctx, _band, _frame = zoomed(doc)
    # Dead centre of the frame, nowhere near the rotation grip.
    tool.on_press(ctx, 6, 5, MOD_SECONDARY)
    tool.on_move(ctx, 16, 12, MOD_SECONDARY)
    assert tool._gesture.transform.angle != 0.0


def test_the_secondary_button_never_resizes_even_over_a_handle():
    """It always means rotate, so a right-drag that happens to begin on a
    corner does not silently become a resize."""
    from daubed.tools.base import MOD_SECONDARY

    doc = big_doc()
    tool, ctx, _band, _frame = zoomed(doc)
    tool.on_press(ctx, 10, 8, MOD_SECONDARY)
    tool.on_move(ctx, 14, 10, MOD_SECONDARY)
    assert tool._gesture.transform.sx == pytest.approx(1.0)
    assert tool._gesture.transform.sy == pytest.approx(1.0)
    assert tool._gesture.transform.angle != 0.0


def test_the_secondary_button_outside_the_frame_does_nothing():
    from daubed.tools.base import MOD_SECONDARY

    doc = big_doc()
    tool, ctx, band, _frame = zoomed(doc)
    before = band.last
    tool.on_press(ctx, 30, 30, MOD_SECONDARY)
    tool.on_move(ctx, 20, 20, MOD_SECONDARY)
    assert band.last == before


def test_holding_shift_snaps_a_secondary_button_rotation_too():
    from daubed.tools.base import MOD_CONSTRAIN, MOD_SECONDARY

    doc = big_doc()
    tool, ctx, _band, _frame = zoomed(doc)
    tool.on_press(ctx, 6, 5, MOD_SECONDARY)
    tool.on_move(ctx, 16, 12, MOD_SECONDARY | MOD_CONSTRAIN)
    step = math.radians(15.0)
    angle = tool._gesture.transform.angle
    assert math.remainder(angle, step) == pytest.approx(0.0, abs=1e-9)


def test_only_a_tool_that_asks_for_it_gets_the_secondary_button():
    """The button means two unrelated things, and each tool takes it because
    it has a use for it rather than because the canvas hands it round.

    The two frame tools rotate whatever they are holding; the four colour
    tools reach the *secondary* value: the second palette entry on an
    indexed document, the Colours panel's second swatch otherwise. The four
    selections are the ones still outside, and a right-drag there does nothing
    at all, which is what this asserts.

    The list is spelled out rather than counted, so adding a tool to it is a
    deliberate edit here as well as there.

    **Scoped to the tools this program ships.** The flag is a per-class
    decision, so a tool registered at runtime may well declare it and would
    otherwise turn this into a failure about an addon existing rather than
    about a shipped tool changing its mind.
    """
    from daubed.tools import TOOL_CLASSES, TOOL_REGISTRY

    wanting = {
        name
        for name in TOOL_REGISTRY.builtin_names()
        if TOOL_CLASSES[name].wants_secondary_drag
    }
    assert wanting == {
        "bounds",
        "move",
        "pencil",
        "brush",
        "eraser",
        "fill",
        "recolour",
        "shapes",
        "line",
        "gradient",
        "eyedropper",
        "spray",
    }


# ----------------------------------------------------------------------
# The cursor seam
# ----------------------------------------------------------------------


def test_the_cursor_names_the_handle_under_the_pointer():
    doc = big_doc()
    tool, ctx, _band, _frame = zoomed(doc)
    assert tool.cursor_at(ctx, 10, 8) == "resize-nwse"
    assert tool.cursor_at(ctx, 10, 2) == "resize-nesw"
    assert tool.cursor_at(ctx, 6, 2) == "resize-ns"
    assert tool.cursor_at(ctx, 10, 5) == "resize-ew"
    assert tool.cursor_at(ctx, 6, 5) == "move"
    assert tool.cursor_at(ctx, 0, 0) is None
    grip = spin_grip(tool, ctx)
    assert tool.cursor_at(ctx, round(grip.x), round(grip.y)) == "rotate"


#: A square selection at rest, and after a quarter turn clockwise. Written out
#: by hand rather than derived, because deriving them would be a second copy of
#: the bucketing arithmetic and would agree with it however wrong it was.
#:
#: Read the second row against the first: every handle has taken the cursor of
#: the handle two places anticlockwise of it, because a quarter turn is two of
#: the four 45-degree buckets. That shift *is* the property: a table of
#: cursors fixed per handle name would leave both rows identical.
CURSORS_AT_REST = {
    "top-left": "resize-nwse",
    "top": "resize-ns",
    "top-right": "resize-nesw",
    "right": "resize-ew",
    "bottom-right": "resize-nwse",
    "bottom": "resize-ns",
    "left": "resize-ew",
}
CURSORS_AFTER_A_QUARTER_TURN = {
    "top-left": "resize-nesw",
    "top": "resize-ew",
    "top-right": "resize-nwse",
    "right": "resize-ns",
    "bottom-right": "resize-nesw",
    "bottom": "resize-ew",
    "left": "resize-ns",
}


@pytest.mark.parametrize(
    "degrees,expected",
    [(0.0, CURSORS_AT_REST), (90.0, CURSORS_AFTER_A_QUARTER_TURN)],
    ids=["at rest", "quarter turn"],
)
def test_the_resize_cursors_turn_with_the_frame(degrees, expected):
    """Qt has no rotated resize cursor, so a frame that has been turned has to
    re-choose from the four it does have: the handle that was on top is on
    the right after a quarter turn, and must say so."""
    from dataclasses import replace

    from daubed.core.transform import PointF
    from daubed.tools.frame import _resize_cursor

    square = Rect(2, 2, 8, 8)
    doc = make_doc(selection=Selection.from_rect(square))
    tool, ctx, _band, _frame = zoomed(doc)
    tool._gesture.transform = replace(
        tool._gesture.transform,
        angle=math.radians(degrees),
        pivot=PointF(square.x + square.w / 2.0, square.y + square.h / 2.0),
    )
    frame = tool._frame()
    points = dict(tool._gesture.handle_points(frame))
    for name, want in expected.items():
        assert _resize_cursor(frame.centre, points[name]) == want, name


def test_the_cursor_is_a_semantic_name_and_never_a_qt_type():
    """`tools/` is Qt-free and a test enforces it, so the tool says what the
    pointer means and the canvas owns the translation."""
    doc = big_doc()
    tool, ctx, _band, _frame = zoomed(doc)
    assert isinstance(tool.cursor_at(ctx, 10, 8), str)


def test_the_grip_keeps_its_cursor_for_the_whole_drag():
    """A resize routinely pulls the pointer off the handle it started on, and a
    cursor changing under the hand would say the grip had changed."""
    doc = big_doc()
    tool, ctx, _band, _frame = zoomed(doc)
    tool.on_press(ctx, 10, 8)
    tool.on_move(ctx, 6, 5)
    # The pointer is now the frame's own bottom-right corner, so ask somewhere
    # unambiguously interior to it instead once the drag has ended.
    assert tool.cursor_at(ctx, 4, 3) == "resize-nwse"
    tool.on_release(ctx, 6, 5)
    assert tool.cursor_at(ctx, 4, 3) == "move"


def test_nothing_selected_means_no_cursor_opinion():
    tool, ctx, _band, _frame = adopted(make_doc(selection=None))
    assert tool.cursor_at(ctx, 3, 3) is None


# ----------------------------------------------------------------------
# Non-rectangular regions, which is why this waited on the lasso and wand
# ----------------------------------------------------------------------


def test_a_masked_region_moves_without_being_resampled():
    """A whole-pixel move hands the same mask on. Re-rasterising per mouse-move
    would roughen a lasso shape as the drag went on."""
    mask = np.zeros((3, 3), dtype=bool)
    mask[0, :] = True
    mask[:, 0] = True
    source = Selection.from_mask(PATCH, mask)
    doc = make_doc(selection=source)
    tool, ctx, band, _frame = adopted(doc)
    tool.nudge(ctx, 2, 1)
    assert band.last.packed is source.packed
    assert band.last.bounds == PATCH.translated(2, 1)


def test_a_masked_region_survives_a_landing_at_the_edge():
    mask = np.zeros((3, 3), dtype=bool)
    mask[0, :] = True
    mask[:, 0] = True
    doc = make_doc(selection=Selection.from_mask(PATCH, mask))
    tool, ctx, _band, _frame = adopted(doc)
    tool.nudge(ctx, -2, 0)
    tool.commit(ctx)
    doc.validate()
    assert doc.selection.bounds == Rect(0, 2, 3, 3)


# ----------------------------------------------------------------------
# Redoing what a Ctrl+Z stepped back through
# ----------------------------------------------------------------------
#
# `MoveTool`'s arrangement with the pixels taken out: nothing was written, so
# an un-discard is three fields and a re-show. What is not the same is the
# window around it: a Ctrl+Z here reaches `adopt_selection` on the way back,
# which is why that method is the one path that re-reads the document without
# dropping a pending step.


def dragged(doc: Document):
    """A tool with the frame adopted and then dragged two pixels right."""
    tool, ctx, band, frame = adopted(doc)
    tool.on_press(ctx, 3, 3)
    tool.on_move(ctx, 5, 3)
    tool.on_release(ctx, 5, 3)
    return tool, ctx, band, frame


def test_a_reverted_frame_transform_comes_back_on_one_redo_press():
    doc = make_doc()
    tool, ctx, band, _frame = dragged(doc)
    moved = tool._gesture.transform
    assert band.last == Selection.from_rect(PATCH.translated(2, 0))

    assert tool.undo_step(ctx) is True
    assert band.last == Selection.from_rect(PATCH)

    assert tool.redo_step(ctx) is True

    assert tool._gesture.transform == moved
    assert band.last == Selection.from_rect(PATCH.translated(2, 0))


def test_two_presses_back_and_two_forward_restore_the_dragged_frame():
    doc = make_doc()
    tool, ctx, band, _frame = dragged(doc)
    moved = tool._gesture.transform

    tool.undo_step(ctx)
    tool.discard_for_step_back(ctx)
    assert tool.is_live is False

    assert tool.redo_step(ctx) is True, "the frame comes back first"
    assert tool.redo_step(ctx) is True, "then the transform it displaced"

    assert tool.is_live is True
    assert tool._gesture.transform == moved
    assert band.last == Selection.from_rect(PATCH.translated(2, 0))


def test_the_discard_record_is_what_carries_the_revert_underneath_it():
    """**The reason the second record exists at all here.** Its own payload is
    often what `adopt_selection` would have put back anyway; what would be lost
    without it is the transform revert beneath, since `on_cancel` empties the
    slot. Two presses back have to answer to two presses forward."""
    doc = make_doc()
    tool, ctx, _band, _frame = dragged(doc)
    moved = tool._gesture.transform
    tool.undo_step(ctx)

    tool.discard_for_step_back(ctx)
    tool.redo_step(ctx)

    assert tool.can_redo_step(ctx) is True, "the revert survived the discard"
    tool.redo_step(ctx)
    assert tool._gesture.transform == moved


def test_a_re_adopt_between_the_presses_keeps_the_step():
    """**The window's own path, and the one that would silently break this.**
    A Ctrl+Z here ends in `_sync_selection`, which re-adopts the document's
    selection at the identity before the user can press Ctrl+Y. Clearing the
    slot in `adopt_selection` (as every other document-re-reading path does)
    would destroy the record between the press that made it and the press
    that spends it.
    """
    doc = make_doc()
    tool, ctx, band, _frame = dragged(doc)
    moved = tool._gesture.transform
    tool.undo_step(ctx)

    tool.adopt_selection(ctx)  # what the window does on the way back

    assert tool.redo_step(ctx) is True
    assert tool._gesture.transform == moved
    assert band.last == Selection.from_rect(PATCH.translated(2, 0))


def test_escape_leaves_the_frame_with_nothing_to_redo():
    doc = make_doc()
    tool, ctx, _band, _frame = dragged(doc)

    tool.on_cancel(ctx)  # what Escape reaches

    assert tool.can_redo_step(ctx) is False
    assert tool.redo_step(ctx) is False


def test_a_restored_frame_survives_a_selection_change():
    """`_sync_transform_frames` re-adopts on every selection change and
    declines only while a grip is held or the transform is off the identity.
    A restored frame sitting at a *moved* transform therefore declines, and
    keeps what the redo put back, asserted rather than assumed."""
    doc = make_doc()
    tool, ctx, band, _frame = dragged(doc)
    tool.undo_step(ctx)
    tool.redo_step(ctx)

    tool.adopt_selection(ctx)

    assert band.last == Selection.from_rect(PATCH.translated(2, 0))
    assert tool._source == Selection.from_rect(PATCH)


def test_a_discarded_frame_is_refused_once_the_document_has_moved_on():
    doc = make_doc()
    tool, ctx, _band, _frame = dragged(doc)
    tool.undo_step(ctx)
    tool.discard_for_step_back(ctx)

    commands.set_selection(doc, Selection.from_rect(Rect(0, 0, 4, 4)))

    assert tool.can_redo_step(ctx) is False
    assert tool.redo_step(ctx) is False


def test_a_commit_drops_a_pending_redo():
    """A landed region is a pushed history item, which makes the redo branch
    unreachable for the same reason `HistoryStack.push` clears its own."""
    doc = make_doc()
    tool, ctx, _band, _frame = dragged(doc)
    tool.undo_step(ctx)
    assert tool.can_redo_step(ctx) is True

    tool.on_press(ctx, 3, 3)
    tool.on_move(ctx, 4, 3)
    tool.on_release(ctx, 4, 3)
    tool.commit(ctx)

    assert tool.can_redo_step(ctx) is False


@pytest.mark.parametrize(
    "carry_on",
    [
        pytest.param(lambda tool, ctx: tool.nudge(ctx, 1, 0), id="a-nudge"),
        pytest.param(lambda tool, ctx: tool.on_press(ctx, 3, 3), id="a-fresh-grip"),
    ],
)
def test_carrying_on_drops_a_pending_frame_redo(carry_on):
    doc = make_doc()
    tool, ctx, _band, _frame = dragged(doc)
    tool.undo_step(ctx)
    assert tool.can_redo_step(ctx) is True

    carry_on(tool, ctx)

    assert tool.can_redo_step(ctx) is False


def test_a_press_that_misses_the_frame_keeps_a_pending_frame_redo():
    doc = make_doc()
    tool, ctx, _band, _frame = dragged(doc)
    tool.undo_step(ctx)

    tool.on_press(ctx, 9, 7)

    assert tool.can_redo_step(ctx) is True


def test_forgetting_the_frames_step_history_withdraws_the_offer():
    doc = make_doc()
    tool, ctx, _band, _frame = dragged(doc)
    tool.undo_step(ctx)

    tool.forget_step_history()

    assert tool.can_redo_step(ctx) is False
