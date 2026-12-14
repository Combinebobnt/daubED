"""The Move tool: lifting, staying live, and costing exactly one undo press.

Qt-free like the tool, so press/move/release are driven directly. The things
worth guarding are the ones a running window would not settle either way: that
a whole gesture is one history item rather than two, that the source hole
appears immediately while the destination is untouched for the whole drag,
that landing happens only on an explicit action rather than an incidental
click, and that the selection highlight tracks the piece rather than the
place it came from.

**The erase-timing model is Paint.NET's, by the user's explicit instruction
after testing an earlier draft that deferred it.** That draft erased the hole
only at commit, on the theory that nothing should be destroyed before the
gesture finished, but against the convention this tool means to match, the
*source* showing a hole at once is what says the pixels have been picked up,
and the thing that actually needed protecting was always the *destination*,
which `commit` only ever writes once, on landing, regardless of which draft is
running.

**Landing is deliberately narrow.** A press outside the floating piece used to
commit it; now it does nothing at all, matching the same convention: the
piece stays live until Ctrl+D, Enter, a tool switch, or a document swap, never
a stray click while repositioning.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import clipboard
from daubed.core.document import Document
from daubed.core.geometry import Point, Rect, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection, pack_mask
from daubed.core.transform import Resample, transformed_block
from daubed.tools.base import MOD_CONSTRAIN, MOD_SECONDARY, ToolContext
from daubed.tools.move import INDEXED_SAMPLING_REASON, TOO_LARGE_FOR_ROTSPRITE, MoveTool

SIZE = Size(10, 8)
PATCH = Rect(2, 2, 3, 3)


def make_palette(*, transparent: bool = True) -> Palette:
    entries = np.zeros((4, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[0] = (10, 20, 30, 255)
    entries[1] = (200, 30, 30, 255)
    entries[2] = (30, 200, 30, 255)
    entries[3] = (30, 30, 200, 255)
    if transparent:
        # Index 2, not 0: every indexed fixture in this suite putting the
        # transparent index at 0 is a known trap here, because it makes a
        # zero fill accidentally correct.
        entries[2] = (0, 0, 0, 0)
    return Palette(entries=entries, trns_length=4 if transparent else 0)


def make_doc(*, transparent: bool = True) -> Document:
    pixels = np.zeros((SIZE.h, SIZE.w), dtype=np.uint8)
    pixels[PATCH.slices()] = 1
    doc = Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Base")],
        palette=make_palette(transparent=transparent),
    )
    doc.selection = Selection.from_rect(PATCH)
    return doc


class Recorder:
    def __init__(self) -> None:
        self.shown: list[object] = []

    def __call__(self, value) -> None:
        self.shown.append(value)

    @property
    def last(self):
        return self.shown[-1] if self.shown else None


def context_for(doc: Document) -> tuple[ToolContext, Recorder]:
    """A context with the floating recorder, and a frame recorder wired in.

    **The frame recorder is installed even though this builder does not hand it
    back.** `ToolContext`'s default for it is a no-op, so a tool pushing a frame
    into a hand-built context would appear to work while showing nothing, and
    every test here would pass with the frame silently missing. The tests that
    actually assert on it use `context_with_frame` below; this one exists so the
    default is never the silent one.
    """
    floating = Recorder()
    return (
        ToolContext(
            document=doc,
            show_floating_preview=floating,
            show_transform_frame=Recorder(),
            show_pixels_in_hand=Recorder(),
        ),
        floating,
    )


def context_with_selection_preview(
    doc: Document,
) -> tuple[ToolContext, Recorder, Recorder]:
    """Like `context_for`, plus the selection-preview recorder.

    A second builder rather than widening `context_for` itself, so the common
    case stays a two-tuple and every existing call site is untouched: only
    the tests that check the highlight following the piece need the third
    value.
    """
    floating = Recorder()
    selection = Recorder()
    ctx = ToolContext(
        document=doc,
        show_floating_preview=floating,
        show_selection_preview=selection,
        show_transform_frame=Recorder(),
        show_pixels_in_hand=Recorder(),
    )
    return ctx, floating, selection


def drag(tool, ctx, start, end) -> None:
    tool.on_press(ctx, *start)
    tool.on_move(ctx, *end)
    tool.on_release(ctx, *end)


# ----------------------------------------------------------------------
# Lifting and staying live
# ----------------------------------------------------------------------


def test_a_press_lifts_the_selection_and_leaves_the_empty_value_behind():
    """**The source hole appears immediately.** Not deferred to commit: the
    pixels being visibly picked up is what says the gesture started."""
    doc = make_doc()
    ctx, _ = context_for(doc)

    MoveTool().on_press(ctx, 3, 3)

    assert (doc.layers[0].pixels[PATCH.slices()] == 2).all(), (
        "the hole is the palette's transparent index, not zero"
    )


def test_the_tool_is_live_after_a_drag_ends():
    """The whole reason `is_live` became a question rather than a class flag:
    the interesting state is *after* the pointer is up."""
    doc = make_doc()
    tool = MoveTool()
    ctx, _ = context_for(doc)

    assert tool.is_live is False
    drag(tool, ctx, (3, 3), (6, 6))
    assert tool.is_live is True


def test_floating_max_index_reads_the_piece_inside_its_mask():
    """What a palette attach has to count, since the lift erased it from the
    layer. None with nothing floating; a masked-out cell never lands, so its
    index 3 does not count while the piece's own 1 does."""
    doc = make_doc()
    doc.layers[0].pixels[2, 2] = 3
    mask = np.ones((PATCH.h, PATCH.w), dtype=bool)
    mask[0, 0] = False
    doc.selection = Selection.from_mask(PATCH, mask)
    tool = MoveTool()
    ctx, _ = context_for(doc)

    assert tool.floating_max_index is None
    tool.on_press(ctx, 3, 3)
    assert tool.is_live is True
    assert tool.floating_max_index == 1
    tool.on_cancel(ctx)
    assert tool.floating_max_index is None


def test_the_destination_is_untouched_for_the_whole_live_period():
    """**The user's own report, pinned as a test.** "Dragging the selection
    over another part of the image shouldn't cut any of those pixels". The
    source hole is expected and immediate, but everywhere the floating piece
    passes over on its way to being dropped must stay exactly as it was until
    the move actually lands.
    """
    doc = make_doc()
    # A distinct value at exactly where the piece will end up sitting: the
    # region the floating overlay visually covers once dragged there, and
    # disjoint from PATCH so this cannot be measuring the source hole by
    # accident.
    doc.layers[0].pixels[5:8, 5:8] = 3
    waypoint = doc.layers[0].pixels[5:8, 5:8].copy()
    tool = MoveTool()
    ctx, floating = context_for(doc)

    tool.on_press(ctx, 3, 3)
    tool.on_move(ctx, 6, 6)  # the piece now visually sits over the waypoint

    assert floating.last is not None, "it went to the preview callback"
    assert np.array_equal(doc.layers[0].pixels[5:8, 5:8], waypoint), (
        "content the piece is visually sitting over must stay untouched "
        "until commit"
    )
    assert not doc.history.can_undo, "and nothing was recorded yet"


def test_the_piece_follows_the_pointer_by_where_it_was_grabbed():
    doc = make_doc()
    tool = MoveTool()
    ctx, _ = context_for(doc)

    # Grabbed one pixel in from the patch's corner, so a drop at (6, 6) puts
    # the corner at (5, 5) rather than at the pointer.
    drag(tool, ctx, (3, 3), (6, 6))

    assert tool._piece.origin == Point(5, 5)


def test_a_nudge_moves_the_piece_a_whole_pixel_at_any_zoom():
    doc = make_doc()
    tool = MoveTool()
    ctx, _ = context_for(doc)
    drag(tool, ctx, (3, 3), (6, 6))

    assert tool.nudge(ctx, -1, 0) is True

    assert tool._piece.origin == Point(4, 5)


def test_nudging_a_tool_holding_nothing_over_a_real_selection_lifts_and_moves():
    """**Inverted from the tool's earlier behaviour.** An arrow key with
    nothing yet floating used to do nothing at all over a real selection,
    an asymmetry with `MoveBoundsTool`, which has always let a nudge start its
    own gesture. An arrow key is now as valid a way to begin as a press is."""
    doc = make_doc()
    ctx, _ = context_for(doc)
    tool = MoveTool()

    assert tool.nudge(ctx, 1, 0) is True

    assert tool.is_live is True
    assert (doc.layers[0].pixels[PATCH.slices()] == 2).all(), (
        "the lift's hole, exactly as a press would have left it"
    )


def test_nudging_a_locked_layer_refuses_and_writes_nothing():
    """The same gate `on_press` applies, reached without a press: a nudge
    that skipped it would erase a locked layer's pixels."""
    doc = make_doc()
    doc.layers[0].locked = True
    original = doc.layers[0].pixels.copy()
    ctx, _ = context_for(doc)
    messages = []
    ctx.show_status = messages.append

    assert MoveTool().nudge(ctx, 1, 0) is False
    assert np.array_equal(doc.layers[0].pixels, original)
    assert not doc.history.can_undo
    assert messages == [f"{doc.layers[0].name} is locked."]


# ----------------------------------------------------------------------
# The selection highlight follows the piece
# ----------------------------------------------------------------------


def test_the_selection_preview_follows_the_piece_as_it_drags():
    """The committed selection still names the original location for the
    whole live period; the still band the canvas draws from this preview is
    what makes the highlight move with the content instead of staying behind
    it."""
    doc = make_doc()
    tool = MoveTool()
    ctx, _, selection = context_with_selection_preview(doc)

    drag(tool, ctx, (3, 3), (6, 6))

    assert selection.last == Selection.from_rect(Rect(5, 5, 3, 3))

    tool.nudge(ctx, -1, 0)

    assert selection.last == Selection.from_rect(Rect(4, 5, 3, 3))


def test_committing_clears_the_selection_preview():
    doc = make_doc()
    tool = MoveTool()
    ctx, _, selection = context_with_selection_preview(doc)
    drag(tool, ctx, (3, 3), (6, 6))

    tool.commit(ctx)

    assert selection.last is None


def test_cancelling_clears_the_selection_preview():
    doc = make_doc()
    tool = MoveTool()
    ctx, _, selection = context_with_selection_preview(doc)
    drag(tool, ctx, (3, 3), (6, 6))

    tool.on_cancel(ctx)

    assert selection.last is None


# ----------------------------------------------------------------------
# Committing
# ----------------------------------------------------------------------


def test_a_whole_gesture_costs_exactly_one_undo_press():
    """**The defect this tool was most likely to ship with.** The pixels and
    the selection both move, and recorded separately the second press would
    appear to do nothing. Still true with the source erased immediately: the
    "before" clone is taken once, at the lift, regardless of when the erase
    that follows it happens."""
    doc = make_doc()
    tool = MoveTool()
    ctx, _ = context_for(doc)

    drag(tool, ctx, (3, 3), (6, 6))
    tool.nudge(ctx, 1, 1)
    tool.commit(ctx)

    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_description == "Move"


def test_one_undo_puts_back_both_the_pixels_and_the_selection():
    doc = make_doc()
    original = doc.layers[0].pixels.copy()
    tool = MoveTool()
    ctx, _ = context_for(doc)

    drag(tool, ctx, (3, 3), (6, 6))
    tool.commit(ctx)
    assert doc.selection == Selection.from_rect(Rect(5, 5, 3, 3))

    doc.history.undo(doc)

    assert np.array_equal(doc.layers[0].pixels, original)
    assert doc.selection == Selection.from_rect(PATCH)


def test_redo_puts_the_move_back():
    doc = make_doc()
    tool = MoveTool()
    ctx, _ = context_for(doc)
    drag(tool, ctx, (3, 3), (6, 6))
    tool.commit(ctx)
    doc.history.undo(doc)

    doc.history.redo(doc)

    assert (doc.layers[0].pixels[5:8, 5:8] == 1).all()
    assert doc.selection == Selection.from_rect(Rect(5, 5, 3, 3))


def test_a_commit_clears_the_preview_and_ends_the_live_period():
    doc = make_doc()
    tool = MoveTool()
    ctx, floating = context_for(doc)
    drag(tool, ctx, (3, 3), (6, 6))

    tool.commit(ctx)

    assert tool.is_live is False
    assert floating.last is None


def test_committing_with_nothing_held_does_nothing_at_all():
    """Every commit call site fires regardless of what the tool is doing, so
    this is the precondition the whole commit path relies on."""
    doc = make_doc()
    ctx, _ = context_for(doc)
    MoveTool().commit(ctx)
    assert not doc.history.can_undo


def test_content_dragged_off_the_edge_is_clipped_at_the_commit():
    doc = make_doc()
    tool = MoveTool()
    ctx, _ = context_for(doc)

    drag(tool, ctx, (3, 3), (0, 0))  # corner lands at (-1, -1)
    tool.commit(ctx)

    assert (doc.layers[0].pixels[0:2, 0:2] == 1).all()
    assert doc.selection == Selection.from_rect(Rect(0, 0, 2, 2))


def test_a_piece_dropped_back_over_its_own_start_shows_the_stamp_not_the_hole():
    """The erase happened long before this, at the lift; the stamp at commit
    is what runs last and wins on the overlap, purely because it runs later in
    time: there is no ordering decision left to make inside `commit` itself
    now that the erase is not made there at all."""
    doc = make_doc()
    tool = MoveTool()
    ctx, _ = context_for(doc)

    drag(tool, ctx, (3, 3), (4, 4))  # a one-pixel drag, guaranteed to overlap
    tool.commit(ctx)

    assert (doc.layers[0].pixels[PATCH.translated(1, 1).slices()] == 1).all(), (
        "the overlap must show the moved content, not the empty value"
    )


def test_a_press_outside_the_piece_does_nothing():
    """**The user's instruction, after testing.** Paint.NET convention: a
    click elsewhere is not "finished with it": the piece stays exactly
    where it was, live, waiting for a press that lands on it or an explicit
    commit."""
    doc = make_doc()
    tool = MoveTool()
    ctx, _ = context_for(doc)
    drag(tool, ctx, (3, 3), (6, 6))
    origin_before = tool._piece.origin

    tool.on_press(ctx, 0, 0)

    assert tool.is_live is True
    assert tool._piece.origin == origin_before
    assert not doc.history.can_undo


def test_a_press_back_on_the_piece_picks_it_up_again():
    doc = make_doc()
    tool = MoveTool()
    ctx, _ = context_for(doc)
    drag(tool, ctx, (3, 3), (6, 6))

    drag(tool, ctx, (6, 6), (7, 7))

    assert tool.is_live is True
    assert tool._piece.origin == Point(6, 6)
    assert not doc.history.can_undo, "still one gesture, still unrecorded"


# ----------------------------------------------------------------------
# Cancelling and refusing
# ----------------------------------------------------------------------


def test_a_cancel_restores_the_erased_hole():
    """**Cancel has real work to do again**, now that the erase happens at the
    lift rather than the commit: Escape's meaning is "put it back exactly as
    it was", which now means undoing a write that already happened rather than
    discarding one that never did."""
    doc = make_doc()
    original = doc.layers[0].pixels.copy()
    tool = MoveTool()
    ctx, floating = context_for(doc)
    drag(tool, ctx, (3, 3), (6, 6))
    assert not np.array_equal(doc.layers[0].pixels, original), (
        "the hole must already be there for this test to mean anything"
    )

    tool.on_cancel(ctx)

    assert np.array_equal(doc.layers[0].pixels, original)
    assert not doc.history.can_undo
    assert tool.is_live is False
    assert floating.last is None


@pytest.mark.parametrize("how", ["locked", "hidden"])
def test_a_piece_whose_layer_is_refused_after_the_lift_is_put_back(how):
    """The hole is already cut, so a refused commit has to restore the layer
    as Escape does rather than stamp the piece or leave the hole unrecorded.
    Set directly rather than by command, so the history holds only the tool's."""
    doc = make_doc()
    original = doc.layers[0].pixels.copy()
    selection = doc.selection
    tool = MoveTool()
    ctx, floating = context_for(doc)
    messages = []
    ctx.show_status = messages.append
    drag(tool, ctx, (3, 3), (6, 6))
    assert not np.array_equal(doc.layers[0].pixels, original)  # the hole is there
    assert messages == [], "an accepted press says nothing"

    if how == "locked":
        doc.layers[0].locked = True
    else:
        doc.layers[0].visible = False
    tool.commit(ctx)

    assert np.array_equal(doc.layers[0].pixels, original)
    assert doc.history.undo_items() == ()
    assert doc.selection == selection
    assert tool.is_live is False
    assert floating.last is None
    assert messages == [f"Not applied: {doc.layers[0].name} is {how}."]


def test_a_palette_with_no_transparent_index_refuses_to_lift():
    """There is no colour meaning "empty" in such a palette, and filling with
    index 0 would paint a real colour into the hole. The refusal happens
    before anything is written, so there is nothing to undo."""
    doc = make_doc(transparent=False)
    original = doc.layers[0].pixels.copy()
    tool = MoveTool()
    ctx, _ = context_for(doc)

    tool.on_press(ctx, 3, 3)

    assert tool.is_live is False
    assert np.array_equal(doc.layers[0].pixels, original)


def test_nothing_selected_means_the_whole_image_moves():
    """**Inverted from the tool's earlier behaviour.** No selection now
    stands for "everything", as if Ctrl+A had run first, rather than leaving
    a press with nothing to do."""
    doc = make_doc()
    doc.selection = None
    tool = MoveTool()
    ctx, _ = context_for(doc)

    tool.on_press(ctx, 3, 3)

    assert tool.is_live is True


def test_a_whole_image_lift_still_refuses_with_no_transparent_index():
    """The sibling of `test_a_palette_with_no_transparent_index_refuses_to_lift`
    for the implicit region: the refusal has to survive the fallback too,
    rather than the fallback bypassing the check that guards a real
    selection."""
    doc = make_doc(transparent=False)
    doc.selection = None
    original = doc.layers[0].pixels.copy()
    tool = MoveTool()
    ctx, _ = context_for(doc)

    tool.on_press(ctx, 3, 3)

    assert tool.is_live is False
    assert np.array_equal(doc.layers[0].pixels, original)


def test_undo_after_a_whole_image_move_restores_no_selection_in_one_press():
    """The control for the claim that `None` and `Selection.all_of` stay
    distinguishable at rest: the implicit region is a local stand-in only
    until the commit, so undoing the move has to put the document back to
    having *no* selection, not to a whole-image one, in a single press."""
    doc = make_doc()
    doc.selection = None
    original = doc.layers[0].pixels.copy()
    tool = MoveTool()
    ctx, _ = context_for(doc)

    drag(tool, ctx, (3, 3), (4, 3))
    tool.commit(ctx)
    assert len(doc.history.undo_items()) == 1
    assert doc.selection is not None

    doc.history.undo(doc)

    assert doc.selection is None
    assert np.array_equal(doc.layers[0].pixels, original)


def test_after_a_whole_image_move_the_selection_is_the_moved_region():
    """Proof the gesture really moved something, rather than leaving
    `Selection.all_of` sitting there unmoved: the selection lands trimmed
    from the leading edge, exactly as `clipboard.stamp` clips the pixels."""
    doc = make_doc()
    doc.selection = None
    tool = MoveTool()
    ctx, _ = context_for(doc)

    drag(tool, ctx, (3, 3), (4, 3))
    tool.commit(ctx)

    assert doc.selection == Selection.from_rect(Rect(1, 0, 9, 8))


def test_a_locked_layer_refuses():
    doc = make_doc()
    doc.layers[0].locked = True
    original = doc.layers[0].pixels.copy()
    tool = MoveTool()
    ctx, _ = context_for(doc)
    messages = []
    ctx.show_status = messages.append

    tool.on_press(ctx, 3, 3)

    assert tool.is_live is False
    assert np.array_equal(doc.layers[0].pixels, original)
    assert messages == [f"{doc.layers[0].name} is locked."]


# ----------------------------------------------------------------------
# Adopting a paste
# ----------------------------------------------------------------------


def test_an_adopted_block_floats_without_lifting_anything():
    doc = make_doc()
    original = doc.layers[0].pixels.copy()
    tool = MoveTool()
    ctx, floating = context_for(doc)
    block = clipboard.lift(doc, doc.selection).moved_to(Point(6, 1))

    assert tool.adopt(ctx, block) is True

    assert tool.is_live is True
    assert floating.last is block
    assert np.array_equal(doc.layers[0].pixels, original), "a paste erases nothing"


def test_undoing_an_adopted_block_removes_it_and_puts_nothing_back():
    doc = make_doc()
    original = doc.layers[0].pixels.copy()
    tool = MoveTool()
    ctx, _ = context_for(doc)
    tool.adopt(ctx, clipboard.lift(doc, doc.selection).moved_to(Point(6, 1)))

    tool.commit(ctx)
    assert (doc.layers[0].pixels[1:4, 6:9] == 1).all()

    doc.history.undo(doc)

    assert np.array_equal(doc.layers[0].pixels, original)


def test_adopting_onto_a_hidden_layer_refuses():
    doc = make_doc()
    block = clipboard.lift(doc, doc.selection)
    doc.layers[0].visible = False
    tool = MoveTool()
    ctx, _ = context_for(doc)
    messages = []
    ctx.show_status = messages.append

    assert tool.adopt(ctx, block) is False
    assert tool.is_live is False
    assert messages == [f"{doc.layers[0].name} is hidden."]


# ----------------------------------------------------------------------
# undo_step: one press reverses the drag, a second discards the lift
# ----------------------------------------------------------------------


def test_undo_step_reverses_a_drag_back_to_where_the_piece_landed():
    doc = make_doc()
    original = doc.layers[0].pixels.copy()
    tool = MoveTool()
    ctx, floating = context_for(doc)

    drag(tool, ctx, (3, 3), (6, 1))
    assert tool._piece.origin == Point(5, 0)

    assert tool.undo_step(ctx) is True

    assert tool.is_live is True, "one step back must not discard the piece"
    assert tool._piece.origin == PATCH.top_left
    assert floating.last is tool._piece
    # The source hole is untouched by stepping the position back: only
    # where the piece is shown moves, not what was erased to lift it.
    assert not np.array_equal(doc.layers[0].pixels, original)


def test_undo_step_collapses_several_moves_into_one_press():
    doc = make_doc()
    tool = MoveTool()
    ctx, _ = context_for(doc)

    drag(tool, ctx, (3, 3), (6, 1))
    tool.nudge(ctx, 2, 2)
    drag(tool, ctx, (7, 3), (0, 0))
    assert tool._piece.origin != PATCH.top_left

    assert tool.undo_step(ctx) is True

    assert tool._piece.origin == PATCH.top_left, (
        "however many moves happened, one press returns to the landed origin"
    )


def test_undo_step_with_nothing_moved_does_nothing_and_stays_live():
    """A fresh lift or paste has nowhere to step back to: the caller's job
    (`CanvasWidget.step_back_or_cancel`) is to fall through to `on_cancel`
    when this returns False, not this method's."""
    doc = make_doc()
    tool = MoveTool()
    ctx, _ = context_for(doc)
    tool.adopt(ctx, clipboard.lift(doc, doc.selection).moved_to(Point(6, 1)))

    assert tool.undo_step(ctx) is False
    assert tool.is_live is True


def test_undo_step_on_a_tool_holding_nothing_does_nothing():
    tool = MoveTool()
    doc = make_doc()
    ctx, _ = context_for(doc)

    assert tool.undo_step(ctx) is False


def test_two_undo_steps_match_a_fresh_pastes_single_cancel():
    """The behaviour this was built for: drag, one Ctrl-Z reverts the
    position, a second discards the piece entirely, landing in the same
    state a Ctrl-Z on a never-moved paste reaches in one press."""
    doc = make_doc()
    original = doc.layers[0].pixels.copy()
    tool = MoveTool()
    ctx, _ = context_for(doc)

    drag(tool, ctx, (3, 3), (6, 1))

    assert tool.undo_step(ctx) is True
    assert tool.is_live is True

    assert tool.undo_step(ctx) is False, "nothing left to step back through"
    tool.on_cancel(ctx)

    assert tool.is_live is False
    assert np.array_equal(doc.layers[0].pixels, original)


# ----------------------------------------------------------------------
# A palette recoloured under a floating piece
# ----------------------------------------------------------------------


def test_a_palette_change_with_nothing_lifted_does_nothing():
    doc = make_doc()
    tool = MoveTool()
    ctx, floating = context_for(doc)
    commands.set_palette(doc, doc.palette.with_entry(1, (9, 9, 9, 255)))

    tool.options_changed(ctx)

    assert tool._source is None
    assert floating.shown == []


def test_an_unchanged_palette_leaves_the_floating_source_alone():
    """A primary or secondary colour change reaches `options_changed` too,
    and must not rebuild or redraw anything."""
    doc = make_doc()
    tool = MoveTool()
    ctx, floating = context_for(doc)
    drag(tool, ctx, (3, 3), (6, 6))
    before, pushes = tool._source, len(floating.shown)

    tool.options_changed(ctx)

    assert tool._source is before
    assert len(floating.shown) == pushes


def test_a_recoloured_palette_rebases_the_floating_source_and_keeps_its_place():
    """The piece keeps the palette it was lifted under otherwise, and shows
    the old colour until it lands, even though landing writes indices and so
    lands the new one."""
    doc = make_doc()
    tool = MoveTool()
    ctx, floating = context_for(doc)
    drag(tool, ctx, (3, 3), (6, 6))
    tool.nudge(ctx, 1, 0)
    pixels, origin = tool._source.pixels, tool._piece.origin

    commands.set_palette(doc, doc.palette.with_entry(1, (9, 9, 9, 255)))
    tool.options_changed(ctx)

    assert tool._source.palette is doc.palette
    assert tool._source.pixels is pixels, "indices are kept, not rebuilt"
    assert tool._piece.origin == origin, "the nudge survives"
    assert floating.last is tool._piece
    assert tool._piece.palette is doc.palette
    assert tool.is_live is True


# ----------------------------------------------------------------------
# The handle frame: resizing and rotating the pixels
# ----------------------------------------------------------------------


#: A patch with room in the middle. `make_doc`'s 3x3 is smaller than the frame's
#: handles are, so every press inside it lands on one and the interior cannot be
#: reached at all, and `HANDLE_SHARE_OF_FRAME` shrinking them does not save it.
#: A second fixture rather than a wider first one: the tests above pin behaviour
#: at that size and must go on doing so.
BIG_PATCH = Rect(4, 4, 8, 8)
BIG_SIZE = Size(24, 24)


def big_doc() -> Document:
    pixels = np.zeros((BIG_SIZE.h, BIG_SIZE.w), dtype=np.uint8)
    pixels[BIG_PATCH.slices()] = 1
    # A second value inside the patch, so a rotation cannot pass by handing
    # back a uniform block that merely landed in the right place.
    pixels[BIG_PATCH.y, BIG_PATCH.x] = 3
    doc = Document(
        size=BIG_SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Base")],
        palette=make_palette(),
    )
    doc.selection = Selection.from_rect(BIG_PATCH)
    return doc


def big_rgba_doc() -> Document:
    """`big_doc`, but truecolour.

    Every fixture above this point is indexed, so nothing in this file has
    ever driven `MoveTool` over an `(h, w, 4)` block: `resample_pixels` is
    oracle-tested for RGBA and the tool is exercised end to end, but never
    both at once. This is what closes that gap.
    """
    pixels = np.zeros((BIG_SIZE.h, BIG_SIZE.w, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    pixels[BIG_PATCH.slices()] = (200, 30, 30, 255)
    # A second colour inside the patch, so a rotation cannot pass by handing
    # back a uniform block that merely landed in the right place.
    pixels[BIG_PATCH.y, BIG_PATCH.x] = (30, 30, 200, 255)
    doc = Document(
        size=BIG_SIZE,
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="Base")],
    )
    doc.selection = Selection.from_rect(BIG_PATCH)
    return doc


def ragged_selection() -> Selection:
    """An L over `BIG_PATCH`: the middle of the patch is a hole."""
    window = np.zeros((BIG_PATCH.h, BIG_PATCH.w), dtype=bool)
    window[0, :] = True
    window[:, 0] = True
    return Selection(bounds=BIG_PATCH, packed=pack_mask(window))


def context_with_frame(doc: Document, scale: float = 4.0):
    """`context_for`, plus the frame recorder handed back and a view scale.

    The scale is load-bearing rather than decorative: handle hit testing is in
    *screen* pixels, so at 1x the eight handles on an 8x8 region crowd out its
    interior and a press meant for the middle lands on one of them.
    """
    floating, frame = Recorder(), Recorder()
    ctx = ToolContext(
        document=doc,
        show_floating_preview=floating,
        show_transform_frame=frame,
        show_pixels_in_hand=Recorder(),
        scale=scale,
    )
    return ctx, floating, frame


def lifted(doc: Document):
    """A tool with the selection picked up and nothing else done to it."""
    tool = MoveTool()
    ctx, floating, frame = context_with_frame(doc)
    tool.on_press(ctx, BIG_PATCH.x + 1, BIG_PATCH.y + 1)
    tool.on_release(ctx, BIG_PATCH.x + 1, BIG_PATCH.y + 1)
    return tool, ctx, floating, frame


def resize_from_corner(tool, ctx, to: tuple[int, int]) -> None:
    tool.on_press(ctx, BIG_PATCH.right, BIG_PATCH.bottom)
    tool.on_move(ctx, *to)
    tool.on_release(ctx, *to)


def rotate_with_the_right_button(tool, ctx, to: tuple[int, int]) -> None:
    middle = (BIG_PATCH.x + 4, BIG_PATCH.y + 4)
    tool.on_press(ctx, *middle, MOD_SECONDARY)
    tool.on_move(ctx, *to, MOD_SECONDARY)
    tool.on_release(ctx, *to, MOD_SECONDARY)


def test_a_right_drag_rotates_by_the_exact_pointer_inside_one_image_pixel():
    """`ctx.pointer` reaches the Move tool's rotation as well as the bounds
    tool's: two pointers in the same floored pixel give different angles."""
    from daubed.core.transform import PointF

    doc = big_doc()
    tool, ctx, _floating, _frame = lifted(doc)
    middle = (BIG_PATCH.x + 4, BIG_PATCH.y + 4)
    ctx.pointer = PointF(middle[0] + 0.5, middle[1] + 0.5)
    tool.on_press(ctx, *middle, MOD_SECONDARY)

    angles = []
    for fx in (0.1, 0.9):
        px, py = BIG_PATCH.x + 9 + fx, BIG_PATCH.y + 1.1
        ctx.pointer = PointF(px, py)
        tool.on_move(ctx, int(px), int(py), MOD_SECONDARY)
        angles.append(tool._gesture.transform.angle)

    assert angles[0] != pytest.approx(angles[1])


def test_choosing_the_tool_raises_the_frame_before_any_press():
    """**The user's report, pinned.** Selecting a region and then picking this
    tool used to leave the region merely highlighted: the eight handles only
    appeared once something had been grabbed, which is after the moment they
    were needed to say a resize was available."""
    doc = big_doc()
    tool = MoveTool()
    ctx, _floating, frame = context_with_frame(doc)

    tool.adopt_selection(ctx)

    quad = frame.last
    assert quad is not None
    assert (quad.top_left.x, quad.top_left.y) == (
        float(BIG_PATCH.x),
        float(BIG_PATCH.y),
    )
    assert tool.cursor_at(ctx, BIG_PATCH.right, BIG_PATCH.bottom) == "resize-nwse"


def test_raising_the_frame_lifts_nothing_and_is_not_an_edit():
    """Picking a tool must not change the document. Lifting cuts pixels out, so
    doing it on a tool switch would make cycling `M` past this tool edit twice
    on the way through."""
    doc = big_doc()
    original = doc.layers[0].pixels.copy()
    tool = MoveTool()
    ctx, floating, _frame = context_with_frame(doc)

    tool.adopt_selection(ctx)

    assert tool.is_live is False, "nothing is floating, so nothing needs landing"
    assert floating.last is None
    assert np.array_equal(doc.layers[0].pixels, original)
    assert not doc.history.can_undo


def test_the_band_is_shown_beside_the_pre_lift_frame():
    """The canvas hides the committed selection's ants while a frame is up, so
    a frame with no band beside it reads as having deselected the region."""
    doc = big_doc()
    tool = MoveTool()
    band = Recorder()
    ctx = ToolContext(
        document=doc,
        show_selection_preview=band,
        show_transform_frame=Recorder(),
        scale=4.0,
    )

    tool.adopt_selection(ctx)

    assert band.last == Selection.from_rect(BIG_PATCH)


def test_a_handle_pressed_before_the_lift_lifts_and_starts_the_resize():
    """The handles are drawn from the moment the tool is chosen, so they have
    to work from that moment too: a drawn handle that needs a preparatory
    click elsewhere is worse than no handle."""
    doc = big_doc()
    tool = MoveTool()
    ctx, _floating, _frame = context_with_frame(doc)
    tool.adopt_selection(ctx)

    tool.on_press(ctx, BIG_PATCH.right, BIG_PATCH.bottom)
    tool.on_move(ctx, BIG_PATCH.x + 16, BIG_PATCH.y + 16)

    assert tool.is_live is True, "the press lifted"
    assert tool._piece.size.w > BIG_PATCH.w, "and began a resize, not a drag"


def test_a_press_away_from_the_pre_lift_frame_still_lifts_and_drags():
    """Unchanged from before the frame existed. `_lift` never consulted the
    pointer, so a first press outside the region picks it up all the same:
    only once something is floating does a press off the frame mean "leave
    it alone"."""
    doc = big_doc()
    tool = MoveTool()
    ctx, _floating, _frame = context_with_frame(doc)
    tool.adopt_selection(ctx)

    tool.on_press(ctx, 22, 22)
    tool.on_move(ctx, 21, 20)

    assert tool.is_live is True
    assert tool._piece.origin == Point(BIG_PATCH.x - 1, BIG_PATCH.y - 2)


def test_a_right_drag_on_the_pre_lift_frame_lifts_and_rotates_in_one_gesture():
    """**The user's report, pinned.** Requiring a left press first made the
    right button behave differently here than on the bounds tool with nothing
    behind the difference, and a left press on the frame already lifts, so
    the button was not being kept away from anything a left click could not
    already do."""
    doc = big_doc()
    tool = MoveTool()
    ctx, _floating, _frame = context_with_frame(doc)
    tool.adopt_selection(ctx)

    middle = (BIG_PATCH.x + 4, BIG_PATCH.y + 4)
    tool.on_press(ctx, *middle, MOD_SECONDARY)
    tool.on_move(ctx, BIG_PATCH.x + 9, BIG_PATCH.y + 1, MOD_SECONDARY)

    assert tool.is_live is True, "the right press lifted"
    assert tool._gesture.transform.angle != 0.0, "and turned it, rather than dragging"


def test_a_right_press_off_the_frame_will_not_lift():
    """**What survives of the old refusal, and the part that was load-bearing.**
    A press with no grip still lifts under the primary button, so inheriting
    that here would make a right-click over empty canvas cut the selection out,
    from a button that does nothing anywhere else in the program, at a
    coordinate the user was not pointing at anything with."""
    doc = big_doc()
    original = doc.layers[0].pixels.copy()
    tool = MoveTool()
    ctx, _floating, _frame = context_with_frame(doc)
    tool.adopt_selection(ctx)

    tool.on_press(ctx, 22, 22, MOD_SECONDARY)
    tool.on_move(ctx, 20, 20, MOD_SECONDARY)

    assert tool.is_live is False
    assert np.array_equal(doc.layers[0].pixels, original)


def test_the_tool_says_it_is_carrying_pixels_from_the_moment_it_adopts():
    """What drops the selection wash. Pushed from `_show` alongside the band it
    qualifies, so the two cannot describe different moments, and true before
    the lift as well as after, which is the whole reason the view cannot derive
    it from the floating block it already holds."""
    doc = big_doc()
    tool = MoveTool()
    carrying = Recorder()
    ctx = ToolContext(
        document=doc,
        show_transform_frame=Recorder(),
        show_pixels_in_hand=carrying,
        scale=4.0,
    )

    tool.adopt_selection(ctx)
    assert carrying.last is True, "before anything is lifted"

    tool.on_press(ctx, BIG_PATCH.x + 4, BIG_PATCH.y + 4)
    assert carrying.last is True, "and still after"

    tool.commit(ctx)
    assert carrying.last is False


def test_standing_down_says_the_pixels_are_no_longer_in_hand():
    doc = big_doc()
    tool = MoveTool()
    carrying = Recorder()
    ctx = ToolContext(
        document=doc,
        show_transform_frame=Recorder(),
        show_pixels_in_hand=carrying,
        scale=4.0,
    )
    tool.adopt_selection(ctx)

    tool.stand_down(ctx)

    assert carrying.last is False


def test_standing_down_before_a_lift_takes_the_frame_with_it():
    doc = big_doc()
    tool = MoveTool()
    ctx, _floating, frame = context_with_frame(doc)
    tool.adopt_selection(ctx)
    assert frame.last is not None

    tool.stand_down(ctx)

    assert frame.last is None


def test_a_cancel_before_any_lift_leaves_the_frame_alone():
    """**Focus loss and Escape both reach here.** Nothing was written, so there
    is nothing to restore, and dropping the frame would take the handles away
    with no path that puts them back, the window only re-raising them on a
    selection change."""
    doc = big_doc()
    tool = MoveTool()
    ctx, _floating, frame = context_with_frame(doc)
    tool.adopt_selection(ctx)

    tool.on_cancel(ctx)

    assert frame.last is not None
    assert tool.cursor_at(ctx, BIG_PATCH.x + 4, BIG_PATCH.y + 4) == "move"


def test_adopting_declines_while_a_piece_is_floating():
    """That piece's frame is derived from where it now sits; a selection change
    underneath must not drag the frame back to the region's outline."""
    doc = big_doc()
    tool, ctx, _floating, _frame = lifted(doc)
    tool.on_press(ctx, BIG_PATCH.x + 4, BIG_PATCH.y + 4)
    tool.on_move(ctx, BIG_PATCH.x + 7, BIG_PATCH.y + 7)
    tool.on_release(ctx, BIG_PATCH.x + 7, BIG_PATCH.y + 7)
    moved = tool._piece.origin

    doc.selection = Selection.from_rect(Rect(0, 0, 4, 4))
    tool.adopt_selection(ctx)

    assert tool._piece.origin == moved


def test_lifting_raises_the_handle_frame_around_the_piece():
    tool, ctx, _floating, frame = lifted(big_doc())

    quad = frame.last
    assert quad is not None, "the frame is up the moment pixels are floating"
    assert (quad.top_left.x, quad.top_left.y) == (
        float(BIG_PATCH.x),
        float(BIG_PATCH.y),
    )
    assert tool.cursor_at(ctx, BIG_PATCH.x + 4, BIG_PATCH.y + 4) == "move"


def test_the_frame_comes_down_when_the_piece_is_committed():
    doc = big_doc()
    tool, ctx, _floating, frame = lifted(doc)
    tool.commit(ctx)
    assert frame.last is None
    assert tool.cursor_at(ctx, 5, 5) is None


def test_a_corner_handle_resizes_the_floating_pixels():
    doc = big_doc()
    tool, ctx, _floating, _frame = lifted(doc)

    resize_from_corner(tool, ctx, (BIG_PATCH.x + 16, BIG_PATCH.y + 16))

    assert tool._piece.size.w > BIG_PATCH.w
    assert tool._piece.size.h > BIG_PATCH.h


def test_the_constrain_key_on_an_edge_handle_takes_effect_with_the_pointer_still():
    doc = big_doc()
    tool, ctx, _floating, _frame = lifted(doc)
    middle = (BIG_PATCH.right, BIG_PATCH.y + BIG_PATCH.h // 2)
    tool.on_press(ctx, *middle)
    tool.on_move(ctx, middle[0] + 4, middle[1], 0)
    assert tool._gesture.transform.sy == 1.0
    tool.on_modifiers_changed(ctx, middle[0] + 4, middle[1], MOD_CONSTRAIN)
    transform = tool._gesture.transform
    assert transform.sx > 1.0 and transform.sy == pytest.approx(transform.sx)
    tool.on_modifiers_changed(ctx, middle[0] + 4, middle[1], 0)
    assert tool._gesture.transform.sy == 1.0
    tool.on_release(ctx, middle[0] + 4, middle[1], 0)


@pytest.mark.parametrize("shift", [False, True], ids=["plain", "shift"])
def test_an_edge_handle_resizes_one_axis_or_with_shift_both(shift):
    """The floating piece shares the bounds tool's frame, so Shift on a side
    handle scales it proportionally too, growing about its middle row (moved
    down by under a pixel onto the grid)."""
    doc = big_doc()
    tool, ctx, _floating, frame = lifted(doc)
    modifiers = MOD_CONSTRAIN if shift else 0
    middle = (BIG_PATCH.right, BIG_PATCH.y + BIG_PATCH.h // 2)
    tool.on_press(ctx, *middle)
    tool.on_move(ctx, middle[0] + 4, middle[1], modifiers)
    tool.on_release(ctx, middle[0] + 4, middle[1], modifiers)

    transform = tool._gesture.transform
    assert transform.sx > 1.0
    assert tool._piece.size.w > BIG_PATCH.w
    if shift:
        assert transform.sy == pytest.approx(transform.sx)
        assert tool._piece.size.h > BIG_PATCH.h
        ideal = BIG_PATCH.y + BIG_PATCH.h / 2
        assert ideal <= frame.last.centre.y < ideal + 1.0
    else:
        assert transform.sy == 1.0
        assert tool._piece.size.h == BIG_PATCH.h


@pytest.mark.parametrize("offset", range(-6, 9))
def test_a_shift_edge_resize_lands_the_size_a_shift_corner_resize_does(offset):
    """The user's square stays square in pixels: 9x9, as a Shift corner drag at
    the same factor gives, where centring the other axis exactly gave 9x10."""
    doc = big_doc()
    tool, ctx, _floating, _frame = lifted(doc)
    middle = (BIG_PATCH.right, BIG_PATCH.y + BIG_PATCH.h // 2)
    tool.on_press(ctx, *middle)
    tool.on_move(ctx, middle[0] + offset, middle[1], MOD_CONSTRAIN)
    tool.on_release(ctx, middle[0] + offset, middle[1], MOD_CONSTRAIN)
    by_edge = tool._piece.size

    doc = big_doc()
    tool, ctx, _floating, _frame = lifted(doc)
    # Pulled up near the top, so the width's factor is the larger one the
    # corner lock takes.
    to = (BIG_PATCH.right + offset, BIG_PATCH.y + 1)
    tool.on_press(ctx, BIG_PATCH.right, BIG_PATCH.bottom)
    tool.on_move(ctx, *to, MOD_CONSTRAIN)
    tool.on_release(ctx, *to, MOD_CONSTRAIN)
    by_corner = tool._piece.size

    assert by_edge == by_corner


def test_shift_on_an_edge_dragged_past_its_anchor_mirrors_the_piece_one_way():
    """Right edge pulled past the left one with Shift: the piece mirrors left
    to right and shrinks proportionally, but is not also turned upside down."""
    doc = big_doc()
    tool, ctx, _floating, _frame = lifted(doc)
    middle = (BIG_PATCH.right, BIG_PATCH.y + BIG_PATCH.h // 2)
    tool.on_press(ctx, *middle)
    tool.on_move(ctx, BIG_PATCH.x - 3, middle[1], MOD_CONSTRAIN)
    tool.on_release(ctx, BIG_PATCH.x - 3, middle[1], MOD_CONSTRAIN)

    transform = tool._gesture.transform
    assert transform.sx < 0.0
    assert transform.sy == pytest.approx(-transform.sx)


@pytest.mark.parametrize("grip", ["corner", "edge"])
@pytest.mark.parametrize(
    "aspect", [None, "original", "current"], ids=["default", "original", "current"]
)
def test_shift_after_a_stretch_keeps_the_proportions_the_preference_names(aspect, grip):
    """The Move tool follows the same preference as Select Bounds: Shift keeps
    the square piece square (the default), or keeps the stretch an earlier
    drag in the same edit gave it."""
    doc = big_doc()
    tool, ctx, _floating, frame = lifted(doc)
    ctx.shift_aspect = aspect
    middle = (BIG_PATCH.right, BIG_PATCH.y + BIG_PATCH.h // 2)
    tool.on_press(ctx, *middle)
    tool.on_move(ctx, middle[0] + 4, middle[1])
    tool.on_release(ctx, middle[0] + 4, middle[1])
    held = tool._gesture.transform
    assert held.sx > held.sy == 1.0

    handle = frame.last.corners[2] if grip == "corner" else frame.last.edge_midpoints[2]
    tool.on_press(ctx, int(handle.x), int(handle.y))
    assert tool._gesture.grip == ("bottom-right" if grip == "corner" else "bottom")
    tool.on_move(ctx, int(handle.x), int(handle.y) + 3, MOD_CONSTRAIN)
    tool.on_release(ctx, int(handle.x), int(handle.y) + 3, MOD_CONSTRAIN)

    transform = tool._gesture.transform
    assert transform.sy > 1.0
    kept = held.sx / held.sy if aspect == "current" else 1.0
    assert transform.sx / transform.sy == pytest.approx(kept)
    assert tool._piece.size.h > BIG_PATCH.h


def test_the_right_button_rotates_a_floating_piece_from_anywhere_on_it():
    doc = big_doc()
    tool, ctx, _floating, _frame = lifted(doc)

    rotate_with_the_right_button(tool, ctx, (BIG_PATCH.x + 9, BIG_PATCH.y + 1))

    assert tool._gesture.transform.angle != 0.0


def test_the_right_button_will_not_lift_with_no_frame_raised_at_all():
    """A tool that was never handed the selection has no frame, so there is
    nowhere the right button responds and nothing for it to turn. It must not
    fall through to the lift and cut the region out."""
    doc = big_doc()
    original = doc.layers[0].pixels.copy()
    tool = MoveTool()
    ctx, _floating, _frame = context_with_frame(doc)

    tool.on_press(ctx, BIG_PATCH.x + 1, BIG_PATCH.y + 1, MOD_SECONDARY)

    assert tool.is_live is False
    assert np.array_equal(doc.layers[0].pixels, original), "nothing was cut"


def test_what_the_frame_showed_is_exactly_what_lands():
    """The piece the user was looking at is the piece that is stamped. Anything
    recomputed at the commit instead could differ from the preview by a pixel
    and there would be nothing on screen to say which was right."""
    doc = big_doc()
    tool, ctx, _floating, _frame = lifted(doc)
    resize_from_corner(tool, ctx, (BIG_PATCH.x + 14, BIG_PATCH.y + 11))
    rotate_with_the_right_button(tool, ctx, (BIG_PATCH.x + 9, BIG_PATCH.y + 1))
    piece = tool._piece

    tool.commit(ctx)

    rect = piece.rect.intersect(doc.rect)
    window = piece.pixels[
        rect.y - piece.origin.y : rect.bottom - piece.origin.y,
        rect.x - piece.origin.x : rect.right - piece.origin.x,
    ]
    mask = (
        None
        if piece.mask is None
        else piece.mask[
            rect.y - piece.origin.y : rect.bottom - piece.origin.y,
            rect.x - piece.origin.x : rect.right - piece.origin.x,
        ]
    )
    landed = doc.layers[0].pixels[rect.slices()]
    assert np.array_equal(
        landed if mask is None else landed[mask],
        window if mask is None else window[mask],
    )


@pytest.mark.parametrize("ragged", [False, True], ids=["rectangle", "lasso"])
def test_a_resize_and_rotate_introduces_no_index_the_source_lacked(ragged):
    """**The fidelity pin.** Nearest neighbour can only hand back a value it
    read, so a landed piece holding an index the source did not is the signature
    of an interpolate-and-requantise path, or of `resample_pixels`'s zero fill
    escaping the mask that is supposed to contain it.

    The fixture puts the transparent index at 2 rather than at 0 for exactly
    this: with the usual 0 the zero fill would be indistinguishable from a
    legitimately transparent cell and the test could not fail.
    """
    doc = big_doc()
    if ragged:
        doc.selection = ragged_selection()
    before = doc.layers[0].pixels.copy()
    tool, ctx, _floating, _frame = lifted(doc)
    allowed = set(np.unique(tool._piece.pixels[tool._piece.mask]).tolist()) if (
        tool._piece.mask is not None
    ) else set(np.unique(tool._piece.pixels).tolist())

    resize_from_corner(tool, ctx, (BIG_PATCH.x + 14, BIG_PATCH.y + 11))
    rotate_with_the_right_button(tool, ctx, (BIG_PATCH.x + 9, BIG_PATCH.y + 1))
    tool.commit(ctx)

    after = doc.layers[0].pixels
    # The empty value is allowed alongside the source's own indices: it is what
    # the lift wrote into the hole, which is part of this same diff.
    landed = set(np.unique(after[after != before]).tolist())
    assert landed <= allowed | {2}, (
        "an index appeared that was neither in the source piece nor the "
        "empty value"
    )


def test_a_resize_and_rotate_and_commit_runs_end_to_end_on_a_truecolour_document():
    """**The tool-level hole this closes.** `transformed_block`'s `palette=None`
    path and `clipboard.stamp`'s RGBA path both "should just work" from reading
    the code, and the round-trip suite is this project's primary correctness
    signal precisely because "should just work" is what it exists to disbelieve.
    Nothing above this point ever ran a resize and a rotate through `MoveTool`
    over an `(h, w, 4)` block, only over indices.

    Same fidelity pin as the indexed version: nearest-neighbour can only hand
    back a colour it read, so a landed pixel outside the source's own colours
    (or the transparent-black empty fill the lift leaves behind) is the
    signature of a fill escaping the mask that is supposed to contain it.
    """
    doc = big_rgba_doc()
    before = doc.layers[0].pixels.copy()
    tool, ctx, _floating, _frame = lifted(doc)
    piece = tool._piece
    window = piece.pixels[piece.mask] if piece.mask is not None else piece.pixels
    allowed = {tuple(px) for px in window.reshape(-1, 4).tolist()}

    resize_from_corner(tool, ctx, (BIG_PATCH.x + 14, BIG_PATCH.y + 11))
    rotate_with_the_right_button(tool, ctx, (BIG_PATCH.x + 9, BIG_PATCH.y + 1))
    tool.commit(ctx)

    assert doc.history.undo_description == "Move"
    after = doc.layers[0].pixels
    changed = (after != before).any(axis=2)
    landed = {tuple(px) for px in after[changed].tolist()}
    assert landed <= allowed | {(0, 0, 0, 0)}, (
        "a colour appeared that was neither in the source piece nor the "
        "transparent-black empty fill"
    )


def test_a_plain_drag_still_hands_the_same_pixel_array_on():
    """The canvas keys its ARGB cache on this array's identity, so a drag that
    resampled would miss it on every frame, and would quantise a lassoed
    shape a little further with every mouse-move."""
    doc = big_doc()
    tool, ctx, _floating, _frame = lifted(doc)
    source = tool._piece

    tool.on_press(ctx, BIG_PATCH.x + 4, BIG_PATCH.y + 4)
    tool.on_move(ctx, BIG_PATCH.x + 7, BIG_PATCH.y + 6)

    assert tool._piece.pixels is source.pixels
    assert tool._piece.origin != source.origin


def test_where_a_resize_ends_up_does_not_depend_on_the_route_taken():
    """**Every frame re-derives from the piece as lifted.** Composing onto the
    last frame instead would resample a resample, so the pixels would roughen as
    the drag went on, and the giveaway is that the answer would then depend on
    how the pointer got there, which is what this drives.

    Not stated as "drag out and back returns the original": it cannot. Sampling
    is at pixel centres, so releasing on the coordinate the handle started on
    puts it half a pixel beyond the boundary and asks for a scale a shade over
    1. That is the convention working, not a defect.
    """
    doc = big_doc()
    wandering, _ctx, _floating, _frame = lifted(doc)
    ctx = _ctx
    wandering.on_press(ctx, BIG_PATCH.right, BIG_PATCH.bottom)
    for point in ((20, 20), (6, 6), (18, 15), (15, 14)):
        wandering.on_move(ctx, *point)
    wandering.on_release(ctx, 15, 14)

    direct, straight_ctx, _floating2, _frame2 = lifted(big_doc())
    resize_from_corner(direct, straight_ctx, (15, 14))

    assert np.array_equal(wandering._piece.pixels, direct._piece.pixels)
    assert wandering._piece.origin == direct._piece.origin


def test_the_source_hole_is_not_turned_by_a_later_rotation():
    """What was cut out is a fact about the layer as it was, settled at the
    lift. A hole that followed the piece around would be a second edit nobody
    asked for."""
    doc = big_doc()
    tool, ctx, _floating, _frame = lifted(doc)
    hole = doc.layers[0].pixels.copy()

    rotate_with_the_right_button(tool, ctx, (BIG_PATCH.x + 9, BIG_PATCH.y + 1))

    assert np.array_equal(doc.layers[0].pixels, hole)


def test_undo_step_reverses_a_resize_in_one_press_then_a_second_cancels():
    doc = big_doc()
    original = doc.layers[0].pixels.copy()
    tool, ctx, _floating, _frame = lifted(doc)

    resize_from_corner(tool, ctx, (BIG_PATCH.x + 16, BIG_PATCH.y + 16))

    assert tool.undo_step(ctx) is True
    assert tool.is_live is True, "one step back must not discard the piece"
    assert tool._piece.size == Size(BIG_PATCH.w, BIG_PATCH.h)

    assert tool.undo_step(ctx) is False
    tool.on_cancel(ctx)
    assert np.array_equal(doc.layers[0].pixels, original)


def test_a_whole_resize_and_rotate_gesture_is_still_one_undo_press():
    doc = big_doc()
    tool, ctx, _floating, _frame = lifted(doc)

    resize_from_corner(tool, ctx, (BIG_PATCH.x + 14, BIG_PATCH.y + 12))
    rotate_with_the_right_button(tool, ctx, (BIG_PATCH.x + 9, BIG_PATCH.y + 1))
    tool.nudge(ctx, 1, 1)
    tool.commit(ctx)

    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_description == "Move", (
        "one gesture, one word, not three depending on which handle was used"
    )


def test_a_nudge_slides_a_turned_piece_without_straightening_it():
    doc = big_doc()
    tool, ctx, _floating, _frame = lifted(doc)
    rotate_with_the_right_button(tool, ctx, (BIG_PATCH.x + 9, BIG_PATCH.y + 1))
    angle = tool._gesture.transform.angle

    assert tool.nudge(ctx, -1, 0) is True

    assert tool._gesture.transform.angle == angle
    assert tool._gesture.transform.dx == -1.0


def test_a_press_on_a_mask_hole_inside_the_frame_now_grabs():
    """**A deliberate behaviour change**, and the right button is the reason:
    `grip_at` rewrites any grip to a rotation under it, so a mask-aware interior
    would make right-drag-rotate dead over a lasso's holes, and that button
    exists precisely to be the gesture that never depends on hitting a target.
    A drawn frame that says "grabbable" where it is not is the other half."""
    doc = big_doc()
    doc.selection = ragged_selection()
    tool, ctx, _floating, _frame = lifted(doc)
    origin = tool._piece.origin

    hole = (BIG_PATCH.x + 4, BIG_PATCH.y + 4)
    assert not tool._piece.covers(Point(*hole)), "the fixture must be a hole"
    tool.on_press(ctx, *hole)
    tool.on_move(ctx, hole[0] + 3, hole[1] + 2)

    assert tool._piece.origin == origin.translated(3, 2)


def test_a_press_outside_the_frame_still_does_nothing():
    doc = big_doc()
    tool, ctx, _floating, _frame = lifted(doc)
    origin = tool._piece.origin

    tool.on_press(ctx, 22, 22)
    tool.on_move(ctx, 20, 20)

    assert tool.is_live is True
    assert tool._piece.origin == origin
    assert not doc.history.can_undo


def test_a_move_tool_frame_survives_a_selection_change():
    """**A cross-tool hazard, not a Move-tool one.** The window syncs the bounds
    tool's frame on every selection change, and that sync stands the *inactive*
    tool down, which pushes `show_transform_frame(None)` and
    `show_selection_preview(None)` over whatever the active tool just put there.

    **This covers the guard, not the wiring.** It calls `stand_down` by hand, so
    it says nothing about which tool the window actually stands down or how many
    places do it. `test_main_window.py`'s
    `test_a_selection_change_does_not_clear_a_floating_pieces_frame` is the one
    that goes through `_sync_bounds_frame`; both are kept, because this one
    fails with a readable stack and that one fails for the real reason.
    """
    from daubed.tools.select_bounds import MoveBoundsTool

    doc = big_doc()
    tool, ctx, _floating, frame = lifted(doc)
    bounds = MoveBoundsTool()

    # The bounds tool has been used and put away, exactly as the window leaves
    # it once the user cycles `M` past it.
    bounds.adopt_selection(ctx)
    bounds.stand_down(ctx)
    tool._show(ctx)
    assert frame.last is not None

    # Now a Select All, or an undo, or anything else that moves the selection.
    doc.selection = Selection.from_rect(Rect(0, 0, BIG_SIZE.w, BIG_SIZE.h))
    bounds.stand_down(ctx)

    assert frame.last is not None, (
        "the inactive bounds tool must not clear the active tool's frame"
    )


# ----------------------------------------------------------------------
# Redoing what a Ctrl+Z stepped back through
# ----------------------------------------------------------------------
#
# Both presses `step_back_or_cancel` resolves to are redoable: the transform
# revert, then the discard of the whole lift or paste. Neither is a
# `HistoryItem` (the piece was never committed, so the document's stack has
# nothing to replay), which is why this tier exists at the tool at all.

DRAG_FROM = (BIG_PATCH.x + 4, BIG_PATCH.y + 4)
DRAG_TO = (BIG_PATCH.x + 9, BIG_PATCH.y + 2)


def test_a_reverted_transform_comes_back_on_one_redo_press():
    doc = big_doc()
    tool, ctx, _floating, _frame = lifted(doc)
    drag(tool, ctx, DRAG_FROM, DRAG_TO)
    moved = tool._gesture.transform

    assert tool.undo_step(ctx) is True
    assert tool._gesture.transform.is_identity

    assert tool.redo_step(ctx) is True

    assert tool._gesture.transform == moved
    assert tool.is_live is True


def test_two_presses_back_and_two_forward_land_on_the_same_floating_piece():
    """**The fidelity pin.** Two Ctrl+Z presses answer a floating piece; two
    Ctrl+Y presses must put back exactly the piece and the transform that were
    there, hole included, not an approximation that merely floats again.

    The fixture's transparent index is 2, not 0, so a hole re-cut with a zero
    fill cannot pass by accident.
    """
    doc = big_doc()
    tool, ctx, _floating, _frame = lifted(doc)
    resize_from_corner(tool, ctx, (BIG_PATCH.x + 14, BIG_PATCH.y + 12))
    rotate_with_the_right_button(tool, ctx, (BIG_PATCH.x + 9, BIG_PATCH.y + 1))
    tool.nudge(ctx, 1, 1)

    mid_gesture = doc.layers[0].pixels.copy()
    transform = tool._gesture.transform
    piece = tool._piece

    tool.undo_step(ctx)
    tool.discard_for_step_back(ctx)
    assert tool.is_live is False

    assert tool.redo_step(ctx) is True, "the discard comes back first"
    assert tool.redo_step(ctx) is True, "then the transform it displaced"

    assert tool.is_live is True
    assert tool._gesture.transform == transform
    assert tool._piece.origin == piece.origin
    assert np.array_equal(tool._piece.pixels, piece.pixels)
    assert np.array_equal(doc.layers[0].pixels, mid_gesture), (
        "the hole is re-cut with the document's empty value, index 2 here"
    )


def test_committing_an_un_discarded_piece_lands_what_it_would_have_landed():
    """The round trip cannot leave the tool holding something that commits
    differently, including the "before" clone, which the record hands back
    rather than re-taking, so the whole gesture is still one undo press."""
    doc = big_doc()
    tool, ctx, _floating, _frame = lifted(doc)
    drag(tool, ctx, DRAG_FROM, DRAG_TO)

    straight = big_doc()
    straight_tool, straight_ctx, _f, _fr = lifted(straight)
    drag(straight_tool, straight_ctx, DRAG_FROM, DRAG_TO)
    straight_tool.commit(straight_ctx)

    tool.undo_step(ctx)
    tool.discard_for_step_back(ctx)
    tool.redo_step(ctx)
    tool.redo_step(ctx)
    tool.commit(ctx)

    assert np.array_equal(doc.layers[0].pixels, straight.layers[0].pixels)
    assert len(doc.history.undo_items()) == 1, "still one press to take back"


def test_escape_leaves_nothing_to_redo():
    """**The positive control on the whole split.** `undo_step` was separated
    from `on_cancel` so Escape could not gain a gentler first press; recording
    the redo inside `on_cancel` would have handed Escape a redoable discard
    instead, which is the same mistake pointed the other way."""
    doc = big_doc()
    original = doc.layers[0].pixels.copy()
    tool, ctx, _floating, _frame = lifted(doc)
    drag(tool, ctx, DRAG_FROM, DRAG_TO)

    tool.on_cancel(ctx)  # what Escape reaches

    assert tool.can_redo_step(ctx) is False
    assert tool.redo_step(ctx) is False
    assert np.array_equal(doc.layers[0].pixels, original)


def test_a_discarded_piece_is_refused_once_the_document_has_moved_on():
    """After the discard the tool is not live, so anything can happen next.
    Every edit in the program pushes a history item, so the undo list is a
    complete signature of "something else happened", and restoring a piece
    into a document that has moved past it would write pixels the user has no
    item to take back."""
    doc = big_doc()
    tool, ctx, _floating, _frame = lifted(doc)
    drag(tool, ctx, DRAG_FROM, DRAG_TO)
    tool.undo_step(ctx)
    tool.discard_for_step_back(ctx)
    settled = doc.layers[0].pixels.copy()

    commands.set_selection(doc, Selection.from_rect(Rect(0, 0, 4, 4)))

    assert tool.can_redo_step(ctx) is False
    assert tool.redo_step(ctx) is False
    assert tool.is_live is False
    assert np.array_equal(doc.layers[0].pixels, settled)


def test_an_undo_followed_by_a_different_edit_is_refused_on_a_matching_count():
    """**The tuple, not its length.** Undoing one item and then making a
    different edit clears the redo branch and pushes in its place, so the count
    comes back to exactly what it was over a stack that is not the same stack.
    A pair of counts would wave that through.
    """
    doc = big_doc()
    commands.set_selection(doc, Selection.from_rect(Rect(0, 0, 6, 6)))
    commands.set_selection(doc, Selection.from_rect(BIG_PATCH))
    tool, ctx, _floating, _frame = lifted(doc)
    drag(tool, ctx, DRAG_FROM, DRAG_TO)
    tool.undo_step(ctx)
    tool.discard_for_step_back(ctx)
    before = len(doc.history.undo_items())
    assert tool.can_redo_step(ctx) is True

    doc.history.undo(doc)
    commands.set_selection(doc, Selection.from_rect(Rect(2, 2, 5, 5)))

    assert len(doc.history.undo_items()) == before, "the trap this guards"
    assert tool.can_redo_step(ctx) is False


def test_an_undo_and_redo_that_cancel_out_leave_the_record_usable():
    """The other side of that line, and the reason the check is the *items*
    rather than a revision counter: an undo followed by a redo puts the same
    items back in the same order and the document with them, so the piece is
    still restorable and refusing it would be a Redo greyed for no reason."""
    doc = big_doc()
    commands.set_selection(doc, Selection.from_rect(BIG_PATCH))
    tool, ctx, _floating, _frame = lifted(doc)
    drag(tool, ctx, DRAG_FROM, DRAG_TO)
    tool.undo_step(ctx)
    tool.discard_for_step_back(ctx)

    doc.history.undo(doc)
    doc.history.redo(doc)

    assert tool.can_redo_step(ctx) is True
    assert tool.redo_step(ctx) is True
    assert tool.is_live is True


def test_nothing_is_recorded_when_the_source_layer_is_already_gone():
    """The layer the pixels came off deleted from the panel while the piece
    floated: there is nothing to restore into, the same branch `commit`
    declines rather than stamping into whichever layer is active now."""
    doc = big_doc()
    tool, ctx, _floating, _frame = lifted(doc)
    doc.layers.append(Layer(pixels=doc.layers[0].pixels.copy(), name="Other"))
    del doc.layers[0]

    tool.discard_for_step_back(ctx)

    assert tool.can_redo_step(ctx) is False
    assert tool.redo_step(ctx) is False


def test_an_un_discarded_paste_re_cuts_no_hole():
    """A paste never took anything off the layer, so putting it back must not
    punch one: the reason `erased` rides on `_land` rather than being set in
    `_lift` and `adopt` separately."""
    doc = big_doc()
    doc.selection = None
    tool = MoveTool()
    ctx, _floating, _frame = context_with_frame(doc)
    block = clipboard.PixelBlock(
        pixels=np.full((3, 3), 1, dtype=np.uint8),
        kind=PixelKind.INDEX8,
        origin=Point(2, 2),
        palette=doc.palette,
        mask=np.ones((3, 3), dtype=bool),
    )
    untouched = doc.layers[0].pixels.copy()

    assert tool.adopt(ctx, block) is True
    tool.discard_for_step_back(ctx)

    assert tool.redo_step(ctx) is True
    assert tool.is_live is True
    assert np.array_equal(doc.layers[0].pixels, untouched), (
        "a paste's un-discard writes no pixels at all"
    )


@pytest.mark.parametrize(
    "carry_on",
    [
        pytest.param(
            lambda tool, ctx: tool.on_press(ctx, BIG_PATCH.x + 1, BIG_PATCH.y + 1),
            id="a-fresh-grip-inside",
        ),
        pytest.param(lambda tool, ctx: tool.nudge(ctx, 1, 0), id="a-nudge"),
        pytest.param(
            lambda tool, ctx: tool.on_press(ctx, BIG_PATCH.right, BIG_PATCH.bottom),
            id="a-corner-grip",
        ),
    ],
)
def test_carrying_on_drops_a_pending_redo(carry_on):
    """A new gesture makes the redo branch unreachable, exactly as a pushed
    history item clears the document's own redo list."""
    doc = big_doc()
    tool, ctx, _floating, _frame = lifted(doc)
    drag(tool, ctx, DRAG_FROM, DRAG_TO)
    tool.undo_step(ctx)
    assert tool.can_redo_step(ctx) is True

    carry_on(tool, ctx)

    assert tool.can_redo_step(ctx) is False


def test_a_fresh_lift_drops_a_pending_redo():
    """The discard's counterpart to the parametrised cases above: the tool is
    not live at all, and the next press picks something new up."""
    doc = big_doc()
    tool, ctx, _floating, _frame = lifted(doc)
    drag(tool, ctx, DRAG_FROM, DRAG_TO)
    tool.undo_step(ctx)
    tool.discard_for_step_back(ctx)
    assert tool.can_redo_step(ctx) is True

    tool.on_press(ctx, BIG_PATCH.x + 1, BIG_PATCH.y + 1)

    assert tool.can_redo_step(ctx) is False


def test_a_press_that_misses_the_frame_keeps_a_pending_redo():
    """The other half of the same rule: a press off the frame does nothing at
    all (Paint.NET convention, pinned above), so it must not quietly throw
    away a transform the user could still ask back."""
    doc = big_doc()
    tool, ctx, _floating, _frame = lifted(doc)
    drag(tool, ctx, DRAG_FROM, DRAG_TO)
    tool.undo_step(ctx)

    tool.on_press(ctx, 0, BIG_SIZE.h - 1)

    assert tool.can_redo_step(ctx) is True


def test_forgetting_the_step_history_withdraws_the_offer():
    doc = big_doc()
    tool, ctx, _floating, _frame = lifted(doc)
    drag(tool, ctx, DRAG_FROM, DRAG_TO)
    tool.undo_step(ctx)

    tool.forget_step_history()

    assert tool.can_redo_step(ctx) is False


# ----------------------------------------------------------------------
# A floating piece answers to the layer it came off, not the active one
# ----------------------------------------------------------------------


def lifted_with_a_second_layer(doc: Document):
    """`lifted` on layer 0, then a second layer added above and made active."""
    tool, ctx, floating, frame = lifted(doc)
    doc.add_layer(Layer(pixels=np.zeros_like(doc.layers[0].pixels), name="Top"))
    assert doc.active_index == 1
    messages = []
    ctx.show_status = messages.append
    return tool, ctx, messages


def refuse(layer: Layer, how: str) -> None:
    if how == "locked":
        layer.locked = True
    else:
        layer.visible = False


@pytest.mark.parametrize("how", ["locked", "hidden"])
def test_a_refused_active_layer_does_not_stop_a_grab_on_a_piece_from_another(how):
    """The piece lands on the layer it was lifted from, so the active layer's
    state has nothing to say about a grab on its frame."""
    doc = big_doc()
    tool, ctx, messages = lifted_with_a_second_layer(doc)
    refuse(doc.layers[1], how)

    drag(tool, ctx, DRAG_FROM, DRAG_TO)

    assert not tool._gesture.transform.is_identity, "the grab was taken"
    assert messages == []


@pytest.mark.parametrize("how", ["locked", "hidden"])
def test_a_grab_on_a_piece_whose_layer_was_refused_says_that_layers_name(how):
    doc = big_doc()
    tool, ctx, messages = lifted_with_a_second_layer(doc)
    refuse(doc.layers[0], how)

    drag(tool, ctx, DRAG_FROM, DRAG_TO)

    assert tool._gesture.transform.is_identity, "no grab"
    assert tool.is_live is True, "the piece still floats"
    assert messages == [f"Base is {how}."]


@pytest.mark.parametrize("how", ["locked", "hidden"])
def test_a_nudge_on_a_piece_whose_layer_was_refused_is_not_consumed(how):
    doc = big_doc()
    tool, ctx, messages = lifted_with_a_second_layer(doc)
    refuse(doc.layers[0], how)

    assert tool.nudge(ctx, 1, 0) is False

    assert tool._gesture.transform.is_identity
    assert messages == [f"Base is {how}."]


@pytest.mark.parametrize("how", ["locked", "hidden"])
def test_a_discarded_lift_is_not_redone_into_a_layer_refused_since(how):
    """Redoing a discarded lift re-cuts its hole, which is a write into the
    layer. The slot is kept, so the Redo comes back once the layer does."""
    doc = big_doc()
    tool, ctx, _floating, _frame = lifted(doc)
    drag(tool, ctx, DRAG_FROM, DRAG_TO)
    holed = doc.layers[0].pixels.copy()
    tool.undo_step(ctx)
    tool.discard_for_step_back(ctx)
    settled = doc.layers[0].pixels.copy()
    assert not np.array_equal(settled, holed)  # the discard put the patch back

    refuse(doc.layers[0], how)
    assert tool.can_redo_step(ctx) is False
    assert tool.redo_step(ctx) is False
    np.testing.assert_array_equal(doc.layers[0].pixels, settled)

    doc.layers[0].locked = False
    doc.layers[0].visible = True
    assert tool.can_redo_step(ctx) is True
    assert tool.redo_step(ctx) is True
    np.testing.assert_array_equal(doc.layers[0].pixels, holed)


# ----------------------------------------------------------------------
# Sampling: the filter a resized or turned piece is resampled with
# ----------------------------------------------------------------------


#: Reds across the patch in `gradient_rgba_doc`, one per column.
GRADIENT_REDS = tuple(20 + 25 * column for column in range(BIG_PATCH.w))


def gradient_rgba_doc() -> Document:
    """`big_rgba_doc` with a horizontal red ramp over the patch, so a filtered
    enlargement lands reds between two neighbouring columns' values."""
    doc = big_rgba_doc()
    doc.layers[0].pixels[BIG_PATCH.slices()] = (0, 90, 40, 255)
    doc.layers[0].pixels[BIG_PATCH.slices()][..., 0] = GRADIENT_REDS
    return doc


def patch_reds(block) -> set[int]:
    shown = block.pixels if block.mask is None else block.pixels[block.mask]
    return set(shown[..., 0].reshape(-1).tolist())


def scaled_up(doc: Document, sampling: str):
    """Lift the patch with `sampling` stored and drag its corner to twice
    the size, releasing."""
    tool = MoveTool()
    tool.set_option("sampling", sampling)
    ctx, floating, _frame = context_with_frame(doc)
    tool.on_press(ctx, BIG_PATCH.x + 1, BIG_PATCH.y + 1)
    tool.on_release(ctx, BIG_PATCH.x + 1, BIG_PATCH.y + 1)
    resize_from_corner(tool, ctx, (BIG_PATCH.x + 16, BIG_PATCH.y + 16))
    return tool, ctx, floating


def test_move_offers_the_resize_modes_as_sampling_defaulting_to_nearest():
    option = MoveTool().options_schema()[0]
    assert option.name == "sampling"
    assert option.default == "nearest"
    assert [label for _value, label in option.choices] == [
        "Nearest Neighbor",
        "Bilinear",
        "Bicubic",
        "Lanczos",
        "Supersampling",
        "RotSprite",
    ]


# Control: `_sampling` ignoring the stored option landed only source reds; red.
def test_a_bicubic_enlargement_lands_values_between_its_neighbours():
    doc = gradient_rgba_doc()
    tool, ctx, _floating = scaled_up(doc, "bicubic")
    tool.commit(ctx)

    landed = doc.layers[0].pixels[4:20, 4:20, 0]
    between = set(landed.reshape(-1).tolist()) - set(GRADIENT_REDS)
    assert between, "a nearest copy only repeats the source's own reds"
    # Away from the piece's own edge, where a cubic may ring a step past the ramp.
    interior = landed[:, 2:-2].reshape(-1)
    assert GRADIENT_REDS[0] <= interior.min() and interior.max() <= GRADIENT_REDS[-1]


def test_a_bicubic_enlargement_of_an_opaque_piece_keeps_a_hard_edge():
    """Filtered inside, but the edge is the nearest footprint's: every cell of
    the doubled piece lands fully opaque, and nothing past it changes."""
    doc = gradient_rgba_doc()
    before = doc.layers[0].pixels.copy()
    tool, ctx, _floating = scaled_up(doc, "bicubic")
    tool.commit(ctx)

    after = doc.layers[0].pixels
    piece = Rect(BIG_PATCH.x, BIG_PATCH.y, 2 * BIG_PATCH.w, 2 * BIG_PATCH.h)
    assert (after[piece.slices()][..., 3] == 255).all()
    outside = np.ones(after.shape[:2], dtype=bool)
    outside[piece.slices()] = False
    np.testing.assert_array_equal(after[outside], before[outside])


def same_block(a, b) -> bool:
    """Whether two pieces carry the same pixels over the same footprint."""
    if a.rect != b.rect or not np.array_equal(a.pixels, b.pixels):
        return False
    if a.mask is None or b.mask is None:
        return a.mask is None and b.mask is None
    return np.array_equal(a.mask, b.mask)


# Control: `_show` rendering Nearest with the grip released too left the
# floating piece a nearest copy after release; red.
@pytest.mark.parametrize("sampling", ["bicubic", "rotsprite"])
def test_a_drag_shows_nearest_and_the_release_shows_the_filter(sampling):
    """Compared against `transformed_block` itself, since RotSprite only ever
    copies source values and so cannot be told from Nearest by new reds."""
    doc = gradient_rgba_doc()
    tool = MoveTool()
    tool.set_option("sampling", sampling)
    ctx, floating, _frame = context_with_frame(doc)
    tool.on_press(ctx, BIG_PATCH.x + 1, BIG_PATCH.y + 1)
    tool.on_release(ctx, BIG_PATCH.x + 1, BIG_PATCH.y + 1)

    tool.on_press(ctx, BIG_PATCH.right, BIG_PATCH.bottom)
    tool.on_move(ctx, BIG_PATCH.x + 16, BIG_PATCH.y + 16)
    source, transform = tool._source, tool._gesture.transform
    nearest = transformed_block(source, transform, Resample.NEAREST)
    filtered = transformed_block(source, transform, Resample(sampling))
    assert not same_block(nearest, filtered), "the fixture must tell them apart"
    assert same_block(floating.last, nearest), "mid-drag is Nearest"

    tool.on_release(ctx, BIG_PATCH.x + 16, BIG_PATCH.y + 16)
    assert same_block(floating.last, filtered), "released is filtered"


# Control: dropping `commit`'s re-derive landed the mid-drag Nearest frame;
# red.
@pytest.mark.parametrize("sampling", ["bicubic", "rotsprite"])
def test_a_commit_while_the_grip_is_still_held_lands_the_filtered_piece(sampling):
    """Held, released and Nearest runs of one gesture: the held commit must
    land what the released one does, and that must not be the Nearest one."""
    landed = {}
    for run, stored in (
        ("held", sampling),
        ("released", sampling),
        ("nearest", "nearest"),
    ):
        doc = gradient_rgba_doc()
        tool = MoveTool()
        tool.set_option("sampling", stored)
        ctx, _floating, _frame = context_with_frame(doc)
        tool.on_press(ctx, BIG_PATCH.x + 1, BIG_PATCH.y + 1)
        tool.on_release(ctx, BIG_PATCH.x + 1, BIG_PATCH.y + 1)
        tool.on_press(ctx, BIG_PATCH.right, BIG_PATCH.bottom)
        tool.on_move(ctx, BIG_PATCH.x + 16, BIG_PATCH.y + 16)
        if run != "held":
            tool.on_release(ctx, BIG_PATCH.x + 16, BIG_PATCH.y + 16)
        tool.commit(ctx)
        landed[run] = doc.layers[0].pixels

    assert not np.array_equal(landed["released"], landed["nearest"])
    np.testing.assert_array_equal(landed["held"], landed["released"])


# Control: passing the stored filter through on an indexed piece raised the
# indices refusal from inside the drag; red.
def test_an_indexed_piece_is_nearest_whatever_sampling_says():
    stored, nearest = big_doc(), big_doc()
    for doc, sampling in ((stored, "bicubic"), (nearest, "nearest")):
        tool, ctx, _floating = scaled_up(doc, sampling)
        tool.commit(ctx)
    np.testing.assert_array_equal(stored.layers[0].pixels, nearest.layers[0].pixels)

    assert MoveTool().option_state("sampling", big_rgba_doc()).enabled is True
    assert MoveTool().option_state("sampling", big_rgba_doc()).disabled_choices == ()


# Control: `options_changed` without the Sampling check left the preview on
# the old filter; red.
def test_changing_sampling_while_a_piece_floats_rerenders_it_without_history():
    doc = gradient_rgba_doc()
    tool, ctx, floating = scaled_up(doc, "nearest")
    before = floating.last
    undo_before = doc.history.undo_items()

    tool.set_option("sampling", "bicubic")
    tool.options_changed(ctx)

    assert floating.last is not before
    assert patch_reds(floating.last) - set(GRADIENT_REDS)
    assert doc.history.undo_items() == undo_before
    assert tool.is_live is True


def test_undo_after_a_filtered_commit_restores_the_layer_exactly():
    """Guard: the snapshot taken at the lift, unchanged by filtering."""
    doc = gradient_rgba_doc()
    original = doc.layers[0].pixels.copy()
    tool, ctx, _floating = scaled_up(doc, "lanczos3")
    tool.commit(ctx)
    assert not np.array_equal(doc.layers[0].pixels, original)

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, original)


def test_a_recolour_rebase_under_a_bicubic_setting_keeps_its_indexed_piece_nearest():
    """Guard: the recolour rebase and the Sampling check share one
    `options_changed`, and an indexed piece still re-renders Nearest."""
    doc = big_doc()
    tool, ctx, floating = scaled_up(doc, "bicubic")
    commands.set_palette(doc, doc.palette.with_entry(1, (9, 9, 9, 255)))

    tool.options_changed(ctx)

    assert tool._source.palette is doc.palette
    assert floating.last is tool._piece
    assert set(np.unique(tool._piece.pixels).tolist()) <= {0, 1, 3}


# ----------------------------------------------------------------------
# RotSprite: a selecting mode, so indexed pieces may use it
# ----------------------------------------------------------------------


SPRITE = Rect(8, 8, 16, 16)
SPRITE_SIZE = Size(32, 32)
#: The transparent index. Not 0: index 0 is an opaque magenta used nowhere,
#: so a zero fill escaping into the layer shows up as a new value.
CLEAR = 5
BACKGROUND = 1


def sprite_palette() -> Palette:
    entries = np.zeros((8, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[0] = (255, 0, 255, 255)
    entries[1] = (90, 90, 90, 255)
    entries[3] = (30, 30, 200, 255)
    entries[4] = (230, 200, 20, 255)
    entries[CLEAR] = (0, 0, 0, 0)
    return Palette(entries=entries, trns_length=8)


def sprite_doc() -> Document:
    """A 16x16 sprite on a transparent ground, over an opaque background.

    A shallow 1px line and a solid block, so a 30-degree turn has stair-steps
    for RotSprite to smooth. No cell anywhere holds index 0.
    """
    pixels = np.full((SPRITE_SIZE.h, SPRITE_SIZE.w), BACKGROUND, dtype=np.uint8)
    sprite = np.full((SPRITE.h, SPRITE.w), CLEAR, dtype=np.uint8)
    for x in range(SPRITE.w):
        sprite[2 + x // 3, x] = 3
    sprite[9:14, 3:8] = 4
    pixels[SPRITE.slices()] = sprite
    doc = Document(
        size=SPRITE_SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Base")],
        palette=sprite_palette(),
    )
    doc.selection = Selection.from_rect(SPRITE)
    return doc


def sprite_lifted(doc: Document, sampling: str):
    """A tool with `sampling` stored, the sprite lifted, and a status log."""
    tool = MoveTool()
    tool.set_option("sampling", sampling)
    ctx, floating, _frame = context_with_frame(doc)
    said: list[str] = []
    ctx.show_status = said.append
    inside = (SPRITE.x + 3, SPRITE.y + 3)
    tool.on_press(ctx, *inside)
    tool.on_release(ctx, *inside)
    return tool, ctx, floating, said


def turn_30_degrees(tool, ctx) -> None:
    """Right-drag about the frame's centre, Shift-snapped to exactly 30 degrees."""
    import math

    from daubed.core.transform import PointF

    rect = tool._source.rect
    cx, cy = rect.x + rect.w / 2.0, rect.y + rect.h / 2.0
    ctx.pointer = PointF(cx + 5.5, cy)
    tool.on_press(ctx, int(cx + 5.5), int(cy), MOD_SECONDARY)
    to = PointF(cx + 5.5 * math.cos(math.radians(31)), cy + 5.5 * math.sin(math.radians(31)))
    ctx.pointer = to
    tool.on_move(ctx, int(to.x), int(to.y), MOD_SECONDARY | MOD_CONSTRAIN)
    tool.on_release(ctx, int(to.x), int(to.y), MOD_SECONDARY | MOD_CONSTRAIN)
    ctx.pointer = None
    assert tool._gesture.transform.angle == pytest.approx(math.radians(30))


# Control: `_sampling` forcing Nearest on indexed, as before RotSprite; red.
def test_an_indexed_rotsprite_turn_lands_only_its_own_indices_and_is_not_nearest():
    landed = {}
    for sampling in ("rotsprite", "nearest"):
        doc = sprite_doc()
        before = doc.layers[0].pixels.copy()
        tool, ctx, _floating, _said = sprite_lifted(doc, sampling)
        allowed = set(np.unique(tool._source.pixels).tolist())
        turn_30_degrees(tool, ctx)
        tool.commit(ctx)
        after = doc.layers[0].pixels
        changed = set(np.unique(after[after != before]).tolist())
        assert changed <= allowed | {CLEAR}
        assert 0 not in after
        landed[sampling] = after

    assert not np.array_equal(landed["rotsprite"], landed["nearest"])


def test_a_committed_rotsprite_turn_leaves_the_rotsprite_footprint_selected():
    """The whole lifted rectangle is the piece, so its turned outline loses
    corner cells under RotSprite that Nearest keeps; the landed selection is
    that RotSprite outline."""

    def placed(block) -> np.ndarray:
        mask = np.zeros((SPRITE_SIZE.h, SPRITE_SIZE.w), dtype=bool)
        rect = block.rect.intersect(Rect(0, 0, SPRITE_SIZE.w, SPRITE_SIZE.h))
        window = block.mask[
            rect.y - block.origin.y : rect.y - block.origin.y + rect.h,
            rect.x - block.origin.x : rect.x - block.origin.x + rect.w,
        ]
        mask[rect.slices()] = window
        return mask

    doc = sprite_doc()
    tool, ctx, _floating, _said = sprite_lifted(doc, "rotsprite")
    turn_30_degrees(tool, ctx)
    source, transform = tool._source, tool._gesture.transform
    footprint = placed(transformed_block(source, transform, Resample.ROTSPRITE))
    nearest = placed(transformed_block(source, transform, Resample.NEAREST))
    assert (nearest & ~footprint).any()

    tool.commit(ctx)

    np.testing.assert_array_equal(doc.selection.to_mask(SPRITE_SIZE), footprint)


# Control: returning the old greyed state (disabled, Nearest, one reason); red.
def test_indexed_sampling_offers_nearest_and_rotsprite_and_greys_the_other_four():
    doc = sprite_doc()
    tool = MoveTool()
    blending = ("bilinear", "bicubic", "lanczos3", "supersample")
    for stored, shown in (
        ("rotsprite", "rotsprite"),
        ("nearest", "nearest"),
        ("bicubic", "nearest"),
    ):
        tool.set_option("sampling", stored)
        state = tool.option_state("sampling", doc)
        assert state.enabled is True
        assert state.value == shown
        assert state.reason == ""
        assert state.disabled_choices == tuple(
            (choice, INDEXED_SAMPLING_REASON) for choice in blending
        )


# Control: building on every `_transformed` call counted 5; red.
def test_rotsprite_builds_once_per_lift(monkeypatch):
    from daubed.core import rotsprite

    builds = []
    real_build = rotsprite.build

    def counted(*args, **kwargs):
        builds.append(args[0].shape)
        return real_build(*args, **kwargs)

    monkeypatch.setattr(rotsprite, "build", counted)
    doc = sprite_doc()
    tool, ctx, floating, _said = sprite_lifted(doc, "rotsprite")
    assert builds == [], "a lift with no turn resamples nothing"

    turn_30_degrees(tool, ctx)
    assert len(builds) == 1
    tool.nudge(ctx, 1, 0)
    tool.nudge(ctx, 0, 1)
    tool.set_option("sampling", "nearest")
    tool.options_changed(ctx)
    tool.set_option("sampling", "rotsprite")
    tool.options_changed(ctx)
    assert tool.undo_step(ctx)
    assert tool.redo_step(ctx)

    assert len(builds) == 1
    # Guard: the reused build gives what a fresh one does.
    fresh = transformed_block(tool._source, tool._gesture.transform, Resample.ROTSPRITE)
    assert same_block(floating.last, fresh)


# Control: reusing `_prepared` without the block identity test raised from
# `transformed_block`; red.
def test_a_palette_rebase_mid_float_rebuilds_rotsprite_for_the_new_block():
    doc = sprite_doc()
    tool, ctx, floating, _said = sprite_lifted(doc, "rotsprite")
    turn_30_degrees(tool, ctx)
    old_source = tool._source
    assert tool._prepared.block is old_source

    commands.set_palette(doc, doc.palette.with_entry(3, (9, 9, 9, 255)))
    tool.options_changed(ctx)

    assert tool._source is not old_source
    assert tool._source.palette is doc.palette
    assert tool._prepared.block is tool._source
    assert floating.last is tool._piece
    assert floating.last.palette is doc.palette


# Control: `_sampling` not consulting the ceiling let `build` raise; red.
# Dropping the told flag said it on every render; red.
def test_an_oversize_rotsprite_piece_lands_nearest_and_says_so_once_per_lift(monkeypatch):
    from daubed.core import rotsprite

    monkeypatch.setattr(rotsprite, "MAX_CELLS", 64)
    landed, said_by = {}, {}
    for sampling in ("rotsprite", "nearest"):
        doc = sprite_doc()
        tool, ctx, _floating, said = sprite_lifted(doc, sampling)
        turn_30_degrees(tool, ctx)
        tool.nudge(ctx, 1, 0)
        tool.commit(ctx)
        landed[sampling], said_by[sampling] = doc.layers[0].pixels.copy(), said
        # A second lift of the landed piece is a new lift, so it says it again.
        tool.on_press(ctx, SPRITE.x + 8, SPRITE.y + 8)
        tool.on_release(ctx, SPRITE.x + 8, SPRITE.y + 8)
        assert tool.is_live

    np.testing.assert_array_equal(landed["rotsprite"], landed["nearest"])
    assert said_by["rotsprite"] == [TOO_LARGE_FOR_ROTSPRITE] * 2
    assert said_by["nearest"] == []


# Control: saying it only from `_show` (which a Nearest to Nearest change never
# reaches) said nothing; red.
def test_choosing_rotsprite_for_an_oversize_floating_piece_says_so(monkeypatch):
    from daubed.core import rotsprite

    monkeypatch.setattr(rotsprite, "MAX_CELLS", 64)
    doc = sprite_doc()
    tool, ctx, _floating, said = sprite_lifted(doc, "nearest")
    turn_30_degrees(tool, ctx)
    assert said == []

    tool.set_option("sampling", "rotsprite")
    tool.options_changed(ctx)
    assert said == [TOO_LARGE_FOR_ROTSPRITE]

    # A recolour and a nudge are not Sampling changes: nothing more is said.
    commands.set_palette(doc, doc.palette.with_entry(3, (9, 9, 9, 255)))
    tool.options_changed(ctx)
    tool.nudge(ctx, 1, 0)
    assert said == [TOO_LARGE_FOR_ROTSPRITE]

    # Away and back again is a fresh choice of RotSprite: said once more.
    tool.set_option("sampling", "bicubic")
    tool.options_changed(ctx)
    tool.set_option("sampling", "rotsprite")
    tool.options_changed(ctx)
    assert said == [TOO_LARGE_FOR_ROTSPRITE] * 2


@pytest.mark.parametrize("end", ["commit", "cancel", "discard"])
def test_a_rotsprite_piece_holds_no_build_once_it_ends(end):
    """Guard: undo restores a RotSprite commit exactly, and the build is freed."""
    doc = sprite_doc()
    original = doc.layers[0].pixels.copy()
    tool, ctx, _floating, _said = sprite_lifted(doc, "rotsprite")
    turn_30_degrees(tool, ctx)
    assert tool._prepared is not None

    if end == "commit":
        tool.commit(ctx)
        assert not np.array_equal(doc.layers[0].pixels, original)
        doc.history.undo(doc)
    elif end == "cancel":
        tool.on_cancel(ctx)
    else:
        tool.discard_for_step_back(ctx)

    assert tool._prepared is None
    np.testing.assert_array_equal(doc.layers[0].pixels, original)


# ----------------------------------------------------------------------
# The release bar: a slow filtered render opens `ctx.open_progress`
# ----------------------------------------------------------------------


class Bar:
    """Stands in for `ToolContext.open_progress`: records each title, and
    hands out `progress`, a `RecordingProgress` unless a test swaps it."""

    def __init__(self) -> None:
        from daubed.core.progress import RecordingProgress

        self.opened: list[str] = []
        self.progress = RecordingProgress()

    def __call__(self, title: str):
        import contextlib

        self.opened.append(title)
        return contextlib.nullcontext(self.progress)


def barred(monkeypatch, sampling: str, *, rotated: int, aligned: int):
    """`gradient_rgba_doc`'s patch lifted with `sampling` stored, behind a
    `Bar`, with the two thresholds patched to fit the 8x8 piece (64 px)."""
    from daubed.tools import move

    monkeypatch.setattr(move, "_BAR_PIXELS_ROTATED", rotated)
    monkeypatch.setattr(move, "_BAR_PIXELS_ALIGNED", aligned)
    doc = gradient_rgba_doc()
    tool = MoveTool()
    tool.set_option("sampling", sampling)
    ctx, floating, _frame = context_with_frame(doc)
    bar = Bar()
    ctx.open_progress = bar
    tool.on_press(ctx, BIG_PATCH.x + 1, BIG_PATCH.y + 1)
    tool.on_release(ctx, BIG_PATCH.x + 1, BIG_PATCH.y + 1)
    assert bar.opened == [], "a lift does not resample"
    return tool, ctx, bar


TURN_TO = (BIG_PATCH.x + 9, BIG_PATCH.y + 1)


def turn_and_hold(tool, ctx) -> None:
    middle = (BIG_PATCH.x + 4, BIG_PATCH.y + 4)
    tool.on_press(ctx, *middle, MOD_SECONDARY)
    tool.on_move(ctx, *TURN_TO, MOD_SECONDARY)


def test_a_release_over_the_threshold_opens_the_bar_once_and_a_drag_frame_never(
    monkeypatch,
):
    tool, ctx, bar = barred(monkeypatch, "bicubic", rotated=1, aligned=10**9)
    turn_and_hold(tool, ctx)
    assert bar.opened == [], "a drag frame renders Nearest"

    tool.on_release(ctx, *TURN_TO, MOD_SECONDARY)
    assert bar.opened == [MoveTool.title]
    assert bar.progress.calls, "the render reports to the bar it opened"


# Control: `commit` rendering through `_transformed` opened nothing; red.
@pytest.mark.parametrize("event", ["sampling", "commit", "nudge", "redo"])
def test_every_other_filtered_render_opens_the_bar_once(monkeypatch, event):
    """A Sampling change, a commit with the grip still held, a nudge and a
    transform redo each render the chosen filter in full, as a release does."""
    stored = "nearest" if event == "sampling" else "bicubic"
    tool, ctx, bar = barred(monkeypatch, stored, rotated=1, aligned=10**9)
    turn_and_hold(tool, ctx)
    if event != "commit":
        tool.on_release(ctx, *TURN_TO, MOD_SECONDARY)
    if event == "redo":
        assert tool.undo_step(ctx) is True
    bar.opened.clear()

    if event == "sampling":
        tool.set_option("sampling", "bicubic")
        tool.options_changed(ctx)
    elif event == "commit":
        tool.commit(ctx)
    elif event == "nudge":
        assert tool.nudge(ctx, 1, 0) is True
    else:
        assert tool.redo_step(ctx) is True
    assert bar.opened == [MoveTool.title]


@pytest.mark.parametrize("sampling", ["nearest", "rotsprite"])
def test_a_selecting_filter_never_opens_the_bar(monkeypatch, sampling):
    tool, ctx, bar = barred(monkeypatch, sampling, rotated=1, aligned=1)
    turn_and_hold(tool, ctx)
    tool.on_release(ctx, *TURN_TO, MOD_SECONDARY)
    tool.nudge(ctx, 1, 0)
    tool.commit(ctx)
    assert bar.opened == []


# Control: `_wants_bar` without the area test opened the bar here and on the
# unturned piece between the two thresholds; red.
def test_a_turned_piece_under_its_threshold_does_not_open_the_bar(monkeypatch):
    tool, ctx, bar = barred(monkeypatch, "bicubic", rotated=10**9, aligned=1)
    turn_and_hold(tool, ctx)
    tool.on_release(ctx, *TURN_TO, MOD_SECONDARY)
    tool.commit(ctx)
    assert bar.opened == []


ENLARGE_TO = (BIG_PATCH.x + 16, BIG_PATCH.y + 16)


def test_an_unturned_piece_between_the_two_thresholds_does_not_open_the_bar(monkeypatch):
    """At or over the turned threshold and one pixel under the unturned one,
    which is the one an unturned piece answers to. The enlarged area is
    measured first, since the destination rounds outward."""
    probe, probe_ctx, _bar = barred(monkeypatch, "bicubic", rotated=10**9, aligned=10**9)
    resize_from_corner(probe, probe_ctx, ENLARGE_TO)
    area = probe._piece.rect.area
    assert area > BIG_PATCH.area

    for aligned, opened in ((area + 1, []), (area, [MoveTool.title])):
        tool, ctx, bar = barred(monkeypatch, "bicubic", rotated=area, aligned=aligned)
        resize_from_corner(tool, ctx, ENLARGE_TO)
        assert tool._gesture.transform.angle == 0.0
        assert bar.opened == opened


# Control: gating on the destination area alone left this shrink unbarred; red.
def test_a_shrink_answers_to_its_source_area(monkeypatch):
    """8x8 to about 4x4: the destination is under the threshold, the source's
    64 px over it, and a shrink costs by its source."""
    tool, ctx, bar = barred(monkeypatch, "bicubic", rotated=10**9, aligned=32)
    resize_from_corner(tool, ctx, (BIG_PATCH.x + 4, BIG_PATCH.y + 4))
    assert tool._piece.rect.area < 32 <= BIG_PATCH.area
    assert bar.opened == [MoveTool.title]


# Control: `_show` assigning the filter before the render saw Bicubic; red.
def test_a_paint_pumped_by_the_bar_sees_the_piece_and_filter_it_already_had(monkeypatch):
    tool, ctx, bar = barred(monkeypatch, "bicubic", rotated=1, aligned=10**9)
    turn_and_hold(tool, ctx)
    frame = tool._piece
    assert tool._piece_filter is Resample.NEAREST
    seen = []

    class ReadsTheTool:
        def report(self, done, total, note=""):
            seen.append((tool._piece_filter, tool._piece is frame))

    bar.progress = ReadsTheTool()
    tool.on_release(ctx, *TURN_TO, MOD_SECONDARY)

    assert seen
    assert set(seen) == {(Resample.NEAREST, True)}
    assert tool._piece_filter is Resample.BICUBIC
    assert tool._piece is not frame
