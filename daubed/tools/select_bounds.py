"""Move the selection outline without moving a single pixel.

The Move tool's counterpart, and the pair is Paint.NET's: one carries
the pixels under the selection, this one carries the *region*. Before it there
was no way to adjust a region at all: a lasso or a wand result that landed in
the wrong place had to be drawn again from scratch, throwing away the shape to
fix the position.

**The frame is up the moment the tool is chosen, not on the first press.** That
is the interaction, not an optimisation of it: arrow-key nudging is dispatched
only while a tool is live, and `is_live` is "there is a region in hand", so a
tool that adopted the selection on `on_press` would leave the arrow keys dead
until the user had already dragged, and nudging a region one pixel without
otherwise disturbing it is precisely the case the live model exists for. The
window raises the frame on selection, the same way it raises the sprite-offset
crosshair.

**So this tool is live while its transform is still the identity, which reads
against "is there something outstanding that a commit would land".** Defensible,
and checked rather than assumed: a commit at identity reaches
`commands.set_selection`, which compares old against new and declines to record,
so the spurious commit every unconditional commit path makes is a genuine no-op
rather than an empty undo step. Losing focus leaves a live tool alone, which
costs nothing when there is nothing to lose.

**Off-canvas is lossless while dragging and clipped only on landing.**
`Document.validate` refuses a selection whose bounds escape the document, so an
off-canvas region cannot be *stored*, but dragging out and back within one
gesture must lose nothing. The tool therefore holds the untransformed source
plus a transform of its own and clips only where it writes, which is the same
arrangement the Move tool's floating piece already has.

**The gesture itself lives in `frame.py`**, shared with the Move tool, which
raises the same frame over a floating piece of pixels. What stays here is
everything that is about a *selection*: adopting one, clipping one, and
recording one.

**This does not participate in the combine modes.** Replace, add, subtract and
intersect are about building a region out of two; this edits the one that is
already there.
"""

from __future__ import annotations

from dataclasses import dataclass

from daubed.core.document import Document
from daubed.core.history import commands
from daubed.core.history.item import HistoryItem
from daubed.core.selection import Selection
from daubed.core.transform import AffineTransform, Quad, transformed_selection
from daubed.tools.base import Tool, ToolContext
from daubed.tools.frame import FrameGesture


@dataclass(frozen=True)
class _RevertedTransform:
    """What the *first* Ctrl+Z reverted, kept so a Redo can put it back."""

    transform: AffineTransform
    #: The slot this displaced, so undo-undo-redo-redo needs no second
    #: structure. None at the bottom.
    earlier: object = None


@dataclass(frozen=True)
class _DiscardedFrame:
    """What the *second* Ctrl+Z dropped: the frame and the region under it.

    No pixels, which is the whole difference from the Move tool's equivalent:
    nothing was ever written to a layer, so putting this back is restoring
    three fields and re-showing.

    Carries the document and its undo list at the discard, so a restore into a
    document that has since moved on is refused rather than attempted. A
    selection change is a pushed item, so the same signature bites here.
    """

    source: Selection
    landed: AffineTransform
    transform: AffineTransform
    document: Document
    undo_items: tuple[HistoryItem, ...]
    earlier: object = None


class MoveBoundsTool(Tool):
    """Drag the selection outline to move it. The pixels stay where they are."""

    name = "bounds"
    title = "Move Selection Bounds"

    #: This tool wants the secondary button's drags as well as the primary's.
    #:
    #: **Opt-in rather than delivered to everything**, because the button does
    #: not mean one thing: here it rotates what the frame is holding, in the
    #: colour tools it reaches the secondary value, and in the four selections
    #: it means nothing at all. A tool that has a use for it says which; there
    #: is no shared behaviour to hand the rest.
    wants_secondary_drag = True

    def __init__(self) -> None:
        super().__init__()
        #: The selection as the document last committed it, what every frame
        #: is re-derived from, never the previous frame.
        self._source: Selection | None = None
        self._gesture = FrameGesture()
        #: The transform as of the last commit, and `undo_step`'s target. Not
        #: the same as the identity: a second drag after a commit steps back to
        #: where that commit left the frame, not to where the tool started.
        self._landed = AffineTransform()
        #: One slot, holding at most the two steps the two Ctrl+Z presses a
        #: live frame answers produce: the discard carrying the revert it
        #: displaced. `MoveTool`'s arrangement; see there for why this is not
        #: a per-tool history and must not become one.
        self._undone: _RevertedTransform | _DiscardedFrame | None = None

    @property
    def is_live(self) -> bool:
        """A region in hand, whether or not it has been moved yet. See the
        module docstring for why the identity counts."""
        return self._source is not None

    @property
    def has_uncommitted_change(self) -> bool:
        """False at the just-committed identity, unlike `is_live` above.

        A grip taken but not yet moved still counts: the drag is genuinely in
        flight even before `on_move` first changes the transform. Comparing
        against `_landed` rather than assuming it is always the identity
        matches `undo_step`'s own check, for the same reason: a second drag
        after a commit steps back to where that commit left the frame, not to
        the tool's original identity.
        """
        return self._source is not None and (
            self._gesture.grip is not None
            or self._gesture.transform != self._landed
        )

    # ------------------------------------------------------------------
    # Taking the region on
    # ------------------------------------------------------------------

    def adopt_selection(self, ctx: ToolContext) -> None:
        """Take the document's selection as the frame's source.

        The non-pointer entry point, called when this tool becomes active and
        again whenever the selection changes underneath it: an undo, a Select
        All, this tool's own commit. `MoveTool.adopt` is the precedent; the
        difference is that nothing is lifted, so this is free to run often.

        **Declines while a gesture is outstanding**, which is what makes it
        safe to hang off every selection change: re-reading the document
        mid-drag would throw away the transform the user is still dragging, and
        a drag ends with a commit that re-adopts anyway.

        **Deliberately does not drop a step held for a Redo, unlike every other
        path that re-reads the document.** This runs on every selection change,
        and the window reaches a selection change *through an undo*, so a
        Ctrl+Z that reverts the transform, or one that drops the frame, is
        followed immediately by this re-adopting at the identity. Clearing here
        would therefore destroy every record between the press that made it and
        the user's chance to press Ctrl+Y. What guards a genuinely stale
        restore is the fingerprint, which bites precisely because a real
        selection change is a pushed history item and this refresh is not.
        """
        if self._gesture.grip is not None or not self._gesture.transform.is_identity:
            return
        self._source = ctx.document.selection
        self._landed = AffineTransform()
        self._gesture.reset()
        self._show(ctx)

    def stand_down(self, ctx: ToolContext) -> None:
        """Put the frame away because another tool is taking over.

        Nothing to restore and nothing to record: no pixel and no document
        field was ever written, exactly as when the offsets tool's drag is
        dropped. The commit that lands an outstanding move has already happened
        by the time this runs: the canvas commits an outgoing tool before it
        installs the incoming one.

        **Declines when it is holding nothing.** The window calls this on every
        selection change, for whichever tool is *not* active, so an unguarded
        reset pushes `show_transform_frame(None)` and
        `show_selection_preview(None)` over whatever the active tool has just
        put there. Now that the Move tool raises a frame of its own, that would
        be a Select All silently clearing another tool's live display, and it
        already cleared the Move tool's band before this tool had a frame to
        share.
        """
        if self._source is None:
            return
        self._reset(ctx)

    # ------------------------------------------------------------------
    # Pointer handling
    # ------------------------------------------------------------------

    def _frame(self) -> Quad | None:
        if self._source is None:
            return None
        return self._gesture.frame(self._source.bounds)

    def _grip_at(
        self, ctx: ToolContext, x: int, y: int, modifiers: int = 0
    ) -> str | None:
        """Which grip is under `(x, y)`, or None with no region in hand."""
        if self._source is None:
            return None
        return self._gesture.grip_at(
            self._source.bounds, ctx.scale, x, y, modifiers, ctx.pointer
        )

    def on_press(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        """Grab the frame, or do nothing at all.

        A press outside the frame is ignored rather than treated as "start a
        new selection here", the same convention the Move tool follows, and
        the reason is the same: the frame stays exactly where it is, waiting
        for a press that lands on it or for an explicit commit.

        **`ctx.can_paint()` is deliberately not consulted**, unlike every other
        tool that handles a press. It answers "will the active layer accept
        pixels", and this tool writes none: adjusting which region is selected
        is as reasonable over a locked or hidden layer as it is anywhere else,
        and refusing there would be a restriction with no edit behind it.

        **The secondary button rotates, from anywhere on the frame.** It is the
        only gesture here that does not depend on hitting a target: the grip is
        a small screen-sized dot, and a drag that means "turn this" wherever it
        starts is the easier gesture at any zoom.

        **Nothing selected stands for the whole image, but only once a grip is
        actually taken.** `FrameGesture.press` returns `None` outside the
        frame, so trying the whole-image region first and storing it only
        after a real grip keeps a press in the grey area around the canvas
        from making this tool live with a frame nobody asked for.
        """
        source = self._source
        if source is None:
            source = Selection.all_of(ctx.document.size)
        grip = self._gesture.press(
            source.bounds, ctx.scale, x, y, modifiers, ctx.pointer
        )
        if grip is None:
            return
        self._source = source
        # Gated on a grip being taken, not on the press: a press outside
        # the frame is ignored, so it must not drop a pending redo either.
        self._undone = None

    def on_move(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        if self._source is None:
            return
        if self._gesture.move(
            self._source.bounds, x, y, modifiers, ctx.pointer, ctx.shift_aspect
        ):
            self._show(ctx)

    def on_modifiers_changed(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        self.on_move(ctx, x, y, modifiers)

    def on_release(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        """Ends the *drag*, not the operation: the frame stays up."""
        self._gesture.release()

    def cursor_at(self, ctx: ToolContext, x: int, y: int) -> str | None:
        if self._source is None:
            return None
        return self._gesture.cursor_at(
            self._source.bounds, ctx.scale, x, y, ctx.pointer
        )

    def nudge(self, ctx: ToolContext, dx: int, dy: int) -> bool:
        """Shift the frame by whole pixels. Returns whether it moved.

        Nothing selected stands for the whole image, exactly as `on_press`
        treats it: an arrow key is as valid a way to start this gesture as a
        press on the frame is.
        """
        if self._source is None:
            self._source = Selection.all_of(ctx.document.size)
            self._landed = AffineTransform()
        # A nudge moves the transform, making a reverted one unreachable.
        self._undone = None
        self._gesture.nudge(dx, dy)
        self._show(ctx)
        return True

    # ------------------------------------------------------------------
    # Ending
    # ------------------------------------------------------------------

    def commit(self, ctx: ToolContext) -> None:
        """Write the transformed region into the document as one step.

        **Guarded on the clipped result, never on its bounding box.** A region
        can have a bounding box that overlaps the document while every selected
        cell falls outside it, and an empty region reaching `set_selection`
        would arrive as `None`, silently deselecting instead of declining. So
        an empty clip keeps the source and records nothing.

        Safe with nothing outstanding, which every commit path needs: at the
        identity the region is unchanged, `set_selection` compares old against
        new and declines, and no history item appears.
        """
        if self._source is None:
            return
        region = self._region(ctx)
        if region is None:
            return
        commands.set_selection(
            ctx.document, region, description="Move Selection Bounds"
        )
        # The frame stays up on what was just committed, so a second move
        # carries on from here rather than needing the tool picked again.
        self._source = region
        self._landed = AffineTransform()
        # A landed region is a pushed history item, which makes the redo
        # branch unreachable for the same reason `HistoryStack.push` clears
        # its own.
        self._undone = None
        self._gesture.reset()
        self._show(ctx)

    def on_cancel(self, ctx: ToolContext) -> None:
        """Drop the frame. The document was never written, so there is nothing
        to put back."""
        self._reset(ctx)

    def undo_step(self, ctx: ToolContext) -> bool:
        """Reverse the drag or nudge, one press however many of each there
        were, before a second press drops the frame outright."""
        if self._source is None or self._gesture.transform == self._landed:
            return False
        self._undone = _RevertedTransform(self._gesture.transform, self._undone)
        self._gesture.transform = self._landed
        self._show(ctx)
        return True

    def discard_for_step_back(self, ctx: ToolContext) -> None:
        """Drop the frame as `on_cancel` does, recording what a Redo needs.

        **This record is what carries the `earlier` chain, not just its own
        payload.** By itself the restore often lands on the state the window
        has already put back: a Ctrl+Z reaches `_sync_selection`, which
        re-adopts the document's selection at the identity, which is exactly
        what was discarded. What would be lost without it is the transform
        revert *underneath*: `on_cancel` empties the slot, so a second Ctrl+Z
        with nothing recorded would leave the first one unredoable too, and
        two presses back would answer to no presses forward.

        The whole record is built before `on_cancel` for that reason: the
        reset inside it clears the slot this is reading.
        """
        record = None
        if self._source is not None:
            document = ctx.document
            record = _DiscardedFrame(
                source=self._source,
                landed=self._landed,
                transform=self._gesture.transform,
                document=document,
                undo_items=document.history.undo_items(),
                earlier=self._undone,
            )
        self.on_cancel(ctx)
        self._undone = record

    def _pending_step(self, ctx: ToolContext):
        """The step a Redo would put back, or None.

        Shared by `can_redo_step` and `redo_step` so a greyed menu item and the
        keypress it stands for cannot disagree.
        """
        step = self._undone
        if step is None:
            return None
        if isinstance(step, _RevertedTransform):
            return step if self._source is not None else None
        document = ctx.document
        if step.document is not document:
            return None
        # The items rather than their count, for the reason `MoveTool` states:
        # an undo plus a *different* edit restores the count over a stack that
        # is not the same stack.
        if document.history.undo_items() != step.undo_items:
            return None
        return step

    def can_redo_step(self, ctx: ToolContext) -> bool:
        return self._pending_step(ctx) is not None

    def redo_step(self, ctx: ToolContext) -> bool:
        """Put back what a Ctrl+Z took: the transform on the first press, the
        frame and its region on the second. Returns whether it did anything.

        Empties the slot either way: a record the document has moved past is
        not going to become usable again, and one left sitting would keep the
        Redo item lit over a press that declines.
        """
        step = self._pending_step(ctx)
        self._undone = None
        if step is None:
            return False
        if isinstance(step, _RevertedTransform):
            self._gesture.transform = step.transform
        else:
            self._source = step.source
            self._landed = step.landed
            self._gesture.reset()
            self._gesture.transform = step.transform
        self._undone = step.earlier
        self._show(ctx)
        return True

    def forget_step_history(self) -> None:
        self._undone = None

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def _region(self, ctx: ToolContext) -> Selection | None:
        """The transformed selection clipped to the document, or None if
        nothing of it survives."""
        if self._source is None:
            return None
        clipped = transformed_selection(
            self._source, self._gesture.transform
        ).clipped_to(ctx.document.rect)
        return None if clipped.is_empty else clipped

    def _show(self, ctx: ToolContext) -> None:
        """Push both halves of what the tool is showing.

        The band gets the **clipped** region and the frame gets the unclipped
        quad. That split is deliberate: the band is a selection, and the canvas
        does not grow its bounding rect for one, so an off-canvas band would
        paint into a region Qt was never told to repaint. The frame is the thing
        the user is dragging and has to stay visible off-canvas, so the canvas
        takes it into its bounding rect explicitly.
        """
        ctx.show_selection_preview(self._region(ctx))
        ctx.show_transform_frame(self._frame())

    def _reset(self, ctx: ToolContext) -> None:
        self._source = None
        self._landed = AffineTransform()
        # `discard_for_step_back` is the one caller that wants a record
        # afterwards, and it re-assigns once this has run.
        self._undone = None
        self._gesture.reset()
        ctx.show_selection_preview(None)
        ctx.show_transform_frame(None)


__all__ = ["MoveBoundsTool"]
