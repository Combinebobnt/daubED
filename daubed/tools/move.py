"""Move the selected pixels: lift, drag, resize, rotate, and land in one step.

**Live until an explicit commit.** A drag does not end the operation: the
piece stays floating and adjustable, so it can be dragged again or nudged a
pixel at a time with the arrow keys, and only a commit event lands it. That is
Paint.NET's behaviour and it is the only way "nudge by one pixel"
works at all: an operation that committed on mouse-up would put one undo step
in the stack per correction.

**The same handle frame the bounds tool raises, over pixels instead of an
outline.** `frame.py` owns the gesture, so a corner handle scales and the
rotation grip turns identically in both, and the pair reads as one idea with two
subjects rather than as two tools with different manners. What is different here
is only what the transform is applied to.

**The frame is up the moment the tool is chosen, before anything is lifted.**
Reported by the user after testing the first build, which raised it on the first
press: handles that appear only once you have grabbed something are showing you
what there *was* to grab. So `adopt_selection` raises the frame over the
document's selection as chrome, and the lift still happens on the press. That
split is the whole difference from the bounds tool, whose adopt costs nothing
because it never writes: lifting cuts pixels out, so doing it on a tool switch
would make choosing a tool an edit, and cycling `M` past this one would edit the
document twice on the way through.

**Every grip on that frame is live from the same moment, the rotation one
included.** A first press on a corner lifts and resizes in the one gesture, and
a first right-drag lifts and rotates. An earlier build made the right button
wait for a left press, on the grounds that it would otherwise lift; reported as
a defect, and correctly, because a left press on the frame already lifts and
nobody reads that as destructive. What survives of the concern is narrower and
is enforced in `on_press`: the secondary button lifts only where the frame
responds, never from empty canvas.

**The frame is derived from the piece as lifted, never from the last frame.**
`_source` is the block exactly as it came off the layer or arrived from a paste,
and `_piece` is that block put through the current transform from scratch every
time. Composing onto the previous frame instead would resample the pixels again
on every mouse-move, so dragging a corner out and back would not come home to
the image it started from.

**Sampling picks the filter a scaled or turned piece is resampled with**, six
modes: Nearest (the default), the four interpolating modes Resize Image also
offers, and RotSprite. The interpolating four blend values, which on palette
indices is arithmetic on labels, so an indexed piece greys them and lands
Nearest if one is stored; `core/transform.py`'s `resample_pixels` carries the
refusal and the reason. RotSprite is allowed on indexed pieces because it
selects rather than blends: every output pixel is a copy of one source pixel,
chosen by comparing pixels for equality, so an index goes in and the same
index comes out. The piece's edge stays hard under every mode; only its
interior is filtered, and never from a cell the lift left out.

**RotSprite reshapes the outline as well as the interior.** Its mask is its own
footprint, not the nearest one, so stair-steps along the edge smooth and a
rectangle's corners can lose a pixel. The landed selection follows that
outline, because it is derived from the landed piece's mask.

**While a grip is held, frames render Nearest; the chosen filter renders on
release, on a Sampling change, a nudge and a step back or forward.** Measured
on four cores, a turned piece from 512 to 1000 pixels square renders Nearest in
2 to 4 ms per frame, inside the 7.5 that keeps a drag at 30 ms on hardware four
times slower, where Lanczos takes 75 ms at 512 and 218 at 1000. A commit
always lands the filtered piece, so what is stamped never depends on whether
the pointer was still down.

**A filtered render that slow shows a progress bar, with no Cancel.** Only an
interpolating filter on a piece that actually resamples opens it, and only
past `_BAR_PIXELS_ROTATED` or `_BAR_PIXELS_ALIGNED`; a drag frame is Nearest,
so it never does. No Cancel, because the piece must always end in the chosen
filter and a commit must never be half-done under a caller that assumed it
finished. The bar pumps events while the render runs, which is why `_show`
assigns the piece and its filter together only once the render returns: a
paint in between would otherwise see a filter that does not match the piece.

RotSprite's worst release render at 512 (building its enlarged copy of the
piece, then sampling it) measured 89 ms, truecolour at 2x, and it opens no bar.
The copy depends only on the piece, never on the transform, so it is built once
per lift and reused by every later release, nudge, step and Sampling change.

**RotSprite has a size limit: 875,000 pixels, about a 935-pixel square.** Its
enlarged copy grows with the piece, and at that size it is already about 64
MiB. A larger piece with RotSprite chosen lands Nearest instead, and the status
bar says so once per lift, and again if Sampling is changed back to RotSprite
while it floats.

**The source is cut immediately, on the press that lifts it.** An earlier
draft deferred the erase to the commit, on the reasoning that nothing should
be destroyed before the gesture finished. But hands-on, against the Paint.NET
convention this tool is deliberately modelled on, that read backwards: the
*source* hole appearing at once is what says the pixels have actually been
picked up, and it is the *destination* that must stay untouched while
dragging, which was never actually at risk: `commit` only ever stamps once,
on landing, in both drafts. `_lift` therefore erases immediately and `on_cancel`
restores the layer from the "before" clone taken at that same moment; the
`SnapshotItem` recorded at commit still covers the whole gesture as one step,
because it was only ever the *before* and *after* clones that mattered to it,
never how many writes happened in between.

**That hole is the untransformed footprint, and it stays put.** Turning the
piece afterwards does not turn the hole: what was cut out is a fact about the
layer as it was, settled at the lift, and a hole that followed the piece around
would be a second edit nobody asked for.

**Landing is deliberately narrow: Ctrl+D, Enter, a tool switch, or a document
swap, never an incidental click.** Modelled on the same editor: a press
*inside* the floating piece re-grabs it; a press *outside* it does nothing at
all, rather than treating "clicked elsewhere" as "must be finished".

**"Inside" now means the frame quad rather than the piece's own mask**, which
gives up the older rule that a press on a transparent hole in a lassoed piece
counted as a press outside it. The discriminator is not the mouse button:
`FrameGesture.grip_at` rewrites any grip to a rotation under the secondary
button, so a mask-aware interior would make right-drag-rotate dead over a
lasso's holes, and the right button exists precisely to be the gesture that
never depends on hitting a target. A drawn frame that says "grabbable" where it
is not is the other half of the argument.

**The lift is a Cut and the drop is a Paste, but there is only one history
step.** `record_snapshot_and_selection` exists for this: the "before" clone is
taken when the tool picks the pixels up and the "after" clone when they land,
so however much dragging happened in between costs one undo press, and the
selection travels in the same item, because two items would take two presses
for one gesture and the second would look like it did nothing. The description
stays "Move" whether the gesture turned out to be a drag, a resize or a
rotation: it is one gesture to the user, and naming the shape it happened to
take would put three different words on the same undo entry.

**A commit ends the operation here, unlike the bounds tool**, whose frame stays
up on what it just committed. Landing pixels drops them; re-lifting is a fresh
gesture, because the second lift would have to cut them out again and that is
an edit rather than a continuation.

**The selection highlight follows the piece, not the place it came from.**
`_show` pushes `show_floating_preview`, `show_selection_preview`,
`show_transform_frame` and `show_pixels_in_hand` together, so all four describe
the same moment. The
committed (ants) selection would otherwise keep naming the original location for
the whole drag, which reads as two selections disagreeing about where the
content is.

**The hole left behind is filled with what "empty" means in this document**,
which on an indexed image is the palette's transparent index and not zero. A
palette with no transparent entry cannot be cut from at all, and the tool
refuses rather than filling with an opaque colour that composites, validates
and saves perfectly well while being visibly wrong. The refusal happens before
anything is touched, so there is nothing to undo when it fires.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from daubed.core import clipboard, rotsprite
from daubed.core.document import Document
from daubed.core.geometry import Rect
from daubed.core.history import commands
from daubed.core.history.item import HistoryItem
from daubed.core.layer import Layer, PixelKind
from daubed.core.progress import NULL_PROGRESS, Progress
from daubed.core.selection import Selection
from daubed.core.transform import (
    RESAMPLE_CHOICES,
    AffineTransform,
    Resample,
    RotSpritePrep,
    prepare_rotsprite,
    resamples_by_axis,
    transformed_block,
)
from daubed.tools.base import MOD_SECONDARY, ChoiceOption, OptionState, Tool, ToolContext
from daubed.tools.frame import FrameGesture

#: Why a blending Sampling choice greys on an indexed document. Read on hover.
INDEXED_SAMPLING_REASON = (
    "Blending palette indices is arithmetic on labels, not colours; an indexed "
    "image can use Nearest Neighbor or RotSprite."
)

#: Said once per lift when RotSprite is chosen but the piece exceeds its
#: limit. Short, because the status bar clips what does not fit.
TOO_LARGE_FOR_ROTSPRITE = "Too large for RotSprite: using Nearest Neighbor."

#: The larger of source and destination area at which each path's slowest filter
#: took 75 ms on four cores (the bar's 300 ms at x4), linear between measured sizes.
_BAR_PIXELS_ROTATED = 448_000
_BAR_PIXELS_ALIGNED = 4_300_000


@dataclass(frozen=True)
class _RevertedTransform:
    """What the *first* Ctrl+Z zeroed, kept so a Redo can put it back.

    One value, because that is exactly what `undo_step` discards: the drag,
    resize and rotation a gesture accumulated all live in one `AffineTransform`.
    """

    transform: AffineTransform
    #: The slot this record displaced, so an undo-undo-redo-redo round trip
    #: works without a second data structure. None at the bottom.
    earlier: object = None


@dataclass(frozen=True)
class _DiscardedPiece:
    """What the *second* Ctrl+Z threw away: the whole lift or paste.

    Carries the document and the undo list **as it stood at the discard**, so a
    restore into a document that has since moved on can be refused rather than
    attempted. The tuple itself, not its length: an undo followed by a redo
    returns both lengths to what they were, so a pair of counts would accept a
    record it has to turn down.
    """

    source: clipboard.PixelBlock
    piece: clipboard.PixelBlock | None
    pending: Selection | None
    before: Layer
    layer_uid: int
    transform: AffineTransform
    #: Whether the piece came off the layer (a lift) or arrived from outside it
    #: (a paste). Only a lift left a hole, and only a lift's hole is re-made.
    erased: bool
    document: Document
    undo_items: tuple[HistoryItem, ...]
    earlier: object = None


class MoveTool(Tool):
    """Drag, resize and rotate the selection's pixels. Lands on Ctrl+D, Enter,
    or a tool switch, never on a stray click outside the piece."""

    name = "move"
    title = "Move Selection"

    #: The secondary button rotates a floating piece, from anywhere on its
    #: frame. See `MoveBoundsTool.wants_secondary_drag` for why this is opt-in
    #: rather than delivered to every tool.
    wants_secondary_drag = True

    def __init__(self) -> None:
        super().__init__()
        #: The piece exactly as lifted or adopted, never resampled. Every frame
        #: is re-derived from this one, so a gesture cannot degrade it.
        self._source: clipboard.PixelBlock | None = None
        #: `_source` put through the current transform: what is shown and what
        #: lands. Derived, and only in `_show`.
        self._piece: clipboard.PixelBlock | None = None
        #: The filter `_piece` was resampled with, so a commit can tell a
        #: mid-drag Nearest frame from the filtered piece it must land.
        self._piece_filter = Resample.NEAREST
        #: The selection the frame stands ready over *before* anything is
        #: lifted. Not a piece and not an edit: no pixel has been touched while
        #: this is what the frame is drawn from.
        self._pending: Selection | None = None
        self._gesture = FrameGesture()
        #: The clone taken *before* the erase, so `on_cancel` can restore the
        #: layer byte-exact and a commit's `SnapshotItem` can diff against the
        #: true starting point regardless of how much dragging happened.
        self._before: Layer | None = None
        self._layer_uid: int | None = None
        #: Whether `_source` was cut out of the layer. A paste's un-discard
        #: must not punch a hole the paste never made.
        self._erased = False
        #: **One slot, not a stack**, holding at most what the two Ctrl+Z
        #: presses a floating piece answers produced: a reverted transform
        #: and a discard, the discard carrying the revert it displaced. This is
        #: not a per-tool history and must not grow into one: the document's
        #: own stack is the tier for that, and a tool's uncommitted content has
        #: no item there because it was never committed.
        self._undone: _RevertedTransform | _DiscardedPiece | None = None
        #: RotSprite's build of `_source`, reused across renders. Rebuilt when
        #: `_source` is replaced (a rebase, a lift, a redo); dropped by `_reset`.
        self._prepared: RotSpritePrep | None = None
        #: Whether the too-large sentence has been said for this lift. Cleared
        #: by `_land`, and by `_tell_fallback` once the fallback stops applying.
        self._fallback_told = False

    def options_schema(self) -> tuple[ChoiceOption, ...]:
        return (
            ChoiceOption(
                name="sampling",
                label="Sampling",
                choices=tuple((member.value, label) for member, label in RESAMPLE_CHOICES),
                default=Resample.NEAREST.value,
                tip=(
                    "How a resized or turned piece is resampled. Its edge stays "
                    "hard; indexed images can use Nearest Neighbor or RotSprite."
                ),
            ),
        )

    def option_state(self, name: str, document=None) -> OptionState:
        """On an indexed document Sampling stays enabled with the blending
        choices greyed, and shows the value the piece would actually use.

        A greyed current item stays shown in the combo, so a stored Bicubic
        must display as Nearest here or the strip would name a mode that
        never runs. The size limit is not folded in: it is per piece, and
        this answers per document.
        """
        if name == "sampling" and document is not None and document.kind is PixelKind.INDEX8:
            stored = Resample(self.option("sampling"))
            shown = stored if stored.selects else Resample.NEAREST
            return OptionState(
                True,
                shown.value,
                disabled_choices=tuple(
                    (member.value, INDEXED_SAMPLING_REASON)
                    for member, _label in RESAMPLE_CHOICES
                    if not member.selects
                ),
            )
        return super().option_state(name, document)

    def _sampling(self) -> Resample:
        """The filter the piece lands with.

        The stored choice, except: Nearest when a blending mode is stored on
        an indexed piece, and Nearest when RotSprite is stored but the piece
        is over its size limit.
        """
        if self._source is None:
            return Resample.NEAREST
        stored = Resample(self.option("sampling"))
        if self._source.kind is PixelKind.INDEX8 and not stored.selects:
            return Resample.NEAREST
        if stored is Resample.ROTSPRITE and self._too_large_for_rotsprite():
            return Resample.NEAREST
        return stored

    def _too_large_for_rotsprite(self) -> bool:
        """Whether `_source` exceeds RotSprite's limit, tested exactly as
        `rotsprite.build` tests it, so the build can never refuse a piece."""
        if self._source is None:
            return False
        h, w = self._source.pixels.shape[:2]
        return h * w > rotsprite.MAX_CELLS

    def _tell_fallback(self, ctx: ToolContext) -> None:
        """Say once per lift that RotSprite was refused for size.

        Cleared whenever the fallback is not in force on a floating piece.
        The piece's size is fixed while it floats, so only a Sampling change
        can do that: choosing RotSprite again then says it once more.
        """
        if self._source is None:
            return
        stored = Resample(self.option("sampling"))
        if stored is not Resample.ROTSPRITE or not self._too_large_for_rotsprite():
            self._fallback_told = False
            return
        if not self._fallback_told:
            self._fallback_told = True
            ctx.show_status(TOO_LARGE_FOR_ROTSPRITE)

    @property
    def is_live(self) -> bool:
        return self._source is not None

    @property
    def holds_paste(self) -> bool:
        """Floating a pasted piece, which (unlike a lifted one) cut nothing
        out of the layer, so a cancel only drops it."""
        return self._source is not None and not self._erased

    @property
    def floating_max_index(self) -> int | None:
        """The highest palette index the floating piece can still land, or
        None when nothing indexed floats.

        Read from the source, not the shown piece: a resample only drops
        indices, and undoing the transform brings them back. The lift already
        erased them from the layer, so a palette check reading layers alone
        cannot see them.
        """
        source = self._source
        if source is None or source.kind is not PixelKind.INDEX8:
            return None
        pixels = source.pixels if source.mask is None else source.pixels[source.mask]
        return int(pixels.max()) if pixels.size else None

    # ------------------------------------------------------------------
    # Taking content on
    # ------------------------------------------------------------------

    def adopt(self, ctx: ToolContext, block: clipboard.PixelBlock) -> bool:
        """Float `block` without lifting anything, what a Paste hands over.

        Returns whether it was taken. The "before" clone is of the untouched
        layer, so undoing a paste removes it and puts nothing back, which is
        what a paste's undo means.
        """
        if not ctx.check_paint():
            return False
        self._begin(ctx)
        self._land(block, erased=False)
        self._show(ctx)
        return True

    def adopt_selection(self, ctx: ToolContext) -> None:
        """Raise the frame over the document's selection, lifting nothing.

        **The frame has to be up before the first press.** A tool that raised
        its handles only once something was already floating would be showing
        you what you could have grabbed, after you had grabbed it - and the
        eight handles are the whole affordance saying a resize is available at
        all. So this runs on becoming active and on every selection change,
        exactly as the bounds tool's does.

        **Nothing is lifted here, and that is the difference from that tool.**
        Lifting cuts pixels out of the layer, so doing it on a tool switch
        would make picking a tool an edit, and cycling `M` past this one would
        edit the document twice on the way through. The frame is chrome until a
        press; `_lift` still runs on the press, as it always has.

        Declines while a piece is already floating: that piece has its own
        frame, derived from where it now sits, and a selection change
        underneath must not drag it back to the region's outline.
        """
        if self._source is not None:
            return
        self._pending = ctx.document.selection
        self._show(ctx)

    def stand_down(self, ctx: ToolContext) -> None:
        """Put the pre-lift frame away because another tool is taking over.

        Guarded on holding a pending selection *and* nothing floating, for the
        reason `Tool.stand_down` gives: this is called on every inactive tool
        at every selection change, so clearing the shared previews
        unconditionally would wipe the active tool's display.
        """
        if self._source is not None or self._pending is None:
            return
        self._pending = None
        ctx.show_selection_preview(None)
        ctx.show_transform_frame(None)
        ctx.show_pixels_in_hand(False)

    def _begin(self, ctx: ToolContext) -> None:
        layer = ctx.layer
        self._before = layer.clone_content()
        self._layer_uid = layer.uid

    def _land(self, block: clipboard.PixelBlock, *, erased: bool) -> None:
        """Set the source piece and start it at the identity.

        The one place `self._source` is first assigned, from both `adopt` and
        `_lift`, so the transform cannot be left carrying a previous
        gesture's scale by being reset in only one of the two callers.
        `erased` rides here for that same reason: set in one caller and
        forgotten in the other, a paste's un-discard would punch a hole the
        paste never made, and only into a layer nobody had cut from.
        """
        self._source = block
        self._piece = block
        # Untransformed, so every filter gives this same block.
        self._piece_filter = self._sampling()
        self._pending = None
        self._erased = erased
        # A fresh lift or paste, so the size fallback is said again once.
        self._fallback_told = False
        self._gesture.reset()
        # A fresh piece makes any earlier step unreachable, exactly as a
        # pushed history item clears the redo list.
        self._undone = None

    def _lift(self, ctx: ToolContext) -> bool:
        """Take the selected pixels off the layer, leaving the empty value.

        Returns whether anything was lifted. The fill value is resolved
        *first*: a palette with no transparent index refuses before anything
        floats or is written, which is what keeps the refusal free to undo.

        **Nothing selected stands for the whole image.** An explicit `is None`
        check rather than `document.selection or Selection.all_of(...)`: an
        empty `Selection` is a distinct third state, and `or` would rest that
        distinction on default object truthiness instead of stating it.
        """
        document = ctx.document
        region = document.selection
        if region is None:
            region = Selection.all_of(document.size)
        try:
            value = clipboard.empty_value(document)
        except ValueError:
            return False

        block = clipboard.lift(document, region)
        if block.is_empty:
            return False

        self._begin(ctx)
        layer = ctx.layer
        rect = clipboard.erase(layer, block, value)
        layer.touch()
        ctx.invalidate(rect, layer)
        self._land(block, erased=True)
        return True

    # ------------------------------------------------------------------
    # Pointer handling
    # ------------------------------------------------------------------

    def on_press(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        """Grab the frame, or lift the selection if nothing is floating yet.

        **The secondary button lifts too, but only where the frame responds.**
        It rotates from anywhere on the frame, exactly as it does on the bounds
        tool, and requiring a left press first to make that work would be an
        asymmetry between the two with nothing behind it, reported as one.

        What it must not do is lift from *off* the frame. A press that finds no
        grip still lifts under the primary button, which is this tool's oldest
        behaviour, and inheriting that here would make a right-click over empty
        canvas cut the selection out: destructive, from a button that does
        nothing anywhere else in the program, at a coordinate the user was not
        pointing at anything with. On the frame it is the same lift a left
        press there already makes, and it is what "turn this" has to mean.
        """
        if self._source is not None:
            # The latched layer, not the active one: that is where the piece lands.
            if not ctx.check_latched(self._layer_uid):
                return
            # A press that finds no grip does nothing at all: Paint.NET
            # convention, and not "must be finished with it": the piece stays
            # exactly where it is, waiting for a press that lands on the frame
            # or an explicit commit (Ctrl+D, Enter, a tool switch).
            grip = self._gesture.press(
                self._source.rect, ctx.scale, x, y, modifiers, ctx.pointer
            )
            if grip is not None:
                # Gated on a grip actually being taken, not on the press:
                # a press off the frame does nothing at all, so it must not
                # drop a transform the user could still ask back.
                self._undone = None
            return

        if not ctx.check_paint():
            return
        if modifiers & MOD_SECONDARY and not self._on_the_frame(ctx, x, y, modifiers):
            return
        if not self._lift(ctx):
            return
        assert self._source is not None  # _lift returned True
        grip = self._gesture.press(
            self._source.rect, ctx.scale, x, y, modifiers, ctx.pointer
        )
        if grip is None:
            # **A press that hit no grip still lifts and still drags**, which
            # is what this tool has always done: `_lift` never consulted the
            # pointer, so a first press outside the region picks it up all the
            # same and has to go on carrying it. Only once something is
            # floating does a press off the frame mean "leave it alone".
            self._gesture.take_hold(x, y)
        self._show(ctx)

    def _frame_rect(self) -> Rect | None:
        """What the handle frame is drawn around, in *untransformed* pixels.

        The floating piece as lifted if there is one, otherwise the selection
        the tool is standing ready over, otherwise nothing. One accessor rather
        than the branch written at each of the four call sites, because the
        pre-lift and post-lift frames are the same frame and every one of them
        would have to agree about that.
        """
        if self._source is not None:
            return self._source.rect
        return None if self._pending is None else self._pending.bounds

    def _on_the_frame(
        self, ctx: ToolContext, x: int, y: int, modifiers: int = 0
    ) -> bool:
        """Whether `(x, y)` is somewhere the frame would answer a press.

        The secondary button's gate before the lift, and deliberately the same
        question `grip_at` answers for every other purpose: "anywhere the frame
        responds" has to mean one thing, or the button would be live a pixel
        outside where the cursor said it was.

        **Asking twice across the lift is safe, and only because of an
        invariant.** This tests `_pending.bounds` and `on_press` then tests
        `_source.rect` once the lift has happened; `clipboard.lift` intersects
        with the document, so those could in principle differ - except that
        `Document.validate` refuses a selection whose bounds escape the
        document at all, which makes the intersection a no-op. If that ever
        stops holding, the failure is silent and specific: the second hit test
        misses, `take_hold` fires, and a right-drag moves instead of turning.
        """
        rect = self._frame_rect()
        if rect is None:
            return False
        return (
            self._gesture.grip_at(rect, ctx.scale, x, y, modifiers, ctx.pointer)
            is not None
        )

    def on_move(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        rect = self._frame_rect()
        if rect is None:
            return
        if self._gesture.move(rect, x, y, modifiers, ctx.pointer, ctx.shift_aspect):
            self._show(ctx)

    def on_modifiers_changed(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        self.on_move(ctx, x, y, modifiers)

    def on_release(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        """Ends the *drag*, not the operation: the piece stays floating, and
        re-renders with the chosen filter if the drag showed Nearest."""
        self._gesture.release()
        if self._source is not None and self._piece_filter is not self._sampling():
            self._show(ctx)

    def cursor_at(self, ctx: ToolContext, x: int, y: int) -> str | None:
        rect = self._frame_rect()
        if rect is None:
            return None
        return self._gesture.cursor_at(rect, ctx.scale, x, y, ctx.pointer)

    def nudge(self, ctx: ToolContext, dx: int, dy: int) -> bool:
        """Shift the floating piece by whole pixels. Returns whether it moved.

        A method rather than a key handler: `tools/` is Qt-free, so the canvas
        translates an arrow key (plain or Ctrl-multiplied) into a direction and
        this does the rest. It moves the *transform*, so nudging a piece that
        has been resized or turned slides it without disturbing either.

        **Lifts first when nothing is floating yet**, closing the asymmetry
        with a plain press: an arrow key over a real selection now moves it
        exactly as a press would. `check_paint()` is asked here rather than
        left to `_lift`, which only writes pixels and does not itself gate on
        a locked or hidden layer. That check normally runs in `on_press`
        before any lift, and a nudge reaching `_lift` without going through a
        press has to make it too, or an arrow key would erase a locked layer.
        Once a piece floats it asks about the layer it came off instead, as a
        press on the frame does.
        """
        if self._source is None:
            if not ctx.check_paint():
                return False
            if not self._lift(ctx):
                return False
        elif not ctx.check_latched(self._layer_uid):
            return False
        # A nudge moves the transform, so it makes a reverted one unreachable
        # in the same way a fresh drag does.
        self._undone = None
        self._gesture.nudge(dx, dy)
        self._show(ctx)
        return True

    # ------------------------------------------------------------------
    # Ending
    # ------------------------------------------------------------------

    def commit(self, ctx: ToolContext) -> None:
        """Stamp the piece where it now sits and record the whole gesture as
        one step. The source was already erased at the lift."""
        if self._source is None:
            return
        if not ctx.check_commit_to(self._layer_uid):
            # Locked or hidden since the lift: put the layer back as Escape does.
            self.on_cancel(ctx)
            return
        if self._piece_filter is not self._sampling():
            # A commit mid-drag: land the filtered piece, not the Nearest frame.
            self._piece = self._render(ctx, self._sampling())
        piece, before, layer_uid = self._piece, self._before, self._layer_uid
        self._reset(ctx)
        assert piece is not None  # derived alongside _source, never after it

        document = ctx.document
        index = (
            None if layer_uid is None else document.layer_index_by_uid(layer_uid)
        )
        if index is None or before is None:
            # The layer the pixels came off is gone, deleted from the panel
            # while a piece floated. Nothing can be landed into it, so the
            # piece is dropped rather than stamped into whichever layer
            # happens to be active now. The erase already made at the lift is
            # not undone here either: it lives inside whatever the delete
            # command captured, which is the same state a delete mid-edit
            # already leaves for any other in-progress tool.
            return

        layer = document.layers[index]
        rect = clipboard.stamp(layer, piece)
        layer.touch()
        ctx.invalidate(rect, layer)
        commands.record_snapshot_and_selection(
            document,
            before,
            index,
            clipboard.selection_for(piece, document),
            description="Move",
        )

    def on_cancel(self, ctx: ToolContext) -> None:
        """Put the layer back exactly as it was before the lift.

        Restoring the whole "before" clone rather than re-stamping the piece
        is what makes this exact regardless of how far the piece travelled,
        what it was scaled or turned to, or whether it was clipped by the
        document edge along the way.

        **Does nothing at all before a lift, rather than dropping the frame.**
        Nothing was written, so there is nothing to restore - and clearing the
        pending frame here would take the handles away on the first Escape or
        focus loss with no path that puts them back, since the window only
        re-raises them on a selection change.
        """
        if self._source is None:
            return
        source, before, layer_uid = self._source, self._before, self._layer_uid
        self._reset(ctx)
        if source is None or before is None or layer_uid is None:
            return

        document = ctx.document
        index = document.layer_index_by_uid(layer_uid)
        if index is None:
            return
        layer = document.layers[index]
        layer.pixels = before.pixels.copy()
        layer.touch()
        # The whole layer, because that is what was restored: a narrow rect
        # would have to be the union of the hole and everywhere the piece has
        # been shown, and cheaper to just say "all of it".
        ctx.invalidate(document.rect, layer)

    def _reset(self, ctx: ToolContext) -> None:
        self._source = None
        self._piece = None
        self._pending = None
        self._before = None
        self._layer_uid = None
        self._erased = False
        # Covers a commit and every plain cancel. `discard_for_step_back` is
        # the one caller that wants a record afterwards, and it re-assigns the
        # slot once this has run rather than being exempted from it.
        self._undone = None
        # Frees the piece's RotSprite build at commit or cancel.
        self._prepared = None
        self._gesture.reset()
        ctx.show_floating_preview(None)
        ctx.show_selection_preview(None)
        ctx.show_transform_frame(None)
        ctx.show_pixels_in_hand(False)

    def undo_step(self, ctx: ToolContext) -> bool:
        """Reverse the drag, resize or rotation, one press regardless of how
        many of each happened, before a second press discards the lift or paste
        outright via `on_cancel`.

        Only the *transform* moves back: the source hole and the "before"
        clone are untouched, because they were never a function of where the
        piece has been shown. The identity is the whole target: a commit ends
        the operation here, so there is no earlier landing to step back to the
        way the bounds tool has. `_show` reruns so the display and the document
        selection preview both catch up, the same refresh a drag already does
        on every move.
        """
        if self._source is None or self._gesture.transform.is_identity:
            return False
        self._undone = _RevertedTransform(self._gesture.transform, self._undone)
        self._gesture.transform = AffineTransform()
        self._show(ctx)
        return True

    def discard_for_step_back(self, ctx: ToolContext) -> None:
        """Throw the lift or paste away as `on_cancel` does, but record what a
        Redo would need to bring it back.

        **The discard always happens; only the record is conditional.**
        Skipping the cancel when there is nothing worth recording would leave
        the piece floating and the second Ctrl+Z doing nothing visible.

        No record is kept once the layer the pixels came off is gone, deleted
        from the panel while the piece floated: there is nothing to restore
        into, which is the branch `commit` already declines the same way.

        The whole record is built *before* `on_cancel`, `earlier` included,
        because the reset that runs inside it empties the slot. Reading
        `self._undone` afterwards would silently lose the transform revert
        this discard displaced, and with it the undo-undo-redo-redo round trip.
        """
        source, before, layer_uid = self._source, self._before, self._layer_uid
        document = ctx.document
        record = None
        if source is not None and before is not None and layer_uid is not None:
            if document.layer_index_by_uid(layer_uid) is not None:
                record = _DiscardedPiece(
                    source=source,
                    piece=self._piece,
                    pending=self._pending,
                    before=before,
                    layer_uid=layer_uid,
                    transform=self._gesture.transform,
                    erased=self._erased,
                    document=document,
                    undo_items=document.history.undo_items(),
                    earlier=self._undone,
                )
        self.on_cancel(ctx)
        self._undone = record

    def _pending_step(self, ctx: ToolContext):
        """The step a Redo would put back, or None.

        Shared by `can_redo_step` and `redo_step` so the greyed menu item and
        the keypress cannot disagree about whether there is anything there:
        an action enabled off a record the press then declines is an item that
        does nothing when clicked, which is the whole reason `can_redo_step`
        takes a context at all.
        """
        step = self._undone
        if step is None:
            return None
        if isinstance(step, _RevertedTransform):
            # Only reachable while the piece is still floating: a discard
            # displaces this record rather than sitting beside it.
            return step if self._source is not None else None
        document = ctx.document
        if step.document is not document:
            return None
        # **The items, not their count.** Undoing one edit and then making a
        # different one clears the redo branch and pushes in its place, so the
        # count comes back to what it was over a stack that is not the same
        # stack. A pair of counts would wave that through. Comparing the
        # items also keeps an undo and a redo that cancel out *usable*, which
        # a revision counter would not: the document really is back where the
        # record left it. Every edit in the program pushes an item, so the
        # list is a complete signature of what happened while the piece was
        # gone.
        if document.history.undo_items() != step.undo_items:
            return None
        if document.layer_index_by_uid(step.layer_uid) is None:
            return None
        if ctx.refuses_commit_to(step.layer_uid):
            # Locked or hidden since: re-cutting the hole would write into it.
            # The slot is kept, so unlocking brings the Redo back.
            return None
        return step

    def can_redo_step(self, ctx: ToolContext) -> bool:
        return self._pending_step(ctx) is not None

    def redo_step(self, ctx: ToolContext) -> bool:
        """Put back what a Ctrl+Z took: the transform on the first press, the
        whole lift or paste on the second. Returns whether it did anything.

        **A refused step keeps its slot.** The window asks here before real
        history, so a discard followed by a real Ctrl+Z is refused on the
        first Ctrl+Y and has to still be there once the real Redo catches the
        document up. The Redo item meanwhile answers to real history, since
        `can_redo_step` refuses on the same test.

        **The un-discard writes pixels straight into the layer rather than
        through the history commands, and that is not the breach it looks
        like**: it is the same write the lift already made, because a floating
        piece is not committed state and has no item on the stack. What keeps
        it honest is that the record hands back the *original* "before" clone
        rather than re-cloning the holed layer, so a commit after this still
        diffs its snapshot against the true pre-lift pixels, and the whole
        gesture stays one undo press however many times it was stepped through.
        """
        step = self._pending_step(ctx)
        if step is None:
            return False
        self._undone = None
        if isinstance(step, _RevertedTransform):
            self._gesture.transform = step.transform
            self._undone = step.earlier
            self._show(ctx)
            return True

        document = ctx.document
        index = document.layer_index_by_uid(step.layer_uid)
        assert index is not None  # _pending_step refused otherwise
        self._source = step.source
        self._piece = step.piece
        self._pending = step.pending
        self._before = step.before
        self._layer_uid = step.layer_uid
        self._erased = step.erased
        self._gesture.reset()
        self._gesture.transform = step.transform
        if step.erased:
            # Re-cut rather than restored from a second clone: the hole is a
            # deterministic function of the source block and the document's
            # empty value, so re-running the call that made it is exact and
            # costs no extra copy of a layer the tool already clones once.
            layer = document.layers[index]
            clipboard.erase(layer, step.source, clipboard.empty_value(document))
            layer.touch()
            # The whole document, matching `on_cancel`'s restore: that is what
            # this is undoing, and a narrow rect would have to be the union of
            # the hole and everywhere the piece was shown.
            ctx.invalidate(document.rect, layer)
        self._undone = step.earlier
        self._show(ctx)
        return True

    def forget_step_history(self) -> None:
        self._undone = None

    def options_changed(self, ctx: ToolContext) -> None:
        """Follow a recoloured palette or a Sampling change: rebase and/or
        re-render the floating piece, with one `_show` for both.

        **The rebase is sound only because every palette edit that reaches
        here keeps indices.** The ones that remap them (sort, remap) commit
        this tool first, so a piece still floating here holds indices that
        mean the same entries under the new palette. A colour change leaves
        the palette object alone and so rebases nothing.

        **Sampling re-renders only when the filter the piece would land with
        differs from the one it shows**, so a colour pick or a palette edit
        does not pay for a resample. Neither pushes a history item: the piece
        is still uncommitted.

        **The size fallback is said before that test, not through `_show`.**
        Choosing RotSprite for a piece over its limit leaves the filter at
        Nearest, so nothing re-renders, and the user still has to be told.
        """
        source, palette = self._source, ctx.document.palette
        if source is None:
            return
        self._tell_fallback(ctx)
        rebased = (
            source.palette is not None and palette is not None and source.palette is not palette
        )
        if rebased:
            # A discarded piece needs no rebase: the recolour pushed a history
            # item, so its record is redoable only once that is undone again.
            self._source = dataclasses.replace(source, palette=palette)
        if rebased or self._piece_filter is not self._sampling():
            self._show(ctx)

    def _transformed(
        self, filter: Resample, progress: Progress = NULL_PROGRESS
    ) -> clipboard.PixelBlock | None:
        """`_source` through the current transform, reusing RotSprite's build.

        Block identity is the whole invalidation: a rebase, a lift and a redo
        each put a different object in `_source`. Nothing is built for a
        whole-pixel move, which `transformed_block` returns without resampling.
        """
        source = self._source
        if source is None:
            return None
        transform = self._gesture.transform
        prepared = None
        if filter is Resample.ROTSPRITE and self._resamples():
            if self._prepared is None or self._prepared.block is not source:
                self._prepared = prepare_rotsprite(source)
            prepared = self._prepared
        return transformed_block(
            source, transform, filter, prepared=prepared, progress=progress
        )

    def _resamples(self) -> bool:
        transform = self._gesture.transform
        return not (transform.is_identity or transform.is_integral_translation)

    def _wants_bar(self, filter: Resample) -> bool:
        """Whether rendering `_source` with `filter` is slow enough for a bar.

        Only an interpolating filter reports, and only a resampling transform
        pays for one. The area is the larger of source and destination because
        a shrink's cost follows its source; the threshold is per path because
        a turned piece costs several times an unturned one of the same area.
        """
        source = self._source
        if source is None or filter.selects or not self._resamples():
            return False
        transform = self._gesture.transform
        area = max(source.rect.area, transform.bbox_of(source.rect).area)
        aligned = resamples_by_axis(transform.inverse())
        return area >= (_BAR_PIXELS_ALIGNED if aligned else _BAR_PIXELS_ROTATED)

    def _render(self, ctx: ToolContext, filter: Resample) -> clipboard.PixelBlock | None:
        """`_transformed`, behind the window's progress bar when `_wants_bar`
        says so. Otherwise exactly `_transformed`, with nothing pumped."""
        if not self._wants_bar(filter):
            return self._transformed(filter)
        with ctx.open_progress(self.title) as progress:
            return self._transformed(filter, progress)

    def _show(self, ctx: ToolContext) -> None:
        """Re-derive the piece from the source, then push all three previews.

        **The one place `_piece` is computed** (bar a commit landing mid-drag),
        so it cannot go stale against the transform: every path that changes
        the transform ends here.

        **Four pushes, never fewer**, so no view state can describe a moment
        this tool has already left. `show_pixels_in_hand` is the one that is
        not a value but a fact *about* the other three: it says the band names
        pixels being carried rather than a region being outlined, which is what
        drops the wash off them.

        **The band is pushed before the lift as well as after**, and it has to
        be: the canvas suppresses the committed selection's marching ants while
        a transform frame is up, so a frame raised over a region with no band
        beside it would read as having deselected it. Before the lift the band
        *is* the committed selection, drawn still rather than crawling, which
        is the same pairing the bounds tool shows at rest.
        """
        # Nearest while a grip is held (see the module docstring's timings).
        dragging = self._gesture.grip is not None
        # Every path that lifts or re-renders ends here; the flag keeps it to once.
        self._tell_fallback(ctx)
        filter = Resample.NEAREST if dragging else self._sampling()
        # Together, after the render: its bar pumps paints, which must never see
        # a filter that does not match the piece.
        self._piece, self._piece_filter = self._render(ctx, filter), filter
        ctx.show_floating_preview(self._piece)
        ctx.show_selection_preview(
            self._pending
            if self._piece is None
            else clipboard.selection_for(self._piece, ctx.document)
        )
        rect = self._frame_rect()
        ctx.show_transform_frame(
            None if rect is None else self._gesture.frame(rect)
        )
        # Pushed from here rather than from the two places that set the state,
        # so it cannot disagree with the band it qualifies: every path that
        # changes what is in hand already ends in this method.
        ctx.show_pixels_in_hand(rect is not None)


__all__ = ["MoveTool"]
