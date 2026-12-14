"""The sprite-offset crosshair: drag where the engine hangs the sprite.

A `grAb` chunk says which pixel of an image is its origin, and every Doom-engine
sprite has one. General-purpose editors either drop it on save or have no way to
show it, which is most of why this program exists, so this is the one tool
here that no other editor provides.

**The handle is hit-tested in screen space.** A grab target measured in image
pixels would be untouchable at 1600% and unmissable at 1/32, so `ToolContext`
carries the view's scale and the radius below is device pixels converted back.
That is the whole reason `scale` was added to the protocol.

**The offset is never clamped to the image.** Negative offsets are ordinary
(a sprite whose origin sits above and left of its own bitmap is how tall things
are hung), and the generated hard-case test set (`tests/hard_cases.py`)
carries them deliberately.
Clamping a dragged handle to the document rect is the natural instinct and it
would silently rewrite real sprite data, invisibly to the corpus round-trip,
whose files are never dragged.

**A drag in progress is not document state**, exactly as a rubber band is not:
it reaches the display through `ToolContext.show_offset_preview` and the
document is written once, on release, through `commands.set_offsets`. Writing
per mouse-move would be a hundred undo steps for one gesture, and the first
draft of this file did it by assigning `document.offsets` directly, which is
the unrecorded-edit case the commands rule exists to stop.

**No new history machinery.** An offset is a document scalar, so it records as
a `ParametricItem`, exactly as a palette or a selection does.

**A document with no offset gets one at the first drag**, defaulting to the
image's top-left. "No `grAb` chunk at all" and "an offset of (0, 0)" are
different states and stay different: the save path writes a chunk for the
second and none for the first, so opening a plain PNG and never touching this
tool must not add one.

**A crosshair dragged far off the image can lose a press to a mirror knob.**
The canvas gives a knob the press unless the tool's `cursor_at` names a
handle there, and this tool has none, so an origin 24 or more screen pixels
outside an edge, right under a shown line's knob, moves the line instead.
Rare enough to accept rather than add a cursor to answer it.
"""

from __future__ import annotations

from daubed.core.geometry import Point
from daubed.core.history import commands
from daubed.tools.base import Tool, ToolContext

#: How near the crosshair a press has to land, in *screen* pixels. Roughly
#: Paint.NET's handle size; large enough to hit without aiming, small
#: enough that two crosshairs could not both be grabbed if there were ever two.
GRAB_RADIUS_PX = 8.0


class OffsetsTool(Tool):
    """Drag the sprite's origin. Click anywhere else to place it there."""

    name = "offsets"
    title = "Offsets"

    def __init__(self) -> None:
        super().__init__()
        self._at: Point | None = None
        #: Whether the press grabbed the existing handle rather than placing a
        #: new offset, and whether the pointer has moved since. Together they
        #: are what tells a real gesture from a click that landed on the
        #: handle and did nothing. See `on_release`.
        self._grabbed = False
        self._moved = False

    @staticmethod
    def current(document) -> Point:
        """Where the crosshair sits, whether or not the file carried one."""
        return document.offsets if document.offsets is not None else Point(0, 0)

    def _within_handle(self, ctx: ToolContext, x: int, y: int) -> bool:
        """Whether (x, y) is on the handle, measured on screen.

        `scale` is screen pixels per image pixel, so the radius divides rather
        than multiplies: at 8x a screen-pixel handle spans one eighth of an
        image pixel, and at 1/8 it spans eight.
        """
        origin = self.current(ctx.document)
        reach = GRAB_RADIUS_PX / max(ctx.scale, 1e-6)
        return abs(x - origin.x) <= reach and abs(y - origin.y) <= reach

    def on_press(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        """Grab the handle, or place it where the press landed.

        Placing on a press away from the handle rather than refusing: an
        offset is a single point, so "put it there" is unambiguous, and it
        saves hunting for a handle that may be off screen entirely on a sprite
        with a large negative offset.
        """
        self._grabbed = self._within_handle(ctx, x, y)
        self._moved = False
        self._at = self.current(ctx.document) if self._grabbed else Point(x, y)
        ctx.show_offset_preview(self._at)

    def on_move(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        if self._at is None:
            return
        if Point(x, y) != self._at:
            self._moved = True
        self._at = Point(x, y)
        ctx.show_offset_preview(self._at)

    def on_release(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        """Record the whole drag as one step.

        **Grabbing the handle and letting go without moving records nothing**,
        and that is not the same check as `set_offsets` declining a no-op. On a
        file carrying no `grAb` chunk the crosshair is displayed at the origin
        as a default, so a click that merely lands on it would move the offset
        from *absent* to `(0, 0)`, a real change by the command's reckoning,
        and one that adds a chunk to a file the user only meant to look at.
        A press away from the handle still places one, because that is the
        unambiguous "put it there" gesture the tool exists for.
        """
        landed, grabbed, moved = self._at, self._grabbed, self._moved
        self._reset(ctx)
        if landed is None or (grabbed and not moved):
            return
        commands.set_offsets(ctx.document, landed, description="Set Offsets")

    def on_cancel(self, ctx: ToolContext) -> None:
        """Drop the drag. The document was never written, so there is nothing
        to put back."""
        self._reset(ctx)

    def _reset(self, ctx: ToolContext) -> None:
        self._at = None
        self._grabbed = False
        self._moved = False
        ctx.show_offset_preview(None)


__all__ = ["GRAB_RADIUS_PX", "OffsetsTool"]
