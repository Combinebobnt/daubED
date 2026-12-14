"""The handle frame's gesture: which grip is grabbed, and what a drag does to it.

Extracted from the Move Selection Bounds tool once a second tool needed the same
frame. Two tools now raise it - one over a selection outline, one over a floating
piece of pixels - and they differ only in *what* is being transformed, never in
how a corner handle scales or how the rotation grip turns.

**A plain class rather than a mixin or a base tool.** The two tools have
genuinely different sources (a `Selection`, a `PixelBlock`), different lifetimes
and different commits; inheritance would force those apart-ness into a shared
hierarchy for the sake of the one thing they do share. Composition keeps the
shared part exactly as large as it is.

**Qt-free and `ToolContext`-free.** Every method takes the source `Rect` and the
view scale as arguments instead of reading them off a tool, so the gesture can be
driven from a test with two numbers and cannot grow a dependency on which widget
is showing the document. `base.py` is the precedent for a non-tool module living
here.

**Every frame re-derives from the source, never from the last frame.** A
transform composed onto the previous one would resample on every mouse-move,
roughening the result as the drag went on and leaving a different answer
depending on how the pointer got there. That rule is what makes a handle dragged
out and back within one gesture lossless, and it is why `transform` is a value
this object replaces wholesale rather than a matrix it accumulates into.
"""

from __future__ import annotations

import math
from dataclasses import replace

from daubed.core.geometry import Rect
from daubed.core.options import ChoiceOption
from daubed.core.transform import (
    AffineTransform,
    Matrix2x3,
    PointF,
    Quad,
    handle_extent,
    rotation_handle,
    stalk_length,
)
from daubed.tools.base import MOD_CONSTRAIN, MOD_SECONDARY

#: Dragging the frame itself, as opposed to one of its handles.
GRIP_MOVE = "move"

#: The eight resize handles, named for the part of the *source* each one
#: moves rather than for where it sits on screen. A rotated frame puts its
#: "top-left" handle wherever the rotation put it, and the handle has to keep
#: meaning the same corner of the region while the frame turns. Names derived
#: from screen position would make a grabbed handle jump to a different one the
#: moment the frame passed a quarter turn.
#:
#: Corners first, so that on a region small enough for a corner and an edge
#: handle to overlap on screen, the corner wins: resizing both axes at once
#: is the harder gesture to recover if the wrong one is picked.
GRIP_CORNERS = ("top-left", "top-right", "bottom-right", "bottom-left")
GRIP_EDGES = ("top", "right", "bottom", "left")

#: The grip out on its own stalk past the top edge. Hit-tested *after* the
#: eight resize handles, so a resize wins any ambiguity.
#:
#: The stalk is a constant length on screen at every zoom, sixteen pixels
#: against a six-pixel handle radius, so the two never overlap and the order
#: only matters on a frame small enough for the cap to bite. The secondary
#: button also rotates from anywhere on the frame, so that gesture never
#: depends on hitting the dot.
GRIP_ROTATE = "rotate"

#: Rotation snap while the Constrain key is held, in degrees. Twelve steps to the turn,
#: which puts every 90 and every 45 on the grid.
ROTATE_SNAP_DEGREES = 15.0

#: How near a handle a press has to land, in *screen* pixels. Matched to
#: `OffsetsTool.GRAB_RADIUS_PX`: a target measured in image pixels would be
#: untouchable at 1600% and unmissable at 1/32.
HANDLE_RADIUS_PX = 6.0

#: Smallest extent a resize may leave, in image pixels. **A floor rather than a
#: refusal**: dragging a handle past the opposite side is an ordinary gesture
#: (it flips the region, which is allowed), and it necessarily passes through
#: zero on the way. At zero the transform is singular and there is no source
#: pixel any destination pixel came from, so `AffineTransform.inverse` raises;
#: this is what keeps that unreachable from a drag.
MIN_EXTENT_PX = 1.0

#: What the Constrain key on a resize handle holds the frame to. "original" is the
#: source's own aspect, the shape the selection or piece had when the edit
#: began; "current" is the shape at the press, so a stretch made by an earlier
#: drag in the same edit is kept. An app-wide preference rather than a tool
#: option, since Select Bounds and Move share the one frame; it reaches the
#: gesture as `ToolContext.shift_aspect`.
SHIFT_ASPECT_ORIGINAL = "original"
SHIFT_ASPECT_CURRENT = "current"
SHIFT_ASPECT_OPTION = ChoiceOption(
    name="shift_aspect",
    label="Constrain key on a resize handle keeps",
    choices=(
        (SHIFT_ASPECT_ORIGINAL, "Original proportions"),
        (SHIFT_ASPECT_CURRENT, "Current proportions"),
    ),
    default=SHIFT_ASPECT_ORIGINAL,
    tip=(
        "What the Constrain key (Shift by default) holds when resizing a "
        "selection or a moved piece by a handle: the proportions it had when "
        "the edit began, or the shape earlier drags in the same edit "
        "stretched it to."
    ),
)


def shift_aspect_override(value) -> str | None:
    """What a settings store should hold for `value`: `None` at the option's
    default, so the store keeps only a choice that differs from it and a later
    build changing the default still reaches everyone who never chose."""
    value = SHIFT_ASPECT_OPTION.clamp(value)
    return None if value == SHIFT_ASPECT_OPTION.default else value


#: The four resize cursors, by the screen direction they point along, in
#: 45-degree buckets starting at "horizontal".
_RESIZE_CURSORS = ("resize-ew", "resize-nwse", "resize-ns", "resize-nesw")


def _resize_cursor(centre: PointF, handle: PointF) -> str:
    """Which resize cursor a handle at this screen direction should show.

    **Bucketed from the direction rather than looked up from the handle's
    name**, because Qt has no rotated resize cursor: on a frame turned 30
    degrees the "top" handle no longer points up, and a fixed name-to-cursor
    table would have every cursor on a rotated frame pointing the wrong way.
    Four buckets is all there is to spend, so each handle takes the nearest.
    """
    angle = math.degrees(math.atan2(handle.y - centre.y, handle.x - centre.x))
    # A resize cursor is symmetric, so opposite directions are the same bucket.
    bucket = int(round((angle % 180.0) / 45.0)) % 4
    return _RESIZE_CURSORS[bucket]


class FrameGesture:
    """The handle frame over one source rect, and whatever drag is in progress.

    Holds the transform a tool is building plus the four scraps of per-drag
    state that make a grip stay under the pointer. It owns no source of its own:
    the rect arrives on every call, so one gesture object can outlive several
    different things being transformed and cannot hold a stale copy of one.
    """

    def __init__(self) -> None:
        self.transform = AffineTransform()
        #: Which grip the current drag has hold of, or None between drags.
        self.grip: str | None = None
        #: Pointer offset from the transform's translation, for a frame drag.
        self.grab: tuple[float, float] | None = None
        #: Where the pinned point sat when the drag began, in image
        #: coordinates. Held for the whole drag rather than recomputed per
        #: move: a resize pins the opposite corner, and re-deriving it from a
        #: frame that is itself being resized would let it creep.
        self.anchor: PointF | None = None
        #: Pointer bearing minus frame angle at the press, so the grip stays
        #: under the pointer instead of snapping to it on the first move.
        self.grab_angle: float | None = None
        #: The frame's `(sx, sy)` at the press, held like `anchor`, so letting
        #: go of the Constrain key mid-way through an edge drag puts the other axis back.
        self.held_scale: tuple[float, float] | None = None

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------

    def frame(self, source: Rect) -> Quad:
        """Where `source`'s outline currently sits under this transform."""
        return self.transform.applied_to_rect(source)

    @staticmethod
    def handle_points(frame: Quad) -> tuple[tuple[str, PointF], ...]:
        """Every handle and where it currently sits, corners before edges."""
        return tuple(zip(GRIP_CORNERS, frame.corners)) + tuple(
            zip(GRIP_EDGES, frame.edge_midpoints)
        )

    @staticmethod
    def _point(x: int, y: int, at: PointF | None) -> PointF:
        """The exact pointer position, or the centre of pixel `(x, y)`.

        `at` is `ToolContext.pointer`. Without it the pixel centre is the best a
        pair of integers can say, which keeps the gesture drivable from a test
        with two numbers.
        """
        return at if at is not None else PointF(x + 0.5, y + 0.5)

    def grip_at(
        self,
        source: Rect,
        scale: float,
        x: int,
        y: int,
        modifiers: int = 0,
        at: PointF | None = None,
    ) -> str | None:
        """Which grip is under `(x, y)`: a resize handle, the rotation grip,
        `GRIP_MOVE` for the frame's interior, or `None` for a press outside it.

        Hit-tested on screen, like the offset crosshair: `scale` is screen
        pixels per image pixel, so the radius divides rather than multiplies.
        `at` is the exact pointer (`ToolContext.pointer`), so a handle is the
        same size on screen at every zoom rather than being floored to what a
        whole pixel can address.

        **Resize handles first, rotation second, the interior last**, which is
        the order of how specific each answer is. The secondary button skips
        that order entirely and always means rotate.
        """
        frame = self.frame(source)
        point = self._point(x, y, at)
        grip = None

        reach = handle_extent(frame, HANDLE_RADIUS_PX / max(scale, 1e-6))
        for candidate, at in self.handle_points(frame):
            if abs(point.x - at.x) <= reach and abs(point.y - at.y) <= reach:
                grip = candidate
                break

        if grip is None:
            # Uncapped: the rotation grip sits outside the frame, so it
            # competes with nothing for the interior and a small region has no
            # reason to shrink it.
            spin = HANDLE_RADIUS_PX / max(scale, 1e-6)
            at = rotation_handle(frame, stalk_length(scale))
            if abs(point.x - at.x) <= spin and abs(point.y - at.y) <= spin:
                grip = GRIP_ROTATE

        if grip is None and frame.contains(point.x, point.y):
            grip = GRIP_MOVE

        if grip is not None and modifiers & MOD_SECONDARY:
            # **Rewritten from whatever was found, rather than tested
            # separately.** "Anywhere the frame responds" is the rule, and the
            # frame responds a little outside its own outline: a handle's
            # grab box straddles the corner it marks. Asking only whether the
            # point is *inside* the quad would refuse a right-drag begun on the
            # boundary, which is exactly where a user aiming at the frame puts
            # the pointer.
            return GRIP_ROTATE
        return grip

    def grip_geometry(
        self, source: Rect, grip: str
    ) -> tuple[PointF, PointF, bool, bool]:
        """`(pivot, dragged, free_x, free_y)` for `grip`, in *source* pixels.

        The pivot is what a resize pins: the opposite corner for a corner
        handle, the opposite edge's midpoint for an edge one. It is the same
        point `anchor` records, in the other coordinate space: this is where
        it sits on the untransformed source, `anchor` where the frame has
        currently put it. The free flags say
        which axes that handle may scale: an edge handle changes one and
        leaves the other exactly as the user last set it, which is the whole
        difference between the two kinds. (Constrain is the exception: it carries
        the other axis along by the same factor, in `_resized`.)
        """
        left, top = float(source.x), float(source.y)
        right, bottom = float(source.right), float(source.bottom)
        middle_x, middle_y = (left + right) / 2.0, (top + bottom) / 2.0
        table = {
            "top-left": (PointF(right, bottom), PointF(left, top), True, True),
            "top-right": (PointF(left, bottom), PointF(right, top), True, True),
            "bottom-right": (PointF(left, top), PointF(right, bottom), True, True),
            "bottom-left": (PointF(right, top), PointF(left, bottom), True, True),
            "top": (PointF(middle_x, bottom), PointF(middle_x, top), False, True),
            "bottom": (PointF(middle_x, top), PointF(middle_x, bottom), False, True),
            "left": (PointF(right, middle_y), PointF(left, middle_y), True, False),
            "right": (PointF(left, middle_y), PointF(right, middle_y), True, False),
        }
        return table[grip]

    def pivot_for(self, source: Rect, grip: str) -> PointF:
        """The point a gesture pins, in source pixels: the frame's centre for a
        rotation, the handle's opposite corner or edge for a resize."""
        if grip is GRIP_ROTATE:
            return PointF(source.x + source.w / 2.0, source.y + source.h / 2.0)
        return self.grip_geometry(source, grip)[0]

    # ------------------------------------------------------------------
    # The drag itself
    # ------------------------------------------------------------------

    def press(
        self,
        source: Rect,
        scale: float,
        x: int,
        y: int,
        modifiers: int = 0,
        at: PointF | None = None,
    ) -> str | None:
        """Take hold of whichever grip is under the pointer, and say which.

        Returns `None` for a press outside the frame, having changed nothing:
        each tool decides for itself what that means, and for both of today's
        two it means the gesture is simply not theirs.
        """
        grip = self.grip_at(source, scale, x, y, modifiers, at)
        if grip is None:
            return None
        self.release()
        self.grip = grip
        if grip is GRIP_MOVE:
            self.grab = (x - self.transform.dx, y - self.transform.dy)
            return grip
        # The pinned point is read once, from the frame as it stands at the
        # press, and held for the whole drag: a resize pins the opposite corner
        # and a rotation pins the centre, and re-deriving either from a frame
        # that is itself moving would let it creep.
        pivot = self.pivot_for(source, grip)
        self.anchor = self.transform.matrix().applied_to(pivot.x, pivot.y)
        self.held_scale = (self.transform.sx, self.transform.sy)
        if grip is GRIP_ROTATE:
            point = self._point(x, y, at)
            self.grab_angle = (
                math.atan2(point.y - self.anchor.y, point.x - self.anchor.x)
                - self.transform.angle
            )
        return grip

    def take_hold(self, x: int, y: int) -> None:
        """Begin a frame drag at `(x, y)` without hit-testing for one.

        What a tool calls when the gesture that *raised* the frame is itself
        the grab. The Move tool's first press lifts the pixels wherever it
        landed, the region's own bounds included or not, and that same press
        has to go on dragging what it just picked up - so there is nothing to
        hit-test against, the frame having existed for no time at all.
        """
        self.release()
        self.grip = GRIP_MOVE
        self.grab = (x - self.transform.dx, y - self.transform.dy)

    def move(
        self,
        source: Rect,
        x: int,
        y: int,
        modifiers: int = 0,
        at: PointF | None = None,
        aspect: str | None = None,
    ) -> bool:
        """Follow the pointer with whatever grip is held. Says whether it did.

        `at` reaches a rotation only: moving and resizing stay on whole pixels.
        `aspect` is what a Constrain resize keeps (`SHIFT_ASPECT_OPTION`), `None`
        or an unknown value meaning its default."""
        if self.grip is None:
            return False
        if self.grip is GRIP_MOVE:
            if self.grab is None:
                return False
            self.transform = replace(
                self.transform, dx=x - self.grab[0], dy=y - self.grab[1]
            )
        elif self.grip is GRIP_ROTATE:
            self.transform = self._rotated(source, x, y, modifiers, at)
        else:
            self.transform = self._resized(source, x, y, modifiers, aspect)
        return True

    def release(self) -> None:
        """End the *drag*, keeping the transform it produced."""
        self.grip = None
        self.grab = None
        self.anchor = None
        self.grab_angle = None
        self.held_scale = None

    def reset(self) -> None:
        """Drop the drag and the transform both, back to the identity."""
        self.release()
        self.transform = AffineTransform()

    def nudge(self, dx: int, dy: int) -> None:
        """Shift the frame by whole pixels, leaving scale and angle alone."""
        self.transform = replace(
            self.transform, dx=self.transform.dx + dx, dy=self.transform.dy + dy
        )

    def _resized(
        self, source: Rect, x: int, y: int, modifiers: int, aspect: str | None = None
    ) -> AffineTransform:
        """The transform that puts the dragged handle under the pointer while
        the anchor stays exactly where it was when the drag began.

        **Expressed by moving the pivot to the anchor**, which is what makes it
        one transform rather than a composition. With `q = P + R S (p - P) + T`
        and the pivot `P` at the anchor's source position, setting
        `T = anchor - P` pins the anchor for any scale at all; the dragged
        handle then lands wherever `S` puts it, so `S` is read straight off the
        pointer with the rotation undone first. That last step is what makes
        this keep working once the frame can be rotated: a handle on a turned
        frame scales along the *region's* axes, not the screen's.
        """
        assert self.grip is not None and self.anchor is not None
        # Whole pixels on purpose, unlike `_rotated`: a resize lands on the
        # pixel grid, which is what pixel-art work wants.
        anchor = self.anchor
        pivot, dragged, free_x, free_y = self.grip_geometry(source, self.grip)
        base = self.transform

        # The pointer's offset from the anchor, in the region's own axes.
        unrotated = Matrix2x3(
            math.cos(-base.angle),
            -math.sin(-base.angle),
            0.0,
            math.sin(-base.angle),
            math.cos(-base.angle),
            0.0,
        ).applied_to(x + 0.5 - anchor.x, y + 0.5 - anchor.y)

        # The axis an edge handle leaves alone stays as it was at the press.
        held_sx, held_sy = self.held_scale or (base.sx, base.sy)
        span_x, span_y = dragged.x - pivot.x, dragged.y - pivot.y
        sx = unrotated.x / span_x if free_x and span_x else held_sx
        sy = unrotated.y / span_y if free_y and span_y else held_sy
        # The scale pair Constrain keeps proportional: equal scales are the
        # source's own aspect, the scales at the press are the current shape.
        if SHIFT_ASPECT_OPTION.clamp(aspect) == SHIFT_ASPECT_CURRENT:
            ratio_x, ratio_y = abs(held_sx), abs(held_sy)
        else:
            ratio_x = ratio_y = 1.0
        if modifiers & MOD_CONSTRAIN and free_x and free_y:
            # Aspect locked to the larger of the two, so the region grows to
            # cover where the pointer is rather than stopping short of it.
            # Magnitudes, so a handle dragged past the anchor still flips.
            larger = max(abs(sx) / ratio_x, abs(sy) / ratio_y)
            sx = math.copysign(larger * ratio_x, sx)
            sy = math.copysign(larger * ratio_y, sy)
        nudge_x = nudge_y = 0.0
        if modifiers & MOD_CONSTRAIN and free_x and not free_y:
            sy, nudge_x, nudge_y = self._edge_locked(
                sx * ratio_y / ratio_x, held_sy, source.h, anchor, base.angle,
                other_is_y=True,
            )
        elif modifiers & MOD_CONSTRAIN and free_y and not free_x:
            sx, nudge_x, nudge_y = self._edge_locked(
                sy * ratio_x / ratio_y, held_sx, source.w, anchor, base.angle,
                other_is_y=False,
            )

        return replace(
            base,
            sx=self._floored(sx, source.w),
            sy=self._floored(sy, source.h),
            pivot=pivot,
            dx=anchor.x - pivot.x + nudge_x,
            dy=anchor.y - pivot.y + nudge_y,
        )

    @classmethod
    def _edge_locked(
        cls,
        dragged: float,
        held: float,
        extent: int,
        anchor: PointF,
        angle: float,
        other_is_y: bool,
    ) -> tuple[float, float, float]:
        """The other axis's scale for a Constrain edge drag, and the x and y nudge
        that puts its near edge on the pixel grid.

        **`dragged` is the scale the other axis should take**, already converted
        by `_resized` to the proportions Constrain keeps: the dragged axis's own
        scale for the original aspect, so an 8x6 selection comes back 4:3 even
        from a frame an earlier drag had stretched, or scaled by the ratio at
        the press for the current one. Magnitude only, keeping the held sign, so
        a flip past the anchor mirrors the dragged axis alone.

        **One edge on the grid, as a corner drag has.** Grown exactly about its
        centre line, the other axis has two fractional edges where a corner drag
        has one, and each rasteriser rounds the second one its own way: a moved
        piece's bounds round outward, so a square came back 9x10 against a
        corner's 9x9. Moving the near edge onto the grid makes the extent the
        same one a corner drag at that factor lays from its pinned edge, so
        every rasteriser counts the same pixels. Snapping the extent itself to
        whole pixels would not: the selection counts pixel centres rather than
        rounding outward.

        **Which way depends on the size.** Growing, the near edge moves down or
        right; shrinking, up or left, so the far edge stays inside where it was
        at the press. Down or right on a shrink pushed a selection flush with
        the document's bottom or right past it, and the clip cost a row a
        corner drag keeps.

        A frame turned by a quarter turn or a half turn is still on the grid;
        an odd quarter turn lays the other axis along the document's other
        one. Any other angle has no grid to land on, so it stays centred.
        """
        other = cls._floored(math.copysign(abs(dragged), held), extent)
        turns = angle / (math.pi / 2.0)
        quarter = round(turns)
        if abs(turns - quarter) > 1e-9 or extent <= 0:
            return other, 0.0, 0.0
        on_y = other_is_y != bool(quarter % 2)
        near = (anchor.y if on_y else anchor.x) - abs(other) * extent / 2.0
        if abs(other) < abs(held):
            nudge = math.floor(near + 1e-9) - near
        else:
            nudge = math.ceil(near - 1e-9) - near
        return (other, 0.0, nudge) if on_y else (other, nudge, 0.0)

    @staticmethod
    def _floored(scale: float, extent: int) -> float:
        """`scale`, but never so small that the extent falls below one pixel.

        The sign is kept, so dragging a handle past the anchor still flips the
        region rather than sticking at a minimum on the near side.
        """
        if extent <= 0:
            return scale
        smallest = MIN_EXTENT_PX / float(extent)
        if abs(scale) >= smallest:
            return scale
        return math.copysign(smallest, scale) if scale else smallest

    def _rotated(
        self, source: Rect, x: int, y: int, modifiers: int, at: PointF | None = None
    ) -> AffineTransform:
        """The transform that turns the frame to follow the pointer.

        The pivot goes to the frame's centre and the translation pins it there,
        exactly as a resize pins its anchor, so a rotation cannot also drift
        the region, which is what dragging the frame is for.
        """
        assert self.anchor is not None and self.grab_angle is not None
        anchor, pivot = self.anchor, self.pivot_for(source, GRIP_ROTATE)
        point = self._point(x, y, at)
        angle = math.atan2(point.y - anchor.y, point.x - anchor.x) - self.grab_angle
        if modifiers & MOD_CONSTRAIN:
            # Snapped on the absolute angle, not on the change: the point of a
            # snap is to reach a *stated* orientation (square, or a
            # half-square), and snapping the delta would only quantise the
            # drag while leaving wherever it started as the zero.
            step = math.radians(ROTATE_SNAP_DEGREES)
            angle = round(angle / step) * step
        return replace(
            self.transform,
            angle=angle,
            pivot=pivot,
            dx=anchor.x - pivot.x,
            dy=anchor.y - pivot.y,
        )

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def cursor_at(
        self,
        source: Rect,
        scale: float,
        x: int,
        y: int,
        at: PointF | None = None,
    ) -> str | None:
        """What the pointer means here: a handle, the frame, or nothing.

        **While a drag is running the grip's own cursor wins**, regardless of
        where the pointer has got to. A resize routinely pulls the pointer well
        off the handle it started on, and a cursor that changed under the hand
        mid-gesture would say the grip had changed when it had not.
        """
        grip = (
            self.grip
            if self.grip is not None
            else self.grip_at(source, scale, x, y, 0, at)
        )
        if grip is None:
            return None
        if grip is GRIP_MOVE:
            return "move"
        if grip is GRIP_ROTATE:
            return "rotate"
        frame = self.frame(source)
        at = dict(self.handle_points(frame))[grip]
        return _resize_cursor(frame.centre, at)


__all__ = [
    "GRIP_CORNERS",
    "GRIP_EDGES",
    "GRIP_MOVE",
    "GRIP_ROTATE",
    "HANDLE_RADIUS_PX",
    "MIN_EXTENT_PX",
    "ROTATE_SNAP_DEGREES",
    "SHIFT_ASPECT_CURRENT",
    "SHIFT_ASPECT_OPTION",
    "SHIFT_ASPECT_ORIGINAL",
    "FrameGesture",
]
