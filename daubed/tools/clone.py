"""Clone stamp: paint with pixels copied from elsewhere on the same layer.

**Two gestures, Paint.NET's.** Ctrl+click sets the source, which
opens no scratch and records nothing, since choosing where to copy from is not
an edit. A plain press then paints, copying from wherever the source sits
relative to it. With no source set a press does nothing, the same refusal shape
as a fill that has nothing to fill.

**Aligned, and only aligned.** The first plain press after a Ctrl+click fixes
the offset between the two points, and every later stroke keeps that offset
until the next Ctrl+click. A stroke ending does not reset it, which is the
point of aligned mode: lifting the pointer to reposition mid-job must not
move the source back to where it started.

**The marker shows where the next dab would sample from.** Before the offset
is fixed that is the anchor. Once it is fixed, the marker follows the pointer
at that offset, hovering as well as painting, and stays where it last was when
the pointer leaves the canvas. Snapping it back to the anchor after a stroke
would show a source no press can reach any more.

**A stroke samples the layer as it was at the press, never live.** Reading the
live layer would let a stroke whose source and destination overlap copy its
own output forward, so the result would depend on the drag's direction and
speed. The stroke's scratch already holds the original pixels, so the source is
read from there. On a large layer that scratch is per tile and only holds what
was noted, so the source rect is noted before it is read: the destination is
the only rect the shared stroke machinery notes for itself.

**A dab shrinks where its source or its destination leaves the image**, in
both directions at once, so the copy never wraps and never reads out of bounds.
The selection clips only where pixels land; it has no say over where they are
read from.

**Except on an edge tiling glues, where the image is a torus.** A tiled copy
keeps the primary's offset, as a translation should, so its source is where
the primary's would be, moved by the same lattice step. On a glued axis the
destination is clipped to the canvas alone and the source is read modulo the
image size, from at most four in-image pieces of the scratch, each noted
before it is read. That is what makes a press on a tile copy
the anchor's pixels into the real tile, and a dab straddling the seam copy
both halves. An axis that is not glued keeps the shrinking above. With an
interval below the image size the rule is the same, so each copy clones from
its own neighbourhood: a glued read wraps modulo the image size, not the
interval, and on an axis the interval does not glue a source leaving the
image paints nothing there. A Ctrl+click on a tile copy sets the
source at the image pixel shown there, the Picker's rule, so a source picked
on the ring copies from that pixel even on an axis nothing glues; on a glued
axis it paints exactly what the raw point would, since every read there is
taken modulo the image size.

**Hard-edged at Hardness 100 without Anti-alias, the defaults**, with the
Pencil's tip mask and its write: each dab copies its source window as it
lands, and a feathered selection blends that copy in by its coverage, through
the Pencil's own feathered write. No coverage buffer is allocated, unless
Match tone is on.

**Softer than that, the Brush's coverage path.** This is a `BrushTool`, so a
soft or anti-aliased dab only folds its kernel into a per-stroke coverage
buffer by maximum, and the Brush's per-tile flush rewrites each touched pixel
from the stroke's `before`. A per-dab blend could not carry a kernel:
overlapping dabs would each overwrite the last, so a spacing-1 stroke would
show the trailing dab's faint rim everywhere. What the flush writes is the
copy, not a colour: truecolour moves `before` toward the source pixel by the
coverage (`blend_through`, so a fully covered pixel is the hard copy's bytes,
and a clear source pixel lerps toward a hole, as Overwrite does), and an
indexed image copies the source index wherever the Brush's stipple says so.

**One buffer per mirror orientation.** A pixel's source is a fixed function of
where it is for the whole stroke, per orientation: a lattice copy keeps the
offset, a mirrored one reflects it. A pixel covered by a dab and by its mirror
twin therefore has two sources, which one buffer could not tell apart, so each
flipped orientation gets its own, allocated on its first dab. The flush
composites them in a fixed order, each over the last, so where twins overlap
at the mirror line the result does not depend on which was drawn first. Each
orientation's dabs are clipped to where its source is on the image, so the
bounding box of its coverage is too, and the source read there stays in
bounds. A source tile the flush reads is noted first, and a tile the stroke
has written was noted before that write, so either way the scratch holds its
press-time pixels.

**Anti-aliased and zoomed to 400% or more, dabs sit between pixels**, as the
Brush's do. Only the rim moves between pixels: a destination pixel's source
stays a whole-pixel translation of it.

**Match tone shifts the finished copy to meet what surrounds it**, truecolour
only. The drag paints the plain copy; at release `_finish_stroke` adds to it
the membrane of (surroundings - copy) taken on the ring of pixels just
outside the stroke (`core/membrane.py`), so the copy's colour and brightness
move to match while its own detail stays. Once per stroke and not per dab,
because the solve needs the whole stroke's outline, and before the stroke is
recorded, so it is still one history item. The outline is the coverage
buffers', so a stroke with Match tone on takes the coverage path at every
hardness: at Hardness 100 the kernel is 1.0 inside the tip and the drag still
shows the hard copy's bytes, but twins overlapping at a mirror line composite
in the soft path's fixed order instead of the later one showing.

Each orientation is solved in `ORIENTATIONS` order against the result so far,
which the layer itself holds: its stroke pixels are first put back to the
press-time ones, then each orientation's matched copy is blended in by its
coverage, exactly as the flush blends the plain one. A ring pixel is boundary
data only where both the result so far and the source are opaque there; a
transparent pixel's stored RGB is not a colour, and a source that leaves the
image is not there at all, so both leave a free edge. A copy with no boundary
data stays plain. On a glued axis a stroke that reaches the seam is solved
on the torus, or the tone would step exactly on the seam. The solve costs by
the window's area, so past `MATCH_TONE_MAX_AREA` the stroke stays a plain
copy and says so.
"""

from __future__ import annotations

import weakref

import numpy as np

from daubed.core.geometry import Point, Rect, Size, ring_pixel
from daubed.core.layer import PixelKind
from daubed.core.membrane import solve_membrane
from daubed.core.selection import clip_window
from daubed.core.stamp import TIP_ROUND, blend_through, dab_coverage
from daubed.tools.base import (
    MOD_CTRL,
    BoolOption,
    ChoiceOption,
    IntOption,
    OptionState,
    ToolContext,
)
from daubed.tools.brush import BrushTool
from daubed.tools.paint_blend import OVERWRITE
from daubed.tools.paint_options import antialias_option, hardness_option
from daubed.tools.stroke import (
    MAX_SIZE,
    MAX_SPACING,
    dab_mask,
    tip_option,
)

#: Smallest size offered: 3, where the Pencil and Brush go down to 1. No use
#: for a one- or two-pixel copy has come up, though Anti-alias would apply
#: there; lowering this constant is the whole change if one does.
MIN_SIZE = 3

#: The order the flush composites mirror orientations in, `(flip_h, flip_v)`.
ORIENTATIONS = ((False, False), (True, False), (False, True), (True, True))

#: The most window area, summed over a stroke's orientations, that Match tone
#: solves. Cost follows the window, not the ink: 512 x 512 took 0.25 s.
MATCH_TONE_MAX_AREA = 512 * 512

#: Said when a stroke is past that. Short: the status bar elides.
TONE_NOT_MATCHED = "Tone not matched: stroke too large. Plain copy kept."

#: Why Match tone greys on an indexed document.
MATCH_TONE_INDEXED = "An indexed image has no in-between colours to shift a copy through."

#: `cursor_at`'s answer while there is no source to copy from.
NO_SOURCE_CURSOR = "no-source"


class CloneTool(BrushTool):
    """Copy pixels from a Ctrl+clicked source, at a fixed offset."""

    name = "clone"
    title = "Clone Stamp"
    history_description = "Clone Stamp"

    #: A copy has no secondary value to paint with.
    wants_secondary_drag = False

    def __init__(self) -> None:
        super().__init__()
        self._anchor: Point | None = None
        self._offset: tuple[int, int] | None = None
        # Where the pointer last was over the anchor's document, so the marker
        # can be put back at its offset when this tool returns.
        self._pointer: Point | None = None
        # Weak, so a closed document is not kept alive by a tool that was
        # last used on it.
        self._anchor_document = None
        # The flipped orientations' coverage buffers, keyed `(flip_h, flip_v)`;
        # `(False, False)` is the Brush's own `_coverage`.
        self._flipped: dict[tuple[bool, bool], np.ndarray] = {}
        #: Whether this stroke matches tone at release, latched at the press
        #: so a mid-stroke toggle cannot split one stroke.
        self._tone = False

    def options_schema(self) -> tuple[IntOption | BoolOption | ChoiceOption, ...]:
        return (
            IntOption(
                name="size",
                label="Size",
                minimum=MIN_SIZE,
                maximum=MAX_SIZE,
                default=7,
                suffix=" px",
                tip="Stamp width, in pixels.",
            ),
            tip_option(),
            hardness_option(100),
            antialias_option(),
            IntOption(
                name="spacing",
                label="Spacing",
                minimum=1,
                maximum=MAX_SPACING,
                default=1,
                suffix=" px",
                tip="Distance between dabs along the stroke. 1 is continuous.",
            ),
            BoolOption(
                name="match_tone",
                label="Match tone",
                default=False,
                tip="On release, shift the copy's colour and brightness to "
                "match what surrounds the stroke. The copied detail is kept.",
            ),
        )

    def option_state(self, name: str, document=None) -> OptionState:
        """Match tone greys on an indexed document and shows off there,
        whatever is stored: the Brush's Edge arrangement. The stored value is
        kept, and the paint path derives what it uses (`_match_tone`)."""
        if (
            name == "match_tone"
            and document is not None
            and document.kind is PixelKind.INDEX8
        ):
            return OptionState(enabled=False, value=False, reason=MATCH_TONE_INDEXED)
        return super().option_state(name, document)

    def _match_tone(self, layer) -> bool:
        """Match tone as a stroke on `layer` uses it: never on an indexed
        one. `.get`, so a subclass with its own schema says no."""
        return layer.kind is PixelKind.RGBA8 and bool(self._options.get("match_tone", False))

    # ------------------------------------------------------------------
    # The source
    # ------------------------------------------------------------------

    def _anchor_on(self, ctx: ToolContext) -> Point | None:
        """The source if it was set on `ctx`'s document, else None. A pure
        read: an anchor set on another document is reported absent, not dropped.
        """
        held = None if self._anchor_document is None else self._anchor_document()
        return self._anchor if held is ctx.document else None

    def _anchor_for(self, ctx: ToolContext) -> Point | None:
        """The source for `ctx`'s document, dropping one set on another.

        An anchor is a point in one image, so carried across a document swap
        it would copy from coordinates that mean nothing in the new one.
        **Only a press or a document switch drops it**, never a hover: those
        are the two moments the tool is really acting on another document,
        while a cursor query is asked on every mouse move and must not forget
        the source as a side effect of merely looking.
        """
        anchor = self._anchor_on(ctx)
        if anchor is None:
            self._anchor = None
            self._offset = None
            self._pointer = None
            self._anchor_document = None
        return anchor

    def _source_of(self, x: int, y: int) -> Point:
        dx, dy = self._offset
        return Point(x - dx, y - dy)

    def _resting_marker(self) -> Point | None:
        """Where the marker sits between strokes: the source under the last
        known pointer once the offset is fixed, else the anchor."""
        if self._offset is not None and self._pointer is not None:
            return self._source_of(self._pointer.x, self._pointer.y)
        return self._anchor

    def cursor_at(self, ctx: ToolContext, x: int, y: int) -> str | None:
        return NO_SOURCE_CURSOR if self._anchor_on(ctx) is None else None

    def adopt_selection(self, ctx: ToolContext) -> None:
        """Put the source marker back up when this tool becomes active again.

        At the last known pointer's source rather than at the anchor, which
        no press reaches once the offset is fixed. A tool picked from the dock
        has the pointer off the canvas, so that is where it was last seen; the
        first hover moves it on from there.
        """
        if self._layer is not None:
            return  # mid-stroke the marker is tracking the moving source
        if self._anchor_for(ctx) is not None:
            ctx.show_clone_source(self._resting_marker())

    def stand_down(self, ctx: ToolContext) -> None:
        """Take the marker down, keeping the source for when this tool returns.

        Declines when no source is set, so a tool holding nothing never
        clears a marker it did not raise.
        """
        if self._anchor is None:
            return
        ctx.show_clone_source(None)

    # ------------------------------------------------------------------
    # Pointer handling
    # ------------------------------------------------------------------

    def on_press(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        anchor = self._anchor_for(ctx)
        if modifiers & MOD_CTRL:
            if any(ctx.ring_axes) and not ctx.document.rect.contains(Point(x, y)):
                # A copy on the ring shows a real pixel, so the pick is that pixel.
                wrapped = ring_pixel(x, y, ctx.document.size, axes=ctx.ring_axes)
                if wrapped is not None:
                    x, y = wrapped
            self._anchor = Point(x, y)
            self._offset = None
            self._anchor_document = weakref.ref(ctx.document)
            ctx.show_clone_source(self._anchor)
            return
        if anchor is None:
            return
        # Checked here as well as in the base, so a refused press fixes no offset;
        # `reach()` is never narrower than the base press's reach.
        if not ctx.check_paint():
            return
        if self._refuses_copies(ctx, self._side(), reach=self.reach()):
            return
        if self._offset is None:
            self._offset = (x - anchor.x, y - anchor.y)
        super().on_press(ctx, x, y, modifiers)
        if self._layer is not None:
            self._pointer = Point(x, y)
            ctx.show_clone_source(self._source_of(x, y))

    def on_move(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        super().on_move(ctx, x, y, modifiers)
        if self._layer is not None:
            self._pointer = Point(x, y)
            ctx.show_clone_source(self._source_of(x, y))

    def on_hover(self, ctx: ToolContext, x: int, y: int) -> None:
        """Keep the marker on the next dab's source as the pointer moves.

        Nothing before the offset is fixed, where the marker stays on the
        anchor, and nothing over another document, whose pixels the offset
        does not describe.
        """
        if self._layer is not None or self._offset is None:
            return
        if self._anchor_on(ctx) is None:
            return
        self._pointer = Point(x, y)
        ctx.show_clone_source(self._source_of(x, y))

    def on_release(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        stroking = self._layer is not None
        super().on_release(ctx, x, y, modifiers)
        if stroking and self._anchor is not None:
            self._pointer = Point(x, y)
            ctx.show_clone_source(self._resting_marker())

    def on_cancel(self, ctx: ToolContext) -> None:
        stroking = self._layer is not None
        super().on_cancel(ctx)
        if stroking and self._anchor is not None:
            ctx.show_clone_source(self._resting_marker())

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def _stamp_copy(
        self, layer, x, y, size, value, selection, flip_h, flip_v, *, side
    ):
        """A mirrored dab copies through the mirrored offset.

        With the offset left as it is, a mirrored destination would copy a
        translated patch of some other region, the mirror image of nothing.
        Reflecting the offset along each flipped axis makes the mirrored copy
        the exact pixel mirror of the original one: a reflection maps
        `p - offset` to `mirror(p) - reflected(offset)`, so it is still a
        plain translation and nothing needs flipping. A lattice translation
        leaves the offset alone, so a tiled copy reads the primary's source
        moved by the same step, which a glued edge wraps back onto the image.
        The reflection is pixel-level, so it holds for an even box too.
        """
        if self._offset is None:
            return None
        offset = self._orientation_offset((flip_h, flip_v))
        return self._stamp(layer, x, y, size, value, selection, offset, side=side)

    def _copy_box(self, left, top, width, height, size, offset):
        """`_clipped_box`'s 6-tuple for the `width x height` box at `(left,
        top)` copying through `offset`, or None when nothing of it can copy.

        The box is cut to the image and, on an axis no tiling glues, to the
        image shifted by the offset, which is where a destination pixel's
        source is still on the image. A glued axis drops the shift: a source
        leaving the image there wraps. Shared by every dab path, so a hard,
        a soft and a between-pixels dab all shrink at the same edge.
        """
        dx, dy = offset
        wrap_x, wrap_y = self._glued
        right, bottom = left + width - 1, top + height - 1
        c_left = max(left, 0) if wrap_x else max(left, 0, dx)
        c_top = max(top, 0) if wrap_y else max(top, 0, dy)
        c_right = (
            min(right, size.w - 1)
            if wrap_x
            else min(right, size.w - 1, size.w - 1 + dx)
        )
        c_bottom = (
            min(bottom, size.h - 1)
            if wrap_y
            else min(bottom, size.h - 1, size.h - 1 + dy)
        )
        if c_left > c_right or c_top > c_bottom:
            return None
        return left, top, c_left, c_top, c_right, c_bottom

    def _orientation(self) -> tuple[bool, bool]:
        """The mirror orientation of the copy being written, from `_copy_key`;
        unflipped for a `_stamp` called outside `_paint`."""
        key = self._copy_key
        return (False, False) if key is None else (key[0], key[1])

    def _orientation_offset(self, orientation) -> tuple[int, int]:
        """The offset a copy in `orientation` reads through: the stroke's,
        reflected along each flipped axis (`_stamp_copy`)."""
        flip_h, flip_v = orientation
        dx, dy = self._offset
        return (-dx if flip_h else dx, -dy if flip_v else dy)

    def _coverage_buffer(self) -> np.ndarray:
        """This orientation's buffer, a flipped one allocated on its first dab."""
        orientation = self._orientation()
        if orientation == (False, False):
            return self._coverage
        buffer = self._flipped.get(orientation)
        if buffer is None:
            buffer = np.zeros_like(self._coverage)
            self._flipped[orientation] = buffer
        return buffer

    def _begin_stroke(self, ctx: ToolContext) -> None:
        # Before `super()`, which is where the Brush asks `_needs_coverage`.
        self._tone = self._match_tone(ctx.layer)
        super()._begin_stroke(ctx)

    def _needs_coverage(self, layer, value) -> bool:
        """A soft or anti-aliased rim, or a stroke that matches tone, whose
        outline only the coverage buffers hold. Nothing else: a copy has no
        colour of its own, so neither its alpha nor a blend mode has anything
        to say."""
        return self._tone or self._hardness() < 100 or self._antialias()

    def _blend_mode(self, layer):
        # Declares no `blend` option: a copy replaces, alpha included.
        return OVERWRITE

    def _stipple(self, layer) -> bool:
        # Declares no `edge` option: truecolour always blends, indexed always stipples.
        return layer.kind is PixelKind.INDEX8

    def _reset(self) -> None:
        super()._reset()
        self._flipped = {}
        self._tone = False

    def _stamp(self, layer, x, y, size, value, selection=None, offset=None, *, side):
        if offset is None:
            offset = self._offset
        if self._scratch is None or offset is None:
            return None
        if self._coverage is not None:
            antialias = self._antialias()
            # The Brush's rule: an anti-aliased rim is the Round one whatever the tip.
            tip = TIP_ROUND if antialias else self._tip()
            kernel = dab_coverage(side, self._hardness(), antialias, tip)
            box = kernel.shape[0]
            clipped = self._copy_box(x - box // 2, y - box // 2, box, box, size, offset)
            return self._accumulate(kernel, clipped, value, selection)

        dx, dy = offset
        # The box `StrokeTool._clipped_rect` places: an even dab puts the
        # anchor on the lower-right of its four middle pixels.
        clipped = self._copy_box(x - side // 2, y - side // 2, side, side, size, offset)
        if clipped is None:
            return None
        left, top, c_left, c_top, c_right, c_bottom = clipped

        window = dab_mask(side, self._tip())[
            c_top - top : c_bottom - top + 1,
            c_left - left : c_right - left + 1,
        ]
        if not window.any():
            return None

        dest_rect = Rect(c_left, c_top, c_right - c_left + 1, c_bottom - c_top + 1)
        source_rect = dest_rect.translated(-dx, -dy)
        if self._feathers(layer, selection):
            source = self._source_window(layer, source_rect, size)
            before = self._scratch.window(dest_rect)
            candidate = before.copy()
            candidate[window] = source[window]
            if not self._blend_dab(layer, dest_rect, window, before, candidate, selection):
                return None
            return c_left, c_top, c_right, c_bottom

        window = clip_window(window, selection, dest_rect)
        if window is None:
            return None  # the whole dab fell outside the selection

        before = self._source_window(layer, source_rect, size)
        region = layer.pixels[dest_rect.slices()]
        region[window] = before[window]
        return c_left, c_top, c_right, c_bottom

    def _stamp_fine(self, layer, kernel, left, top, size, value, selection):
        """The Brush's between-pixels dab, cut to where this copy's source is
        on the image as `_stamp`'s are, or it would read off the image."""
        if self._offset is None or self._coverage is None:
            return None
        height, width = kernel.shape
        offset = self._orientation_offset(self._orientation())
        clipped = self._copy_box(left, top, width, height, size, offset)
        return self._accumulate(kernel, clipped, value, selection)

    def _write(self, region, before, coverage, value, origin_x, origin_y, stipple):
        """Each orientation's copy, composited in `ORIENTATIONS` order, each
        over the last, from `before`.

        `coverage` and `value` are the Brush's, unused: each orientation reads
        its own buffer and its own source. The source is read over the
        bounding box of that orientation's coverage alone, never the region's,
        which can reach another orientation's squares: every dab of one
        orientation was clipped to where its source is on the image, so that
        box is too.
        """
        layer = self._layer
        height, width = before.shape[:2]
        size = Size(layer.pixels.shape[1], layer.pixels.shape[0])
        region[:] = before
        for orientation in ORIENTATIONS:
            buffer = (
                self._coverage
                if orientation == (False, False)
                else self._flipped.get(orientation)
            )
            if buffer is None:
                continue
            window = buffer[origin_y : origin_y + height, origin_x : origin_x + width]
            rows = np.flatnonzero(window.any(axis=1))
            if not rows.size:
                continue
            cols = np.flatnonzero(window.any(axis=0))
            y0, y1 = int(rows[0]), int(rows[-1]) + 1
            x0, x1 = int(cols[0]), int(cols[-1]) + 1
            dx, dy = self._orientation_offset(orientation)
            box = Rect(origin_x + x0, origin_y + y0, x1 - x0, y1 - y0)
            source = self._source_window(layer, box.translated(-dx, -dy), size)
            cov = window[y0:y1, x0:x1]
            target = region[y0:y1, x0:x1]
            if stipple:
                painted = self._stipple_mask(cov.astype(np.float32) / 255.0, box.x, box.y)
                target[painted] = source[painted]
            else:
                target[...] = blend_through(target, source, cov)

    # ------------------------------------------------------------------
    # Match tone
    # ------------------------------------------------------------------

    def _finish_stroke(self, ctx: ToolContext) -> None:
        """Shift each orientation's copy to meet its surroundings."""
        layer = self._layer
        if not self._tone or self._coverage is None or self._scratch is None:
            return
        size = Size(layer.pixels.shape[1], layer.pixels.shape[0])
        jobs = []
        for orientation in ORIENTATIONS:
            buffer = (
                self._coverage
                if orientation == (False, False)
                else self._flipped.get(orientation)
            )
            if buffer is None:
                continue
            rows = np.flatnonzero(buffer.any(axis=1))
            if not rows.size:
                continue
            cols = np.flatnonzero(buffer.any(axis=0))
            x, w, wrap_x = self._tone_span(int(cols[0]), int(cols[-1]), size.w, self._glued[0])
            y, h, wrap_y = self._tone_span(int(rows[0]), int(rows[-1]), size.h, self._glued[1])
            jobs.append((orientation, buffer, Rect(x, y, w, h), (wrap_x, wrap_y)))
        if not jobs:
            return
        if sum(window.w * window.h for _, _, window, _ in jobs) > MATCH_TONE_MAX_AREA:
            ctx.show_status(TONE_NOT_MATCHED)
            return
        # The layer becomes the running result, from the press-time pixels.
        # Noted before it is read: the ring lies in tiles no dab may have touched.
        for _, _, window, _ in jobs:
            self._scratch.note(window)
            layer.pixels[window.slices()] = self._scratch.window(window)
        for orientation, buffer, window, wrap in jobs:
            self._match_orientation(layer, orientation, buffer[window.slices()], window, wrap, size)
        layer.touch()
        # One rect per orientation, not their union: twins far apart would
        # recomposite everything between them.
        for _, _, window, _ in jobs:
            ctx.invalidate(window, layer)

    @staticmethod
    def _tone_span(first: int, last: int, extent: int, glued: bool):
        """One axis of a solve window, `(start, length, wraps)`: the covered
        span `first..last` grown by the ring's one pixel and cut to the
        image. On a glued axis a span whose ring would leave the image has
        met the seam, so it takes the whole axis and wraps."""
        if glued and (first == 0 or last == extent - 1):
            return 0, extent, True
        start = max(first - 1, 0)
        return start, min(last + 1, extent - 1) - start + 1, False

    def _match_orientation(self, layer, orientation, coverage, window: Rect, wrap, size) -> None:
        """Blend one orientation's tone-matched copy into `layer` over
        `window`, by its `coverage` there."""
        region = layer.pixels[window.slices()]
        dest = region.copy()
        dx, dy = self._orientation_offset(orientation)
        source, present = self._tone_source(layer, window.translated(-dx, -dy), size)
        inside = coverage > 0
        # Boundary data only where both sides are a colour: a clear pixel's
        # RGB is whatever was last stored under it.
        known = ~inside & present & (dest[..., 3] > 0) & (source[..., 3] > 0)
        mismatch = np.zeros(inside.shape + (3,), dtype=np.float32)
        mismatch[known] = dest[known, :3].astype(np.float32) - source[known, :3]
        solve_membrane(mismatch, inside, ~inside & ~known, wrap)
        matched = source.copy()
        shift = inside & (source[..., 3] > 0)
        matched[shift, :3] = np.clip(
            np.rint(source[shift, :3] + mismatch[shift]), 0, 255
        ).astype(np.uint8)
        np.copyto(region, blend_through(dest, matched, coverage), where=inside[:, :, None])

    def _tone_source(self, layer, rect: Rect, size):
        """The stroke's original pixels under the source `rect` of a solve
        window, and where they exist, `(pixels, present)`.

        Unlike a dab's box, the window's ring can put its source off the
        image on an axis nothing glues. `_source_window` reads the rect it is
        given, and a negative start would slice from the far end, so only
        the part on the image is asked for and the rest is marked absent. A
        glued axis wraps as it does for a dab.
        """
        wrap_x, wrap_y = self._glued
        x0, x1 = (rect.x, rect.right) if wrap_x else (max(rect.x, 0), min(rect.right, size.w))
        y0, y1 = (rect.y, rect.bottom) if wrap_y else (max(rect.y, 0), min(rect.bottom, size.h))
        pixels = np.zeros((rect.h, rect.w, 4), dtype=np.uint8)
        present = np.zeros((rect.h, rect.w), dtype=bool)
        if x0 < x1 and y0 < y1:
            part = (slice(y0 - rect.y, y1 - rect.y), slice(x0 - rect.x, x1 - rect.x))
            pixels[part] = self._source_window(layer, Rect(x0, y0, x1 - x0, y1 - y0), size)
            present[part] = True
        return pixels, present

    def _source_window(self, layer, rect: Rect, size):
        """The stroke's original pixels under the source `rect`, noted first.

        With no edge glued `_copy_box` has kept `rect` on the image, so this is
        one note and one read. On a glued axis `rect` may leave the image and
        is read modulo the image size: at most two in-image spans per axis, so
        at most four pieces, each noted before it is read, since on a large
        layer a wrapped piece sits in tiles the destination never touched.
        """
        wrap_x, wrap_y = self._glued
        if not (wrap_x or wrap_y):
            self._scratch.note(rect)
            return self._scratch.window(rect)
        columns = _wrapped_spans(rect.x, rect.w, size.w, wrap_x)
        rows = _wrapped_spans(rect.y, rect.h, size.h, wrap_y)
        out = np.empty((rect.h, rect.w) + layer.pixels.shape[2:], dtype=layer.pixels.dtype)
        for source_y, height, out_y in rows:
            for source_x, width, out_x in columns:
                piece = Rect(source_x, source_y, width, height)
                self._scratch.note(piece)
                out[out_y : out_y + height, out_x : out_x + width] = self._scratch.window(
                    piece
                )
        return out


def _wrapped_spans(start: int, length: int, extent: int, wrap: bool):
    """`[start, start + length)` on one axis as in-image spans, each
    `(source_start, length, offset_in_window)`.

    Itself on an axis that does not wrap. On one that does, reduced modulo
    `extent` and split where it crosses the far edge: two spans at most,
    since `_copy_box` clips the destination to the canvas, so `length` never
    exceeds `extent`.
    """
    if not wrap:
        return [(start, length, 0)]
    start %= extent
    first = min(length, extent - start)
    spans = [(start, first, 0)]
    if first < length:
        spans.append((0, length - first, first))
    return spans
