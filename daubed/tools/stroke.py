"""The freehand-stroke machinery the Pencil and the Brush share.

Everything a stroke tool does that is not "what one dab writes": press, move,
release and cancel; the `before` clone that makes a whole stroke one undo item;
Bresenham interpolation between mouse events; the spacing counter; and the
touch-then-invalidate ordering the compositor depends on. A subclass supplies
its own options and its own `_stamp`.

**Extracted at two callers, not before.** `tools/base.py` warns that pinning an
abstraction on tools that do not exist yet is how it ends up wrong. The Pencil
was the only stroke tool for a long time and this stayed inside it; the Brush
is the second, and a second caller is what makes the shape knowable rather than
guessed.

**Interpolation is not a refinement.** Mouse move events arrive every few
pixels at ordinary drag speeds and much further apart on a fast one, so a tool
that paints only where events land draws a dotted line. No test built from
single events can see that; the interpolation test drives a jump.

**Spacing counts along the whole stroke, not along one event.** The counter is
deliberately not reset in `on_move`: reset per event, the gaps would restart
wherever the mouse happened to be sampled, so the same gesture drawn slowly and
quickly would leave different marks.

**One history item per stroke.** The scratch is opened on press and the item
pushed on release, so a hundred interpolated dabs cost one undo step rather
than a hundred.

**The compositor is told exactly what changed.** Each segment touches the layer
and invalidates its own bounding box (one per mirror copy, below), quoting the
layer so the compositor keeps that narrow rect instead of recompositing the
document. For a two-layer
1024x1024 truecolour image that is the difference between about 0.05 ms and
20 ms per mouse-move (measured 2026-09-28).

**Mirror and tiling painting happen here, once, for every stroke tool.** Each
dab that survives the spacing check is repeated at every copy
`core.geometry.symmetry_copies` gives: its mirror images, each moved by every
lattice translation (or, with a count, every step of its run) whose dab still
touches the canvas. Each copy is noted in the scratch before it is written, so
one undo item and one cancel cover every copy. The spacing check comes first,
so the counter measures the stroke rather
than the copies. The setting is latched at the press, with whether each edge
is glued and the pattern lookup (`core.geometry.PatternLattice`) a soft dab
dithers through: a toggle mid-stroke must not split one stroke into two
behaviours. The selection is neither mirrored nor tiled, so a copy landing
outside it paints nothing. Each copy invalidates its own bounding box after
the segment's one touch, keyed on its flips and its translation, so a dab and
its twin at opposite edges, or a dab and its wrapped copy across the seam,
recomposite two small squares rather than the strip between them
(`render/compositor.py` has the figures).

**A tip is the mask's shape.** Every tool with a Size has a Tip (Round, Full
round or Square, `core.stamp.dab_mask`), read per segment beside the size,
and the hard write, the footprint and the Brush's soft kernel cutoff all take
the same mask. The anti-aliased rim (the Brush's, which the Spray reuses) is
the one thing outside it: it crosses 50% on the mask's edge and lays a faint
ring a pixel beyond, in a box `_box_side` says is two pixels wider. All three
tips are symmetric under both flips, so a mirrored dab needs no flip of its
own. At sizes 1 and 2 every tip is the same block (one pixel, or 2x2), so Tip
makes no difference there but stays editable.

**Size is the dab's width in pixels, odd or even.** The box spans
`x - size // 2` to `x - size // 2 + size - 1` on each axis, so an odd dab is
centred on the pointer pixel and an even one puts the pointer on the
lower-right of its four middle pixels; the footprint outline is placed by the
same expression, so it shows exactly where the hard mask lands. A wider
`_box_side` box has the same parity, so the same rule centres it in the same
place. A mirror image of an
even dab anchors one pixel further along than an odd one's on each flipped
axis (`core.geometry.mirror_positions`' `even`), which is what makes the
unflipped mask stamped there the exact pixel mirror of the original.

**A dab that could make too many copies refuses.** Every copy costs a whole
dab, and a tiny image tiled both ways at a large size makes thousands, so a
press whose dab could make more than `MAX_SYMMETRY_COPIES` says why and opens
no scratch, the way a locked layer refuses. The size is read per segment, so
each segment checks again: one over the limit paints nothing and says so once
per stroke, which stays one history item.

**Zoomed in, a tool may place dabs between pixels.** Where `_sub_pixel` says
yes (the Brush with Anti-alias in effect) and the press lands at
`FINE_MIN_SCALE` or more with a pointer, the stroke walks real-valued centres
taken from `ToolContext.pointer` instead of Bresenham points, so a diagonal's
edge no longer steps at every whole-pixel jump. Only zoomed in, because only
there does the pointer carry the information: at 100% mouse events arrive on
whole pixels, and centres walked between them follow the same staircase. The
choice is latched at press, so a zoom change mid-stroke does not split one
stroke, while the size and tip stay per segment: a segment whose dab has no
anti-aliased rim paints the whole-pixel way, and both the whole-pixel and the
fine positions advance on every event, so switching back never jumps.
Centres are integers in `SUBPIXEL` units, so mirroring, translating and
deduplicating them are exact, and the walk computes each from the segment's
integer ends, so one straight gesture leaves the same pixels however many
events it arrives in. Spacing there is straight-line distance, carried across
events like the counter above, and spacing 1 means `_continuous_step`; on
Bresenham's path a 45 degree stroke at spacing 4 put dabs 5.66 pixels apart.

**Smoothing takes the between-pixels walk to every zoom.** Where
`_smoothing_px` is above 0 (the Brush's Smoothing, with Anti-alias in
effect), a press with a pointer goes fine at any zoom, and the events pass
through `core.smoothing.PathSmoother` before the walk: a centred window that
many screen pixels either side, latched in image pixels at press. The walk
then runs along the smoothed polyline with its carry, so spacing measures the
smoothed path and the symmetry copies derive from it unchanged. The stroke
trails the pointer by the window while dragging; the release walks the rest
inside the same history item and, at spacing 1, lands one last dab on the
final pointer centre. A segment off the rim mid-stroke flushes the pending
tail on whole pixels, each pixel once, and back on the rim the smoother
restarts at the previous event.

**Pixel-perfect drops the corner of every L.** Where `_pixel_perfect` says
yes (the Pencil's option) and the dab is one pixel, a placed dab that sits
diagonal to the one before last, with the last one touching both by a side,
puts that middle pixel back as it was, so a freehand line steps diagonally
instead of doubling its corners. Each copy records the value it overwrote
just before its own write, and that is what is restored rather than the
stroke's scratch, so a corner landing on a pixel this same
stroke painted earlier keeps that paint, and a mirror copy landing on the
previous dab keeps it too. A corner is only known once the next dab arrives,
so a stroke ending on a turn keeps its last pixel. Latched at press, and the
restore stays inside the stroke's one history item.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from daubed import perf_trace
from daubed.core.geometry import (
    MAX_SYMMETRY_COPIES,
    NO_SYMMETRY,
    SUBPIXEL,
    PatternLattice,
    Rect,
    Symmetry,
    line_points,
    mirror_lines,
    symmetry_copies,
    symmetry_copies_fine,
)
from daubed.core.history import commands
from daubed.core.history.scratch import CloneScratch, TileScratch, open_scratch
from daubed.core.layer import Layer, PixelKind
from daubed.core.selection import clip_window
from daubed.core.smoothing import PathSmoother
from daubed.core.stamp import (
    TIP_FULL_ROUND,
    TIP_ROUND,
    TIP_SQUARE,
    blend_through,
    dab_mask,
    fine_box,
    stipple_mask,
)
from daubed.core.stamp import continuous_step as _continuous_step
from daubed.tools.base import ChoiceOption, Tool, ToolContext

#: Largest dab offered, in pixels across, which is already larger than the
#: whole of most sprites in a real sprite set.
MAX_SIZE = 65

#: Largest gap between dabs, in pixels along the stroke.
MAX_SPACING = 64

#: The least zoom (screen pixels per image pixel) at which a stroke whose tool
#: allows it places dabs between pixels. Below 4x the pointer carries too
#: little sub-pixel position to trust: measured on a slope-0.3 line, 2x was
#: worse than whole-pixel dabs in some cases and 4x better in every one.
FINE_MIN_SCALE = 4

#: Slack on the fine walk's spacing comparison, in `SUBPIXEL` units: half a
#: unit, so float rounding in a carried distance can never drop the dab that
#: belongs exactly at a segment's end.
_FINE_SLACK = 0.5


TIP_CHOICES = (
    (TIP_ROUND, "Round"),
    (TIP_FULL_ROUND, "Full round"),
    (TIP_SQUARE, "Square"),
)

#: The Tip option's hover text for a tool whose Size reaches past 1.
TIP_OPTION_TIP = (
    "The dab's shape. Full round is a fuller circle; Square fills the "
    "whole box, so size 3 is a 3x3 block."
)


def tip_option(tip: str = TIP_OPTION_TIP) -> ChoiceOption:
    """The Tip option every tool with a Size declares, directly after it.

    Per tool rather than shared, as the size is: a square eraser beside a
    round brush is the normal setup. Round is the default, so a stored setting
    from before tips existed paints exactly what it did.
    """
    return ChoiceOption(
        name="tip",
        label="Tip",
        choices=TIP_CHOICES,
        default=TIP_ROUND,
        tip=tip,
    )


#: The three ways down a dab over the copy limit has.
DAB_REMEDY = "try a smaller brush, wider interval or fewer axes."


def copy_limit_refusal(
    count: int,
    limit: int = MAX_SYMMETRY_COPIES,
    noun: str = "a dab",
    remedy: str = DAB_REMEDY,
) -> str:
    """What a gesture over its copy limit says, given `copy_bound`'s count:
    by default a dab over `MAX_SYMMETRY_COPIES`.

    "Up to", because the count is a bound rather than what this dab would
    make. Short, because the status bar elides whatever does not fit beside
    its readouts (94 characters at the nine-digit count of interval 1 on a
    10000x10000 image), and it names the ways down this program offers: for
    a dab a smaller brush, a wider tiling interval, fewer mirror or tiling
    axes (one tiling axis instead of Both). `limit`, `noun` and `remedy` are
    for a gesture with a limit of its own (the Fill's seeds), which has no
    brush to shrink.
    """
    return f"Up to {count} copies {noun}, limit {limit}: {remedy}"


@lru_cache(maxsize=None)
def disc_mask(radius: int) -> np.ndarray:
    """A `(2r+1, 2r+1)` boolean disc, True where a dab paints.

    The odd-sided Round tip's mask: `disc_mask(r)` is exactly
    `dab_mask(2 * r + 1, TIP_ROUND)`. Kept under its own name, and in radii,
    for the Line and Curve pen, which stamps it along a path and whose width
    is its own option.

    Cached because a stroke asks for the same radius hundreds of times, and it
    is a pure function of one small integer.

    Radius 0 is a single True, which is what makes the one-pixel pen the same
    code path as every other width rather than a branch beside it.
    """
    if radius <= 0:
        mask = np.ones((1, 1), dtype=bool)
    else:
        span = np.arange(-radius, radius + 1)
        dy, dx = np.meshgrid(span, span, indexing="ij")
        mask = (dx * dx + dy * dy) <= radius * radius
    # The cache hands the same array to every caller, so it is frozen: a
    # mutation would change the brush shape everywhere for the rest of the
    # session, in a way that would look like a drawing bug rather than a
    # shared-state one.
    mask.flags.writeable = False
    return mask


def is_l_corner(a, b, c) -> bool:
    """Whether three consecutive dabs form an L: `a` and `c` touch diagonally
    and `b` touches each of them by a side, so `b` is the corner."""
    return (
        abs(a[0] - c[0]) == 1
        and abs(a[1] - c[1]) == 1
        and tuple(b) in ((a[0], c[1]), (c[0], a[1]))
    )


class StrokeTool(Tool):
    """Freehand drag-to-paint, with the per-dab write left to a subclass."""

    #: What the history item is called. A subclass names its own operation.
    history_description = "Stroke"

    def __init__(self) -> None:
        super().__init__()
        self._layer: Layer | None = None
        self._scratch: CloneScratch | TileScratch | None = None
        self._last: tuple[int, int] | None = None
        self._painted = False
        # Advances along the whole stroke, never reset per event. See the
        # module docstring: a per-event reset makes the gaps depend on how
        # fast the mouse was moving rather than on the spacing.
        self._step = 0
        #: The mirror and tiling setting, the pattern lookup it implies and
        #: which edges it glues, latched at press. No pattern looks every
        #: pixel up where it is.
        self._symmetry: Symmetry = NO_SYMMETRY
        self._pattern: PatternLattice | None = None
        self._glued: tuple[bool, bool] = (False, False)
        #: Whether this stroke has said a segment was over the copy limit.
        self._said_copy_limit = False
        #: The copy `_stamp_copy` is writing, `(flip_h, flip_v, tx, ty)`, set
        #: by `_paint` for the duration of that call and None otherwise. An
        #: attribute rather than an argument, because an addon overriding
        #: `_stamp_copy` with today's signature would raise on a new keyword.
        #: Read by the Smudge, which keeps one carried buffer per copy, and a
        #: soft Clone, which keeps one coverage buffer per mirror orientation.
        self._copy_key: tuple[bool, bool, int, int] | None = None
        #: Whether this stroke places dabs between pixels, latched at press.
        self._fine = False
        #: The last event's pointer centre in `SUBPIXEL` units, kept beside
        #: `_last` on every event of a fine stroke whichever path painted it.
        self._last_fine: tuple[int, int] | None = None
        #: Distance since the last fine dab, in `SUBPIXEL` units, carried
        #: across events as `_step` is.
        self._travel = 0.0
        #: The Smoothing window in image pixels, latched at press, and the
        #: smoother a fine stroke feeds when it is above 0.
        self._smooth_w = 0.0
        self._smoother: PathSmoother | None = None
        #: Where a smoother spent by a whole-pixel segment restarts.
        self._resume_at: tuple[float, float] | None = None
        #: Whether this stroke drops L corners, latched at press, and the
        #: last two kept dabs as `((x, y), [(x, y, key, prior), ...])`.
        self._pp = False
        self._pp_tail: list = []

    # ------------------------------------------------------------------
    # Pointer handling
    # ------------------------------------------------------------------

    def on_press(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        if not ctx.check_paint():
            return
        # Decided before the copy limit, whose reach it widens, and latched:
        # a zoom change mid-stroke must not split one stroke into two looks.
        smoothing = self._smoothing_px() if ctx.pointer is not None else 0
        fine = (
            self._sub_pixel()
            and ctx.pointer is not None
            and (ctx.scale >= FINE_MIN_SCALE or smoothing > 0)
        )
        side = self._side()
        reach = self._box_side(side) // 2 + (1 if fine else 0)
        if self._refuses_copies(ctx, side, reach=reach):
            return
        # The clone is taken before the first pixel is written, and the layer
        # is remembered rather than re-read: an active-layer change mid-stroke
        # would otherwise finish the stroke on a layer it never started.
        self._layer = ctx.layer
        self._symmetry = ctx.symmetry
        size = ctx.document.size
        self._pattern = PatternLattice.of(self._symmetry, size)
        self._glued = self._symmetry.glued(size)
        self._said_copy_limit = False
        self._scratch = open_scratch(self._layer) if self._needs_scratch() else None
        self._last = (x, y)
        self._fine = fine
        self._last_fine = self._fine_centre(ctx, x, y) if fine else None
        self._travel = 0.0
        self._smooth_w = smoothing / ctx.scale if fine else 0.0
        self._smoother = None
        if self._smooth_w > 0:
            self._smoother = PathSmoother(self._smooth_w)
            self._smoother.start(*self._centre(ctx))
        self._painted = False
        # Zero, so the press itself always lands on a dab whatever the spacing.
        self._step = 0
        self._pp = self._pixel_perfect()
        self._pp_tail = []
        self._begin_stroke(ctx)
        if fine:
            self._paint_fine(ctx, [self._last_fine], modifiers)
        else:
            self._paint(ctx, [(x, y)], modifiers)

    def on_move(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        if self._layer is None or self._last is None:
            return
        # The first point of this segment is the last point of the previous
        # one, which the previous call already considered. Dropping it keeps
        # the step counter measuring distance along the stroke rather than
        # counting one extra point per mouse event.
        if self._smoother is not None:
            self._move_smoothed(ctx, x, y, modifiers)
            return
        points = line_points(*self._last, x, y)[1:]
        self._last = (x, y)
        if self._fine:
            # Both ends move on every event, whichever path paints, so a
            # segment that falls back to whole pixels never leaves a jump.
            start, end = self._last_fine, self._fine_centre(ctx, x, y)
            self._last_fine = end
            if self._sub_pixel():
                self._paint_fine(ctx, self._walk(start, end), modifiers)
                return
            # A carry from before this segment would misplace the walk's next
            # dab; it resumes from here as from a press.
            self._travel = 0.0
        self._paint(ctx, points, modifiers)

    def on_release(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        if self._layer is None:
            return
        if self._smoother is not None and not self._smoother.spent:
            # Inside the one history item, recorded below.
            self._flush_smoothed(ctx, modifiers, release=True)
        if self._painted:
            # Before the recording, so what it writes is in the one history item.
            self._finish_stroke(ctx)
        if self._painted and self._scratch is not None and self._changed_pixels():
            index = ctx.document.layer_index_by_uid(self._layer.uid)
            if index is not None:
                commands.record_pixel_edit(
                    ctx.document,
                    self._scratch,
                    index,
                    description=self.history_description,
                )
        self._stroke_finished()
        self._reset()

    def on_cancel(self, ctx: ToolContext) -> None:
        """Put the pixels back. Stopping without reverting would leave an edit
        in the document with no history item able to reverse it."""
        if self._layer is not None and self._scratch is not None and self._painted:
            restored = self._scratch.restore(self._layer)
            self._layer.touch()
            # restored should always be a rect here, since self._painted true
            # means at least one dab was noted, but guard defensively rather
            # than assume the scratch always has something to report.
            if restored is not None:
                ctx.invalidate(restored, self._layer)
        self._reset()

    def footprint(self, ctx: ToolContext) -> np.ndarray | None:
        """The mask `_stamp` paints at the current size and tip.

        Exact for every subclass but one case: the Brush's soft kernel is cut
        off at the same tip mask, and the others stamp `dab_mask` itself. An
        anti-aliased Brush, Clone or Spray rim crosses 50% on this mask's edge and
        lays a faint outer ring a pixel beyond it, which the outline leaves
        out by design.
        """
        return dab_mask(self._side(), self._tip())

    def _side(self) -> int:
        """The dab's width in pixels, read per segment.

        Read from the instance's own values, as `_tip` is and for the same
        reason: a size is per tool, so the values hold it exactly when the
        schema declares it, and this runs on every dab. **An addon subclass
        written before sizes** declares `radius` instead, and gets the dab it
        always painted, `2 * radius + 1` wide; one declaring neither gets a
        single pixel. Reading `size` outright would raise from `footprint` on
        every hover for both.
        """
        options = self._options
        if "size" in options:
            return max(1, int(options["size"]))
        if "radius" in options:
            return 2 * max(0, int(options["radius"])) + 1
        return 1

    def _box_side(self, side: int) -> int:
        """The width of the box a dab `side` wide writes into, read per
        segment: `side` here. The Brush's and the Spray's anti-aliased rim
        reaches a pixel past the mask on each side, so they answer wider. Every box, reach and
        mirror use of the size goes through this; a kernel lookup keeps the
        real side."""
        return side

    def reach(self) -> int:
        """The dab box's half-side, `_box_side // 2`: the reach `symmetry_copies` and
        `Symmetry.copy_bound` take for it, which covers an even box with a
        column to spare. Public for a caller outside the stroke, such as a
        dialog bounding the copies a dab could make. One more wherever
        `_sub_pixel` says yes: the dialog cannot know the zoom of the next
        stroke, so it bounds for a box a pixel wider rather than accept a
        lattice the press then refuses."""
        return self._box_side(self._side()) // 2 + (1 if self._sub_pixel() else 0)

    def _tip(self) -> str:
        """The dab's shape, read per segment like the size.

        Round for a tool that declares no `tip`, such as an addon subclass
        whose own schema predates tips: reading it outright would raise from
        `footprint` on every hover. A tip is per tool and never shared, so the
        instance's own values hold it exactly when the schema declares it, and
        asking them is constant time where `find_option` rebuilds the schema:
        this runs on every dab, and that rebuild measured adding a quarter to
        two thirds to a whole stroke's time.
        """
        return self._options.get("tip", TIP_ROUND)

    # ------------------------------------------------------------------
    # Between-pixel dabs
    # ------------------------------------------------------------------

    def _sub_pixel(self) -> bool:
        """Whether this tool's dabs may sit between pixels, asked at press
        and again per segment. No here; the Brush says yes while its rim is
        anti-aliased, and a tool that says yes supplies `_fine_kernels` and
        `_stamp_fine`."""
        return False

    @staticmethod
    def _centre(ctx: ToolContext) -> tuple[float, float]:
        """The pointer as a dab centre, in image coordinates where pixel `i`'s
        centre is `i`: the centre of the screen pixel under the mouse.

        `ctx.pointer` is the *top-left corner* of that screen pixel, since
        mapping a viewport position to the scene maps the pixel's corner, so
        its centre is half a screen pixel (`0.5 / scale`) further on, and
        image pixel `i` spans `i` to `i + 1`, so a centre sits half an image
        pixel before the coordinate. This is an odd dab's centre; an even one
        puts its middle corner here, so its centre is half a pixel up-left.
        """
        pointer, half = ctx.pointer, 0.5 / ctx.scale
        return pointer.x + half - 0.5, pointer.y + half - 0.5

    def _fine_centre(self, ctx: ToolContext, x: int, y: int) -> tuple[int, int]:
        """`_centre` in `SUBPIXEL` units, or the whole pixel `(x, y)` for an
        event that carries no pointer."""
        if ctx.pointer is None:
            return x * SUBPIXEL, y * SUBPIXEL
        cx, cy = self._centre(ctx)
        return round(cx * SUBPIXEL), round(cy * SUBPIXEL)

    def _fine_step(self, side: int) -> float:
        """The distance between fine dabs, in `SUBPIXEL` units: the spacing,
        measured in a straight line, or `_continuous_step` at spacing 1."""
        spacing = self._spacing()
        step = _continuous_step(side) if spacing == 1 else float(spacing)
        return step * SUBPIXEL

    def _walk(self, start: tuple[int, int], end: tuple[int, int]) -> list[tuple[int, int]]:
        """The fine dab centres along the straight segment `start` to `end`,
        in `SUBPIXEL` units, spaced by `_fine_step` and carrying what is left
        over into the next event, so the gaps measure the whole stroke.

        Each centre is computed from the segment's integer ends rather than
        stepped from the last one, so splitting one straight gesture into more
        events moves no dab. A dab lands once the carried distance reaches the
        step less `_FINE_SLACK`, so rounding in that carry cannot drop the dab
        due exactly at the end, and it is placed where the exact distance puts
        it rather than clamped to the end, which would move it.
        """
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = math.hypot(dx, dy)
        if not length:
            return []
        step = self._fine_step(self._side())
        centres = []
        along = step - self._travel
        while along <= length + _FINE_SLACK:
            t = along / length
            centres.append(
                (start[0] + math.floor(dx * t + 0.5), start[1] + math.floor(dy * t + 0.5))
            )
            along += step
        self._travel = length - (along - step)
        return centres

    def _walk_path(self, vertices: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """`_walk` along a polyline, the carry flowing through its vertices,
        so spacing measures the whole path."""
        centres = []
        for start, end in zip(vertices, vertices[1:]):
            centres += self._walk(start, end)
        return centres

    # ------------------------------------------------------------------
    # Smoothing
    # ------------------------------------------------------------------

    def _smoothing_px(self) -> float:
        """The stroke smoothing window's half-width in screen pixels, read at
        press; 0, off, here. Only a fine stroke smooths."""
        return 0

    @staticmethod
    def _to_fine(points) -> list[tuple[int, int]]:
        """Image-pixel float points in `SUBPIXEL` units, rounding half up
        (a smoothed staircase lands on .5 often, where half-to-even would
        wobble)."""
        fixed = np.floor(np.asarray(points, dtype=np.float64) * SUBPIXEL + 0.5)
        return [(int(cx), int(cy)) for cx, cy in fixed]

    def _event_centre(self, ctx: ToolContext, x: int, y: int) -> tuple[float, float]:
        return self._centre(ctx) if ctx.pointer is not None else (float(x), float(y))

    def _move_smoothed(self, ctx: ToolContext, x: int, y: int, modifiers: int) -> None:
        """`on_move` for a smoothed fine stroke: feed the smoother and walk
        what it emits. A segment off the rim flushes the pending tail on whole
        pixels first; back on the rim the smoother restarts at that event."""
        smoother = self._smoother
        centre = self._event_centre(ctx, x, y)
        if self._sub_pixel():
            if smoother.spent:
                # From the last event, which the whole-pixel path reached.
                smoother.reset(*self._resume_at)
            emitted = smoother.feed(*centre)
            self._last = (x, y)
            if not len(emitted):
                return
            vertices = [self._last_fine] + self._to_fine(emitted)
            self._last_fine = vertices[-1]
            self._paint_fine(ctx, self._walk_path(vertices), modifiers)
            return
        if not smoother.spent:
            self._flush_smoothed(ctx, modifiers, release=False, end=(x, y))
        else:
            points = line_points(*self._last, x, y)[1:]
            self._paint(ctx, points, modifiers)
        self._last = (x, y)
        self._last_fine = self._to_fine([centre])[0]
        self._resume_at = centre
        self._travel = 0.0

    def _flush_smoothed(self, ctx: ToolContext, modifiers: int, release: bool, end=None) -> None:
        """Paint the smoother's pending tail. On the rim it is walked between
        pixels, and at release with Spacing 1 a last dab lands on the tail's
        end, which the walk only reaches at a whole step. Off the rim it is
        stamped on whole pixels from the last fine centre through the tail to
        `end`, each pixel once."""
        tail = self._smoother.finish()
        if self._sub_pixel():
            vertices = [self._last_fine] + self._to_fine(tail)
            centres = self._walk_path(vertices)
            if release and self._spacing() == 1 and self._travel > _FINE_SLACK:
                centres.append(vertices[-1])
                self._travel = 0.0
            self._last_fine = vertices[-1]
            if centres:
                self._paint_fine(ctx, centres, modifiers)
            return
        half = SUBPIXEL // 2
        pixels = [
            ((self._last_fine[0] + half) // SUBPIXEL, (self._last_fine[1] + half) // SUBPIXEL)
        ]
        pixels += [
            (int(math.floor(cx + 0.5)), int(math.floor(cy + 0.5))) for cx, cy in tail
        ]
        if end is not None:
            pixels.append(end)
        points: list[tuple[int, int]] = []
        for a, b in zip(pixels, pixels[1:]):
            points += line_points(*a, *b)[1:]
        if points:
            self._paint(ctx, points, modifiers)

    @staticmethod
    def _fine_box(cx: int, cy: int, side: int) -> tuple[int, int, float, float]:
        """`core.stamp.fine_box`, a method so a test can wrap the one call."""
        return fine_box(cx, cy, side)

    def _fine_kernels(self, side: int):
        """`kernel(fx, fy)`, the `(_box_side(side) + 1)`-square coverage of one dab at
        phase `(fx, fy)`, for a tool whose `_sub_pixel` can say yes. Asked
        once per segment, so whatever else the kernel depends on is read once
        rather than per dab."""
        raise NotImplementedError

    def _stamp_fine(self, layer, kernel, left, top, size, value, selection):
        """Write one between-pixels dab, `kernel` with its top-left pixel at
        `(left, top)`, for a tool whose `_sub_pixel` can say yes. Returns its
        bounds as `_stamp` does."""
        raise NotImplementedError

    def _reset(self) -> None:
        self._layer = None
        self._scratch = None
        self._last = None
        self._painted = False
        self._step = 0
        self._symmetry = NO_SYMMETRY
        self._pattern = None
        self._glued = (False, False)
        self._said_copy_limit = False
        self._copy_key = None
        self._fine = False
        self._last_fine = None
        self._travel = 0.0
        self._smooth_w = 0.0
        self._smoother = None
        self._resume_at = None
        self._pp = False
        self._pp_tail = []

    def _refuses_copies(
        self, ctx: ToolContext, side: int, symmetry=None, reach=None
    ) -> bool:
        """Whether a dab `side` pixels wide could make more than
        `MAX_SYMMETRY_COPIES` copies, saying so through `show_status` when it
        could.

        A press asks after `check_paint`, of the context's setting; a segment
        asks of the latched one, passed as `symmetry`, since the size can
        grow mid-stroke. `Symmetry.copy_bound` answers for any point, so the
        press can refuse before it knows where the stroke will go. Its
        half-side is `reach`, by default `side // 2`, which covers an even box
        with a column to spare. Callers pass the reach they paint with:
        `_paint` hands `symmetry_copies` `_box_side(side) // 2`, wider than
        the default for an anti-aliased Brush, and a dab between pixels
        passes one more, its box being a pixel wider again.
        """
        symmetry = ctx.symmetry if symmetry is None else symmetry
        reach = side // 2 if reach is None else reach
        bound = symmetry.copy_bound(ctx.document.size, reach)
        if bound <= MAX_SYMMETRY_COPIES:
            return False
        ctx.show_status(copy_limit_refusal(bound))
        return True

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def _pixel_perfect(self) -> bool:
        """Whether a one-pixel stroke drops its L corners, asked at press. No
        here; the Pencil answers from its option. It applies only where the
        dab's write box is one pixel and `_stamp` writes that pixel at once:
        a wider rim or a write deferred to `_end_segment` would land around
        or after the restore."""
        return False

    def _needs_scratch(self) -> bool:
        """Whether a press clones the layer for the stroke's undo. Yes for
        every tool that writes the layer as it paints; the Smart Fill Brush
        only gathers a mask while dragging, so it says no and pays no copy."""
        return True

    def _finish_stroke(self, ctx: ToolContext) -> None:
        """Hook called at release for a stroke that painted, after the last
        flush and before the stroke is recorded, so a pass over the whole
        stroke lands in its one history item and redo replays it. A subclass
        that writes here touches the layer and invalidates what it wrote.
        Empty here; the Clone Stamp's Match tone is what it exists for."""

    def _stroke_finished(self) -> None:
        """Hook called at release after the last flush and any recording,
        before the stroke's state is reset, so a subclass can keep what the
        stroke built. Empty here."""

    def _changed_pixels(self) -> bool:
        """Whether a stroke that painted is worth a history item, asked at
        release. Yes here, unasked, as it always was: a colour painted over
        itself still records. The Effect Brush compares, since an effect at
        its identity values paints a whole stroke of unchanged pixels."""
        return True

    def _begin_stroke(self, ctx: ToolContext) -> None:
        """Hook for per-stroke state a subclass allocates on press.

        Empty here because the Pencil needs none; the Brush's coverage buffer
        is what this exists for, and allocating it on press rather than lazily
        in `_stamp` keeps "one stroke, one buffer" true by construction.
        """

    def _end_segment(self, layer) -> None:
        """Hook for a subclass that defers its writes to the end of a segment.

        Called once per `_paint`, after the last dab and before the layer is
        touched and invalidated, so a deferred write still lands before the
        revision the compositor is handed. Empty here because the Pencil and
        Spray write each dab as it lands, as a hard Clone does; the Brush and
        a soft Clone batch.
        """

    def _spacing(self) -> int:
        """Distance between dabs along the stroke, in pixels.

        Reads the `spacing` option by name, which every stroke tool but the
        Spray declares; that one has no such option and overrides this
        instead of adding a schema entry nothing else would read.
        """
        return max(1, int(self.option("spacing")))

    def _paint(
        self, ctx: ToolContext, points: list[tuple[int, int]], modifiers: int = 0
    ) -> None:
        layer = self._layer
        if layer is None:
            return
        size = ctx.document.size
        # An index on an indexed layer, an RGBA 4-tuple on a truecolour one.
        # The same assignment writes both, because the trailing axis is exactly
        # what distinguishes the two buffer shapes.
        #
        # Read per segment rather than latched on press, so a colour changed
        # mid-drag takes effect from the next dab. The button cannot change
        # mid-stroke: the view reports the one that opened it.
        value = ctx.value_for(modifiers)
        side = self._side()
        box = self._box_side(side)
        reach = box // 2
        even = box % 2 == 0
        spacing = self._spacing()
        selection = ctx.document.selection

        symmetry = self._symmetry
        if symmetry.copy_bound(size, reach) > MAX_SYMMETRY_COPIES:
            # The press checked its own size; this one may have grown since.
            # The counter still measures the stroke, and it says so once.
            self._step += len(points)
            if not self._said_copy_limit:
                self._refuses_copies(ctx, side, symmetry, reach)
                self._said_copy_limit = True
            return
        # Bounds per copy, keyed on its flips and its translation:
        # `symmetry_copies` drops a copy that lands on another, so an index
        # would shift there, and the flips alone would put a dab and its
        # wrapped copy across the seam in one box spanning the image.
        bounds: dict[tuple[bool, bool, int, int], list[int]] = {}
        if self._pp and box == 1:
            self._paint_pixel_perfect(layer, points, size, value, selection, bounds)
            self._finish_segment(ctx, layer, bounds)
            return
        # `_paint_pixel_perfect` repeats this per-copy sequence; change both.
        for x, y in points:
            step, self._step = self._step, self._step + 1
            if step % spacing:
                continue
            for copy in symmetry_copies(x, y, size, symmetry, reach, even=even):
                self._note_copy(self._clipped_rect(box, copy.x, copy.y, size))
                key = (copy.flip_h, copy.flip_v, copy.tx, copy.ty)
                self._copy_key = key
                # `side` by keyword, never by position: an addon `_stamp` still
                # taking a radius second then raises instead of painting wide.
                painted = self._stamp_copy(
                    layer,
                    copy.x,
                    copy.y,
                    size,
                    value,
                    selection,
                    copy.flip_h,
                    copy.flip_v,
                    side=side,
                )
                self._copy_key = None
                self._grow_bounds(bounds, key, painted)
        self._finish_segment(ctx, layer, bounds)

    def _paint_pixel_perfect(self, layer, points, size, value, selection, bounds) -> None:
        """`_paint`'s loop for a one-pixel pixel-perfect stroke: before each
        placed dab, put back the last one if it is the corner of an L, then
        stamp the dab recording what each copy overwrote."""
        spacing = self._spacing()
        symmetry, tail = self._symmetry, self._pp_tail
        for x, y in points:
            step, self._step = self._step, self._step + 1
            if step % spacing:
                continue
            if len(tail) == 2 and is_l_corner(tail[0][0], tail[1][0], (x, y)):
                for cx, cy, key, prior in reversed(tail.pop()[1]):
                    layer.pixels[cy, cx] = prior
                    self._grow_bounds(bounds, key, (cx, cy, cx, cy))
            records = []
            for copy in symmetry_copies(x, y, size, symmetry, 0, even=False):
                cx, cy = copy.x, copy.y
                inside = 0 <= cx < size.w and 0 <= cy < size.h
                self._note_copy(self._clipped_rect(1, cx, cy, size))
                key = (copy.flip_h, copy.flip_v, copy.tx, copy.ty)
                # Read before the write; a negative index would wrap in numpy.
                prior = layer.pixels[cy, cx].copy() if inside else None
                self._copy_key = key
                painted = self._stamp_copy(
                    layer, cx, cy, size, value, selection, copy.flip_h, copy.flip_v, side=1
                )
                self._copy_key = None
                self._grow_bounds(bounds, key, painted)
                if painted is not None and inside:
                    records.append((cx, cy, key, prior))
            tail.append(((x, y), records))
            del tail[:-2]

    def _paint_fine(
        self, ctx: ToolContext, centres: list[tuple[int, int]], modifiers: int = 0
    ) -> None:
        """`_paint` for dabs between pixels: `centres` are pointer centres in
        `SUBPIXEL` units, already spaced by `_walk`, so there is no counter.

        Each dab's kernel is blended once, for the original. A mirror image
        takes it flipped, in the box that is the pixel mirror of the
        original's box, and a lattice copy takes it unchanged in a box moved
        by the translation, so every copy is the exact pixel image of the dab
        it copies. Its box is never re-derived from the copy's own centre:
        `floor` of a mirrored centre is one pixel off wherever the original
        lands on a whole pixel, where the box's spare column is empty. The
        copy's centre decides only which copies there are.
        """
        layer = self._layer
        if layer is None:
            return
        size = ctx.document.size
        value = ctx.value_for(modifiers)
        side = self._side()
        geo = self._box_side(side)
        reach = geo // 2 + 1
        selection = ctx.document.selection
        symmetry = self._symmetry
        if symmetry.copy_bound(size, reach) > MAX_SYMMETRY_COPIES:
            if not self._said_copy_limit:
                self._refuses_copies(ctx, side, symmetry, reach)
                self._said_copy_limit = True
            return
        kernel_at = self._fine_kernels(side)
        fine_box, clipped_box, stamp = self._fine_box, self._clipped_box, self._stamp_fine
        box = geo + 1
        bounds: dict[tuple[bool, bool, int, int], list[int]] = {}
        if not symmetry.active:
            # The one copy `symmetry_copies_fine` would give, without asking it.
            key = (False, False, 0, 0)
            for cx, cy in centres:
                left, top, fx, fy = fine_box(cx, cy, geo)
                self._note_copy(clipped_box(left, top, box, box, size))
                self._copy_key = key
                painted = stamp(layer, kernel_at(fx, fy), left, top, size, value, selection)
                self._copy_key = None
                self._grow_bounds(bounds, key, painted)
            self._finish_segment(ctx, layer, bounds)
            return
        x2, y2 = mirror_lines(size, symmetry)
        # An even dab's true centre is half a pixel up-left of the pointer's.
        half = SUBPIXEL // 2 if side % 2 == 0 else 0
        for cx, cy in centres:
            left, top, fx, fy = fine_box(cx, cy, geo)
            kernel = kernel_at(fx, fy)
            copies = symmetry_copies_fine(cx - half, cy - half, size, symmetry, reach)
            for copy in copies:
                copy_left = (x2 - 1 - (left + geo) if copy.flip_h else left) + copy.tx
                copy_top = (y2 - 1 - (top + geo) if copy.flip_v else top) + copy.ty
                copy_kernel = kernel
                if copy.flip_h:
                    copy_kernel = copy_kernel[:, ::-1]
                if copy.flip_v:
                    copy_kernel = copy_kernel[::-1]
                self._note_copy(clipped_box(copy_left, copy_top, box, box, size))
                key = (copy.flip_h, copy.flip_v, copy.tx, copy.ty)
                self._copy_key = key
                painted = stamp(layer, copy_kernel, copy_left, copy_top, size, value, selection)
                self._copy_key = None
                self._grow_bounds(bounds, key, painted)
        self._finish_segment(ctx, layer, bounds)

    def _note_copy(self, clipped) -> None:
        """Note one copy's clipped box in the scratch, before the copy is
        written, from the same clipped box the write builds, so the scratch
        holds the original pixels of whatever region the write ends up
        changing. Both loops note, write and grow in that order."""
        if clipped is not None:
            _left, _top, c_left, c_top, c_right, c_bottom = clipped
            self._scratch.note(
                Rect(c_left, c_top, c_right - c_left + 1, c_bottom - c_top + 1)
            )

    @staticmethod
    def _grow_bounds(bounds, key, painted) -> None:
        """Grow copy `key`'s bounds by what one write `painted`."""
        if painted is None:
            return  # the overscroll margin is real scene space, not an error
        left, top, right, bottom = painted
        box = bounds.get(key)
        if box is None:
            bounds[key] = [left, top, right, bottom]
        else:
            box[0], box[1] = min(box[0], left), min(box[1], top)
            box[2], box[3] = max(box[2], right), max(box[3], bottom)

    def _finish_segment(self, ctx: ToolContext, layer, bounds) -> None:
        """Flush, touch and invalidate once the segment's last dab is down."""
        # Before the early return, so nothing is ever left pending between
        # events, and before the touch, which must follow the last write.
        with perf_trace.sub_phase("tool", "segment"):
            self._end_segment(layer)
        if not bounds:
            return  # every dab of this segment was off-image
        self._painted = True
        # One touch per segment, not per pixel, then one invalidate per copy:
        # the acknowledgement records the revision it is handed, so it has to
        # be taken after the last write of the batch.
        layer.touch()
        for left, top, right, bottom in bounds.values():
            ctx.invalidate(
                Rect(left, top, right - left + 1, bottom - top + 1), layer
            )

    @staticmethod
    def _clipped_rect(side, x, y, size):
        """The document-clipped bounds of a dab `side` pixels wide anchored at
        `(x, y)`, or None when it is off-image.

        Shared because every stroke tool asks the same question first, and two
        copies of it would disagree about the edge exactly once. The box
        starts `side // 2` before the anchor, so an even dab puts the anchor
        on the lower-right of its four middle pixels.
        """
        return StrokeTool._clipped_box(x - side // 2, y - side // 2, side, side, size)

    @staticmethod
    def _clipped_box(left, top, width, height, size):
        """`(left, top, clipped_left, clipped_top, clipped_right,
        clipped_bottom)` for the `width x height` box at `(left, top)`, right
        and bottom inclusive, or None when it is off-image: the one edge rule
        both a whole-pixel dab and a between-pixels one's wider box take."""
        right, bottom = left + width - 1, top + height - 1
        clipped_left, clipped_top = max(0, left), max(0, top)
        clipped_right = min(size.w - 1, right)
        clipped_bottom = min(size.h - 1, bottom)
        if clipped_left > clipped_right or clipped_top > clipped_bottom:
            return None
        return (left, top, clipped_left, clipped_top, clipped_right, clipped_bottom)

    def _stamp_copy(
        self, layer, x, y, size, value, selection, flip_h, flip_v, *, side
    ):
        """Write one dab of a stroke, told whether it is a mirror image.

        Every dab of `_paint` comes through here, the original with both flags
        False. A tool whose dab has a direction of its own (the Clone Stamp's
        offset) overrides this; every other tool's dab is symmetric, so a
        mirror image is just the same `_stamp` somewhere else. A lattice
        translation changes nothing about how one dab is written, so it is not
        passed: `x, y` already include it. `side` is keyword-only here and in
        every `_stamp`, as `_paint` explains.
        """
        # Per dab, in Python: off, one bool check (no numpy loop body here).
        with perf_trace.sub_phase("tool", "stamp"):
            return self._stamp(layer, x, y, size, value, selection, side=side)

    def _stipple_mask(self, coverage, origin_x: int, origin_y: int):
        """`core.stamp.stipple_mask` through the stroke's latched pattern
        lookup, so every mirrored or tiled copy of a soft dab dithers as the
        exact image of the dab it copies. With symmetry off that lookup is the
        identity, so the stipple is what it always was."""
        return stipple_mask(coverage, origin_x, origin_y, pattern=self._pattern)

    def _stamp(self, layer, x, y, size, value, selection=None, *, side):
        """Write one dab `side` pixels wide, clipped to the document and to
        the selection.

        Returns its bounds, or None when nothing was painted.

        **`side` is keyword-only, in every override.** This is the subclass
        extension point, and an addon written when the second argument was a
        radius would otherwise be handed the side positionally and paint a
        dab about twice as wide, which still looks like a working brush.
        Passed by keyword it fails with a `TypeError` instead.

        The mask is applied to a *slice* of the layer rather than pixel by
        pixel, so a large dab costs one numpy assignment instead of
        thousands of Python writes. The same assignment serves an indexed and a
        truecolour layer for the reason the scalar write did: a boolean mask
        indexes the leading two axes and leaves the trailing one, which is
        exactly what distinguishes the two buffer shapes.

        **With no selection this is the code it always was.** `clip_window`
        hands the window straight back, so the existing single-pixel
        bit-exactness guarantee is a property of the same instructions rather
        than of a second path that happens to agree. With a rectangular
        selection the dab is answered by one rect comparison, not an
        allocation. A feathered selection on a truecolour layer takes
        `_blend_dab` instead, which lerps the dab in by the coverage.
        """
        clipped = self._clipped_rect(side, x, y, size)
        if clipped is None:
            return None
        left, top, clipped_left, clipped_top, clipped_right, clipped_bottom = clipped

        mask = dab_mask(side, self._tip())
        window = mask[
            clipped_top - top : clipped_bottom - top + 1,
            clipped_left - left : clipped_right - left + 1,
        ]
        if not window.any():
            # The bounding box clipped back into the document but the dab
            # itself did not, so nothing is painted. This must not widen the
            # invalidation rect either.
            return None

        region_rect = Rect(
            clipped_left,
            clipped_top,
            clipped_right - clipped_left + 1,
            clipped_bottom - clipped_top + 1,
        )
        source = self._dab_source(layer, region_rect, value)
        per_pixel = source is not value
        if per_pixel and source.shape[:2] != window.shape:
            raise ValueError(f"_dab_source gave {source.shape}, not the dab's {window.shape}")
        if self._feathers(layer, selection):
            before = self._before_window(layer, region_rect)
            candidate = before.copy()
            if per_pixel:
                candidate[window] = source[window]
            else:
                candidate[window] = value
            if not self._blend_dab(layer, region_rect, window, before, candidate, selection):
                return None
            return clipped_left, clipped_top, clipped_right, clipped_bottom
        window = clip_window(window, selection, region_rect)
        if window is None:
            return None  # the whole dab fell outside the selection

        region = layer.pixels[region_rect.slices()]
        if per_pixel:
            region[window] = source[window]
        else:
            region[window] = value
        return clipped_left, clipped_top, clipped_right, clipped_bottom

    def _dab_source(self, layer, rect: Rect, value):
        """What a hard dab writes over `rect`: `value` itself, or an array
        the shape of the region giving each pixel its own value.

        The default returns `value`, and `_stamp` then runs exactly the
        assignments it always did, so every tool that does not override this
        keeps its bit-exact write. Recolour's Keep shading overrides it to
        shift each pixel from the stroke's original ones.
        """
        return value

    @staticmethod
    def _feathers(layer, selection) -> bool:
        """Whether a hard dab blends through `selection`'s coverage.

        Only a feathered selection on a truecolour layer does. Everything else
        keeps the boolean write above, so a hard selection stays bit-exact.
        """
        return (
            selection is not None
            and selection.coverage is not None
            and layer.kind is PixelKind.RGBA8
        )

    def _before_window(self, layer, rect: Rect):
        """The stroke's original pixels under `rect`, from the press-time
        scratch, or a copy of the live layer when no stroke is open."""
        if self._scratch is None:
            return layer.pixels[rect.slices()].copy()
        return self._scratch.window(rect)

    @staticmethod
    def _blend_dab(layer, rect, window, before, candidate, selection) -> bool:
        """Write `candidate` over `before` under the dab's `window`, blended by
        the feathered `selection`'s coverage. False when nothing is covered.

        **Blended from the stroke's `before`, never the live layer.** A hard
        write is idempotent, but a blend is not: re-lerping an already
        blended pixel on every overlapping dab would saturate the feathered
        edge to hard within a few dabs of a spacing-1 stroke.
        """
        coverage = selection.coverage_window(rect)
        coverage[~window] = 0
        if not coverage.any():
            return False
        blended = blend_through(before, candidate, coverage)
        region = layer.pixels[rect.slices()]
        region[window] = blended[window]
        return True
