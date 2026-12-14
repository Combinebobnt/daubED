"""Gradient tool: press sets the start point, drag sets the end, release
leaves the tool live until an explicit Finish.

**Live until Finish.** A press begins the gesture and the gradient follows
the pointer from then on: a move records the end point and the handles
chrome, the next tick paints the ramp (the same restore/rebuild/write path,
through `ctx.value_for`, that every later recompute uses), and a release
paints it once more at the release point and leaves both endpoints
draggable. While live, dragging an endpoint recomputes; dragging anywhere
else moves the whole line, both endpoints together, and recomputes. Every
kind of drag repaints on a tick rather than on every move (the throttle
paragraph below says why), and a tick whose endpoints match what the layer
already shows repaints nothing, so a press held still costs nothing and does
not flood the region with the start colour before the pointer has moved. A
press released in place still lands the zero-length gradient (the start
colour throughout), as it always has. `Enter`, a tool switch or a Deselect commit
(`commit`, one recorded `PixelDiffItem`); `Escape` discards (`on_cancel`, restoring
`original` exactly).
The shared live-until-Finish seam (`Tool.options_changed`,
`ToolContext.show_handles`/`Handles`, `Tool.deselects_on_commit`) was built by
the Line/Curve tool and needed no changes here; `tools/line.py`'s `LineTool` is
the structural reference (`is_live`, `options_changed` calling a shared
recompute helper, `on_cancel`/`_reset`, handle hit-testing), though its own
gesture (press off-handle commits and starts a new curve) does not carry over:
a Gradient never has that "commit and restart" behaviour, only endpoint drags
and a whole-line move.

**The region is fixed at press and never re-derived.** `document.rect`
intersected with the selection's bounds if one exists, else the whole
document rect. `sub`, the selection-clipped write mask over that region, and
`original`, the region's pre-gradient pixels, are captured at the same time
and carried through to the eventual commit: `Select All`/`Deselect` are not
among the things that land a tool's content, so the selection can genuinely
change while a gesture is in flight, and re-deriving the clip later would
then land a different set of pixels than the ones `original` describes.
Under a feathered selection the region's coverage is captured with them, `sub`
is everything it reaches (`coverage > 0`), and each recompute blends the ramp
in through that coverage rather than writing it hard.

**Every recompute restores `original` into the region before rewriting the
ramp.** That is what keeps repeated recomputes (an endpoint drag, a
whole-line move, an option or colour change) from drifting and what keeps
`original` valid as the eventual commit's `stored` value, whether that commit
lands on the first recompute or the fiftieth.

**A recompute against a latched layer since locked or hidden writes nothing**
and marks the gradient stale instead: the endpoints and handles still follow
the user, but the pixels stay as they were. A live press on that layer is
refused with the reason. `commit` recomputes a stale gradient before landing
it, so lock, change Shape, unlock, Enter lands the shape now showing in the
options rather than the one left in the layer when the lock arrived.

**Colour mode paints a ramp through Blend; alpha mode dissolves.** Colour
mode lerps between the two endpoint values on a truecolour document and
stipples between their two palette indices on an indexed one
(`core/stamp.py`'s document-anchored `stipple_mask`, the same answer
`brush.py` gives indexed hardness). The truecolour lerp is premultiplied
where the endpoint alphas differ, so a ramp toward a clear colour fades the
colour out rather than darkening through a half-opacity black.

The ramp then meets the layer through the shared Blend option
(`paint_blend`). Overwrite, the default and the behaviour before Blend
existed, writes the ramp alpha included, so a clear endpoint erases toward
transparency. Normal and the layer modes composite it over `original` at
full coverage (`paint_source`), so the ramp's alpha is the paint's opacity
and a clear endpoint leaves the layer exactly as it was, hidden RGB under
transparent pixels included; an all-clear gradient therefore records nothing.
An indexed layer always overwrites. Under a feathered selection the
composited candidate goes through `blend_through` as the plain ramp did, which
for Normal differs from a one-step composite at the feather's fraction only by
rounding. Blend greys in Alpha mode, which paints no colour. Alpha
mode ignores the endpoint values entirely: it ramps each pixel's own existing
opacity down to nothing, multiplicatively rather than by lerping between two
alphas, so a pixel already fully transparent is never exposed by an
endpoint's alpha of 255. Indexed alpha mode stipples between a pixel's
*existing* index and the document's transparent index, and is unavailable
through `option_state` when the palette has none.

**The colour slot latches once, at the press that starts the gesture, as
`LineTool._secondary` does** (set in its `on_press`, read by its preview and
commit): a right-drag (latched `MOD_SECONDARY`) swaps which colour is the
start and which is the end via `ctx.value_for(latched)` /
`ctx.value_for(latched ^ MOD_SECONDARY)`, re-resolved fresh on every
recompute (including from `options_changed`, which is how a live gradient
tracks a colour-panel change) rather than cached, with no tool testing
`MOD_SECONDARY` itself. Which slot a drag uses is latched once for the
gradient's whole life. **The 45-degree snap is not latched**: `MOD_CONSTRAIN`
is read from every move, key change and release of the drag in flight, the
initial one or an endpoint drag (snapping against the *other* endpoint), so
the Constrain key can be pressed or let go mid-drag, as it can on a line
node. A commit before the first release snaps as the last event did.

**The live recompute is too slow to run on every move.** Measured 2026-09-17
on a 5000x5000 document: ~220ms indexed and ~1050-1150ms truecolour per
recompute, against the 125ms tick this program budgets for a held drag at
that size. So this tool uses the spray-can seam, inverted. `on_move` during
any drag (the initial one, an endpoint or the whole line) updates
`self._start`/`self._end` (cheap tuple arithmetic) and the handles chrome,
both synchronously, so the display tracks the cursor with no lag; the
expensive restore/rebuild/write/`touch`/`invalidate` path moves to
`on_tick`, throttled to `GRADIENT_TICK_MS`, and is a no-op when no drag is
in flight. This bounds how *often* the expensive
recompute runs; it does nothing to make one recompute itself faster, so a
single `on_tick` call still costs what was measured above.

Blend's cost per recompute, measured 2026-11-26 at 5000x5000 truecolour with a
red-to-clear ramp, 3 interleaved runs each, wall time equal to CPU time in
every run (so no scheduler wait): Overwrite 1.89-2.00 s at 0.94 GB peak RSS;
Normal 3.23-3.48 s at 1.05 GB, about 1.7x Overwrite; Multiply 3.56-4.05 s at
1.08 GB. Before Blend existed the peak was 1.52 GB (2026-11-25). The premultiplied
lerp and `paint_source` both work in row bands, which keeps a ramp whose
endpoint alphas differ under the old peak; an equal-alpha ramp still takes the
unbanded `lerp_rgba`, so its peak is the old one.

**Mirror painting folds the field toward the start point's side.** A gradient
covers its whole region, so a second ramp from the mirrored endpoints would
overlap the first everywhere with no symmetric way to combine the two.
Instead each pixel takes `t` at its mirror-folded coordinate
(`parameter_field`'s `coords`, from `geometry.PatternLattice.home`), folded
onto the half (with both toggles, the quadrant) holding the start, so that
side is exactly the unmirrored gradient and the other is its mirror image. A
fold toward a fixed side would overwrite a gradient drawn on the far half
with the mirror of whatever its tail left on the near one. The indexed
stipple looks its thresholds up through `geometry.symmetry_pattern`, the
lookup a mirror stroke uses, so the dither is an exact mirror too. The
toggles are read from the context at every recompute rather than latched at
press, as the options and colours are, and the side is re-derived each time,
so dragging the start across a line moves the source side with it. Endpoints
and handles stay the primary's.

**Tiling generalises the fold: every pixel takes `t` at its image in the
domain holding the start**, the one `PatternLattice.home` maps to. With no
mirror that is the lattice cell (brick) holding the start, so each brick gets
the same ramp and the jump falls on the lattice lines; with a mirror too it is
the stretch between the two reflection lines bracketing the start, so the ramp
folds at each. At the image size an on-image start changes nothing, and a
start out on the ring of tile copies paints as if started where it wraps to.
With a shift and a mirror together the copies' own pattern repeats every
`gcd(period, 2 * shift)` across, and the domain is the lattice lookup's: exact
under every copy, but not one connected brick. The coordinates are mapped,
never the endpoints, since a reflection reverses a conical sweep. The dither
reads the same full lattice through `symmetry_pattern`.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from daubed.core.geometry import (
    PatternLattice,
    Point,
    Symmetry,
    snap_line_end,
    symmetry_pattern,
)
from daubed.core.gradient import (
    REPEAT_NONE,
    REPEATS,
    SHAPE_LINEAR,
    SHAPES,
    apply_repeat,
    lerp_rgba_premultiplied,
    parameter_field,
)
from daubed.core.history import commands
from daubed.core.layer import PixelKind
from daubed.core.selection import clip_window, pack_mask
from daubed.core.stamp import blend_through, stipple_mask
from daubed.tools.base import (
    MOD_CONSTRAIN,
    MOD_SECONDARY,
    ChoiceOption,
    Handles,
    OptionState,
    Tool,
    ToolContext,
)
from daubed.tools.frame import HANDLE_RADIUS_PX
from daubed.tools.paint_blend import (
    OVERWRITE,
    blend_for_layer,
    blend_option_state,
    effective_blend,
    paint_source,
)
from daubed.tools.paint_options import blend_option

SHAPE_OPTION = "shape"
REPEAT_OPTION = "repeat"
MODE_OPTION = "mode"

MODE_COLOUR = "colour"
MODE_ALPHA = "alpha"

#: In the order a Mode option combo should present them.
MODES = (MODE_COLOUR, MODE_ALPHA)

_SHAPE_LABELS = {
    SHAPE_LINEAR: "Linear",
    "linear-reflected": "Linear Reflected",
    "radial": "Radial",
    "diamond": "Diamond",
    "conical": "Conical",
}
_REPEAT_LABELS = {
    REPEAT_NONE: "None",
    "wrapped": "Wrapped",
    "reflected": "Reflected",
}
_MODE_LABELS = {MODE_COLOUR: "Colour", MODE_ALPHA: "Alpha"}


def _uncounted(symmetry: Symmetry) -> Symmetry:
    """`symmetry` with every count other than 1 made unlimited, what the
    Gradient reads: it fills its region, so a run has nothing to count, and
    one axis counted would otherwise drop the shift (`row_shift`). A count
    of 1 is kept, since it turns that axis off."""
    return replace(
        symmetry,
        count_horizontal=1 if symmetry.count_horizontal == 1 else None,
        count_vertical=1 if symmetry.count_vertical == 1 else None,
    )


#: Milliseconds between repaints while a drag is held, the program's tick
#: budget for a held drag on a 5000x5000 document. It bounds how often the
#: expensive recompute runs, not how long one takes: a single recompute
#: measured up to ~1.1s on a 5000x5000 truecolour document, well over this.
GRADIENT_TICK_MS = 125

SHAPE_CHOICES = tuple((shape, _SHAPE_LABELS[shape]) for shape in SHAPES)
REPEAT_CHOICES = tuple((repeat, _REPEAT_LABELS[repeat]) for repeat in REPEATS)
MODE_CHOICES = tuple((mode, _MODE_LABELS[mode]) for mode in MODES)

SHAPE_TIP = "The field shape the gradient is built from."
REPEAT_TIP = "How the gradient continues past its two endpoints."
MODE_TIP = (
    "Colour: interpolate (or stipple, on an indexed image) between the two "
    "endpoint colours. Alpha: dissolve each pixel's own opacity to nothing, "
    "ignoring the endpoint colours."
)

#: Why Alpha mode is unavailable, greyed by `option_state` rather than doing
#: nothing silently. Short: this is the status bar's own wording, and a
#: message past about 52 characters clips mid-glyph there rather than eliding.
ALPHA_MODE_NO_TRANSPARENT_INDEX = (
    "Cannot use Alpha mode: this palette has no transparent index."
)

#: Why Blend greys in Alpha mode, which paints no colour to blend.
BLEND_UNUSED_IN_ALPHA_MODE = "Blend applies to Colour mode only."


class GradientTool(Tool):
    """Drag a two-point gradient, live until Finish."""

    name = "gradient"
    title = "Gradient"

    #: A right-drag swaps which endpoint carries which colour, as every other
    #: colour-drawing tool here does.
    wants_secondary_drag = True

    #: A gradient fills a selection rather than carrying one: landing it is
    #: not a second, separate thing the user did to the region, so Enter
    #: should not cost a second Ctrl+Z for a selection the gesture never
    #: touched. Line/Curve sets it False for the same reason.
    deselects_on_commit = False

    #: The expensive recompute runs in `on_tick`, throttled to this interval,
    #: rather than on every `on_move`: see the module docstring.
    tick_interval_ms = GRADIENT_TICK_MS

    def __init__(self) -> None:
        super().__init__()
        #: The gradient's two endpoints. Set at the first press and kept
        #: through every later drag; cleared only by `commit`/`on_cancel`.
        #: `is_live` reads `self._start` directly, matching `LineTool._nodes`'
        #: own idiom: true from the first press, not only once live pixels
        #: exist, because from then on there are endpoints in hand and a
        #: commit would land something.
        self._start: tuple[int, int] | None = None
        self._end: tuple[int, int] | None = None
        #: True from the first press until the first release: the initial
        #: drag. It paints on the tick like any other drag, but its handles
        #: cannot be grabbed and a second press is ignored while it is set.
        self._initial = False
        #: The `(start, end)` the layer's pixels currently show, or the press
        #: point twice before anything is painted. A tick that would repaint
        #: the same endpoints is skipped: see the module docstring.
        self._shown: tuple[tuple[int, int], tuple[int, int]] | None = None
        #: Whether any recompute has written into the layer, so `on_cancel`
        #: knows there is something of this gradient's to restore.
        self._wrote = False
        #: The whole modifiers int from the press that started this
        #: gradient, latched once for its whole life: see the module
        #: docstring for why this is a single latch rather than per-drag.
        self._modifiers = 0
        self._layer_uid: int | None = None
        self._region = None
        #: The selection-clipped write mask over `_region`, computed once at
        #: press and never re-derived. `None` means nothing to paint.
        self._sub: np.ndarray | None = None
        #: A feathered selection's uint8 coverage over `_region`, captured
        #: with `_sub`, or None when the selection is hard or absent.
        self._coverage: np.ndarray | None = None
        #: `_region`'s pixels before the gradient, captured at press. This is
        #: the diff's `stored` value, the source for the alpha-mode
        #: dissolve's per-pixel starting opacity, and what every recompute
        #: restores before rewriting the ramp.
        self._original: np.ndarray | None = None
        #: Which drag is live while the gradient is: `"start"`/`"end"` for an
        #: endpoint, `"move"` for a whole-line drag, `None` between drags.
        self._dragging: str | None = None
        #: Whether the Constrain key was held at the drag's latest event
        #: (press, move, key change or release): what a commit before the
        #: first release snaps by.
        self._constrain = False
        #: The press position and the endpoints-at-press-time for a
        #: whole-line move drag, so every move computes the same delta from
        #: the same anchor rather than drifting from its own last position.
        self._drag_anchor: tuple[int, int] | None = None
        self._move_from: tuple[tuple[int, int], tuple[int, int]] | None = None
        #: A recompute was skipped because the latched layer refused, so its
        #: pixels no longer match the endpoints, options and colours.
        self._stale = False

    @property
    def is_live(self) -> bool:
        return self._start is not None

    def options_schema(self) -> tuple[ChoiceOption, ...]:
        return (
            ChoiceOption(
                name=SHAPE_OPTION,
                label="Shape",
                choices=SHAPE_CHOICES,
                default=SHAPE_LINEAR,
                tip=SHAPE_TIP,
            ),
            ChoiceOption(
                name=REPEAT_OPTION,
                label="Repeat",
                choices=REPEAT_CHOICES,
                default=REPEAT_NONE,
                tip=REPEAT_TIP,
            ),
            ChoiceOption(
                name=MODE_OPTION,
                label="Mode",
                choices=MODE_CHOICES,
                default=MODE_COLOUR,
                tip=MODE_TIP,
            ),
            blend_option(default=OVERWRITE.value, strokes=False),
        )

    # ------------------------------------------------------------------
    # What the document does to the options
    # ------------------------------------------------------------------

    def effective_mode(self, document) -> str:
        """`mode` as the paint path will actually use it.

        Derived rather than enforced on the way in, the same shape as
        `BrushTool.effective_edge` (`brush.py:123-132`): the stored value
        keeps meaning what the user chose, so opening a document with no
        transparent index does not silently overwrite an Alpha preference
        that would work again on a different document.
        """
        if (
            document is not None
            and document.kind is PixelKind.INDEX8
            and (document.palette is None or document.palette.transparent_index is None)
        ):
            return MODE_COLOUR
        return self.option(MODE_OPTION)

    def option_state(self, name: str, document=None) -> OptionState:
        if name == "blend":
            if self.effective_mode(document) == MODE_ALPHA:
                return OptionState(
                    enabled=False,
                    value=effective_blend(self, document).value,
                    reason=BLEND_UNUSED_IN_ALPHA_MODE,
                )
            return blend_option_state(self, document)
        if name != MODE_OPTION:
            return super().option_state(name, document)
        effective = self.effective_mode(document)
        forced = effective != self.option(MODE_OPTION)
        return OptionState(
            enabled=not forced,
            value=effective,
            reason=ALPHA_MODE_NO_TRANSPARENT_INDEX if forced else "",
        )

    # ------------------------------------------------------------------
    # Pointer handling
    # ------------------------------------------------------------------

    def on_press(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        if self._start is not None:
            if self._initial:
                # The initial drag is still running (the button is already
                # held); a second press mid-drag is not a gesture this tool
                # defines.
                return
            if not ctx.check_latched(self._layer_uid):
                return
            target = self._handle_at(ctx, x, y)
            if target is not None:
                self._dragging = target
                self._constrain = bool(modifiers & MOD_CONSTRAIN)
            else:
                # Off both handles: a whole-line move, never a commit-and-
                # restart the way `LineTool`'s off-handle press is. See the
                # module docstring for why Gradient's gesture departs here.
                self._dragging = "move"
                self._drag_anchor = (x, y)
                self._move_from = (self._start, self._end)
            return

        if not ctx.check_paint():
            return
        document = ctx.document
        layer = ctx.layer
        selection = document.selection
        region = document.rect
        if selection is not None:
            region = region.intersect(selection.bounds)

        original = layer.pixels[region.slices()].copy()
        sub = None
        coverage = None
        if not region.is_empty:
            if selection is not None and selection.coverage is not None:
                coverage = selection.coverage_window(region)
                sub = coverage > 0
            else:
                ones = np.ones((region.h, region.w), dtype=bool)
                sub = clip_window(ones, selection, region)

        self._start = (x, y)
        self._end = (x, y)
        self._initial = True
        # Nothing painted yet, and nothing to show until the pointer moves.
        self._shown = (self._start, self._end)
        self._wrote = False
        self._modifiers = modifiers
        # The layer is remembered rather than re-read, the same reason a
        # stroke remembers it: an active-layer change mid-drag must not land
        # the gradient somewhere else.
        self._layer_uid = layer.uid
        self._region = region
        self._sub = sub
        self._coverage = coverage
        self._original = original
        self._dragging = None
        self._constrain = bool(modifiers & MOD_CONSTRAIN)
        self._drag_anchor = None
        self._move_from = None

    def on_move(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        """Position only. The expensive repaint is `on_tick`'s job (see the
        module docstring): this stays cheap tuple arithmetic plus the handles
        chrome, so dragging tracks the cursor with no visible lag even though
        the pixels themselves only catch up on the next tick.
        """
        if self._start is None:
            return
        self._constrain = bool(modifiers & MOD_CONSTRAIN)
        if self._initial:
            # Snapped here as the release will snap it, so the tick paints
            # what the release is going to land.
            self._end = (x, y)
            if self._constrain:
                self._end = snap_line_end(self._start, x, y)
            self._show_handles(ctx)
            return
        if self._dragging in ("start", "end"):
            point = (x, y)
            if self._constrain:
                anchor = self._end if self._dragging == "start" else self._start
                point = snap_line_end(anchor, x, y)
            if self._dragging == "start":
                self._start = point
            else:
                self._end = point
            self._show_handles(ctx)
        elif self._dragging == "move":
            dx = x - self._drag_anchor[0]
            dy = y - self._drag_anchor[1]
            s0, e0 = self._move_from
            self._start = (s0[0] + dx, s0[1] + dy)
            self._end = (e0[0] + dx, e0[1] + dy)
            self._show_handles(ctx)

    def on_modifiers_changed(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        self.on_move(ctx, x, y, modifiers)

    def on_tick(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        """The throttled pixel repaint `on_move` no longer does directly.

        A no-op when no drag is in flight: the canvas only runs the tick
        timer while a button is held, so a live-but-idle gradient between
        drags should never see this fire, but the guard is cheap insurance
        against that changing. Also a no-op when the endpoints are the ones
        the layer already shows, since a held-still pointer would otherwise
        pay a full recompute (up to ~1.1s at 5000x5000) every tick for
        nothing. `self._start`/`self._end` are already current (`on_move`
        updates them synchronously), so `x`/`y` are not needed here beyond
        matching the canvas's own `on_tick` call signature.
        """
        if self._dragging is None and not self._initial:
            return
        if not self._stale and (self._start, self._end) == self._shown:
            return
        self._recompute(ctx)

    def on_release(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        if self._start is None:
            return
        if self._initial:
            self._end = (x, y)
            if modifiers & MOD_CONSTRAIN:
                self._end = snap_line_end(self._start, self._end[0], self._end[1])
            self._initial = False
            # Eager, like every recompute from here on, over the same
            # region/sub/original captured at press: a drag released before
            # its first tick has painted nothing yet.
            self._recompute(ctx)
            return
        # A discrete one-off event, not a per-move stream: eager, like the
        # initial drag's release above. Without this, a drag shorter
        # than one tick (125ms) gets zero `on_tick` calls, so the layer
        # would still hold the pre-drag pixels at release even though
        # `self._start`/`self._end` and the handles already show the new
        # position - and `commit` reads whatever the layer currently holds,
        # so a fast drag-then-Enter would silently commit stale pixels.
        if self._dragging is not None:
            self._recompute(ctx)
        self._dragging = None
        self._constrain = False
        self._drag_anchor = None
        self._move_from = None

    def cursor_at(self, ctx: ToolContext, x: int, y: int) -> str | None:
        return "move" if self._handle_at(ctx, x, y) is not None else None

    def _handle_at(self, ctx: ToolContext, x: int, y: int) -> str | None:
        """Which endpoint `(x, y)` is close enough to grab, or None.

        `LineTool._handle_at`'s own idiom, narrowed to two handles instead
        of a path's nodes and handles: a screen-sized reach (a fixed number of
        image pixels would be unreachable at deep zoom and unmissable zoomed
        out), so hit-testing divides by `ctx.scale`. The initial drag's
        handles are shown but cannot be grabbed until its release.
        """
        if self._start is None or self._initial:
            return None
        reach = HANDLE_RADIUS_PX / max(ctx.scale, 1e-6)
        for name, point in (("start", self._start), ("end", self._end)):
            px, py = point
            if abs(x - px) <= reach and abs(y - py) <= reach:
                return name
        return None

    # ------------------------------------------------------------------
    # The live recompute
    # ------------------------------------------------------------------

    def _showing(self) -> bool:
        """Whether there is a gradient on screen to re-render: always once
        the first release has painted, and during the initial drag only once
        a tick has (before that, the release reads the change anyway)."""
        return self._start is not None and (not self._initial or self._wrote)

    def options_changed(self, ctx: ToolContext) -> None:
        if self._showing():
            # Speaks for a colour-panel change too: the refusal is just as true.
            ctx.check_latched(self._layer_uid)
            self._recompute(ctx)

    def symmetry_changed(self, ctx: ToolContext) -> None:
        """A live gradient re-folds (or re-tiles) at once, by
        `options_changed`'s path."""
        if self._showing():
            ctx.check_latched(self._layer_uid)
            self._recompute(ctx)

    def _show_handles(self, ctx: ToolContext) -> None:
        """The two-point line, at the current endpoints. Shared by `on_move`
        (chrome-only, every move) and `_recompute` (which repaints the
        pixels too), so the two never drift into building `Handles`
        differently."""
        start, end = self._start, self._end
        ctx.show_handles(Handles(points=(start, end), leashes=((start, end),)))

    def _recompute(self, ctx: ToolContext) -> None:
        """Restore `original`, rebuild the ramp from the current endpoints
        and options, and write it. Called from every drag's ticks (the
        initial one included), every release, and `options_changed`.

        Restoring before rewriting is what keeps repeated recomputes from
        drifting and keeps `original` valid as the eventual commit's `stored`
        value, so it is unconditional here rather than only on the first
        call. `ctx.symmetry` is read here, every time, for the field fold and
        the dither lookup (the module docstring's mirror paragraph).
        """
        region, sub, original, layer_uid = (
            self._region,
            self._sub,
            self._original,
            self._layer_uid,
        )
        if sub is None or region is None or region.is_empty or layer_uid is None:
            return
        document = ctx.document
        index = document.layer_index_by_uid(layer_uid)
        if index is None:
            # The layer this gradient started on is gone.
            return
        if ctx.refuses_commit_to(layer_uid):
            # Silent, since this runs per tick; the handles still follow.
            self._stale = True
            self._show_handles(ctx)
            return
        layer = document.layers[index]
        start, end = self._start, self._end

        layer.pixels[region.slices()] = original

        size, symmetry = document.size, _uncounted(ctx.symmetry)
        coords = None
        if symmetry.active:
            coords = PatternLattice.of(symmetry, size).home(
                np.arange(region.x, region.right), np.arange(region.y, region.bottom), start
            )
        t = parameter_field(
            self.option(SHAPE_OPTION),
            region,
            Point(*start),
            Point(*end),
            coords=coords,
        )
        t = apply_repeat(t, self.option(REPEAT_OPTION))
        pattern = symmetry_pattern(size, symmetry)

        if self.effective_mode(document) == MODE_ALPHA:
            candidate = self._alpha_ramp(document, layer, region, original, t, pattern)
        else:
            start_value = ctx.value_for(self._modifiers)
            end_value = ctx.value_for(self._modifiers ^ MOD_SECONDARY)
            ramp = self._colour_ramp(layer, region, start_value, end_value, t, pattern)
            # Overwrite on an indexed layer (`blend_for_layer`): the stipple lands as-is.
            candidate = paint_source(original, ramp, blend_for_layer(self, layer))

        window = layer.pixels[region.slices()]
        if self._coverage is not None:
            window[...] = blend_through(original, candidate, self._coverage)
        else:
            window[sub] = candidate[sub]
        layer.touch()
        ctx.invalidate(region, layer)
        self._stale = False
        self._wrote = True
        self._shown = (start, end)
        self._show_handles(ctx)

    # ------------------------------------------------------------------
    # Ending
    # ------------------------------------------------------------------

    def commit(self, ctx: ToolContext) -> None:
        """Land the gradient in hand, if any, as one recorded diff. Safe to
        call with nothing outstanding, as every commit path needs."""
        if self._start is None:
            return
        if not ctx.check_commit_to(self._layer_uid):
            # Locked or hidden since the press: restore `original` as Escape does.
            self.on_cancel(ctx)
            return
        if self._initial:
            # Committed (Enter, a tool switch) before the first release: finish
            # the initial drag exactly as a release would, whatever its last
            # tick showed, then fall through to the ordinary commit below.
            if self._constrain:
                self._end = snap_line_end(self._start, self._end[0], self._end[1])
            self._initial = False
            self._recompute(ctx)
        if self._stale:
            # A recompute was refused while the layer was locked or hidden.
            self._recompute(ctx)

        region, sub, original, layer_uid = (
            self._region,
            self._sub,
            self._original,
            self._layer_uid,
        )
        feathered = self._coverage is not None
        self._reset()
        ctx.show_handles(None)

        if sub is None or region is None or region.is_empty or layer_uid is None:
            return
        document = ctx.document
        index = document.layer_index_by_uid(layer_uid)
        if index is None:
            # The layer this gradient started on is gone.
            return
        layer = document.layers[index]
        current = layer.pixels[region.slices()]
        if feathered:
            # The pixels the blend moved, never the coverage: undo must reach the faint tail.
            sub = (current != original).any(axis=2)

        # The no-op guard: a gradient whose pixels all already hold what it
        # would write records nothing, the same rule `FillTool` follows,
        # since an undo step that does nothing when taken is worse than no
        # step at all.
        if np.array_equal(original[sub], current[sub]):
            return

        original_sub = original[sub].copy()
        packed = None if sub.all() else pack_mask(sub)
        commands.record_pixel_diff(
            document, region, packed, original_sub, index, description="Gradient"
        )

    def on_cancel(self, ctx: ToolContext) -> None:
        """Escape, a focus loss mid-drag, or a document swap.

        Once any recompute has run (a tick of the initial drag is enough),
        the region was already mutated in place, so this restores `original`
        into it exactly before dropping the state; before that there is only
        in-flight state to drop. The same contract `commit` has: safe to call
        from any state, including with nothing outstanding.
        """
        if self._start is not None and self._wrote:
            region, layer_uid, original = self._region, self._layer_uid, self._original
            if region is not None and not region.is_empty and layer_uid is not None:
                document = ctx.document
                index = document.layer_index_by_uid(layer_uid)
                if index is not None:
                    layer = document.layers[index]
                    layer.pixels[region.slices()] = original
                    layer.touch()
                    ctx.invalidate(region, layer)
        self._reset()
        ctx.show_handles(None)

    def _reset(self) -> None:
        self._start = None
        self._end = None
        self._initial = False
        self._shown = None
        self._wrote = False
        self._modifiers = 0
        self._layer_uid = None
        self._region = None
        self._sub = None
        self._coverage = None
        self._original = None
        self._dragging = None
        self._constrain = False
        self._drag_anchor = None
        self._move_from = None
        self._stale = False

    # ------------------------------------------------------------------
    # Building the ramp
    # ------------------------------------------------------------------

    def _colour_ramp(
        self, layer, region, start_value, end_value, t: np.ndarray, pattern=None
    ) -> np.ndarray:
        """Colour mode's ramp, before Blend composites it: a premultiplied lerp
        on truecolour, a stipple between two indices on indexed. `pattern` is
        the indexed dither's lookup, None with no symmetry."""
        if layer.kind is PixelKind.INDEX8:
            # True means the end index wins, exactly `stipple_mask`'s own
            # "higher value wins" convention, anchored to the *region's*
            # document coordinates so the same gradient reproduces itself
            # however a selection happens to window it.
            painted = stipple_mask(t, region.x, region.y, pattern=pattern)
            return np.where(painted, end_value, start_value).astype(np.uint8)
        return lerp_rgba_premultiplied(start_value, end_value, t)

    def _alpha_ramp(
        self, document, layer, region, original: np.ndarray, t: np.ndarray, pattern=None
    ) -> np.ndarray:
        """Alpha mode: a dissolve from each pixel's own opacity to nothing.

        The endpoint colours are ignored on both document kinds: see the
        module docstring for why a multiply rather than a two-ended lerp is
        what keeps truecolour and indexed one behaviour rather than two.
        `pattern` is `_colour_ramp`'s.
        """
        if layer.kind is PixelKind.INDEX8:
            transparent = document.palette.transparent_index
            painted = stipple_mask(t, region.x, region.y, pattern=pattern)
            return np.where(painted, transparent, original).astype(np.uint8)
        ramp = original.copy()
        alpha = original[:, :, 3].astype(np.float32) * (1.0 - t)
        ramp[:, :, 3] = np.rint(alpha).astype(np.uint8)
        return ramp


__all__ = [
    "ALPHA_MODE_NO_TRANSPARENT_INDEX",
    "BLEND_UNUSED_IN_ALPHA_MODE",
    "GradientTool",
    "MODE_ALPHA",
    "MODE_COLOUR",
    "MODE_OPTION",
    "MODES",
    "REPEAT_OPTION",
    "SHAPE_OPTION",
]
