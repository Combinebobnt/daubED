"""Selection tools: rectangle, ellipse, lasso and magic wand.

**Four tools on one base, because the gesture is the only thing that differs.**
Each one answers "what region did the user just indicate"; everything after
that (resolving the combine mode, previewing, the click-clears rule,
recording the result) is the same question with the same answer, and four
copies of it would disagree at the edges the way two selection lists once did.
A click differs from a one-pixel drag by screen travel measured by the canvas,
not by the number of image pixels the gesture spans.

**The combine mode is shared across all four, and starts every session at
whatever the user set as its default.** Shared because a rectangle set to
Union while the lasso is on Replace is a state nobody wants and the strip
cannot show. It lives as a class attribute, so one value stored under four
per-tool dicts would be four copies of one truth, which is why `__init__`
pops it back out of `self._options` and the settings layer gives it a scalar
key of its own rather than a slot in the per-tool blob.

**The objection was to silent stickiness, not to persistence**, and the
distinction is what changed here. A Subtract arrived at mid-session and
carried over to the next is a mode the user has no reason to go looking for,
so a *toolbar* edit still lasts the session and no longer. A default set
explicitly on the settings page is the opposite: the user put it there and
there is a control showing them so. Nothing is sticky, so the only way to
reach a non-Replace start is to ask for one.

**A modifier is read once, at press, and governs the whole gesture.** Releasing
Ctrl halfway through a drag must not change what the release commits: the
user's hand has left the decision behind by then. A modifier also overrides the
strip for that gesture *only*, and never writes back to it: a control that
silently changed itself because of how the last drag was held would be a second
place the mode lives.

**`is_live` stays false for all four, and that is a decision, re-tuning
included.** A band commits on release like any other stroke, so a wand click
is already in the history when the button comes up. Re-tuning it (below)
rewrites that record and leaves nothing outstanding, so there is nothing for a
commit to land. A live wand would turn a focus loss, Enter, Deselect and a tool
switch into commits, light Finish, and make layer operations treat it as
holding content: all wrong for a selection that is already recorded.

**Changing the wand's Match, Alpha mode, Tolerance or per-channel limits on the
strip after a click re-runs that click**, as Paint.NET does, and
replaces the click's own history item (`commands.set_selection`'s
`merge_into`), so the click and every re-tune undo in one step. The re-run
keeps the click's seed, the layer it sampled, the mode its press latched and
the selection it combined into; only the matching changes. It stays open until
the next press, a switch away from the wand, a document swap, or anything else
recorded in between (an Undo, a Deselect, another tool's edit), which is how
`tools/rerun.py`'s record tells. **Mode does not re-run**: it is the control
people change straight after a click to set up the *next* one, and a Replace
click followed by a switch to Add would otherwise recombine with the selection
that click replaced and bring it back. A default set in Settings does not
re-run either; it is a preference for later clicks.

**Shift at a wand press forces Global for that click**, one way: a stored
Global stays Global, and the stored Match is never written. It is the wand's
own reading of Shift, apart from the combine override, so Ctrl, Alt and the
strip's Mode combine a Shift click exactly as they would any other; the
rectangle and ellipse square on the Constrain key (Shift by default). The click's
record keeps it, so a re-tune after the key is let go stays Global, and a
Match edit under it changes nothing to re-run.

**The wand's tolerance works on indexed images too, as the Fill's does, and
for the same reason**: comparing palette colours only decides which pixels
match, and never has to end in turning a colour back into an index. A
selection writes no pixels, and the fill writes the chosen index over whatever
matched, so nothing is guessed. The duplicate-palette-entry hazard is held
off by alpha taking part in the match: a transparent index that duplicates an
opaque colour differs from it by 255 in alpha, so the two join only at 100 %.

**A rubber band in progress is not document state.** It goes to the display
through `ToolContext.show_selection_preview`, never by being written into the
document: an uncommitted document edit is unrecorded by definition, and writing
one per mouse-move would put a hundred steps in the undo stack for one gesture.

**No `can_paint()` check.** Selecting writes no pixels, so a locked or hidden
active layer is no reason to refuse: the user may well be selecting a region
*in order to* unlock and paint it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from daubed.core.geometry import Point, Rect, bounding_rect_of_mask, rect_between
from daubed.core.history import commands
from daubed.core.rasterise import ellipse_mask, polygon_mask

# The shared combine control's option name (the one option in the program that
# does not live in the tool's own `_options`) and its choices are declared in
# core beside `SelectionMode`, for the macro selection commands too.
from daubed.core.selection import (
    COMBINE_CHOICES,
    COMBINE_OPTION,
    Selection,
    SelectionMode,
    combined,
)
from daubed.tools.base import (
    MOD_ALT,
    MOD_CONSTRAIN,
    MOD_CTRL,
    MOD_DRAGGED,
    MOD_SHIFT,
    ChoiceOption,
    Tool,
    ToolContext,
    ToolOption,
)

# The tolerance group is declared beside the fill, which shares it; its names
# are re-exported here for the callers that have always found them here.
from daubed.tools.fill import (
    ALPHA_MODE_OPTION,
    ALPHA_MODE_SCHEMA,
    ALPHA_TOLERANCE_OPTION,
    CHANNEL_LIMIT_OPTIONS,
    HUE_TOLERANCE_OPTION,
    MATCH_CONTIGUOUS,
    MATCH_GLOBAL,
    PER_CHANNEL_OPTION,
    SATURATION_TOLERANCE_OPTION,
    TOLERANCE_GROUP,
    TOLERANCE_OPTION,
    VALUE_TOLERANCE_OPTION,
    TolerantMatch,
    flood_region,
    matching_pixels,
)
from daubed.tools.rerun import GestureRecord, top_item

COMBINE_TIP = (
    "How a new selection combines with the current one. Hold Ctrl to add, "
    "Alt to subtract or Ctrl+Alt to intersect for one gesture."
)

#: The wand's own Match, which *is* per-tool and persisted, unlike `combine`.
MATCH_TIP = (
    "Contiguous selects the region touching the pixel you click. Global "
    "selects every matching pixel in the layer. Hold Shift as you click for "
    "Global on that click only."
)

class SelectionToolBase(Tool):
    """Shared gesture handling for the four selection tools.

    A subclass says what region a gesture produced, by overriding
    `_region_for`; the base owns everything either side of that.
    """

    #: The combine mode, shared by every selection tool. Class-level state on
    #: purpose. See the module docstring.
    _combine_mode: SelectionMode = SelectionMode.REPLACE

    def __init__(self) -> None:
        super().__init__()
        # `Tool.__init__` seeds every schema entry into `self._options`. The
        # combine mode is deleted straight back out, so it exists in exactly
        # one place: `options` cannot report it, which is what keeps the
        # window's store path and its restore path from writing four copies of
        # one shared value into the settings file. The schema still declares
        # it, so the strip still renders it.
        self._options.pop(COMBINE_OPTION, None)
        self._anchor: tuple[int, int] | None = None
        self._mode: SelectionMode = SelectionMode.REPLACE
        self._square = False
        self._dragged = False

    # ------------------------------------------------------------------
    # Options
    # ------------------------------------------------------------------

    def options_schema(self) -> tuple[ToolOption, ...]:
        return (
            ChoiceOption(
                name=COMBINE_OPTION,
                label="Mode",
                choices=COMBINE_CHOICES,
                default=SelectionMode.REPLACE.value,
                tip=COMBINE_TIP,
            ),
        )

    def option(self, name: str):
        if name == COMBINE_OPTION:
            return SelectionToolBase._combine_mode.value
        return super().option(name)

    def set_option(self, name: str, value) -> None:
        if name != COMBINE_OPTION:
            super().set_option(name, value)
            return
        option = self.find_option(name)
        # Assigned on the base class explicitly: `self._combine_mode = ...`
        # would shadow it on the subclass and give each tool its own, which is
        # the exact state the sharing exists to prevent.
        SelectionToolBase._combine_mode = SelectionMode(option.clamp(value))

    @classmethod
    def reset_combine_mode(cls) -> None:
        """Back to Replace. For tests, which would otherwise leak the mode from
        one into the next: class-level state outlives an instance."""
        cls._combine_mode = SelectionMode.REPLACE

    # ------------------------------------------------------------------
    # Gesture
    # ------------------------------------------------------------------

    @staticmethod
    def _override_from(modifiers) -> SelectionMode | None:
        """The mode these modifiers ask for, or None for "use the strip"."""
        ctrl = bool(modifiers & MOD_CTRL)
        alt = bool(modifiers & MOD_ALT)
        if ctrl and alt:
            return SelectionMode.INTERSECT
        if ctrl:
            return SelectionMode.UNION
        if alt:
            return SelectionMode.SUBTRACT
        return None

    @staticmethod
    def _rect_between(anchor, x: int, y: int, bounds: Rect, *, square=False) -> Rect:
        """`core.geometry.rect_between` clipped to `bounds`.

        Clipped rather than refused: a drag legitimately starts in the canvas
        overscroll margin, so negative coordinates are an ordinary gesture and
        not an error. The inclusive-pixel convention itself lives in `core/`,
        beside the shapes that get inscribed in the rect it returns, and stays
        unclipped there: clipping before inscribing squashes an ellipse.
        """
        return rect_between(anchor, x, y, square=square).intersect(bounds)

    def on_press(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        self._mode = self._override_from(modifiers) or SelectionToolBase._combine_mode
        self._square = bool(modifiers & MOD_CONSTRAIN)
        self._dragged = False
        self._anchor = (x, y)
        self._start(ctx, x, y)
        ctx.show_selection_preview(
            self._region_for(ctx, x, y), hide_existing=self._mode is SelectionMode.REPLACE
        )

    def on_move(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        if self._anchor is None:
            return
        self._dragged |= bool(modifiers & MOD_DRAGGED)
        # Read live, unlike the combine mode: the Constrain key may come or go mid-drag.
        self._square = bool(modifiers & MOD_CONSTRAIN)
        self._track(ctx, x, y)
        ctx.show_selection_preview(
            self._region_for(ctx, x, y), hide_existing=self._mode is SelectionMode.REPLACE
        )

    def on_modifiers_changed(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        self.on_move(ctx, x, y, modifiers)

    def on_release(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        if self._anchor is None:
            return
        self._dragged |= bool(modifiers & MOD_DRAGGED)
        self._square = bool(modifiers & MOD_CONSTRAIN)
        self._track(ctx, x, y)
        region = self._region_for(ctx, x, y)
        mode = self._mode
        self._anchor = None
        self._dragged = False
        ctx.show_selection_preview(None)
        self._commit_region(ctx, region, mode)

    def on_cancel(self, ctx: ToolContext) -> None:
        """Drop the band, keep whatever was already selected.

        The distinction matters because the canvas cancels a stroke on focus
        loss as well as on Escape: alt-tabbing out of the window must not
        throw away a selection the user made before they left.
        """
        self._anchor = None
        self._dragged = False
        ctx.show_selection_preview(None)

    def _commit_region(self, ctx, region, mode: SelectionMode) -> None:
        """Record `region` combined into the document's selection under `mode`.

        **An empty region clears the selection only in REPLACE mode.** In a
        combine mode it is a no-op instead: unioning nothing must not throw the
        selection away, and neither must a lasso that enclosed no pixels or a
        wand press that landed off the image. A click without dragging is
        the natural "get rid of this" gesture only when the gesture was going
        to replace what was there anyway.
        """
        if region is None or region.is_empty:
            if mode is SelectionMode.REPLACE:
                commands.set_selection(ctx.document, None, description="Deselect")
            return
        commands.set_selection(
            ctx.document, combined(ctx.document.selection, region, mode)
        )

    # ------------------------------------------------------------------
    # What a subclass fills in
    # ------------------------------------------------------------------

    def _start(self, ctx: ToolContext, x: int, y: int) -> None:
        """Gesture began. For a tool that accumulates rather than spans."""

    def _track(self, ctx: ToolContext, x: int, y: int) -> None:
        """The pointer moved to (x, y), button held."""

    def _region_for(self, ctx: ToolContext, x: int, y: int) -> Selection | None:
        """The region this gesture indicates right now, or None for nothing."""
        raise NotImplementedError


class RectSelectTool(SelectionToolBase):
    """Drag a rectangle; release commits it. The Constrain key, held at any
    point of the drag, squares it."""

    name = "select"
    title = "Select"

    def _region_for(self, ctx: ToolContext, x: int, y: int) -> Selection | None:
        rect = self._rect_between(
            self._anchor, x, y, ctx.document.rect, square=self._square
        )
        if rect.is_empty:
            return None
        if rect.w <= 1 and rect.h <= 1 and not self._dragged:
            # A click indicates nothing; a drag ending in one pixel selects it.
            return None
        return Selection.from_rect(rect)


class EllipseSelectTool(SelectionToolBase):
    """Drag a bounding box; release commits the ellipse inside it. The
    Constrain key, held at any point of the drag, makes it a circle."""

    name = "ellipse"
    title = "Ellipse"

    def _region_for(self, ctx: ToolContext, x: int, y: int) -> Selection | None:
        # Inscribed in the dragged rect, sampled over its visible part: cropped, not squashed.
        dragged = rect_between(self._anchor, x, y, square=self._square)
        rect = dragged.intersect(ctx.document.rect)
        if rect.is_empty:
            return None
        if rect.w <= 1 and rect.h <= 1 and not self._dragged:
            return None
        return Selection.from_mask(rect, ellipse_mask(dragged, window=rect))


class LassoSelectTool(SelectionToolBase):
    """Draw a freehand outline; release closes and commits it."""

    name = "lasso"
    title = "Lasso"

    def __init__(self) -> None:
        super().__init__()
        self._points: list[tuple[int, int]] = []

    def _start(self, ctx: ToolContext, x: int, y: int) -> None:
        self._points = [(x, y)]

    def _track(self, ctx: ToolContext, x: int, y: int) -> None:
        # Repeats are dropped rather than accumulated: a stationary pointer
        # still delivers moves, and a polygon carrying a hundred copies of one
        # vertex costs the rasteriser a hundred zero-height edges per row.
        if not self._points or self._points[-1] != (x, y):
            self._points.append((x, y))

    def _region_for(self, ctx: ToolContext, x: int, y: int) -> Selection | None:
        """The polygon so far, closed by a straight segment back to the start.

        **Rasterised into the polygon's own bounding box clipped to the
        document**, never at document size: the shape is usually a small part
        of the image, and the clip is at the rect rather than on the polygon
        geometry because the canvas overscroll margin makes negative
        coordinates an ordinary gesture while `Document.validate()` requires a
        selection's bounds to lie inside the document.
        """
        if self._dragged and len(set(self._points)) == 1:
            x, y = self._points[0]
            rect = Rect(x, y, 1, 1).intersect(ctx.document.rect)
            return None if rect.is_empty else Selection.from_rect(rect)
        if len(self._points) < 3:
            return None
        points = np.asarray(self._points)
        span = Rect.from_bounds(
            int(points[:, 0].min()),
            int(points[:, 1].min()),
            int(points[:, 0].max()) + 1,
            int(points[:, 1].max()) + 1,
        ).intersect(ctx.document.rect)
        if span.is_empty:
            return None
        return Selection.from_mask(span, polygon_mask(self._points, span))

    def on_cancel(self, ctx: ToolContext) -> None:
        self._points = []
        super().on_cancel(ctx)


@dataclass(eq=False)
class _WandClick(GestureRecord):
    """A wand click, with what `WandSelectTool.rerun_last` needs to redo it."""

    #: The pixel the press sampled.
    seed: tuple[int, int]
    #: The combine mode the press latched, modifier override included.
    mode: SelectionMode
    #: Whether Shift at the press forced Global: every re-run keeps it.
    global_match: bool
    #: The selection the click combined into.
    base: Selection | None
    #: The document's selection after the click or last re-run, read back from
    #: the document: an equal value leaves the old object there, not ours.
    selection: Selection | None
    #: `_match_inputs()` as the click or last re-run used them.
    inputs: tuple


class WandSelectTool(TolerantMatch, SelectionToolBase):
    """Select the pixels matching the one clicked, on the active layer.

    **The press samples; the release commits.** The region is held in between
    through the base's band machinery like any other selection drag, so Escape
    or a focus loss mid-press drops it with no history item, and the release
    records what the press sampled: re-sampling at the release position would
    move the result if the hand drifted a pixel.

    **The release also keeps the click for `rerun_last`**: its seed, the layer
    it sampled, the mode it latched and the selection it combined into. The
    press drops the previous click before it samples, so a deferred re-run
    that fires mid-press cannot rewrite the click before it.

    The tolerance group (its options and `match_spec`) is
    `TolerantMatch`'s, shared with the fill and Recolour.
    """

    name = "wand"
    title = "Wand"

    def options_schema(self) -> tuple[ToolOption, ...]:
        return super().options_schema() + (
            ChoiceOption(
                name="match",
                label="Match",
                choices=(
                    (MATCH_CONTIGUOUS, "Contiguous"),
                    (MATCH_GLOBAL, "Global"),
                ),
                default=MATCH_CONTIGUOUS,
                tip=MATCH_TIP,
            ),
            # The fill's own option, reused rather than redeclared: same
            # schema object, but the wand's instance keeps its own stored
            # value, independently of the fill's. Neither tool pops it out of
            # `self._options`, so it owns it the ordinary way, unlike
            # `combine` a few lines above, which is genuinely shared and does.
            ALPHA_MODE_SCHEMA,
            *self.tolerance_options("selected"),
        )

    def __init__(self) -> None:
        super().__init__()
        #: The region sampled at press, held until the release commits it.
        self._pending: Selection | None = None
        #: What the press sampled with, `(x, y, layer uid, inputs,
        #: global_match)`, until the release records the click; None for a
        #: press off the image.
        self._pressed: tuple | None = None
        #: Shift at the press, from `on_press` until `_start` consumes it.
        self._shift_global = False
        #: The last click, while a strip edit may still re-run it.
        self._last_click: _WandClick | None = None

    def _match_inputs(self, global_match: bool = False) -> tuple:
        """The options a re-run floods with, as one value to compare: the
        effective Match (Global when `global_match`, whatever is stored),
        Alpha mode and `match_spec()`, a frozen dataclass."""
        match = MATCH_GLOBAL if global_match else self.option("match")
        return (match, self.option(ALPHA_MODE_OPTION), self.match_spec())

    def on_press(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        """Shift forces Global for this click. Latched here, apart from the
        base's square constraint (the Constrain key) and combine override,
        so Ctrl and Alt still pick the mode alongside it."""
        self._shift_global = bool(modifiers & MOD_SHIFT)
        super().on_press(ctx, x, y, modifiers)

    def _start(self, ctx: ToolContext, x: int, y: int) -> None:
        self.forget_rerun()
        self._pressed = None
        global_match, self._shift_global = self._shift_global, False
        document = ctx.document
        if not document.rect.contains(Point(x, y)):
            self._pending = None  # the overscroll margin is real scene space
            return
        inputs = self._match_inputs(global_match)
        self._pending = self._timed_region(document, ctx.layer, x, y, inputs)
        self._pressed = (x, y, ctx.layer.uid, inputs, global_match)

    def on_move(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        """Nothing to track: the region was fixed at the press."""

    def on_release(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        super().on_release(ctx, x, y, modifiers)
        self._pending = None
        self._pressed = None
        self._shift_global = False

    def on_cancel(self, ctx: ToolContext) -> None:
        super().on_cancel(ctx)
        self._pending = None
        self._pressed = None
        self._shift_global = False

    def _commit_region(self, ctx, region, mode: SelectionMode) -> None:
        """The base's commit, then the record a re-run needs, taken from the
        document after the commit rather than from what was computed."""
        document = ctx.document
        mark = top_item(document)
        base = document.selection
        super()._commit_region(ctx, region, mode)
        if self._pressed is None:
            return
        x, y, layer_uid, inputs, global_match = self._pressed
        self._last_click = _WandClick.capture(
            document,
            layer_uid,
            mark,
            seed=(x, y),
            mode=mode,
            global_match=global_match,
            base=base,
            selection=document.selection,
            inputs=inputs,
        )

    def rerun_last(self, ctx: ToolContext) -> bool:
        """The last click again with the strip's current Match (Global still,
        for a Shift click), Alpha mode and tolerance, replacing its history
        item.

        Declines (False, nothing touched) once anything has been recorded
        since, the document's selection is no longer the one the click left,
        or the inputs are what the click already used, which costs no flood.
        """
        click = self._last_click
        document = ctx.document
        if (
            click is None
            or not click.is_current(document)
            or document.selection is not click.selection
        ):
            return False
        index = document.layer_index_by_uid(click.layer_uid)
        # The click's own Shift, not the keyboard's now: a Match edit under a
        # forced Global leaves the inputs equal and costs nothing.
        inputs = self._match_inputs(click.global_match)
        if index is None or inputs == click.inputs:
            return False
        x, y = click.seed
        region = self._timed_region(document, document.layers[index], x, y, inputs)
        if region is None or region.is_empty:
            # `_commit_region`'s rule: an empty region clears only under Replace.
            result = None if click.mode is SelectionMode.REPLACE else click.base
        else:
            result = combined(click.base, region, click.mode)
        changed = commands.set_selection(document, result, merge_into=click.own_item)
        click.advance(document)
        click.selection = document.selection
        click.inputs = inputs
        return changed

    @property
    def has_rerun(self) -> bool:
        click = self._last_click
        if click is None or not click.is_open():
            return False
        document = click.document_ref()
        return document is not None and document.selection is click.selection

    def forget_rerun(self) -> None:
        self._last_click = None

    def stand_down(self, ctx: ToolContext) -> None:
        """A switch away from the wand ends the window for re-running the last
        click. Private state only, touching no shared preview, so this still
        declines in the sense `Tool.stand_down` requires."""
        super().stand_down(ctx)
        self.forget_rerun()

    def forget_step_history(self) -> None:
        """A document swap or a History-panel jump ends the window too. The
        document check alone would only pause it: coming back to the first
        document would reopen it for a strip edit made on the second."""
        super().forget_step_history()
        self.forget_rerun()

    def _timed_region(self, document, layer, x, y, inputs) -> Selection | None:
        """`_region_at`, its wall time kept in `rerun_cost_ms`."""
        started = time.perf_counter()
        region = self._region_at(document, layer, x, y, inputs)
        self.rerun_cost_ms = (time.perf_counter() - started) * 1000.0
        return region

    def _region_at(self, document, layer, x: int, y: int, inputs) -> Selection | None:
        """Every matching pixel of `layer`, or the reachable ones, as a
        selection, for the options in `inputs` (`_match_inputs()`).

        **Samples the active layer**, matching the eyedropper rather than the
        composited image: what is under the pointer on screen may belong to a
        layer the user is not working on. A re-run samples the layer the click
        sampled, since it is that click being re-run.

        **Deliberately does not clip to the existing selection**, which is what
        the fill does and would be wrong here. The combine mode is what relates
        this region to what is already selected, so a wand pre-clipped to the
        old selection could never union outward: it could only ever shrink
        it, which reads as the modifier not working.
        """
        if not document.rect.contains(Point(x, y)):
            return None  # the overscroll margin is real scene space
        match, alpha_mode, spec = inputs
        matches = matching_pixels(
            layer, x, y, document.palette, alpha_mode=alpha_mode, spec=spec
        )
        if match == MATCH_CONTIGUOUS:
            matches = flood_region(matches, x, y)
            if matches is None:
                return None
        span = bounding_rect_of_mask(matches)
        if span.is_empty:
            return None
        return Selection.from_mask(span, matches[span.slices()])

    def _region_for(self, ctx: ToolContext, x: int, y: int) -> Selection | None:
        """The region sampled at the press, wherever the pointer is now."""
        return self._pending


__all__ = [
    "ALPHA_TOLERANCE_OPTION",
    "CHANNEL_LIMIT_OPTIONS",
    "COMBINE_CHOICES",
    "COMBINE_OPTION",
    "COMBINE_TIP",
    "EllipseSelectTool",
    "HUE_TOLERANCE_OPTION",
    "LassoSelectTool",
    "MATCH_CONTIGUOUS",
    "MATCH_GLOBAL",
    "PER_CHANNEL_OPTION",
    "RectSelectTool",
    "SATURATION_TOLERANCE_OPTION",
    "SelectionToolBase",
    "TOLERANCE_GROUP",
    "TOLERANCE_OPTION",
    "VALUE_TOLERANCE_OPTION",
    "WandSelectTool",
]
