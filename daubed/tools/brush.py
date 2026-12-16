"""Brush tool: soft-edged freehand painting, on both kinds of document.

The Pencil's sibling, and a separate tool rather than an option on it for the
reason Paint.NET makes it one: a pencil that paints a fraction of a
pixel is not a pencil. Both share `stroke.py`; what differs is the one thing a
stroke tool decides for itself, which is what a single dab writes.

**A soft edge without inventing a colour.** On a truecolour document the dab's
coverage scales the source alpha and `core.stamp.composite_over` blends. On an
indexed one there is no colour to blend towards, the founding rule of this
program being that indices are authoritative, so coverage becomes a *density*
instead: an ordered stipple of the same index, which is a real answer rather
than a degraded one. Sprite artists have dithered edges by hand for the same
reason for thirty years.

**The stipple is an option, not a hidden branch.** `edge` is Smooth or Stipple
and the user can pick either on a truecolour document; an indexed one forces
Stipple because the alternative does not exist there. Forced, not refused: the
paint path derives the effective value, so correctness never depends on the UI
having greyed anything, and a user's Smooth survives a round trip through an
indexed file.

**Hardness 100 short-circuits to the shared hard-write path, for every tip,
unless the rim is being anti-aliased or a Normal colour is translucent**, in a
stroke that starts there (a stroke that already has a buffer keeps it). No
coverage buffer is allocated, no float arithmetic happens, and the boolean
mask write is the one `StrokeTool` already does. That is what makes "the Brush
at full hardness is bit-exact with a hard stroke" a cross-check that can fail
rather than a claim. At size 1 that is also the fixed Pencil's path.
`antialias` is the one setting that asks for a fraction at the rim whatever the
hardness, so it takes hardness 100 through the coverage path like every softer
setting instead.

**A truecolour value with alpha below 255 blends at hardness 100 too**, so a
semi-transparent colour does not jump from blending at 99 to overwriting at
100. The disc write replaces a pixel's alpha outright, which is the Pencil's
job, not the Brush's. At alpha 255 blending and replacing give identical
pixels, so an opaque colour keeps the short-circuit and the common pixel-art
case stays on the fast path. An indexed value has nothing to blend, so it
always keeps it, and so does a stroke set to Overwrite, at every alpha: the
disc write is what Overwrite writes at coverage 1, so at hardness 100 a clear
or translucent colour replaces the pixel exactly as the Pencil does. The
decision is taken on press, from the value the pressed button paints: a
colour that turns translucent mid-stroke stays on the disc write until the
next stroke, the same way toggling Anti-alias mid-stroke does. The other
direction holds too: a stroke that starts on the coverage path stays on it when
a mid-stroke size, tip, hardness, Anti-alias or colour change would have taken
the disc write, because a disc-written pixel is invisible to the buffer and the
next overlapping dab's flush would lower it.

**Size 1 is a single pixel, as on the Pencil, and keeps what the Pencil
cannot do there**: a blend mode, a translucent colour composited once per
stroke however often it crosses itself, and on the Eraser its Strength. A 1x1
dab is all centre, and every pixel of a 2x2 one is the same distance from its
centre, so neither has an edge to fade. Hardness stays editable at size 1,
showing its stored value for when the size goes up, and the paint path
derives it, so an opaque Normal stroke started there without Anti-alias keeps
the disc write and allocates no buffer whatever is stored. Size 2 is the same.
With Anti-alias, the rim reaches the ring of pixels around either, so both
take the coverage path: a size-1 stroke is a soft line a pixel wide, and size
2 also honours Hardness.
Edge stays live, since a pixel that a feathered selection only partly covers
still needs it.

**Anti-aliasing is a different question from `edge`.** `edge` answers "how is a
partly covered pixel painted"; `antialias` answers "does the rim carry a
fraction at all". So it sits before `edge` in the strip, and it stays available
on an indexed document, where the rim stipples through the same Bayer path a
soft edge already does. The rim window crosses 50% at half the dab's width, so
ticking it does not change the brush's width at any size (size 1's window is
widened a little for that, `aa_radius`); the dab's
box grows a pixel each side to hold the rim's outer half (`_box_side`). From
size 3 it smooths the Round tip only, derived in the paint path: a Square's
rim would be a uniform half-strength border rather than a smoothed edge, and a
Full round's would spill outside the dab's box. At sizes 1 and 2 the three
tips are the same block, so all three take the Round rim. The strip keeps it live on
every tip, showing the stored value.

**Blend is per stroke, and forces the coverage path.** A truecolour stroke
composites through `paint_blend.paint_composite` from the same `before`
clone, so it blends once with what was there before it
(`tools/paint_blend.py`). Set to a blend mode, even at hardness 100 with an
opaque colour it takes the coverage path, since the disc write overwrites and
cannot blend. Overwrite is the exception: it is the disc write's own answer,
so it forces nothing. A stippled truecolour pixel is fully covered, so it
gets what the smooth path writes at coverage 1 in the stroke's mode: a blend
mode blends, a translucent Normal colour composites over the pixel, and
Overwrite writes the colour verbatim. The raw write stays as the fast path
where it gives those same bytes, for Overwrite and an opaque Normal colour.
Indexed strokes are always Overwrite.

**Dabs accumulate by maximum, and every write recomputes from the stroke's
`before` clone.** Adding would saturate any soft edge to hard within a few
pixels at the default spacing of 1, where there is a dab per pixel along the
line, so the falloff would be invisible exactly where it is most wanted.
Recomputing from `before` rather than from the live layer is what makes an
overlapping dab idempotent, so a stroke that crosses itself does not darken at
the crossing and the stipple pattern does not re-roll under a second pass.

**The write happens once per tile per segment, not once per dab.** A dab only
accumulates its coverage and records its square; `_end_segment` then
recomputes each tile the segment's squares reached, once. The pixels are the
ones a per-dab write would leave, because a pixel's final value depends only
on `before` and its final accumulated coverage. Per dab, consecutive squares
at spacing 1 overlap almost entirely, so every pixel was recomposited about
as many times as the dab is wide; at a 65-pixel size that made a fast drag
at fit zoom cost several frames per mouse-move. The flush writes exactly the union
of the squares, never their bounding box: a pixel inside the box but outside
every square may hold coverage from an earlier segment painted in a different
colour, and rewriting it would recolour it.

**The coverage buffer is per stroke, not per tool.** Left behind between
strokes, stroke two would inherit stroke one's coverage, and the symptom reads
as "the brush remembers where I painted" rather than as leaked state.

**Anti-aliased, and zoomed to 400% or more, dabs sit between pixels.** A dab on
whole pixels only moves in whole-pixel jumps, so the edge of a diagonal stroke
steps at every one however soft its rim. `_sub_pixel` says yes exactly when the
rim is anti-aliased, and `stroke.py` then walks dabs at real-valued centres
taken from the pointer (its module docstring has why only zoomed in). Each dab
is `core.stamp.phase_kernel` at its centre's fraction, a box one pixel wider
than the anti-aliased one, and `_stamp_fine` accumulates it exactly as `_stamp` does a
whole-pixel one, into the same coverage buffer and the same per-tile flush.
Hardness, an indexed stipple, a blend mode and a selection all apply
unchanged; a mid-stroke change to a size or tip with no anti-aliased rim paints
that segment the whole-pixel way.

**Smoothing brings that to every zoom.** At 100% the mouse reports whole
pixels, so centres walked between events still follow the staircase;
`smoothing` (screen pixels, default 4, read only while Anti-alias is in
effect) averages the event path first, which `stroke.py` describes. It is not
greyed with Anti-alias off, for the same reason Anti-alias is not greyed on a
Square tip: the strip shows what is stored and the paint path derives.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from daubed import perf_trace
from daubed.core.geometry import Rect
from daubed.core.history.scratch import TILE_SIZE
from daubed.core.layer import BlendMode, PixelKind
from daubed.core.selection import clip_coverage
from daubed.core.stamp import TIP_ROUND, aa_box_side, dab_coverage, dab_coverage_at
from daubed.tools.base import (
    BoolOption,
    ChoiceOption,
    IntOption,
    OptionState,
    ToolContext,
)
from daubed.tools.paint_blend import (
    OVERWRITE,
    PaintMode,
    blend_for_layer,
    blend_option_state,
    paint_composite,
)

# Re-exported: the Recolour and tests import it here.
from daubed.tools.paint_options import (
    INDEXED_FORCES_STIPPLE as INDEXED_FORCES_STIPPLE,
)
from daubed.tools.paint_options import (
    antialias_option,
    blend_option,
    derived_antialias,
    derived_hardness,
    edge_option,
    edge_option_state,
    hardness_option,
)
from daubed.tools.paint_options import effective_edge as _effective_edge
from daubed.tools.stroke import MAX_SIZE, MAX_SPACING, StrokeTool, tip_option

#: The smallest size the Brush offers, the Pencil's 1, a single pixel. Worth
#: having beside the Pencil for what the Pencil cannot do at one pixel: blend
#: modes, a translucent colour composited once per stroke, and the Eraser's
#: Strength. A 1x1 dab has no room for a ramp, nor a 2x2 one without
#: Anti-alias, but Hardness and Anti-alias stay editable for when they apply.
MIN_SIZE = 1

#: Widest Smoothing window offered, in screen pixels either side. Past about
#: 6 a right angle is already cut by over 2 px.
MAX_SMOOTHING = 16


class BrushTool(StrokeTool):
    """Freehand painting with a soft or stippled edge."""

    name = "brush"
    title = "Brush"
    history_description = "Brush"

    #: The right button paints the secondary value, as in the Pencil. Nothing
    #: else here changes: `_stamp` is handed the value `_paint` chose.
    wants_secondary_drag = True

    def __init__(self) -> None:
        super().__init__()
        self._coverage: np.ndarray | None = None
        #: The value the pressed button paints, latched in `on_press` for
        #: `_begin_stroke`, which is handed no modifiers to ask with.
        self._press_value = None
        #: This segment's dab squares, written by `_end_segment`. Empty
        #: between events: the flush runs inside the same `_paint`.
        self._pending: list[Rect] = []
        #: The value this segment's dabs paint, latched by `_stamp`.
        self._pending_value = None
        #: The blend mode this stroke paints with, latched in `_begin_stroke`
        #: so a mid-stroke change waits for the next stroke.
        self._stroke_mode: PaintMode | None = None

    def options_schema(self) -> tuple[IntOption | BoolOption | ChoiceOption, ...]:
        return (
            IntOption(
                name="size",
                label="Size",
                minimum=MIN_SIZE,
                maximum=MAX_SIZE,
                default=3,
                suffix=" px",
                tip="Brush width, in pixels.",
            ),
            tip_option(),
            hardness_option(75),
            antialias_option(),
            edge_option(),
            blend_option(),
            IntOption(
                name="spacing",
                label="Spacing",
                minimum=1,
                maximum=MAX_SPACING,
                default=1,
                suffix=" px",
                tip="Distance between dabs along the stroke. 1 is continuous.",
            ),
            IntOption(
                name="smoothing",
                label="Smoothing",
                minimum=0,
                maximum=MAX_SMOOTHING,
                default=4,
                suffix=" px",
                tip="Stroke smoothing: averages the stroke's path over this "
                "many screen pixels either side, so the mouse's whole-pixel "
                "steps don't show as a staircase. Needs Anti-alias. The "
                "stroke catches up with the pointer when you let go. 0 is off.",
            ),
        )

    # ------------------------------------------------------------------
    # What the document does to the options
    # ------------------------------------------------------------------

    def effective_edge(self, document) -> str:
        """`edge` as the paint path will actually use it.

        Derived rather than enforced on the way in, so the stored value keeps
        meaning what the user chose. Opening an indexed file must not silently
        rewrite a truecolour preference.
        """
        return _effective_edge(self, document)

    def option_state(self, name: str, document=None) -> OptionState:
        """Edge and Blend grey on every indexed document, whatever is stored:
        a live combo there would offer a Smooth or a Multiply that cannot
        paint. Nothing else greys: Anti-alias, Hardness and Tip show what is
        stored and the paint path derives what it uses, so Anti-alias on a
        Full round or Square tip above size 2 is live though it has no effect
        there. Edge
        stays live at every size: it still decides a pixel a feathered
        selection only partly covers."""
        if name == "blend":
            return blend_option_state(self, document)
        if name == "edge":
            return edge_option_state(self, document)
        return super().option_state(name, document)

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def _antialias(self) -> bool:
        """Whether this dab's rim carries a fraction whatever the hardness.

        A method rather than a bare `self.option("antialias")` read so a
        subclass can derive its own answer: `RecolourTool` declares the
        option and overrides this to say no on an indexed document;
        `EraserTool` declares it and inherits this as is.

        Derived here; the strip shows the stored value. At sizes 1 and 2
        every tip is the same block, so every tip takes the Round rim there. From size 3 up a Full
        round or Square tip paints with no rim, since `dab_coverage` refuses
        that combination outright (a Square's rim would be a uniform
        half-strength border and a Full round's spills past even the rim's
        wider box),
        and the strip shows the stored value. `.get`, so a subclass with no
        such option says no even without its override.
        """
        return derived_antialias(
            bool(self._options.get("antialias", False)), self._side(), self._tip()
        )

    def _hardness(self) -> int:
        """Hardness as the paint path uses it: 100 at sizes 1 and 2, where a
        dab has no edge, whatever is stored, unless anti-aliased.

        Derived here; the strip shows the stored value, which paints the same
        at sizes 1 and 2 without Anti-alias, since the kernel is 1.0 at every
        hardness there. It keeps
        an opaque Normal small-dab stroke on the disc write rather than
        allocating a whole-document coverage buffer for it. Anti-aliased,
        both read the stored value as size 3 and up do; at size 1 it has no
        ramp to apply, so it changes nothing.
        """
        return derived_hardness(self.option("hardness"), self._side(), self._antialias())

    def _stipple(self, layer) -> bool:
        """Whether a partly covered pixel on `layer` is stippled, not blended.

        A method for the same reason as `_antialias`: `_stamp` is inherited,
        and a subclass that declares no `edge` option overrides this rather
        than have the read raise on every dab.

        Asked of the *layer* rather than of a document, because a document is
        not among what a `_stamp` is handed. The two cannot disagree: pixel
        kind is uniform per document, which `Document` enforces on every
        layer it accepts. `effective_edge` asks the same question of a
        document, for the options strip's benefit.
        """
        return layer.kind is PixelKind.INDEX8 or self.option("edge") == "stipple"

    def _blend_mode(self, layer) -> PaintMode:
        """The mode a stroke on `layer` composites with.

        A method for the same reason as `_antialias`: `EraserTool` and
        `RecolourTool` inherit `_write` from here and declare no `blend`
        option, so both override this to say Normal. `CloneTool` declares
        none either and says Overwrite, which is what a copy does.
        """
        return blend_for_layer(self, layer)

    def _needs_coverage(self, layer, value) -> bool:
        """Whether painting `value` on `layer` needs the coverage buffer.

        Hardness decides (as `_hardness` derives it, so 100 at a size 1 or 2
        that is not anti-aliased),
        except that anti-aliasing, a blend mode and a translucent colour
        overrule it: 100 is the boolean-disc short-circuit,
        anything below it is a soft edge that needs the float ramp, an
        anti-aliased rim is a fraction the disc write cannot express even at
        100, and a truecolour stroke in a blend mode or with a value whose
        alpha is below 255 has to blend rather than overwrite. Overwrite is
        the exception to the last two: the disc write is Overwrite at
        coverage 1, so it keeps the short-circuit at every alpha. Consulted
        once, at the press (`_begin_stroke`); `_stamp` asks only whether the
        stroke has a buffer, so the decision holds for the whole stroke.

        `EraserTool` overrides this: on an indexed layer there is no colour to
        blend towards, so a stippled hole needs the buffer even at hardness
        100. `RecolourTool` overrides it the other way: an indexed layer never
        needs the buffer, whatever hardness is stored, nor a size-1 dab unless
        anti-aliased. `CloneTool` asks only the rim: a copy has no colour of
        its own to blend.
        """
        if self._hardness() < 100 or self._antialias():
            return True
        mode = self._stroke_mode if self._stroke_mode is not None else self._blend_mode(layer)
        # Overwrite is exactly what the disc write does, whatever the alpha.
        if mode is OVERWRITE:
            return False
        # A blend mode has to mix with the pixel under it, which the disc
        # write's overwrite cannot do even for an opaque colour.
        if mode is not BlendMode.NORMAL:
            return True
        # An index has no alpha of its own to blend by, only its palette
        # entry's, so an indexed value always keeps the disc write.
        return layer.kind is not PixelKind.INDEX8 and int(value[3]) < 255

    def on_press(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        self._press_value = ctx.value_for(modifiers)
        super().on_press(ctx, x, y, modifiers)

    def _begin_stroke(self, ctx: ToolContext) -> None:
        """One coverage buffer per stroke, and only when it is needed.

        Allocated here rather than lazily inside `_stamp` so that "one stroke,
        one buffer" is true by construction; at hardness 100 with an opaque
        colour nothing is allocated at all, which is half of what makes that
        path the Pencil's. Once allocated, the buffer carries every dab of the
        stroke, whatever a mid-stroke change would have chosen.
        """
        self._stroke_mode = self._blend_mode(ctx.layer)
        if not self._needs_coverage(ctx.layer, self._press_value):
            self._coverage = None
            return
        size = ctx.document.size
        self._coverage = np.zeros((size.h, size.w), dtype=np.uint8)

    def _reset(self) -> None:
        super()._reset()
        self._coverage = None
        self._press_value = None
        # `on_cancel` needs no flush of its own: nothing is pending between events.
        self._pending = []
        self._pending_value = None
        self._stroke_mode = None

    def _write(self, region, before, coverage, value, origin_x, origin_y, stipple):
        """The actual write, once the region and the coverage are known.

        Its own method rather than inline in `_end_segment`, so `EraserTool`
        can override just this: the two share everything else (the disc
        slicing, the bounds clipping, the accumulation, the per-tile flush),
        and only what a covered pixel is written *as* differs between painting
        and erasing. `RecolourTool` and `CloneTool` override it the same way.
        """
        mode = self._stroke_mode or BlendMode.NORMAL
        if stipple:
            painted = self._stipple_mask(coverage, origin_x, origin_y)
            region[:] = before
            # A stippled truecolour pixel gets what the smooth path writes at
            # coverage 1; the raw write is exactly that for Overwrite and opaque Normal.
            if before.ndim == 3 and not (
                mode is OVERWRITE
                or (mode is BlendMode.NORMAL and int(value[3]) == 255)
            ):
                region[painted] = paint_composite(before, value, painted, mode)[painted]
            else:
                region[painted] = value
        else:
            region[:] = paint_composite(before, value, coverage, mode)

    def _sub_pixel(self) -> bool:
        """Dabs may sit between pixels exactly when the rim is anti-aliased:
        only a kernel with a fractional rim has anything to gain from a
        fractional centre, and `dab_coverage_phases` exists only for it."""
        return self._antialias()

    def _smoothing_px(self) -> float:
        """The Smoothing window in screen pixels while Anti-alias is in
        effect, else 0. `.get` rather than `option()`, for the reason
        `_antialias` gives: a subclass with its own schema inherits this."""
        if not self._antialias():
            return 0
        return max(0, int(self._options.get("smoothing", 0)))

    def _fine_kernels(self, side: int):
        return partial(dab_coverage_at, side, self._hardness())

    def _stamp_fine(self, layer, kernel, left, top, size, value, selection):
        """Accumulate one between-pixels dab, its `(side + 3)`-square
        `kernel` placed at `(left, top)`, exactly as `_stamp` accumulates a
        whole-pixel one. Called from the fine loop alone, never through
        `_stamp_copy` or `_stamp`, so no override of those changes signature.
        An anti-aliased dab always takes the coverage path, so there is no
        disc write to fall back to."""
        height, width = kernel.shape
        # The fine loop's dab, which never passes `_stamp_copy`'s hook.
        with perf_trace.sub_phase("tool", "stamp"):
            return self._accumulate(
                kernel, self._clipped_box(left, top, width, height, size), value, selection
            )

    def _stamp(self, layer, x, y, size, value, selection=None, *, side):
        # A stroke with a buffer keeps it: a disc-written pixel is invisible to
        # it, so the next overlapping flush would rewrite it from `before`.
        if self._coverage is None or self._scratch is None:
            return super()._stamp(layer, x, y, size, value, selection, side=side)

        antialias = self._antialias()
        # A size-2 rim is the Round one whatever the tip: all three are the same 2x2.
        tip = TIP_ROUND if antialias else self._tip()
        kernel = dab_coverage(side, self._hardness(), antialias, tip)
        # The kernel's own box, wider than `side` when anti-aliased; same parity, same anchor.
        return self._accumulate(
            kernel, self._clipped_rect(kernel.shape[0], x, y, size), value, selection
        )

    def _box_side(self, side: int) -> int:
        """`aa_box_side(side)` while the rim is anti-aliased, else `side`."""
        return aa_box_side(side) if self._antialias() else side

    def _coverage_buffer(self) -> np.ndarray:
        """The buffer `_accumulate` folds a dab into: the stroke's one buffer
        here. `CloneTool` keeps one per mirror orientation and picks it."""
        return self._coverage

    def _accumulate(self, kernel, clipped, value, selection):
        """Fold `kernel`, whose box `clipped` describes, into the stroke's
        coverage and queue its square for `_end_segment`. Returns the
        clipped bounds, or None when nothing was painted."""
        if clipped is None:
            return None
        left, top, c_left, c_top, c_right, c_bottom = clipped
        window = kernel[
            c_top - top : c_bottom - top + 1,
            c_left - left : c_right - left + 1,
        ]
        if not window.any():
            # The bounding box clipped back into the document but the dab did
            # not, so nothing is painted. This must not widen the
            # invalidation rect either.
            return None

        region_rect = Rect(
            c_left, c_top, c_right - c_left + 1, c_bottom - c_top + 1
        )
        window = clip_coverage(window, selection, region_rect)
        if window is None:
            return None  # the whole dab fell outside the selection

        # Accumulate by maximum, in the dab's own rect. The union of a
        # segment's dabs is what gets invalidated, but recompositing the union
        # per dab would turn one fast diagonal drag into a near-full recompute
        # on every mouse-move.
        # `np.clip(window, 0.0, 1.0)` to the bit, without its Python wrapper,
        # which cost a fifth of a small dab.
        dab = np.rint(np.minimum(np.maximum(window, 0.0), 1.0) * 255.0).astype(np.uint8)
        accumulated = self._coverage_buffer()[region_rect.slices()]
        np.maximum(accumulated, dab, out=accumulated)

        # Written by `_end_segment`, once per tile rather than once per dab.
        # `value` cannot change within a segment: `_paint` reads it once.
        self._pending.append(region_rect)
        self._pending_value = value
        return c_left, c_top, c_right, c_bottom

    def _end_segment(self, layer) -> None:
        """Write this segment's dab squares, one recompute per tile they reach.

        Grouped on the grid `open_scratch` gives a `TileScratch`, which is what
        makes reading `before` over a tile's bounding box safe: that box can
        hold pixels no square covers, but never leaves a tile `note()` captured
        whole. Only the union of the squares is written, never the whole box.
        """
        pending = self._pending
        if not pending:
            return
        self._pending = []
        value = self._pending_value
        stipple = self._stipple(layer)
        ts = TILE_SIZE

        # Each square cut into the tiles it overlaps, as (x0, y0, x1, y1).
        tiles: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
        for rect in pending:
            right, bottom = rect.right, rect.bottom
            for row in range(rect.y // ts, (bottom - 1) // ts + 1):
                ty = row * ts
                y0, y1 = max(rect.y, ty), min(bottom, ty + ts)
                for col in range(rect.x // ts, (right - 1) // ts + 1):
                    tx = col * ts
                    part = (max(rect.x, tx), y0, min(right, tx + ts), y1)
                    tiles.setdefault((row, col), []).append(part)

        for parts in tiles.values():
            sx0 = min(part[0] for part in parts)
            sy0 = min(part[1] for part in parts)
            sx1 = max(part[2] for part in parts)
            sy1 = max(part[3] for part in parts)
            sub = Rect(sx0, sy0, sx1 - sx0, sy1 - sy0)
            mask = np.zeros((sub.h, sub.w), dtype=bool)
            for x0, y0, x1, y1 in parts:
                mask[y0 - sy0 : y1 - sy0, x0 - sx0 : x1 - sx0] = True

            before = self._scratch.window(sub)
            coverage = self._coverage[sub.slices()].astype(np.float32) / 255.0
            out = np.empty_like(before)
            self._write(out, before, coverage, value, sx0, sy0, stipple)
            region = layer.pixels[sub.slices()]
            where = mask if region.ndim == 2 else mask[:, :, None]
            np.copyto(region, out, where=where)
