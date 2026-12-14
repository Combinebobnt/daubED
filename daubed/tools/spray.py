"""Spray can: a time-only airbrush, dwelling builds density.

Every other tool in `tools/` is purely event driven; this is the first to use
`Tool.tick_interval_ms`/`on_tick` (`tools/base.py`), the seam a stroke tool
needs to keep painting while the pointer is held **stationary**. `on_move`
deliberately records nothing to paint: a dab comes from a tick alone, one
density mechanism rather than two.

**Reuses `StrokeTool`'s bookkeeping, not its `_stamp`.** The scratch-note,
union-rect and touch-then-invalidate ordering (`AGENTS.md`'s hard rule on
`accounts_for=`) come for free through `_paint`; `on_press` and `on_tick` both
call it with a single point, so every tick is a pixel write that goes through
that one path rather than a second one.

**One pixel model, two threshold fields.** A coverage accumulator (uint8,
0..255, one per stroke, per document) grows every tick by
`dab_coverage(size, hardness, tip=tip) * flow/100`, saturating. Without
Anti-alias what paints is `accumulated > field`, where `field` is either the
Bayer matrix (`core.stamp.bayer_threshold`, the stipple's own thresholds,
anchored to document coordinates), or a per-stroke random field evaluated the
same way: a hash of position, not a buffer, so a repeated stroke reproduces
itself and a full-document `uint8` field is never allocated. Both fields
threshold the same accumulator into the same boolean mask; an indexed layer
writes it outright the way `BrushTool`'s stipple branch does, and a truecolour
one composites through it with `paint_blend.paint_composite`, so a partly
transparent paint colour still blends onto what is there, by the stroke's Blend
mode (`tools/paint_blend.py`).
Set to Overwrite it writes the colour as-is, alpha included, since every
painted pixel is fully covered, so a clear colour sprays holes. Without
Anti-alias the mask is binary, never a continuous ramp, which is what makes
scatter mean something on a truecolour document instead of quietly degrading
to a soft airbrush there.

**Anti-alias softens the speck, not where the dab sits.** On a truecolour
layer each pixel fades in over a band of accumulated coverage centred on its
own threshold (`soft_threshold`) instead of switching on at it. The band is
narrower than the threshold field's 0..1 spread, so at any dwell some pixels
are still untouched and some full: it still scatters, and only the specks
between them carry a fraction. It tapers at both ends, which keeps the mean
strength equal to the coverage, so Flow and Hardness mean what they did. A
sub-pixel dab centre, the Brush's answer, would change nothing here: a
dwelled footprint's edge is a density gradient, not a line.

**The kernel is a rate, so Anti-alias adds a ceiling.** Coverage saturates to
255 everywhere the kernel reaches, given time. On the Round tip the rate
kernel is the Brush's anti-aliased one, whose box is a ring wider, and that
ring would saturate solid too, widening a long dwell by two pixels. So a
second per-stroke buffer accumulates the Brush's hardness-100 anti-aliased
disc by maximum, through the same selection clip, and a pixel's strength is
capped by it: a long dwell settles into the Brush's soft rim, and a feathered
pixel at its feather. Other tips have no anti-aliased rim and cap at their
own mask. An indexed layer has no partial strength, so there the cap alone
applies, dithered through the scatter field.

**A tick adds at least one unit wherever the kernel is nonzero.** Rounded
alone, a faint rim's increment can round to zero, and a ring that adds nothing
per tick never paints however long the button is held: at the default hardness
40 and flow 10 the smoothstep rim loses its outer ring from size 38 up. The
floor applies only where the window is nonzero, so it never paints outside the
dab or the selection, and flow cannot be zero, so it never paints at no flow.

**The seed comes from the press point**, set on the first dab a stroke
paints rather than in `_begin_stroke`, which has no coordinates to give it.
Reproducible given the same event sequence; a dwell tool's tick count depends
on the wall clock regardless, so reproducing a hand-drawn stroke exactly was
never on offer either way.
"""

from __future__ import annotations

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.layer import BlendMode, PixelKind
from daubed.core.noise import position_hash
from daubed.core.selection import clip_coverage
from daubed.core.stamp import TIP_ROUND, aa_box_side, bayer_threshold, dab_coverage, dab_mask
from daubed.tools.base import BoolOption, ChoiceOption, IntOption, OptionState, ToolContext
from daubed.tools.paint_blend import (
    PaintMode,
    blend_for_layer,
    blend_option_state,
    paint_composite,
)
from daubed.tools.paint_options import (
    antialias_option,
    blend_option,
    derived_antialias,
    hardness_option,
)
from daubed.tools.stroke import MAX_SIZE, StrokeTool, tip_option

SPRAY_ANTIALIAS_TIP = (
    "Soften the specks and the rim. An indexed image dithers the rim only. "
    "Off by default: hard specks are the classic spray."
)

#: The full width, in coverage, of the band a speck fades in over with
#: Anti-alias on. Picked from a render at 0.35, 0.5 and 0.75: 0.35 barely
#: differs from hard specks, and 0.75 starts to read as grey noise.
SOFT_BAND = 0.5

#: Milliseconds between ticks: 25Hz. Not an option: `flow` is what the user
#: turns to change how fast density builds; the rate a tick fires at is not a
#: dial the density model depends on.
SPRAY_TICK_MS = 40

SCATTER_CHOICES = (("random", "Random"), ("bayer", "Bayer"))


class SprayTool(StrokeTool):
    """Dwell to build density. Time-only: `on_move` paints nothing."""

    name = "spray"
    title = "Spray"
    history_description = "Spray"
    wants_secondary_drag = True
    tick_interval_ms = SPRAY_TICK_MS

    def __init__(self) -> None:
        super().__init__()
        self._coverage: np.ndarray | None = None
        self._seed: int | None = None
        #: Latched per stroke, as the Brush's is.
        self._stroke_mode: PaintMode = BlendMode.NORMAL
        #: Anti-alias latched per stroke, and the strength each pixel may
        #: reach (uint8, per document), allocated only when it is on.
        self._stroke_aa = False
        self._ceiling: np.ndarray | None = None

    def options_schema(self) -> tuple[IntOption | ChoiceOption | BoolOption, ...]:
        return (
            IntOption(
                name="size",
                label="Size",
                minimum=3,
                maximum=MAX_SIZE,
                default=13,
                suffix=" px",
                tip="Spray width, in pixels.",
            ),
            tip_option(),
            hardness_option(40),
            antialias_option(tip=SPRAY_ANTIALIAS_TIP),
            IntOption(
                name="flow",
                label="Flow",
                minimum=1,
                maximum=100,
                default=10,
                suffix=" %",
                tip="Coverage added per tick. Dwelling builds density; this "
                "is how fast.",
            ),
            ChoiceOption(
                name="scatter",
                label="Scatter",
                choices=SCATTER_CHOICES,
                default="random",
                tip="The pattern a partly covered pixel paints by.",
            ),
            blend_option(),
        )

    def option_state(self, name: str, document=None) -> OptionState:
        """Blend greys on an indexed document, as the Brush's does."""
        if name == "blend":
            return blend_option_state(self, document)
        return super().option_state(name, document)

    # ------------------------------------------------------------------
    # Pointer handling
    # ------------------------------------------------------------------

    def on_move(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        """Time-only: dwelling builds density, not travel. A tick, not this,
        is what paints."""
        self._last = (x, y)

    def on_tick(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        self._paint(ctx, [(x, y)], modifiers)

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def _spacing(self) -> int:
        """No `spacing` option to read: every call to `_paint` is already one
        tick's single point, so every one of them dabs."""
        return 1

    def _begin_stroke(self, ctx: ToolContext) -> None:
        size = ctx.document.size
        self._coverage = np.zeros((size.h, size.w), dtype=np.uint8)
        self._seed = None
        self._stroke_mode = blend_for_layer(self, ctx.layer)
        self._stroke_aa = bool(self._options.get("antialias", False))
        self._ceiling = (
            np.zeros((size.h, size.w), dtype=np.uint8) if self._stroke_aa else None
        )

    def _reset(self) -> None:
        super()._reset()
        self._coverage = None
        self._seed = None
        self._stroke_mode = BlendMode.NORMAL
        self._stroke_aa = False
        self._ceiling = None

    def _rim_aa(self) -> bool:
        """Whether a dab carries the Brush's anti-aliased rim: Anti-alias on
        (latched during a stroke, stored between strokes) and a Round tip."""
        stored = (
            self._stroke_aa
            if self._coverage is not None
            else bool(self._options.get("antialias", False))
        )
        return derived_antialias(stored, self._side(), self._tip())

    def _box_side(self, side: int) -> int:
        """`aa_box_side(side)` while the rim is anti-aliased, else `side`."""
        return aa_box_side(side) if self._rim_aa() else side

    def _stamp(self, layer, x, y, size, value, selection=None, *, side):
        if self._coverage is None or self._scratch is None:
            return None
        if self._seed is None:
            # The first dab a stroke paints is always the press point: `on_move`
            # never dabs, and `_spacing` never skips one.
            self._seed = int(x) * 374761393 ^ int(y) * 668265263

        hardness = int(self.option("hardness"))
        flow = int(self.option("flow"))
        rim = self._rim_aa()
        kernel = dab_coverage(side, hardness, rim, TIP_ROUND if rim else self._tip())
        clipped = self._clipped_rect(kernel.shape[0], x, y, size)
        if clipped is None:
            return None
        left, top, c_left, c_top, c_right, c_bottom = clipped
        cut = (
            slice(c_top - top, c_bottom - top + 1),
            slice(c_left - left, c_right - left + 1),
        )
        window = kernel[cut]
        if not window.any():
            return None

        region_rect = Rect(
            c_left, c_top, c_right - c_left + 1, c_bottom - c_top + 1
        )
        window = clip_coverage(window, selection, region_rect)
        if window is None:
            return None  # the whole dab fell outside the selection

        delta = np.rint(np.clip(window, 0.0, 1.0) * (flow / 100.0) * 255.0)
        # At least one unit per tick wherever the kernel (and the selection,
        # already applied to `window`) reaches, or a faint rim never paints.
        delta = np.where(window > 0, np.maximum(delta, 1), delta)
        accumulated = self._coverage[region_rect.slices()]
        saturated = np.clip(
            accumulated.astype(np.int32) + delta.astype(np.int32), 0, 255
        ).astype(np.uint8)
        accumulated[:] = saturated

        ceiling = None
        if self._ceiling is not None:
            cap = (
                dab_coverage(side, 100, True)
                if rim
                else dab_mask(side, self._tip()).astype(np.float32)
            )
            cap = clip_coverage(cap[cut], selection, region_rect)
            ceiling = self._ceiling[region_rect.slices()]
            if cap is not None:
                np.maximum(ceiling, np.rint(cap * 255.0).astype(np.uint8), out=ceiling)

        coverage = accumulated.astype(np.float32) / 255.0
        threshold = self._threshold(c_left, c_top, c_right, c_bottom)
        alpha = None
        if ceiling is None:
            painted = coverage > threshold
        elif layer.kind is PixelKind.INDEX8:
            # An index has no partial strength, so only the rim's ceiling
            # survives here, dithered through the same field.
            painted = coverage * (ceiling.astype(np.float32) / 255.0) > threshold
        else:
            # Rounded to whole steps of 1/255, the only fractions Overwrite
            # writes exactly.
            alpha = np.rint(soft_threshold(coverage, threshold) * ceiling) / np.float32(255.0)
            painted = alpha > 0
        if not painted.any():
            return None

        before = self._scratch.window(region_rect)
        region = layer.pixels[region_rect.slices()]
        if layer.kind is PixelKind.INDEX8:
            region[:] = before
            region[painted] = value
        else:
            # By the stroke's mode, so a translucent `value` blends unless the
            # user chose Overwrite. Without Anti-alias the binary mask is what
            # keeps the sprayed look; with it, each speck's own fraction.
            if alpha is None:
                alpha = painted.astype(np.float32)
            region[:] = paint_composite(before, value, alpha, self._stroke_mode)
        return c_left, c_top, c_right, c_bottom

    def _threshold(self, c_left, c_top, c_right, c_bottom) -> np.ndarray:
        """The scatter field's thresholds in 0..1 over the clipped window,
        looked up where the stroke's pattern puts each pixel, so every
        mirrored or tiled copy scatters exactly."""
        if self.option("scatter") == "bayer":
            return bayer_threshold(
                c_bottom - c_top + 1,
                c_right - c_left + 1,
                c_left,
                c_top,
                pattern=self._pattern,
            )
        cols = np.arange(c_left, c_right + 1, dtype=np.int64)[None, :]
        rows = np.arange(c_top, c_bottom + 1, dtype=np.int64)[:, None]
        if self._pattern is None:
            xx, yy = np.broadcast_arrays(cols, rows)
        else:
            xx, yy = self._pattern.points(cols, rows)
        return (position_hash(xx, yy, self._seed).astype(np.float32) + 0.5) / 256.0


def soft_threshold(coverage: np.ndarray, threshold: np.ndarray) -> np.ndarray:
    """Each pixel's strength in 0..1: a ramp `2h` wide centred on its
    threshold, `h = min(SOFT_BAND / 2, c, 1 - c)`, and the hard step where
    `h` is 0.

    The taper keeps the band inside 0..1, so over a uniform threshold field
    the mean strength is exactly the coverage and Flow keeps its meaning. An
    untapered band would light a quarter of the footprint at up to half
    strength on the first tick, from the one-unit floor alone. Monotone in
    coverage, so a speck never fades as the dwell goes on.
    """
    half = np.minimum(np.minimum(coverage, 1.0 - coverage), np.float32(SOFT_BAND / 2))
    step = (coverage > threshold).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        ramp = np.clip((coverage - threshold) / (2.0 * half) + 0.5, 0.0, 1.0)
    return np.where(half > 0, ramp, step).astype(np.float32)
