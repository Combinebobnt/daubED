"""Recolour tool: a dab of any tip that only writes where the pixel under it
already matches a reference value.

**The whole tool is a `Selection`.** The pixels matching the reference are
found once, at press, wrapped in a `Selection` and intersected with the
document's own; the inherited `BrushTool._stamp` then clips every dab through
it exactly as it clips through a user's selection. A hard dab takes
`StrokeTool`'s boolean disc write and a soft one the Brush's coverage path
through `clip_coverage`, so the disc slicing, the bounds clipping and the
write are the bases' own instructions, not a second copy that could disagree
about an edge. Under a feathered selection the clip carries that selection's
coverage wherever the match holds, so a dab blends at the soft edge through
the same seam.

**At tolerance 0, the default, an indexed document is index-in, index-out**,
with no colour comparison anywhere: the match relation is then the fill's
equality (`fill.matching_value` with an exact spec), which compares indices,
so a palette with duplicate colours cannot make it recolour an index that
merely looks the same. Above 0 % colours are compared, between palette
entries on an indexed document as the fill and the wand do, always measured
from the reference and never from neighbour to neighbour. Under Flatten the
write is still the paint value over whatever matched, so no index is ever
chosen from a colour and nothing is requantised; Keep (below) is the one
exception. The tolerance group (Tolerance, and the
per-channel switch and limits behind its button) is the fill's
`TolerantMatch`, so a percentage means the same here as there.

**The reference is either the pixel clicked at press or the secondary
colour.** In Secondary-colour mode it is deliberately the *other* value from
the one being painted: a right-drag paints the secondary value, so a reference
fixed at the secondary value would make every right-drag a no-op. Taking the
opposite one means left-drag swaps secondary for primary and right-drag swaps
primary for secondary, the same swap-on-right-button every paint tool here has.

**Shading is Flatten or Keep.** Flatten, the default, paints the one paint
value over every matched pixel. Keep moves each matched pixel by the
difference between the reference and the paint value (`core.colour_shift`),
keeping its alpha, so a shaded band keeps its shading in the new colour. The
shift is computed from the stroke's press-time scratch, never the live layer,
so a pixel under two overlapping dabs (or a dab and its mirror twin) moves
once: a hard dab gets its per-pixel source through `_dab_source`, a soft one
blends towards the shifted colour in `_write`. On an indexed document the
shift is a palette lookup table built once at press, which picks the nearest
same-alpha entry for each shifted colour; at tolerance 0 only the reference
matches and it maps to the paint index (when the two share an alpha), so
Keep is then index-in, index-out.
Shift from picks what the shift is measured from: the reference (above), or
the weighted average of the stroke's whole match (every matching pixel under
Global or a Shift-held press, the flooded union under Contiguous), so the
band's average lands on the paint colour wherever the click fell. That table
forces no index onto the paint one; at an exact match the two agree.
A stroke whose reference or paint value is fully transparent paints as
Flatten, since an invisible colour has no shading to keep. Whether a stroke
keeps shading, and its transfer, are latched at press with the paint value:
changing either mid-stroke changes nothing in a Keep stroke.

**The match is computed once and never refreshed.** A stroke only ever moves
pixels from a matching value to the paint value (under Keep, to a value
computed from the pixel as it was at press), and rewriting an already
recoloured pixel with the same value is idempotent, so the cached mask paints
exactly what a per-dab recomputation would. Each dab then costs a small
unpack of the packed selection rather than a whole-layer comparison. The one
visible consequence: changing the primary colour mid-stroke after the press
found nothing to change leaves the rest of that stroke inert.

**Flood is Global or Contiguous.** Global, the default, recolours every
matching pixel the stroke passes over, which is what this tool always did.
Contiguous keeps only the matching region connected to the press point,
flooded after the selection has narrowed the match, so a press outside the
selection floods nothing. Under mirror painting it floods from the press point
and from each of its mirror images, against the one reference taken at the
press, and every copy of the dab clips through the union of those regions, so
a twin starting on a different value floods nothing. Under tiling the seeds are
every copy on the image, and a flood crosses an edge tiling glues, so a region
running over the seam recolours on both sides; a press off the image on a
glued axis takes its reference from the pixel it wraps to. Secondary-colour mode
forces Global, since there is no clicked pixel to flood from; the paint path
derives that rather than writing it back, and the strip keeps Flood live
showing the stored value, so a Contiguous set there applies once Reference
moves away. Shift held at the press forces Global for one
stroke: the clip is the whole selected match, still painted only under the
dabs, and letting go of Shift mid-stroke changes nothing, since the clip was
built at the press. `effective_flood` leaves the modifier out, because the
modifier is a fact about one press and not a setting.

**Hardness softens the rim on truecolour documents only.** On an indexed one
a soft edge would have to stipple, which gives a dithered half-swap at the rim
rather than the clean replacement this tool exists for, so the option greys
out reading 100 there. At size 1 it has no visible effect, and at size 2 it
works only with Anti-alias on, but it stays editable on a truecolour document.
As with the Brush, a translucent paint value blends over the matched pixels
even at hardness 100, on a truecolour document at size 2 or more; at size 1 it
replaces them outright unless anti-aliased, which costs no whole-document
buffer for one pixel.
Under Keep the paint value's alpha is ignored (each pixel keeps its own), so
only hardness below 100 or Anti-alias takes the buffer.

**Anti-alias is the Brush's own option, with the Brush's derivation**
(`BrushTool._antialias`): a soft rim whatever the hardness, the Round tip only
from size 3, every tip at sizes 1 and 2, and it takes the buffer at every size.
On truecolour documents only: an indexed one greys it reading off, for the
reason Hardness greys there. That is decided at the press, before
`_begin_stroke`, because `stroke.py` asks `_sub_pixel` whether to go between
pixels before the stroke opens, and a between-pixels dab on an indexed layer
would find no buffer to accumulate into. The rim lands only on matched pixels,
since the clip spans the rim's wider box: Anti-alias softens the dab's edge,
never the edge of the match. Zoomed to 400% or more its dabs sit between
pixels through `_stamp_fine`, which has to substitute the clip exactly as
`_stamp` does, or the fine dabs would paint every pixel under them.
"""

from __future__ import annotations

import numpy as np

from daubed.core.colour_shift import (
    delta_to,
    indexed_mean_rgb,
    rgb_delta,
    shift_lut,
    shift_lut_by_delta,
    shift_truecolour,
    weighted_mean_rgb,
)
from daubed.core.geometry import Point, symmetry_copies
from daubed.core.layer import BlendMode, PixelKind
from daubed.core.selection import Selection
from daubed.tools.base import (
    MOD_SECONDARY,
    MOD_SHIFT,
    ChoiceOption,
    IntOption,
    OptionState,
    ToolContext,
    ToolOption,
)
from daubed.tools.brush import INDEXED_FORCES_STIPPLE, BrushTool
from daubed.tools.fill import (
    ALPHA_MODE_OPTION,
    ALPHA_MODE_SCHEMA,
    TolerantMatch,
    flood_from_seeds,
    matching_value,
    writes_anything,
)
from daubed.tools.paint_options import (
    PAINT_ANTIALIAS_TIP,
    antialias_option,
    hardness_option,
)
from daubed.tools.select import MATCH_CONTIGUOUS, MATCH_GLOBAL
from daubed.tools.stroke import MAX_SIZE, MAX_SPACING, tip_option

#: The reference is the pixel under the press.
SAMPLING_ONCE = "once"

#: The reference is whichever of the two colours is not being painted.
SAMPLING_SECONDARY = "secondary"

SAMPLING_CHOICES = (
    (SAMPLING_ONCE, "Clicked pixel"),
    (SAMPLING_SECONDARY, "Secondary colour"),
)

#: The wand's values, in the other order: Global is what Recolour always did.
FLOOD_CHOICES = (
    (MATCH_GLOBAL, "Global"),
    (MATCH_CONTIGUOUS, "Contiguous"),
)

FLOOD_TIP = (
    "Global recolours every matching pixel the stroke passes over. Contiguous "
    "recolours only the matching region touching the first click; with "
    "Reference on Secondary colour it works as Global. Hold Shift "
    "as you start a stroke for Global on that stroke only."
)

#: Every matched pixel becomes the drawing colour.
SHADING_FLATTEN = "flatten"

#: Every matched pixel moves by one difference: from the reference, or from
#: the matched average (Shift from), to the drawing colour.
SHADING_KEEP = "keep"

SHADING_CHOICES = (
    (SHADING_FLATTEN, "Flatten"),
    (SHADING_KEEP, "Keep"),
)

SHADING_TIP = (
    "Flatten paints the drawing colour over every matched pixel. Keep moves "
    "each matched pixel by the difference between the colour being replaced "
    "(or the matched average, set by Shift from) and the drawing colour, so "
    "lighter and darker shades stay lighter and darker. Keep leaves each "
    "pixel's transparency as it was."
)

#: Keep's shift is measured from the reference colour.
SHIFT_FROM_REFERENCE = "reference"

#: Keep's shift is measured from the average of every pixel the stroke can recolour.
SHIFT_FROM_AVERAGE = "average"

SHIFT_FROM_CHOICES = (
    (SHIFT_FROM_REFERENCE, "Reference"),
    (SHIFT_FROM_AVERAGE, "Matched average"),
)

SHIFT_FROM_TIP = (
    "Used by Shading: Keep. Reference moves the colour being replaced onto the "
    "drawing colour, and every other matched shade by the same amount. Matched "
    "average moves the average of all the pixels this stroke can recolour "
    "(every match under Global, the touched patch under Contiguous) onto the "
    "drawing colour instead, so it does not matter which shade you start on. "
    "With an exact match (Tolerance 0) the two are the same, since every match "
    "is the colour being replaced. Each stroke measures the average afresh."
)

#: Recolour's addition to the shared Tolerance tip. The shared tip measures
#: from "the one you click", which Secondary-colour mode replaces.
RECOLOUR_WRITES_NOTE = (
    "With Shading on Flatten, Recolour paints the drawing colour over whatever "
    "it matches, so on an indexed image no index is ever picked from a colour; "
    "on Keep, there, a matched colour moves to the nearest palette entry of the "
    "same transparency. With Reference set to Secondary colour, the "
    "distance is from that colour instead."
)

RECOLOUR_ANTIALIAS_TIP = PAINT_ANTIALIAS_TIP + " On an indexed image Recolour always swaps hard."


class RecolourTool(TolerantMatch, BrushTool):
    """Swap the reference value for the paint value under the dab.

    The tolerance group (its options and `match_spec`) is
    `TolerantMatch`'s, shared with the fill and the wand.
    """

    name = "recolour"
    title = "Recolour"
    history_description = "Recolour"

    #: The right button paints the secondary value, and in Secondary-colour
    #: mode also swaps which value is the reference.
    wants_secondary_drag = True

    def __init__(self) -> None:
        super().__init__()
        self._press: tuple[int, int, int] | None = None
        # None means "this stroke paints nothing", the inverse of a None
        # selection everywhere else, which means "no clipping needed".
        self._clip: Selection | None = None
        # Keep shading, latched at the press: the indexed table or the
        # truecolour delta, whichever the layer needs.
        self._keep = False
        self._lut: np.ndarray | None = None
        self._delta: np.ndarray | None = None
        # Whether this stroke's document is indexed, latched before `stroke.py`
        # asks `_sub_pixel` at the press. False outside a stroke.
        self._indexed = False

    def options_schema(self) -> tuple[ToolOption, ...]:
        # The fill's and the wand's order at the tail: Alpha mode, then the group.
        return (
            ChoiceOption(
                name="sampling",
                label="Reference",
                choices=SAMPLING_CHOICES,
                default=SAMPLING_ONCE,
                tip="Which colour gets replaced: the one under the first click, "
                "or the colour not being painted.",
            ),
            ChoiceOption(
                name="shading",
                label="Shading",
                choices=SHADING_CHOICES,
                default=SHADING_FLATTEN,
                tip=SHADING_TIP,
            ),
            ChoiceOption(
                name="shift_from",
                label="Shift from",
                choices=SHIFT_FROM_CHOICES,
                default=SHIFT_FROM_REFERENCE,
                tip=SHIFT_FROM_TIP,
            ),
            ChoiceOption(
                name="flood",
                label="Flood",
                choices=FLOOD_CHOICES,
                default=MATCH_GLOBAL,
                tip=FLOOD_TIP,
            ),
            IntOption(
                name="size",
                label="Size",
                minimum=1,
                maximum=MAX_SIZE,
                default=1,
                suffix=" px",
                tip="Brush width, in pixels. 1 recolours a single pixel.",
            ),
            tip_option(),
            hardness_option(100),
            antialias_option(tip=RECOLOUR_ANTIALIAS_TIP),
            IntOption(
                name="spacing",
                label="Spacing",
                minimum=1,
                maximum=MAX_SPACING,
                default=1,
                suffix=" px",
                tip="Distance between dabs along the stroke. 1 is continuous.",
            ),
            ALPHA_MODE_SCHEMA,
            *self.tolerance_options("recoloured", RECOLOUR_WRITES_NOTE),
        )

    # ------------------------------------------------------------------
    # What the reference mode does to the options
    # ------------------------------------------------------------------

    def effective_flood(self) -> str:
        """`flood` as the paint path will actually use it.

        Derived rather than written back, so switching Reference to Secondary
        colour and back restores the user's Contiguous instead of losing it.
        The paint path's answer only: the strip shows the stored value.
        """
        if self.option("sampling") == SAMPLING_SECONDARY:
            return MATCH_GLOBAL
        return self.option("flood")

    def _indexed_reason(self, document) -> str:
        """Only an indexed document prevents Hardness and Anti-alias from applying."""
        if document is not None and document.kind is PixelKind.INDEX8:
            return INDEXED_FORCES_STIPPLE
        return ""

    def effective_hardness(self, document) -> int:
        """`hardness` as the options strip should show it.

        The paint path asks `_needs_coverage` instead, of the layer, since a
        `_stamp` is handed no document. The two cannot disagree about the
        kind: pixel kind is uniform per document.
        """
        if self._indexed_reason(document):
            return 100
        return int(self.option("hardness"))

    def option_state(self, name: str, document=None) -> OptionState:
        """Hardness greys reading 100, and Anti-alias reading off, on an
        indexed document; the stored values are kept. Flood stays live
        showing the stored value under Secondary colour, where the paint
        path works as Global (`effective_flood`)."""
        if name == "hardness":
            reason = self._indexed_reason(document)
            return OptionState(
                enabled=not reason,
                value=self.effective_hardness(document),
                reason=reason,
            )
        if name == "antialias":
            reason = self._indexed_reason(document)
            return OptionState(
                enabled=not reason,
                value=False if reason else bool(self.option("antialias")),
                reason=reason,
            )
        return super().option_state(name, document)

    # ------------------------------------------------------------------
    # Pointer handling
    # ------------------------------------------------------------------

    def on_press(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        # `_begin_stroke` is handed neither the point nor the button, and the
        # reference depends on both.
        self._press = (x, y, modifiers)
        # Before `super().on_press`, which asks `_sub_pixel` before `_begin_stroke`.
        self._indexed = ctx.document is not None and ctx.document.kind is PixelKind.INDEX8
        super().on_press(ctx, x, y, modifiers)
        if self._layer is None:
            # Refused without `_reset`; a stale True would narrow `reach()`.
            self._indexed = False

    def _reset(self) -> None:
        super()._reset()
        self._indexed = False
        self._press = None
        self._clip = None
        self._keep = False
        self._lut = None
        self._delta = None

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def _begin_stroke(self, ctx: ToolContext) -> None:
        self._clip = None
        # Set here rather than trusted from `_reset`: every early return below
        # paints nothing, so none of them needs a buffer.
        self._coverage = None
        self._keep = False
        self._lut = None
        self._delta = None
        layer = self._layer
        if layer is None or self._press is None:
            return
        x, y, modifiers = self._press
        document = ctx.document

        if self.option("sampling") == SAMPLING_SECONDARY:
            reference = ctx.value_for(modifiers ^ MOD_SECONDARY)
        else:
            # Off the image on a glued axis a press still lands on the
            # lattice, so its reference is the pixel it wraps to.
            wrap_x, wrap_y = self._glued
            size = document.size
            sx = x % size.w if wrap_x else x
            sy = y % size.h if wrap_y else y
            if not document.rect.contains(Point(sx, sy)):
                return  # the overscroll margin has no pixel to take a reference from
            # Copied: on a truecolour layer this is a view the stroke overwrites.
            reference = layer.pixels[sy, sx].copy()

        match = matching_value(
            layer,
            reference,
            document.palette,
            alpha_mode=self.option(ALPHA_MODE_OPTION),
            spec=self.match_spec(),
        )
        # Narrowed first, so a difference only outside the selection is still a no-op.
        selection = document.selection
        coverage = None
        if selection is not None and selection.coverage is not None:
            coverage = selection.coverage_window(document.rect)
            match = match & (coverage > 0)
        elif selection is not None:
            match = match & selection.to_mask(document.size)
        # After the selection, as in the fill: a seed outside it floods nothing.
        # Shift at the press skips the flood for this stroke, the option untouched.
        if self.effective_flood() == MATCH_CONTIGUOUS and not modifiers & MOD_SHIFT:
            match = self._flood_from_seeds(match, x, y, document.size)
            if match is None:
                return
        self._latch_shading(document, reference, match, coverage)
        if self._keep:
            if not self._keep_writes_anything(layer, match):
                return
        # Against the mask rather than the two values: in Premultiplied mode a
        # match widens to every fully transparent index, so equal values can
        # still change pixels.
        elif not writes_anything(layer, match, ctx.value_for(modifiers)):
            return
        if coverage is None:
            self._clip = Selection.from_mask(document.rect, match)
        else:
            gated = np.where(match, coverage, np.uint8(0))
            self._clip = Selection.from_coverage(document.rect, gated)
        # The Brush's buffer, allocated only for a stroke that can paint.
        super()._begin_stroke(ctx)

    def _latch_shading(self, document, reference, match, coverage) -> None:
        """Decide whether this stroke keeps shading, and build its transfer.

        Keep needs both ends visible: an invisible colour has no shading to
        keep, and since Keep keeps each pixel's alpha, a transparent reference
        would make the stroke a silent no-op where Flatten paints. Under
        Matched average the shift is measured from the mean of `match`
        (weighted by `coverage` when feathered) rather than from `reference`;
        with no visible pixel in it the transfer is the identity.
        """
        if self.option("shading") != SHADING_KEEP:
            return
        paint = self._press_value
        average = self.option("shift_from") == SHIFT_FROM_AVERAGE
        layer = self._layer
        weights = None if coverage is None or not average else coverage[match]
        if document.kind is PixelKind.INDEX8:
            entries = document.palette.entries
            reference, paint = int(reference), int(paint)
            # An index past a short palette's end reads as transparent, as the match does.
            if max(reference, paint) >= len(entries):
                return
            if entries[reference, 3] == 0 or entries[paint, 3] == 0:
                return
            if not average:
                self._lut = shift_lut(document.palette, reference, paint)
            else:
                mean = indexed_mean_rgb(layer.pixels[match], document.palette, weights)
                if mean is None:
                    # Identity for clarity: only alpha-0 pixels matched, and those never move.
                    self._lut = np.arange(256, dtype=np.uint8)
                else:
                    delta = delta_to(mean, entries[paint])
                    self._lut = shift_lut_by_delta(document.palette, delta, paint)
        else:
            if int(reference[3]) == 0 or int(paint[3]) == 0:
                return
            if not average:
                self._delta = rgb_delta(reference, paint)
            else:
                mean = weighted_mean_rgb(layer.pixels[match], weights)
                if mean is None:
                    self._delta = np.zeros(3, dtype=np.int16)
                else:
                    self._delta = delta_to(mean, paint)
        self._keep = True

    def _keep_writes_anything(self, layer, match) -> bool:
        """Whether a Keep stroke over `match` would change any pixel."""
        existing = layer.pixels[match]
        if layer.kind is PixelKind.INDEX8:
            return bool((self._lut[existing] != existing).any())
        shifted = shift_truecolour(existing[None], self._delta)[0]
        return bool((shifted != existing).any())

    def _flood_from_seeds(self, match, x: int, y: int, size) -> np.ndarray | None:
        """The union of the regions of `match` connected to (x, y) and to each
        of its copies under the stroke's symmetry, or None if empty.

        One union clips every copy, rather than one region per copy, because
        `symmetry_copies` drops a copy landing on its own original, and a clip
        per copy would then lose the mirrored half of a dab on the centre line.
        A seed off the image floods nothing, so a press off it seeds from its
        wrapped copies alone; the flood crosses an edge only where it is glued.
        The loop is `fill.flood_from_seeds`, which the Fill's mirror seeds share.
        """
        wrap_x, wrap_y = self._glued
        seeds = [(copy.x, copy.y) for copy in symmetry_copies(x, y, size, self._symmetry)]
        flooded = flood_from_seeds(match, seeds, wrap_x=wrap_x, wrap_y=wrap_y)
        return None if flooded is None else flooded[0]

    def _antialias(self) -> bool:
        # An indexed stroke is always a hard swap, and has no buffer for a fine dab.
        if self._indexed:
            return False
        return super()._antialias()

    def _blend_mode(self, layer) -> BlendMode:
        # Declares no `blend` option: a recolour replaces, it does not blend.
        return BlendMode.NORMAL

    def _stipple(self, layer) -> bool:
        # An indexed dab never reaches the coverage path (`_needs_coverage`),
        # so a partly covered pixel here is always a truecolour blend.
        return False

    def _needs_coverage(self, layer, value) -> bool:
        """The Brush's condition, on a truecolour layer at size 2 or more, or
        at any size when anti-aliased.

        An anti-aliased rim, a soft dab or a translucent `value` needs the
        buffer (under Keep not the last, since Keep ignores the paint value's
        alpha), the third so that at hardness 100 a translucent colour blends
        over the matched pixels exactly as the Brush's does rather than
        replacing them. An indexed layer is always a hard swap, whatever
        hardness or Anti-alias is stored: a soft rim there would have to
        stipple, a dithered half-swap rather than the clean replacement, and
        an index has no alpha of its own to blend by. Unless anti-aliased, a
        stroke that starts at size 1 keeps the disc write, translucent value
        included, since a single pixel would cost a whole-document buffer; a
        stroke that already has a buffer keeps it at size 1, translucent
        value included.

        **Size 1 only, not the `<= 2` at which `_hardness` reads 100.** At
        size 2 the effective hardness is 100 but a translucent colour still
        blends, as the Brush's does there; moved to `<= 2` this would make a
        translucent Recolour replace at size 2 while the Brush blends.
        """
        if layer.kind is PixelKind.INDEX8:
            return False
        if self._antialias():
            # Before the size-1 carve-out: a size-1 rim is a soft line a pixel wide.
            return True
        if self._side() == 1:
            return False
        if self._keep:
            # Keep keeps each pixel's alpha, so the paint's has nothing to blend.
            return self._hardness() < 100
        return self._hardness() < 100 or int(value[3]) < 255

    def _dab_source(self, layer, rect, value):
        """Under Keep, each pixel shifted from the stroke's original ones, so
        a pixel under two overlapping dabs is shifted once."""
        if not self._keep:
            return value
        before = self._before_window(layer, rect)
        if layer.kind is PixelKind.INDEX8:
            return self._lut[before]
        return shift_truecolour(before, self._delta)

    def _write(self, region, before, coverage, value, origin_x, origin_y, stipple):
        """Under Keep, blend each pixel towards its own shifted colour by
        coverage, RGB only; reached only by a soft truecolour Keep stroke."""
        if not self._keep:
            super()._write(region, before, coverage, value, origin_x, origin_y, stipple)
            return
        target = shift_truecolour(before, self._delta)
        base = before[..., :3].astype(np.float32)
        step = (target[..., :3].astype(np.float32) - base) * coverage[..., None]
        region[..., :3] = np.floor(base + step + 0.5).astype(np.uint8)
        region[..., 3] = before[..., 3]

    def _stamp(self, layer, x, y, size, value, selection=None, *, side):
        # A None clip means nothing matched, not "unclipped": passing it
        # through would paint the whole dab.
        if self._clip is None:
            return None
        return super()._stamp(layer, x, y, size, value, self._clip, side=side)

    def _stamp_fine(self, layer, kernel, left, top, size, value, selection):
        # The between-pixels dab, `_stamp`'s twin: it clips through the match too.
        if self._clip is None:
            return None
        return super()._stamp_fine(layer, kernel, left, top, size, value, self._clip)


__all__ = [
    "FLOOD_CHOICES",
    "FLOOD_TIP",
    "RECOLOUR_ANTIALIAS_TIP",
    "RECOLOUR_WRITES_NOTE",
    "RecolourTool",
    "SAMPLING_CHOICES",
    "SAMPLING_ONCE",
    "SAMPLING_SECONDARY",
    "SHADING_CHOICES",
    "SHADING_FLATTEN",
    "SHADING_KEEP",
    "SHADING_TIP",
    "SHIFT_FROM_AVERAGE",
    "SHIFT_FROM_CHOICES",
    "SHIFT_FROM_REFERENCE",
    "SHIFT_FROM_TIP",
]
