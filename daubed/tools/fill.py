"""Flood-fill tool, indexed and RGBA aware.

**Fully-transparent pixels all match each other, by default.** That is
Paint.NET's "premultiplied" tolerance-alpha mode, and it is the default
of a two-way `alpha_mode` option rather than a hardcoded rule: real sprite
sets hold files carrying *two* fully-transparent palette
indices, so premultiplied is what stops a fill from dying at the invisible
boundary between them while it fills a sprite's empty surround. The
alternative, "straight", requires the colour channels to match as well, so
those same two indices no longer match each other. The indexed side is where
this bites, and it consults the palette's `opaque_lut` for the same reason
compositing does: a scalar "the transparent index" cannot describe a palette
with two of them.

**`alpha_mode` only governs that widening, never the base relation**, which at
tolerance 0 is index equality on an indexed document and RGBA-tuple equality
on a truecolour one in both modes, and above 0 is the colour distance below.
One consequence worth stating once: at tolerance 0, two zero-alpha indices
that happen to be literal RGBA duplicates still match under Straight only when
they are the same index, same as any other pair of indices.

**Tolerance decides which pixels match, and nothing else.** Above 0 %
`matching_value` takes a `core.colour_match.MatchSpec` and replaces equality
with a colour distance from the clicked pixel (on an indexed document, between
palette entries), leaving the alpha-mode widening above unchanged. The fill
then writes the chosen index or colour over the region it found, so no pixel's
new value is derived from its old colour and no index is ever guessed from a
colour: nothing is requantised. That holds for every indexed fill and for
Overwrite, the Blend default; under Normal or a layer mode a truecolour fill
composites the colour over each matched pixel instead, and still requantises
nothing, since an indexed fill always overwrites. Tolerance 0 keeps
equality, so two duplicate palette entries stay apart there. Under
Premultiplied an opaque seed never floods into fully transparent pixels at
any tolerance, 100 % included; under Straight, 100 % floods everything
reachable. The tolerance group (Tolerance,
and the per-channel switch and limits behind its button) is declared here as
`TolerantMatch` and shared with the wand and Recolour, so the three cannot
drift apart on what a percentage means.

**Match is Contiguous or Global, as on the wand, and Shift at the press
forces Global.** Contiguous, the default, fills the region connected to the
click. Global fills every pixel the same matching relation accepts on the
layer, still inside the selection, with no connectivity: the reachable mask
below, written as it stands. Shift only ever widens: with Match on Global it
changes nothing. The modifier is read once and kept with the press, so every
re-tune of a Shift fill stays global after the key is let go, a Match edit
included, and Shift pressed after the click changes nothing.

**A global fill does not multiply under mirror painting or tiling.** One
whole-layer match already holds every copy a seed could reach, so there are
no seeds to enumerate and `MAX_FILL_SEEDS` does not apply to it; the toggles
change nothing about it except where an off-image press on a glued axis
takes its value, which is the wrapped pixel as for any fill.

**The region is found on a boolean array, not on the pixels.** Matching is
vectorised once over the whole layer and the span fill then walks a plain
`bool` grid, so the indexed and truecolour cases share one search rather than
one each, and the selection is folded into the same array, which is what
makes "the fill cannot escape the selection" true by construction instead of
by a check somewhere in the loop. A feathered selection folds in as
`coverage > 0`, faint tail included, and the region found is then blended
toward the fill value by that coverage, in the fill's Blend, instead of
written at full strength.

**Blend decides how the colour is written, never which pixels match.**
Overwrite, the default, is the write described above, byte for byte, so a
transparent colour still clears a region; an indexed layer always takes it.
Normal and the layer modes composite the colour once over each matched pixel
through `paint_blend.paint_composite`, at the feather's coverage where there
is one, in bands of `FILL_COMPOSITE_ROWS` rows over the matched pixels alone,
so a sparse global fill costs its matches rather than its bounding box.
A pixel left fully transparent by such a fill keeps its hidden RGB, and a
clear colour in any of those modes writes nothing at all.

**Mirror painting floods from the clicked pixel's mirror images too**, through
the same reachable mask, matched on the clicked pixel's value: a twin landing
on a matching value fills its region, one landing on another fills nothing,
since flooding the twin's own value would change a colour on the far side the
user never clicked. Recolour Contiguous seeds its flood the same way, through
the same `flood_from_seeds`. The selection is not mirrored, so a press outside
it still fills a twin inside it. The regions land as one history item, and
each region's rect is invalidated on its own rather than the gap between them.
The toggles are read at the press, and a re-tune (below) reuses them.

**Tiling floods from every copy of the press on the image** (`symmetry_copies`
at reach 0), matched on the clicked value as the twins are, and a region
crosses an edge only where tiling glues it, so one running over the seam fills
on both sides. These are Recolour Contiguous's rules. A press off the image on
a glued axis matches the pixel it wraps to; on an unglued one it fills
nothing. A press whose seeds could pass `MAX_FILL_SEEDS` refuses with the
reason, as a dab over the copy limit does, and so does a re-tune that turns a
global fill back to Contiguous there, leaving the fill as it was.

**Changing Match, Alpha mode, Tolerance, a per-channel setting, Blend or the
drawing colour after a fill redraws that fill in place**, as Paint.NET
does, and the press and every re-tune undo in one step. The press latches the
clicked pixel, the layer, the mirror setting, the selection and which button
it was: a right-button fill follows the secondary colour. The re-tune matches
on the pixels as they were before the fill, so the fill's own colour never
joins the region it is matched against, which is why the record keeps the
changed cells' pre-fill values rather than only its history item. A
colour-only or Blend-only change reuses the last flood and only rewrites,
compositing over those pre-fill pixels, never over the previous result. The
fill stays not live: the press already recorded it, so nothing is
outstanding. The window closes at the next press,
Enter, a switch away from the Fill, a document swap, or anything else recorded
in between, which is how `tools/rerun.py`'s record tells. Enter is what to
press before choosing the next fill's colour. After a save the re-tune pushes
a new step rather than rewriting the saved one, so one undo goes back to the
saved pixels and a second to before the fill.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from daubed.core.colour_match import MatchSpec
from daubed.core.geometry import (
    MAX_FILL_SEEDS,
    Point,
    Rect,
    Symmetry,
    bounding_rect_of_mask,
    symmetry_copies,
)
from daubed.core.history import commands
from daubed.core.history.item import HistoryError
from daubed.core.layer import Layer, PixelKind

# The tolerance group and the Alpha mode are declared in core, below the
# macro commands that carry them too; re-exported here under the names the
# tools have always used.
from daubed.core.match_options import (
    ALPHA_MODE_OPTION,
    ALPHA_MODE_PREMULTIPLIED,
    ALPHA_MODE_SCHEMA,
    ALPHA_MODE_STRAIGHT,
    ALPHA_TOLERANCE_OPTION,
    ALPHA_TOLERANCE_TIP,
    CHANNEL_LIMIT_OPTIONS,
    HUE_TOLERANCE_OPTION,
    HUE_TOLERANCE_TIP,
    PER_CHANNEL_OPTION,
    PER_CHANNEL_TIP,
    SATURATION_TOLERANCE_OPTION,
    SATURATION_TOLERANCE_TIP,
    TOLERANCE_GROUP,
    TOLERANCE_OPTION,
    VALUE_TOLERANCE_OPTION,
    VALUE_TOLERANCE_TIP,
    match_spec_from,
    tolerance_tip,
)
from daubed.core.match_options import tolerance_options as _tolerance_options
from daubed.core.options import OptionState
from daubed.core.region import matching_value
from daubed.core.selection import Selection, pack_mask
from daubed.core.stamp import blend_through
from daubed.tools.base import (
    MOD_SECONDARY,
    MOD_SHIFT,
    ChoiceOption,
    Tool,
    ToolContext,
    ToolOption,
)
from daubed.tools.paint_blend import (
    OVERWRITE,
    PaintMode,
    blend_for_layer,
    blend_option_state,
    paint_composite,
)
from daubed.tools.paint_options import blend_option
from daubed.tools.rerun import GestureRecord, top_item
from daubed.tools.stroke import copy_limit_refusal


class TolerantMatch:
    """The tolerance group's behaviour, for a tool whose schema carries
    `tolerance_options`.

    Mixed in ahead of the tool's base class. Each tool keeps its own stored
    values: these are ordinary per-tool options, unlike the selection tools'
    combine mode.
    """

    @staticmethod
    def tolerance_options(verb: str, note: str = "") -> tuple[ToolOption, ...]:
        """The six options as a tuple, for the tail of `options_schema`:
        `core.match_options.tolerance_options`, which the macro selection
        commands declare theirs from too."""
        return _tolerance_options(verb, note)

    def match_spec(self) -> MatchSpec:
        """The tolerance options as the matcher reads them, through the same
        `match_spec_from` a macro step's values go through. All six stay live
        in the strip; the half not read has no effect."""
        return match_spec_from(
            {
                name: self.option(name)
                for name in (TOLERANCE_OPTION, PER_CHANNEL_OPTION, *CHANNEL_LIMIT_OPTIONS)
            }
        )


def matching_pixels(
    layer: Layer,
    x: int,
    y: int,
    palette,
    alpha_mode: str = ALPHA_MODE_PREMULTIPLIED,
    spec: MatchSpec | None = None,
) -> np.ndarray:
    """Every pixel of `layer` that counts as the same value as the one at (x, y).

    Under `ALPHA_MODE_PREMULTIPLIED`, the default, fully transparent pixels
    all match each other. Under `ALPHA_MODE_STRAIGHT` they do not: only pixels
    equal to the seed (by index on an indexed layer, by RGBA tuple otherwise)
    match, transparent or not. See the module docstring for why premultiplied
    is the default rather than the only behaviour. `spec` widens "equal" to
    "within tolerance", as `matching_value` describes.
    """
    return matching_value(
        layer, layer.pixels[y, x], palette, alpha_mode=alpha_mode, spec=spec
    )


def flood_region(
    reachable: np.ndarray,
    x: int,
    y: int,
    wrap_x: bool = False,
    wrap_y: bool = False,
    *,
    filled: np.ndarray | None = None,
) -> np.ndarray | Rect | None:
    """The 4-connected component of `reachable` containing (x, y), or None.

    A span fill rather than a per-pixel one: each row's run is found with a
    single numpy scan, so a wide fill costs one vector operation per row
    instead of one Python step per pixel. On a 5000-pixel-wide document that is
    the difference between a fill and a hang.

    `wrap_x` and `wrap_y` glue opposite edges, the grid a torus on that axis:
    a run reaching the first or last column continues at the other end of its
    row, and the row above the first is the last. Tiling's glued edges ask for
    this; off by default, so a planar fill is the code it always was.

    **`filled`, a bool array shaped like `reachable`, is marked instead of a
    fresh one**, and the region's bounding rect comes back in place of the
    region, measured from the runs written (one spanning the axis when the
    region wraps). Pixels already marked count as blocked, which changes
    nothing when they belong to other components: what lets many seeds share
    one array, each costing its own region rather than a whole layer.
    """
    height, width = reachable.shape
    if not (0 <= x < width and 0 <= y < height) or not reachable[y, x]:
        return None

    shared = filled is not None
    if not shared:
        filled = np.zeros_like(reachable)
    elif filled[y, x]:
        return None
    low_x, high_x, low_y, high_y = width, -1, height, -1
    stack = [(x, y)]
    while stack:
        seed_x, seed_y = stack.pop()
        row = reachable[seed_y] & ~filled[seed_y]
        if not row[seed_x]:
            continue  # reached by an earlier span since it was queued

        blocked = np.flatnonzero(~row)
        before = blocked[blocked < seed_x]
        after = blocked[blocked > seed_x]
        left = 0 if before.size == 0 else int(before[-1]) + 1
        right = width - 1 if after.size == 0 else int(after[0]) - 1
        filled[seed_y, left : right + 1] = True
        if shared:
            low_x, high_x = min(low_x, left), max(high_x, right)
            low_y, high_y = min(low_y, seed_y), max(high_y, seed_y)

        if wrap_x:
            # A run stopped only by the edge goes on at the other end of its row.
            if left == 0 and reachable[seed_y, -1] and not filled[seed_y, -1]:
                stack.append((width - 1, seed_y))
            if right == width - 1 and reachable[seed_y, 0] and not filled[seed_y, 0]:
                stack.append((0, seed_y))

        for neighbour_y in (seed_y - 1, seed_y + 1):
            if wrap_y:
                neighbour_y %= height
            elif not 0 <= neighbour_y < height:
                continue
            candidates = (
                reachable[neighbour_y, left : right + 1]
                & ~filled[neighbour_y, left : right + 1]
            )
            found = np.flatnonzero(candidates)
            if found.size == 0:
                continue
            # One seed per contiguous run, not one per pixel: queueing every
            # cell would make the stack the size of the region.
            starts = np.concatenate(([0], np.flatnonzero(np.diff(found) > 1) + 1))
            for start in starts:
                stack.append((left + int(found[start]), neighbour_y))
    if shared:
        return Rect.from_bounds(low_x, low_y, high_x + 1, high_y + 1)
    return filled


def flood_from_seeds(
    reachable: np.ndarray,
    seeds,
    *,
    wrap_x: bool = False,
    wrap_y: bool = False,
) -> tuple[np.ndarray, tuple[Rect, ...]] | None:
    """The union of the regions of `reachable` connected to each of `seeds`,
    with each region's bounding rect, or None if every seed floods nothing.

    `seeds` is `(x, y)` pairs, the primary first. A seed off the grid, or not
    reachable, floods nothing and is skipped, so a twin elsewhere can still
    fill. A seed already inside the union is skipped too: one region spanning
    a centre line floods once, and the regions stay disjoint (their rects may
    overlap). `wrap_x`/`wrap_y`
    are `flood_region`'s, applied to every seed.

    **One union array for every seed**, marked by `flood_region` as each
    region is found, its rect taken from the runs written: a seed costs its
    own region, not a layer-sized allocation, merge and rescan, which is what
    lets a tiled fill flood from hundreds of copies at once.
    """
    height, width = reachable.shape
    union = None
    rects: list[Rect] = []
    for sx, sy in seeds:
        if not (0 <= sx < width and 0 <= sy < height):
            continue
        if union is not None and union[sy, sx]:
            continue
        if not reachable[sy, sx]:
            continue  # no array is worth allocating for a seed that floods nothing
        if union is None:
            union = np.zeros_like(reachable)
        rects.append(
            flood_region(reachable, sx, sy, wrap_x=wrap_x, wrap_y=wrap_y, filled=union)
        )
    return None if union is None else (union, tuple(rects))


def _bounds_of(rects) -> Rect:
    """The bounding box of `flood_from_seeds`' region rects, which is the
    union's own, found without scanning the whole-layer mask again."""
    bounds = rects[0]
    for rect in rects[1:]:
        bounds = bounds.union(rect)
    return bounds


def writes_anything(layer: Layer, region: np.ndarray, value) -> bool:
    """Whether writing `value` over `region` of `layer` would change any pixel."""
    existing = layer.pixels[region]
    if layer.kind is PixelKind.INDEX8:
        return bool((existing != value).any())
    return bool((existing != np.asarray(value, dtype=np.uint8)).any())


#: The Fill's addition to the shared Tolerance tip.
FILL_WRITES_NOTE = "Whatever it matches gets the chosen colour, written by Blend."

#: Match's values, shared with the wand's Match and Recolour's Flood.
MATCH_CONTIGUOUS = "contiguous"
MATCH_GLOBAL = "global"

FILL_MATCH_TIP = (
    "Contiguous fills the region touching the pixel you click. Global fills "
    "every matching pixel in the layer. Hold Shift as you click for Global "
    "on that click only."
)

#: Rows per band of a blended fill's composite. Its float32 temporaries come
#: to about 30 MB a band at 5000 wide, against GB for a whole window.
FILL_COMPOSITE_ROWS = 64

#: The ways down a fill over `MAX_FILL_SEEDS` has: no brush to shrink.
FILL_REMEDY = "try a wider interval or fewer axes."


@dataclass(frozen=True, eq=False)
class _Flooded:
    """A flood's result, cropped to its bounding rect: what a colour-only
    re-tune reuses, since the region does not depend on the colour."""

    #: The region, a bool array over `rect`.
    region: np.ndarray
    rect: Rect
    #: Each seed's region rect, in layer coordinates.
    regions: tuple[Rect, ...]
    #: The feathered selection's coverage over `rect`, or None for a hard one.
    coverage: np.ndarray | None


@dataclass(frozen=True, eq=False)
class _Patch:
    """Some cells of a layer with one value each: the cells a fill changed and
    what they held before it, or the state a re-tune's history item undoes to.

    `values` is `PixelDiffItem.stored`'s shape and order, so a fill's patch is
    its item's content as it stands and is handed over without a copy.
    """

    rect: Rect
    #: Which cells of `rect`, a bool array over it.
    mask: np.ndarray
    #: `mask` packed for a `PixelDiffItem`, None when it covers all of `rect`.
    packed: np.ndarray | None
    #: One value per cell, in `mask`'s row-major order.
    values: np.ndarray
    #: The rects to invalidate once these cells are written, one per region.
    rects: tuple[Rect, ...] = ()

    def read(self, layer: Layer) -> np.ndarray:
        """What `layer` holds at these cells now, as a new array."""
        return layer.pixels[self.rect.slices()][self.mask]

    def put(self, layer: Layer, values: np.ndarray) -> None:
        """Write `values` at these cells, without a touch: the caller touches
        once, after its last write."""
        layer.pixels[self.rect.slices()][self.mask] = values


def _composite(window: np.ndarray, flooded: _Flooded, value, mode: PaintMode) -> np.ndarray:
    """`value` composited in `mode` over `flooded`'s region of the truecolour
    `window`, at the feather's coverage where there is one, as a new array.

    Row-banded, each band gathering only the region's pixels into one
    `(1, n, 4)` row: the composite is per pixel, so the bytes are the
    whole-window composite's. `result` is C-contiguous, so its reshape is a
    view the scatter lands in; `window` itself may be a strided view.
    """
    result = window.copy()
    if flooded.coverage is None:
        weight = flooded.region
    else:
        weight = np.where(flooded.region, flooded.coverage, np.uint8(0))
    rows = FILL_COMPOSITE_ROWS  # read per call, so a test can shrink it
    for top in range(0, window.shape[0], rows):
        flat = result[top : top + rows].reshape(-1, 4)
        band = weight[top : top + rows].reshape(-1)
        at = np.flatnonzero(band)
        if at.size == 0:
            continue
        if flooded.coverage is None:
            coverage = np.ones((1, at.size), dtype=np.float32)
        else:
            coverage = band[at].astype(np.float32)[None] / np.float32(255.0)
        flat[at] = paint_composite(flat[at][None], value, coverage, mode)[0]
    return result


def _write(layer: Layer, flooded: _Flooded, value, mode: PaintMode) -> _Patch | None:
    """Write `value` over `flooded`'s region of `layer` in the paint `mode`,
    blended by the feathered selection's coverage when there is one, and
    return the cells that changed with what they held; None, writing nothing,
    when no cell would change.

    **The patch is the changed cells, not the region**: a cell already holding
    the value stays out of the diff and the invalidation. **No touch**, so a
    re-tune that restores and rewrites touches once for both.

    Overwrite writes the value as-is, alpha included. Any other mode
    composites it, and leaves out a cell fully transparent both before and
    after, so a fill that changes nothing visible keeps the RGB hidden there.
    """
    rect = flooded.rect
    window = layer.pixels[rect.slices()]
    if mode is not OVERWRITE:
        if value[3] == 0:
            return None  # a clear colour composites to nothing visible; skip the cost
        blended = _composite(window, flooded, value, mode)
        changed = (blended != window).any(axis=2) & ~(
            (window[..., 3] == 0) & (blended[..., 3] == 0)
        )
    elif flooded.coverage is None:
        if layer.kind is PixelKind.INDEX8:
            differs = window != value
        else:
            differs = (window != np.asarray(value, dtype=np.uint8)).any(axis=2)
        changed = flooded.region & differs
        blended = None
    else:
        # A truecolour-only path. The diff is what the blend moved, not the
        # coverage, so an undo also restores the faint tail below the 50% edge.
        weight = np.where(flooded.region, flooded.coverage, np.uint8(0))
        candidate = np.empty_like(window)
        candidate[...] = np.asarray(value, dtype=np.uint8)
        blended = blend_through(window, candidate, weight)
        changed = (blended != window).any(axis=2)
    if not changed.any():
        # Filling a region with what it already holds changes nothing, and an
        # undo step that does nothing when taken is worse than no step at all.
        return None
    # One rect per region, as tight as the cells moved inside it, so twins at
    # opposite edges skip the gap between them. Every region lies in `rect`.
    moved = []
    for region_rect in flooded.regions:
        within = changed[region_rect.translated(-rect.x, -rect.y).slices()]
        if within.any():
            moved.append(bounding_rect_of_mask(within).translated(region_rect.x, region_rect.y))
    tight = bounding_rect_of_mask(changed)
    window = window[tight.slices()]
    changed = changed[tight.slices()].copy()
    values = window[changed]  # boolean indexing copies
    window[changed] = value if blended is None else blended[tight.slices()][changed]
    return _Patch(
        rect=tight.translated(rect.x, rect.y),
        mask=changed,
        packed=None if changed.all() else pack_mask(changed),
        values=values,
        rects=tuple(moved),
    )


def _same_cells(a: _Patch | None, b: _Patch | None) -> bool:
    """Whether two patches cover the same cells, None being no cells."""
    if a is None or b is None:
        return a is b
    return a.rect == b.rect and np.array_equal(a.mask, b.mask)


def _diff_from(base: _Patch | None, patch: _Patch | None, layer: Layer):
    """A re-tune's history item, from `base` to what `layer` holds now:
    `(rect, packed, stored)` over the union of the two patches' cells, or None
    when the layer already holds the base state there.

    Both patches are measured from the pre-fill pixels, and `layer` holds them
    outside `patch`. `base` None is the pre-fill state itself, so the item is
    `patch` as it stands, its `values` shared rather than copied. Otherwise the
    base state over the union is `patch`'s pre-fill values with `base`'s laid
    over them.
    """
    if base is None:
        return None if patch is None else (patch.rect, patch.packed, patch.values)
    rect = base.rect if patch is None else base.rect.union(patch.rect)
    pixels = layer.pixels
    mask = np.zeros((rect.h, rect.w), dtype=bool)
    state = np.zeros((rect.h, rect.w) + pixels.shape[2:], dtype=pixels.dtype)
    for cells in (patch, base):  # base last, so its value wins where both have one
        if cells is not None:
            at = cells.rect.translated(-rect.x, -rect.y).slices()
            mask[at] |= cells.mask
            state[at][cells.mask] = cells.values
    stored = state[mask]
    if np.array_equal(stored, pixels[rect.slices()][mask]):
        return None
    return rect, (None if mask.all() else pack_mask(mask)), stored


@dataclass(eq=False)
class _FillPress(GestureRecord):
    """A fill press, with what `FillTool.rerun_last` needs to redo it."""

    #: The pixel whose value the press matched: the clicked one, or where an
    #: off-image press wraps to on a glued axis.
    seed: tuple[int, int]
    #: The press itself, which the seeds are copies of.
    press: tuple[int, int]
    #: Whether the secondary button pressed it: the value follows that slot.
    secondary: bool
    #: Whether Shift was held at the press: every re-tune floods globally too,
    #: whatever Match is set to then.
    global_match: bool
    #: `ctx.symmetry` at the press. A mirror toggle or the tiling mode records nothing,
    #: so it cannot end the window, and the fill re-runs as it was clicked.
    symmetry: Symmetry
    #: The selection at the press. A selection change records, so this is
    #: still the document's while the record is current.
    selection: Selection | None
    #: `_rerun_inputs()` as the press or the last re-run used them.
    inputs: tuple
    #: The last flood, for a colour-only re-run; None if it flooded nothing.
    flooded: _Flooded | None
    #: The cells the current result changed, with their pre-fill values.
    patch: _Patch | None
    #: The state the gesture's own item undoes to where it is not the pre-fill
    #: one: set when a re-run pushes rather than rewriting a saved item.
    base: _Patch | None = None


class FillTool(TolerantMatch, Tool):
    """Flood fill the contiguous region under the pointer, or under Match
    Global (or Shift held at the press) every matching pixel of the layer.

    The tolerance group (its options and `match_spec`) is
    `TolerantMatch`'s, shared with the wand and Recolour.

    **The press also keeps itself for `rerun_last`** (the module docstring's
    re-tune), and drops the previous press first, before any refusal, so even
    a press on a locked layer ends the last fill's window.
    """

    name = "fill"
    title = "Fill"

    #: The right button fills with the secondary value, as in the Pencil.
    wants_secondary_drag = True

    def options_schema(self) -> tuple[ToolOption, ...]:
        # The wand's order, Match, Alpha mode then the group, deciding which
        # pixels; Blend, deciding how they are written, follows.
        return (
            ChoiceOption(
                name="match",
                label="Match",
                choices=((MATCH_CONTIGUOUS, "Contiguous"), (MATCH_GLOBAL, "Global")),
                default=MATCH_CONTIGUOUS,
                tip=FILL_MATCH_TIP,
            ),
            ALPHA_MODE_SCHEMA,
            *self.tolerance_options("filled", FILL_WRITES_NOTE),
            blend_option(default=OVERWRITE.value, strokes=False),
        )

    def option_state(self, name: str, document=None) -> OptionState:
        """Blend greys to Overwrite on an indexed document, as the Brush's
        does; nothing else greys."""
        if name == "blend":
            return blend_option_state(self, document)
        return super().option_state(name, document)

    def __init__(self) -> None:
        super().__init__()
        #: The last press, while a strip edit or a colour change may re-run it.
        self._last_fill: _FillPress | None = None

    def _rerun_inputs(self, ctx: ToolContext, secondary: bool, shift_global: bool) -> tuple:
        """What a re-run compares to decide whether anything changed: the
        effective Match (Global when `shift_global`, whatever is stored), Alpha
        mode and `match_spec()`, which decide the region, then the value the
        press's button writes now, as plain ints, then the stored Blend, which
        decides how it is written. The write resolves Blend per layer."""
        value = ctx.value_for(MOD_SECONDARY if secondary else 0)
        if np.ndim(value):
            value = tuple(int(channel) for channel in value)
        else:
            value = int(value)
        match = MATCH_GLOBAL if shift_global else self.option("match")
        return (
            match, self.option(ALPHA_MODE_OPTION), self.match_spec(), value,
            self.option("blend"),
        )

    def on_press(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        """One press is the whole operation: there is no drag to track.

        Recorded here rather than on release for the same reason: waiting for a
        release the tool does not use would leave the document edited and
        unrecorded for as long as the button was held.
        """
        # Read once, here: a re-tune keeps it whatever the keyboard holds then.
        global_match = bool(modifiers & MOD_SHIFT)
        # Before the refusal, so a refused press ends the last fill's window too.
        self.forget_rerun()
        if not ctx.check_paint():
            return
        document = ctx.document
        size, symmetry = document.size, ctx.symmetry
        # Off the image on a glued axis a press still lands on the lattice,
        # so the value it matches is the pixel it wraps to.
        wrap_x, wrap_y = symmetry.glued(size)
        value_pixel = (x % size.w if wrap_x else x, y % size.h if wrap_y else y)
        if not document.rect.contains(Point(*value_pixel)):
            return  # the overscroll margin is real scene space, not an error
        layer = ctx.layer
        secondary = bool(modifiers & MOD_SECONDARY)
        # The value is chosen before the write, which compares the region
        # against it to leave out cells already holding it.
        inputs = self._rerun_inputs(ctx, secondary, global_match)
        bound = symmetry.copy_bound(size, 0)
        if inputs[0] != MATCH_GLOBAL and bound > MAX_FILL_SEEDS:
            ctx.show_status(
                copy_limit_refusal(bound, MAX_FILL_SEEDS, "a fill", FILL_REMEDY)
            )
            return

        selection = document.selection
        mark = top_item(document)
        started = time.perf_counter()
        flooded = self._flood(
            document, layer, value_pixel, (x, y), symmetry, selection, inputs
        )
        mode = blend_for_layer(self, layer)
        patch = None if flooded is None else _write(layer, flooded, inputs[3], mode)
        self.rerun_cost_ms = (time.perf_counter() - started) * 1000.0
        if patch is not None:
            layer.touch()
            for rect in patch.rects:
                ctx.invalidate(rect, layer)
            index = document.layer_index_by_uid(layer.uid)
            if index is not None:
                # A fill already has its exact diff, so nothing is left to scan
                # or compare, unlike a stroke's scratch. `stored` never holds
                # more than one layer's worth, against a snapshot's two, so it
                # needs no size gate.
                commands.record_pixel_diff(
                    document, patch.rect, patch.packed, patch.values, index,
                    description="Fill",
                )
        self._last_fill = _FillPress.capture(
            document,
            layer.uid,
            mark,
            seed=value_pixel,
            press=(x, y),
            secondary=secondary,
            global_match=global_match,
            symmetry=symmetry,
            selection=selection,
            inputs=inputs,
            flooded=flooded,
            patch=patch,
        )

    def _flood(
        self, document, layer, value_pixel, press, symmetry, selection, inputs
    ) -> _Flooded | None:
        """The region the fill covers on `layer` for `inputs`
        (`_rerun_inputs()`), inside `selection`, matched on the value at
        `value_pixel` and seeded from every copy of `press` on the image;
        None when every seed lies outside it.

        Two points because a press off the image on a glued axis has no
        pixel of its own: its value is the pixel it wraps to, while its
        seeds are the raw press's copies, which already include that pixel.

        An effective Match of Global (`inputs[0]`) returns every matching
        pixel inside the selection instead, with no seeds and so no symmetry
        or seed limit; None when nothing there matches.
        """
        match, alpha_mode, spec = inputs[0], inputs[1], inputs[2]
        reachable = matching_pixels(
            layer, *value_pixel, document.palette, alpha_mode=alpha_mode, spec=spec
        )
        coverage = None
        if selection is not None and selection.coverage is not None:
            # A feather's faint tail is selected too, so it is reachable.
            coverage = selection.coverage_window(document.rect)
            reachable = reachable & (coverage > 0)
        elif selection is not None:
            reachable = reachable & selection.to_mask(document.size)

        if match == MATCH_GLOBAL:
            if not reachable.any():
                return None
            # One rect for the whole match: scanning for its islands only to
            # name their bounds would cost a flood per island.
            rect = bounding_rect_of_mask(reachable)
            return _Flooded(
                region=reachable[rect.slices()].copy(),
                rect=rect,
                regions=(rect,),
                coverage=None if coverage is None else coverage[rect.slices()].copy(),
            )

        size = document.size
        seeds = [(copy.x, copy.y) for copy in symmetry_copies(*press, size, symmetry)]
        wrap_x, wrap_y = symmetry.glued(size)
        flooded = flood_from_seeds(reachable, seeds, wrap_x=wrap_x, wrap_y=wrap_y)
        if flooded is None:
            return None
        region, regions = flooded
        rect = _bounds_of(regions)
        # Cropped copies, so a kept flood does not hold a whole-layer array.
        return _Flooded(
            region=region[rect.slices()].copy(),
            rect=rect,
            regions=regions,
            coverage=None if coverage is None else coverage[rect.slices()].copy(),
        )

    def rerun_last(self, ctx: ToolContext) -> bool:
        """The last fill again with the current Match, Alpha mode, tolerance,
        Blend and drawing colour, matched on the pixels from before the fill,
        rewriting its history item.

        `rerun_cost_ms` is remeasured on a reflood, and on any rewrite that
        composites (a Blend other than Overwrite), since that write can cost
        far more than the press that measured it.

        Declines (False, nothing touched) once anything has been recorded
        since, when its layer is gone or refuses paint, when the inputs are
        what the fill already used, when a re-tune to Contiguous would pass
        `MAX_FILL_SEEDS` (saying so), and when the result is the current one.
        """
        press = self._last_fill
        document = ctx.document
        if press is None or not press.is_current(document):
            return False
        index = document.layer_index_by_uid(press.layer_uid)
        # The press's own Shift, not the keyboard's now.
        inputs = self._rerun_inputs(ctx, press.secondary, press.global_match)
        if index is None or inputs == press.inputs:
            return False
        layer = document.layers[index]
        if not ctx.check_paint(layer):
            return False
        # A global press skipped the seed limit, so Match back to Contiguous
        # must meet it here, or a re-tune seeds every copy unchecked.
        bound = press.symmetry.copy_bound(document.size, 0)
        if inputs[0] != MATCH_GLOBAL and bound > MAX_FILL_SEEDS:
            ctx.show_status(copy_limit_refusal(bound, MAX_FILL_SEEDS, "a fill", FILL_REMEDY))
            return False
        # Decided before computing: the item is measured against the base it
        # undoes to, so a refused replace cannot fall back to a push.
        replace = press.own_item is not None and document.history.can_replace_top
        started = time.perf_counter()
        old = press.patch
        current = None if old is None else old.read(layer)
        if old is not None:
            old.put(layer, old.values)  # the pre-fill pixels, to match on
        patch = None
        try:
            reflood = inputs[:3] != press.inputs[:3]
            if reflood:
                flooded = self._flood(
                    document, layer, press.seed, press.press, press.symmetry,
                    press.selection, inputs,
                )
            else:
                flooded = press.flooded  # the region does not depend on the colour
            mode = blend_for_layer(self, layer)
            patch = None if flooded is None else _write(layer, flooded, inputs[3], mode)
            if reflood or mode is not OVERWRITE:
                self.rerun_cost_ms = (time.perf_counter() - started) * 1000.0
            if _same_cells(old, patch) and (
                old is None or np.array_equal(patch.read(layer), current)
            ):
                # The current result again, in identical bytes: nothing to
                # touch or record. The flood is still kept, since its region
                # can have grown over cells that already held the value.
                press.flooded = flooded
                press.inputs = inputs
                return False
            if replace:
                base = press.base
            else:
                # A push: the item undoes to the result as it stands.
                base = None if old is None else _Patch(old.rect, old.mask, old.packed, current)
            diff = _diff_from(base, patch, layer)
            if diff is None:
                # Back at the base: a step that changes nothing is not worth one.
                if replace and not commands.drop_item(document, press.own_item):
                    # `replace` checked it was on top, so only a broken stack lands here.
                    raise HistoryError("the fill's own item is no longer on top")
            else:
                rect, packed, stored = diff
                commands.record_pixel_diff(
                    document, rect, packed, stored, index,
                    description="Fill",
                    merge_into=press.own_item if replace else None,
                )
        except BaseException:
            # Never leave the layer half restored and out of step with history.
            if patch is not None:
                patch.put(layer, patch.values)
            if old is not None:
                old.put(layer, current)
            raise
        layer.touch()
        for patched in (old, patch):
            if patched is not None:
                for rect in patched.rects:
                    ctx.invalidate(rect, layer)
        press.patch = patch
        press.flooded = flooded
        press.inputs = inputs
        press.advance(document)
        if diff is None:
            # No own item now. Left as it was, `mark` could name an item
            # below a saved one, and a later re-run would rewrite that.
            press.mark = press.top
        elif not replace:
            press.base = base
        return True

    @property
    def has_rerun(self) -> bool:
        return self._last_fill is not None and self._last_fill.is_open()

    def forget_rerun(self) -> None:
        self._last_fill = None

    def stand_down(self, ctx: ToolContext) -> None:
        """A switch away from the Fill ends the window for re-running the last
        fill. Private state only, touching no shared preview, so this still
        declines in the sense `Tool.stand_down` requires."""
        super().stand_down(ctx)
        self.forget_rerun()

    def forget_step_history(self) -> None:
        """A document swap or a History-panel jump ends the window too. The
        document check alone would only pause it: coming back to the first
        document would reopen it for an edit made on the second."""
        super().forget_step_history()
        self.forget_rerun()


__all__ = [
    "ALPHA_MODE_OPTION",
    "ALPHA_MODE_PREMULTIPLIED",
    "ALPHA_MODE_SCHEMA",
    "ALPHA_MODE_STRAIGHT",
    "ALPHA_TOLERANCE_OPTION",
    "ALPHA_TOLERANCE_TIP",
    "CHANNEL_LIMIT_OPTIONS",
    "FILL_COMPOSITE_ROWS",
    "FILL_MATCH_TIP",
    "FILL_REMEDY",
    "FILL_WRITES_NOTE",
    "FillTool",
    "HUE_TOLERANCE_OPTION",
    "HUE_TOLERANCE_TIP",
    "MATCH_CONTIGUOUS",
    "MATCH_GLOBAL",
    "PER_CHANNEL_OPTION",
    "PER_CHANNEL_TIP",
    "SATURATION_TOLERANCE_OPTION",
    "SATURATION_TOLERANCE_TIP",
    "TOLERANCE_GROUP",
    "TOLERANCE_OPTION",
    "TolerantMatch",
    "VALUE_TOLERANCE_OPTION",
    "VALUE_TOLERANCE_TIP",
    "flood_from_seeds",
    "flood_region",
    "matching_pixels",
    "matching_value",
    "tolerance_tip",
    "writes_anything",
]
