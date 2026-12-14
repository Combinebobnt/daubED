"""Shapes tool: bounded figures, pending from release until Finish.

**One tool with a `shape` choice, not one tool per shape.** Siblings would have
to share an options family, and a shared option across sibling tools is the
measured silent-bug root this project's rulebook documents at length: the
selection tools' combine mode is one value living behind four names, and a
stored per-tool key for it decides what all four get.

**Anti-alias smooths curves and diagonal edges, off by default.** The
anti-aliased ring is the shape less its max-norm erosion, area-sampled rather
than sampled at pixel centres (`core.rasterise.ellipse_coverage` and
`polygon_coverage` carry the argument), so turning it on softens the edge
without changing the ring's weight. Straight horizontal and vertical sides are
first snapped to the pixel boundary the hard shape uses
(`core.shape_outlines.snapped_to_pixels`), so they stay crisp; a rectangle is
nothing but such sides and draws the same either way.
An indexed document has no colours to fade through, so it stipples the
partly covered pixels against the document-anchored Bayer matrix, as the
Brush does; there is no Edge choice here, since a shape's rim is a pixel or
two of transition with little for a truecolour stipple to dither. Where a
pixel is part outline and part fill, it lands the area mean of what each
value would land alone, so every part blends once.

**Blend mixes the shape with the layer, Normal by default.** A translucent
colour composites; a clear one lands nothing, outline and fill each judged on
their own, unless Blend is Overwrite, which writes the values as they are,
alpha included, and so punches a hole. An indexed document always overwrites.
With no anti-aliasing and every value written exactly (an indexed layer,
Overwrite, or Normal with opaque values), the boolean writes run untouched,
byte for byte.

**Press latches the anchor and the modifiers; release leaves the shape
pending; `commit` writes it exactly once.** The modifiers are latched, with
one exception: `MOD_CONSTRAIN` (square the shape) is read again on every move,
key change and the release, so the Constrain key can be pressed or let go
mid-drag and the preview always shows what the release will hold. The
secondary button that swaps outline and fill stays latched at press. From
release until Enter, Finish, a tool switch or the next press, `is_live` is
True and the geometry is fixed, constraint included, while the options and
the colour values behind the latched outline and fill roles are read again on
every `options_changed`. Nothing is written before the commit, so Escape has
only the preview to take down, and a Ctrl+Z on a pending shape keeps its
geometry for a Redo rather than recording anything.

**The rect is the one the hand dragged, never the one the canvas can hold.**
`core.geometry.rect_between` is unclipped for exactly this: an ellipse
inscribed in a clipped rect is a narrower *whole* ellipse rather than a cropped
one, plus a false straight edge along the boundary where its own curve was cut.
The shape's rect and the pixels sampled are therefore two different rects
throughout, and only the second one is clipped.

**The outline is morphological, `mask & ~erode`, not the difference of two
inscribed shapes.** That difference is exact for a rectangle and comes apart on
an ellipse, where the band falls thinner than a pixel and nothing samples it:
measured at width 1, a 40x9 ellipse's difference ring is eight disconnected
pieces. `core.rasterise.outline_of` carries the argument. It also has to be
sampled over a window grown by the width and cropped back afterwards, since the
False pad that correctly makes a shape's own extreme pixels part of its outline
would otherwise draw a straight edge along the canvas boundary for a shape
dragged off it. Rectangles and ellipses use per-row spans, since each row is
one run. The other figures can have separated runs (for example the lobes of
a heart), so without Anti-alias they use a closed polygon fill and square
mask erosion.

**Primary outlines, secondary fills, and the secondary only where there is an
outline to tell it apart from.** A lone fill is simply what the drag paints, so
it takes the drag's own value like every other tool here; the secondary is
still one right-drag away, which swaps both roles at once.

**The drag previews through `show_floating_preview`, not through
`show_selection_preview`.** The second one also drives the window's
selection-area readout, so a shape drag would report a selection size in the
status bar while nothing at all is selected. The first carries a block of real
pixels, which is what a preview in the real paint colours wants anyway, and the
canvas already clips it to the document. No ants are drawn around it: the ants
a floating piece wears trace a selection band, which this tool never pushes, so
while a shape is pending the canvas's ant timer runs with no outline to march
along. The block is narrowed by the selection exactly as the commit is: a
preview showing pixels the commit is about to discard reads as the drag and
the drop disagreeing about where the edge is.

**It is not literally what lands, in a few ways.** The preview reads the layer
the shape was started on, as the commit does. Under Normal it shows the paint
itself, partly covered pixels at their coverage's share of the alpha; under a
layer mode, an anti-aliased Overwrite, and for an anti-aliased indexed shape,
it shows the bytes the commit would land. Either way a floating block is drawn above the whole
composited image rather than at the layer's place in the stack, so a layer
above it, or a latched layer that is translucent or not Normal itself, makes
the screen differ from what lands. Overwrite with a clear or translucent value
previews drawn over the old pixels, where the commit writes the value as it is,
and so cannot show the hole a clear one punches.

**A feathered selection blends the shape through its coverage**, out to the
faintest tail rather than only inside the 50% edge the ants trace. The preview
scales each value's alpha by the coverage, which source-over draws as the blend
lands for an opaque value, and the undo record holds every pixel the blend
moved. A hard selection keeps the boolean writes untouched, byte for byte.

**Mirror painting lands the shape's mirror images as well, as one shape.** The
ring and interior are built once, for the rect the hand dragged, and then
flipped into place at each mirror image (`core.geometry.symmetry_union`), the
copies combined by maximum: exact by construction, where drawing the ellipse
again at the mirrored rect would be exact only if the rasteriser were itself
symmetric. Where copies overlap the outline beats the fill, as it does within
one shape, so the union stays symmetric. The selection is not mirrored; it
narrows the union. The toggles are read from each event's context rather than
latched at press, since nothing is written before the commit: a pending shape
gains or loses its copies the moment a toggle changes.

**Tile painting repeats that union across the lattice, as a dab repeats.** On
a tiled axis the masks are sampled over the whole rect the hand dragged, not
clipped to the image, so a shape dragged half off the right edge with wrap
lands its off-image half at the left; `symmetry_union` then places each
translate, or folds them when there are many, with no copy limit since the
fold costs the same at any interval. With Copies across or down set, each
mirror image repeats only along its own run, the mirrored way on a flipped
axis, built by doubling past the placing limit, so a rectangle with Copies
across 3 lands three times and not a fourth. The selection is not tiled
either. On a large image the preview leaves the lattice out
(`preview_symmetry`), showing what it shows with tiling off, and the commit
lands every copy in the same one history item.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from daubed.core.clipboard import PixelBlock
from daubed.core.geometry import (
    Rect,
    preview_symmetry,
    rect_between,
    symmetry_pattern,
    symmetry_source,
    symmetry_union,
)
from daubed.core.history import commands
from daubed.core.layer import BlendMode, PixelKind
from daubed.core.rasterise import (
    closed_polygon_mask,
    ellipse_coverage,
    ellipse_mask,
    erode_mask_square,
    erode_spans,
    polygon_coverage,
    shape_spans,
    spans_to_mask,
)
from daubed.core.selection import clip_coverage, clip_window, pack_mask
from daubed.core.shape_outlines import shape_points, snapped_to_pixels
from daubed.core.stamp import blend_in_place, blend_through, stipple_mask
from daubed.tools.base import (
    MOD_CONSTRAIN,
    MOD_SECONDARY,
    ChoiceOption,
    IntOption,
    OptionState,
    Tool,
    ToolContext,
)
from daubed.tools.paint_blend import (
    OVERWRITE,
    PaintMode,
    blend_for_layer,
    blend_option_state,
    paint_composite,
)
from daubed.tools.paint_options import antialias_option, blend_option

SHAPE_RECTANGLE = "rectangle"
SHAPE_ELLIPSE = "ellipse"

_SHAPES = (
    (SHAPE_RECTANGLE, "Rectangle", "Fills the box."),
    ("rounded_rectangle", "Rounded rectangle", "Corner radius is a fifth of the shorter side."),
    (SHAPE_ELLIPSE, "Ellipse", "The ellipse inscribed in the box."),
    ("triangle", "Triangle", "Point at the top middle, base along the bottom."),
    ("right_triangle", "Right triangle", "Right angle at the bottom left."),
    ("diamond", "Diamond", "Points at the middle of each side."),
    ("pentagon", "Pentagon", "Five sides, point up."),
    ("hexagon", "Hexagon", "Six sides, flat top and bottom."),
    ("octagon", "Octagon", "Eight sides with flat edges along the box."),
    ("star_4", "Four-point star", "Four points, one at the top."),
    ("star_5", "Five-point star", "Five points, one at the top."),
    ("star_6", "Six-point star", "Six points, one at the top."),
    ("arrow_right", "Right arrow", "Points right; the shaft is half the box's height."),
    ("arrow_left", "Left arrow", "Points left; the shaft is half the box's height."),
    ("arrow_up", "Up arrow", "Points up; the shaft is half the box's width."),
    ("arrow_down", "Down arrow", "Points down; the shaft is half the box's width."),
    ("heart", "Heart", "A heart, filling the box."),
    ("cross", "Cross", "A plus, with arms a third of the box thick."),
)
SHAPE_CHOICES = tuple((value, label) for value, label, _ in _SHAPES)
_SHAPE_ICONS = tuple((value, f"shape-{value}") for value, _, _ in _SHAPES)
_SHAPE_TIPS = tuple((value, tip) for value, _, tip in _SHAPES)

STYLE_OUTLINE = "outline"
STYLE_FILLED = "filled"
STYLE_FILLED_OUTLINE = "filled_outline"

STYLE_CHOICES = (
    (STYLE_OUTLINE, "Outline"),
    (STYLE_FILLED, "Filled"),
    (STYLE_FILLED_OUTLINE, "Filled with outline"),
)

#: An undo press should say which shape it is about to take back.
HISTORY_DESCRIPTIONS = dict(SHAPE_CHOICES)

#: The thickest outline offered. Past this a ring on an ordinary sprite is the
#: whole shape, which `Filled` already draws in one write.
MAX_WIDTH = 32

WIDTH_TIP = (
    "Outline thickness, in pixels. Measured inward from the shape's own edge, "
    "so a thicker outline eats into the interior rather than growing the shape."
)

ANTIALIAS_TIP = (
    "Smooth curves and diagonal edges; horizontal and vertical sides stay crisp, so a rectangle "
    "draws the same either way. Indexed images stipple the edge instead. Off by default."
)


def filled_mask(shape: str, rect: Rect, window: Rect) -> np.ndarray:
    """The solid form of `shape` inscribed in `rect`, sampled over `window`.

    `window` is the part actually wanted and may be smaller than `rect`, larger
    than it, or offset from it: the geometry is read from `rect` either way,
    which is what crops a shape dragged off the canvas instead of squashing it.
    """
    if shape == SHAPE_ELLIPSE:
        return ellipse_mask(rect, window=window)
    if shape != SHAPE_RECTANGLE:
        return closed_polygon_mask(shape_points(shape, rect), window)
    mask = np.zeros((window.h, window.w), dtype=bool)
    covered = rect.intersect(window)
    if not covered.is_empty:
        mask[
            covered.y - window.y : covered.bottom - window.y,
            covered.x - window.x : covered.right - window.x,
        ] = True
    return mask


@dataclass(frozen=True)
class _DiscardedShape:
    """A pending shape a Ctrl+Z threw away, kept so a Redo can put it back.

    Geometry and the press-time latches only: the options are read live when
    it comes back, as they are for any pending shape. `document` and
    `undo_items` are what the restore is checked against, the same test
    `MoveTool` applies to its own discarded piece: an edit made or undone
    since the discard means the Redo belongs to the document's history now.
    """

    anchor: tuple[int, int]
    end: tuple[int, int]
    modifiers: int
    layer_uid: int
    document: object
    undo_items: list


def _empty_mask(window: Rect) -> np.ndarray:
    return np.zeros((window.h, window.w), dtype=bool)


@dataclass(frozen=True)
class _Paint:
    """What a shape on the latched layer paints with, derived once and shared
    by the preview and the commit."""

    #: Stored Anti-alias, effective on every shape but a rectangle.
    antialias: bool
    mode: PaintMode
    indexed: bool
    #: Per value, whether it lands nothing: clear, outside Overwrite.
    outline_empty: bool
    fill_empty: bool
    #: Whether the boolean writes are exact: see `ShapesTool._paint`.
    hard: bool


@dataclass(frozen=True)
class _Cover:
    """Where a coverage-path shape lands: `ring` and `inner` as uint8 over
    `window`, never summing past 255, each copy's rect, and the flat indices
    of every pixel where either is strictly between 0 and 255."""

    window: Rect
    ring: np.ndarray
    inner: np.ndarray
    copies: tuple
    partial: np.ndarray


def _partial_pixels(ring: np.ndarray, inner: np.ndarray) -> np.ndarray:
    between = (ring > 0) & (ring < 255)
    between |= (inner > 0) & (inner < 255)
    return np.flatnonzero(between)


def _raw_ok(mode: PaintMode, value) -> bool:
    """Whether a value at full coverage lands as itself: `composite_overwrite`
    at 255 and `composite_over` at 1 with alpha 255 both write it verbatim."""
    return mode is OVERWRITE or (mode is BlendMode.NORMAL and int(value[3]) == 255)


def _landed_one(before: np.ndarray, value, steps: np.ndarray, mode: PaintMode) -> np.ndarray:
    """One value onto `before` (n, 4) at `steps` (n,) uint8 coverage."""
    out = np.empty_like(before)
    full = steps == 255
    raw = full if _raw_ok(mode, value) else np.zeros_like(full)
    if raw.any():
        out[raw] = np.asarray(value, dtype=np.uint8)
    rest = ~raw
    if rest.any():
        fraction = steps[rest].astype(np.float32) / np.float32(255.0)
        out[rest] = paint_composite(before[rest][None], value, fraction[None], mode)[0]
    return out


def _landed(before, outline_value, fill_value, ring, inner, mode: PaintMode) -> np.ndarray:
    """What lands on truecolour `before` (n, 4) where the outline covers
    `ring` and the fill `inner` (n,) uint8 steps, `ring + inner <= 255`.

    A pixel carrying one value is that value's composite at its coverage. One
    carrying both is the area mean of each value's own full composite, then
    moved toward from `before` by the two together: each part blends once,
    where compositing one value over the other would blend the seam twice.
    """
    out = before.copy()
    both = (ring > 0) & (inner > 0)
    for value, steps, alone in (
        (outline_value, ring, (ring > 0) & ~both),
        (fill_value, inner, (inner > 0) & ~both),
    ):
        if alone.any():
            out[alone] = _landed_one(before[alone], value, steps[alone], mode)
    if both.any():
        under = before[both][None]
        ones = np.ones((1, under.shape[1]), dtype=np.float32)
        as_outline = paint_composite(under, outline_value, ones, mode)
        as_fill = paint_composite(under, fill_value, ones, mode)
        cr = ring[both].astype(np.float32)
        total = cr + inner[both]
        share = np.rint(cr * np.float32(255.0) / total).astype(np.uint8)
        mixed = blend_through(as_fill, as_outline, share[None])
        out[both] = blend_through(under, mixed, total.astype(np.uint8)[None])[0]
    return out


def _premultiplied_mix(outline_value, fill_value, ring, inner) -> np.ndarray:
    """The Normal preview of partly covered pixels, (n, 4): each value's
    alpha scaled by its coverage, mixed premultiplied, which source-over draws
    as Normal lands."""
    o = np.asarray(outline_value, dtype=np.float32)
    f = np.asarray(fill_value, dtype=np.float32)
    wo = ring.astype(np.float32) / 255.0 * o[3]
    wf = inner.astype(np.float32) / 255.0 * f[3]
    alpha = wo + wf
    safe = np.where(alpha > 0, alpha, 1.0)
    rgb = (wo[:, None] * o[None, :3] + wf[:, None] * f[None, :3]) / safe[:, None]
    out = np.empty((ring.shape[0], 4), dtype=np.uint8)
    out[:, :3] = np.rint(np.clip(rgb, 0, 255))
    out[:, 3] = np.rint(np.clip(alpha, 0, 255))
    return out


def _changes_anything(pixels: np.ndarray, kind, mask: np.ndarray, value) -> bool:
    """Whether writing `value` through `mask` would change a pixel of `pixels`.

    A window-local sibling of the fill's whole-layer `writes_anything`: the
    masks here are already cropped to the shape's own rect, and widening them
    back out to the layer only to ask this would allocate a document-sized
    boolean per shape.
    """
    if not mask.any():
        return False
    existing = pixels[mask]
    if kind is PixelKind.INDEX8:
        return bool((existing != value).any())
    return bool((existing != np.asarray(value, dtype=np.uint8)).any())


def _packed(value) -> np.uint32:
    """An RGBA 4-tuple as the one `uint32` its bytes make in memory, for
    writing through a `uint32` view of an `(h, w, 4)` uint8 array."""
    return np.asarray(value, dtype=np.uint8).view(np.uint32)[0]


def _narrowed(selection, window: Rect, footprint: np.ndarray):
    """`footprint` narrowed by `selection`, plus the feather's uint8 coverage
    over `window` (None under a hard one), or `(None, None)` when nothing is
    left. One place, so the preview and the commit share one edge."""
    if selection is not None and selection.coverage is not None:
        # The whole `> 0` tail, not `window()`'s 50% shape.
        coverage = np.where(footprint, selection.coverage_window(window), np.uint8(0))
        narrowed = coverage > 0
        return (narrowed, coverage) if narrowed.any() else (None, None)
    narrowed = clip_window(footprint, selection, window)
    if narrowed is None or not narrowed.any():
        return None, None
    return narrowed, None


class ShapesTool(Tool):
    """Drag a figure from anchor to pointer, pending after release until commit."""

    name = "shapes"
    title = "Shapes"

    #: The right button swaps the outline and fill values together, so a
    #: right-drag draws the same shape the other way round.
    wants_secondary_drag = True

    #: Drawing a shape inside a selection is not a statement about being
    #: finished with the region, so landing it leaves the selection alone.
    deselects_on_commit = False

    def __init__(self) -> None:
        super().__init__()
        self._anchor: tuple[int, int] | None = None
        #: Where the release landed: set means a shape is pending a commit.
        self._end: tuple[int, int] | None = None
        self._modifiers = 0
        self._layer_uid: int | None = None
        #: What a Redo would bring back after a Ctrl+Z discarded a pending shape.
        self._undone: _DiscardedShape | None = None

    def options_schema(self) -> tuple[ChoiceOption | IntOption, ...]:
        return (
            ChoiceOption(
                name="shape",
                label="Shape",
                choices=SHAPE_CHOICES,
                default=SHAPE_RECTANGLE,
                tip="Which shape the drag draws.",
                icons=_SHAPE_ICONS,
                tips=_SHAPE_TIPS,
            ),
            ChoiceOption(
                name="style",
                label="Style",
                choices=STYLE_CHOICES,
                default=STYLE_OUTLINE,
                tip="Outline and Filled use the primary colour; Filled with outline "
                "fills with the secondary. A right-drag swaps them.",
            ),
            IntOption(
                name="width",
                label="Width",
                minimum=1,
                maximum=MAX_WIDTH,
                default=1,
                suffix=" px",
                tip=WIDTH_TIP,
            ),
            antialias_option(tip=ANTIALIAS_TIP),
            blend_option(strokes=False),
        )

    def option_state(self, name: str, document=None) -> OptionState:
        """Blend greys on an indexed document, as the Brush's does."""
        if name == "blend":
            return blend_option_state(self, document)
        return super().option_state(name, document)

    # ------------------------------------------------------------------
    # Pointer handling
    # ------------------------------------------------------------------

    @property
    def is_live(self) -> bool:
        """True from release until a commit or cancel: a shape is pending.

        Not during the drag itself, which is an ordinary stroke the canvas
        already tracks, so a focus loss mid-drag still cancels it.
        """
        return self._anchor is not None and self._end is not None

    def on_press(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        if self.is_live:
            # The pending shape is finished work, so a new press lands it
            # rather than throwing it away, then starts the next one.
            self.commit(ctx)
        if not ctx.check_paint():
            return
        self._anchor = (x, y)
        self._end = None
        # Latched rather than re-read at commit: see the module docstring.
        self._modifiers = modifiers
        # The layer is remembered for the reason a stroke remembers it: an
        # active-layer change mid-drag must not land the shape somewhere else.
        self._layer_uid = ctx.layer.uid
        # A fresh shape beats whatever a Ctrl+Z could still ask back.
        self._undone = None
        # A press on its own already describes a one-pixel shape, so the
        # preview starts here rather than on the first move.
        self._preview(ctx, x, y)

    def on_move(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        """Show the shape the drag currently describes, writing nothing.

        Only this event's `MOD_CONSTRAIN` is taken; the rest stay as latched
        at press. The release takes it the same way, so the preview and the
        commit agree about whether the shape is squared.
        """
        if self._end is not None:
            return  # a pending shape's geometry is fixed at release
        self._take_constrain(modifiers)
        self._preview(ctx, x, y)

    def on_modifiers_changed(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        self.on_move(ctx, x, y, modifiers)

    def on_release(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        """Hold the shape as pending, writing nothing until `commit`.

        Re-previewed at the release point, which is the one the commit will
        use, so the shape left on screen is the one that lands.
        """
        if self._anchor is None or self._layer_uid is None or self._end is not None:
            return
        self._take_constrain(modifiers)
        self._end = (x, y)
        self._preview(ctx, x, y)

    def _take_constrain(self, modifiers) -> None:
        self._modifiers = (self._modifiers & ~MOD_CONSTRAIN) | (modifiers & MOD_CONSTRAIN)

    def options_changed(self, ctx: ToolContext) -> None:
        """Re-derive a pending shape from the current options and colours.

        The modifiers latched at press still decide which role is outline and
        which is fill; only the values behind them are read again.
        """
        if self.is_live:
            self._preview(ctx, *self._end)

    def symmetry_changed(self, ctx: ToolContext) -> None:
        """A pending shape gains or loses its copies at once."""
        if self.is_live:
            self._preview(ctx, *self._end)

    def commit(self, ctx: ToolContext) -> None:
        """Land the pending shape as one history item. Safe with nothing
        pending, as every commit path needs."""
        if not self.is_live:
            return
        if not ctx.check_commit_to(self._layer_uid):
            # Locked or hidden since release: nothing was written, so this is a cancel.
            self.on_cancel(ctx)
            return
        # Taken down before the write, so a landed shape is never drawn
        # twice: once in the layer and once as a preview nothing cleared.
        ctx.show_floating_preview(None)
        anchor, (x, y) = self._anchor, self._end
        latched, layer_uid = self._modifiers, self._layer_uid
        self._reset()
        index = ctx.document.layer_index_by_uid(layer_uid)
        if index is None:
            return  # the layer this shape was drawn on is no longer there
        layer = ctx.document.layers[index]
        shape = self.option("shape")
        style = self.option("style")
        outline_value, fill_value = self._values(ctx, style, latched)
        paint = self._paint(layer, shape, style, outline_value, fill_value)
        if paint.hard:
            built = self._build_copies(ctx, shape, style, anchor, latched, x, y)
            if built is None:
                return
            self._commit(ctx, layer, index, shape, style, built, latched)
            return
        cover = self._cover(ctx, paint, shape, style, anchor, latched, x, y)
        if cover is not None:
            self._commit_cover(ctx, layer, index, shape, paint, cover, outline_value, fill_value)

    def on_cancel(self, ctx: ToolContext) -> None:
        """Escape (mid-drag or pending), a focus loss mid-drag, or a document
        swap. A pending shape survives a focus loss. Nothing is written before
        the commit, so the preview is the only thing there is to take down and
        nothing is restored or recorded."""
        ctx.show_floating_preview(None)
        self._reset()
        self._undone = None

    def _reset(self) -> None:
        self._anchor = None
        self._end = None
        self._modifiers = 0
        self._layer_uid = None

    # ------------------------------------------------------------------
    # Ctrl+Z while pending
    # ------------------------------------------------------------------

    def discard_for_step_back(self, ctx: ToolContext) -> None:
        """Drop the pending shape as `on_cancel` does, recording what a Redo
        needs to bring it back."""
        record = None
        if self.is_live:
            document = ctx.document
            record = _DiscardedShape(
                anchor=self._anchor,
                end=self._end,
                modifiers=self._modifiers,
                layer_uid=self._layer_uid,
                document=document,
                undo_items=document.history.undo_items(),
            )
        self.on_cancel(ctx)
        self._undone = record

    def _pending_step(self, ctx: ToolContext) -> _DiscardedShape | None:
        """The shape a Redo would put back, or None. Shared by `can_redo_step`
        and `redo_step` so the menu item and the keypress cannot disagree."""
        step = self._undone
        if step is None or self._anchor is not None:
            return None
        document = ctx.document
        if step.document is not document:
            return None
        # The items rather than their count: undoing one edit and making
        # another restores the count over a different stack.
        if document.history.undo_items() != step.undo_items:
            return None
        if document.layer_index_by_uid(step.layer_uid) is None:
            return None
        return step

    def can_redo_step(self, ctx: ToolContext) -> bool:
        return self._pending_step(ctx) is not None

    def redo_step(self, ctx: ToolContext) -> bool:
        step = self._pending_step(ctx)
        # Kept when refused: a real Redo taken first can make it usable again.
        if step is None:
            return False
        self._undone = None
        self._anchor, self._end = step.anchor, step.end
        self._modifiers = step.modifiers
        self._layer_uid = step.layer_uid
        self._preview(ctx, *step.end)
        return True

    def forget_step_history(self) -> None:
        self._undone = None

    # ------------------------------------------------------------------
    # Building the masks
    # ------------------------------------------------------------------

    def _build(self, ctx, shape, style, anchor, modifiers, x, y):
        """The clipped rect the shape lands in, plus its ring and its interior.

        The two masks are disjoint, so the commit writes each exactly once and
        the union of them is what the history item stores. Mirrored and tiled
        copies are already in both. None means there is nothing on the canvas
        to draw.
        """
        built = self._build_copies(ctx, shape, style, anchor, modifiers, x, y, preview=True)
        return None if built is None else built[:3]

    def _build_copies(self, ctx, shape, style, anchor, modifiers, x, y, *, preview=False):
        """`_build`'s three, plus the rect each copy covers within the
        window, primary first: what the commit invalidates. With no symmetry
        on that is the window alone. A `preview` asks `preview_symmetry`,
        which on a large image leaves the tiled copies to the commit."""
        rect = rect_between(anchor, x, y, square=bool(modifiers & MOD_CONSTRAIN))
        size, symmetry = ctx.document.size, ctx.symmetry
        if preview:
            symmetry = preview_symmetry(rect, size, symmetry)
        # With the centre lines, `rect` clipped to the document on every axis
        # but a tiled one, where a translate can bring the rest back onto it.
        window = symmetry_source(rect, size, symmetry)
        if window.is_empty:
            return None
        ring, interior = self._masks(shape, style, rect, window)
        if not symmetry.active:
            return window, ring, interior, (window,)  # no symmetry: the masks uncopied
        union = symmetry_union(window, (ring, interior), size, symmetry)
        if union is None:
            return None
        window, (ring, interior), rects = union
        # Outline beats fill across copies as within one.
        interior &= ~ring
        return window, ring, interior, rects

    def _masks(self, shape, style, rect, window):
        """The ring and the interior of the shape inscribed in `rect`,
        sampled over `window`, disjoint."""
        width = int(self.option("width"))
        if shape not in (SHAPE_RECTANGLE, SHAPE_ELLIPSE):
            if style == STYLE_FILLED:
                return _empty_mask(window), filled_mask(shape, rect, window)
            # Grow the sample so the erosion sees the shape beyond the crop.
            solid = filled_mask(shape, rect, window.expanded(width))
            crop = np.s_[width:width + window.h, width:width + window.w]
            interior = erode_mask_square(solid, width)[crop]
            ring = solid[crop] & ~interior
            return ring, _empty_mask(window) if style == STYLE_OUTLINE else interior

        ellipse = shape == SHAPE_ELLIPSE
        if style == STYLE_FILLED:
            solid = spans_to_mask(*shape_spans(rect, window, ellipse=ellipse), window.w)
            return _empty_mask(window), solid

        # Sampled over a window grown by `width` and cropped back after the
        # erosion, so the False pad is right where the shape really ends and
        # cannot draw a false edge where it carries on past the canvas.
        sample = window.expanded(width)
        outer = shape_spans(rect, sample, ellipse=ellipse)
        inner = erode_spans(*outer, width)

        def cropped(left, right):
            rows = slice(width, width + window.h)
            return (
                np.clip(left[rows] - width, 0, window.w),
                np.clip(right[rows] - width, 0, window.w),
            )

        (left, right), (inner_left, inner_right) = cropped(*outer), cropped(*inner)
        # The ring is the solid run minus the eroded one inside it: two runs a
        # row where the eroded run survives, the whole solid run where not.
        hollow = inner_left < inner_right
        ring = spans_to_mask(left, np.where(hollow, inner_left, right), window.w)
        second = np.where(hollow, inner_right, 0), np.where(hollow, right, 0)
        spans_to_mask(*second, window.w, out=ring)
        if style == STYLE_OUTLINE:
            return ring, _empty_mask(window)
        # The eroded run lies inside the solid one, so it is the solid minus the ring.
        return ring, spans_to_mask(inner_left, inner_right, window.w)

    def _paint(self, layer, shape, style, outline_value, fill_value) -> _Paint:
        """The derived settings a shape on `layer` paints with.

        `hard` holds when no anti-aliasing is in effect and the boolean write
        is exact: an indexed layer, Overwrite, or Normal with every value that
        lands opaque. Everything else takes the coverage path.
        """
        indexed = layer.kind is PixelKind.INDEX8
        antialias = bool(self.option("antialias")) and shape != SHAPE_RECTANGLE
        mode = blend_for_layer(self, layer)
        values = (outline_value,) if style == STYLE_OUTLINE else (outline_value, fill_value)
        if style == STYLE_FILLED:
            values = (fill_value,)
        opaque = all(int(value[3]) == 255 for value in values) if not indexed else True
        exact = indexed or mode is OVERWRITE or (mode is BlendMode.NORMAL and opaque)

        def empty(value) -> bool:
            # Every layer mode source-overs, which zeroes an alpha-0 result's RGB.
            return not indexed and int(value[3]) == 0 and mode is not OVERWRITE

        return _Paint(
            antialias=antialias,
            mode=mode,
            indexed=indexed,
            outline_empty=style == STYLE_FILLED or empty(outline_value),
            fill_empty=style == STYLE_OUTLINE or empty(fill_value),
            hard=exact and not antialias,
        )

    def _cover(self, ctx, paint: _Paint, shape, style, anchor, modifiers, x, y, *, preview=False):
        """The coverage path's `_build_copies`: where the shape lands as uint8
        coverage, copies, selection and the per-value drop all applied, or
        None when nothing lands."""
        rect = rect_between(anchor, x, y, square=bool(modifiers & MOD_CONSTRAIN))
        size, symmetry = ctx.document.size, ctx.symmetry
        if preview:
            symmetry = preview_symmetry(rect, size, symmetry)
        window = symmetry_source(rect, size, symmetry)
        if window.is_empty:
            return None
        if paint.antialias:
            width = 0 if style == STYLE_FILLED else int(self.option("width"))
            if shape == SHAPE_ELLIPSE:
                ring, inner, partial = ellipse_coverage(rect, window, width)
            else:
                points = snapped_to_pixels(shape_points(shape, rect))
                ring, inner, partial = polygon_coverage(points, window, width)
            if style == STYLE_OUTLINE:
                inner = np.zeros_like(inner)
                values = ring.reshape(-1)[partial]
                partial = partial[(values > 0) & (values < 255)]
        else:
            ring_mask, interior = self._masks(shape, style, rect, window)
            ring = ring_mask.view(np.uint8) * np.uint8(255)
            inner = interior.view(np.uint8) * np.uint8(255)
            partial = np.zeros(0, dtype=np.intp)
        copies = (window,)
        recount = False
        if symmetry.active:
            union = symmetry_union(window, (ring, inner), size, symmetry)
            if union is None:
                return None
            window, (ring, inner), copies = union
            # Outline beats fill across copies as within one.
            np.minimum(inner, np.uint8(255) - ring, out=inner)
            recount = True
        selection = ctx.document.selection
        if selection is not None:
            # Multiplied in after the union, since the selection is not mirrored.
            clipped = []
            for steps in (ring, inner):
                kept = clip_coverage(steps.astype(np.float32), selection, window)
                clipped.append(
                    np.zeros_like(steps) if kept is None else np.rint(kept).astype(np.uint8)
                )
            ring, inner = clipped
            recount = True
        if paint.outline_empty and ring.any():
            ring = np.zeros_like(ring)
            recount = True
        if paint.fill_empty and inner.any():
            inner = np.zeros_like(inner)
            recount = True
        if not (ring.any() or inner.any()):
            return None
        if recount:
            partial = _partial_pixels(ring, inner)
        if paint.indexed:
            ring, inner = self._stippled(ctx, ring, inner, window, copies)
            partial = np.zeros(0, dtype=np.intp)
        return _Cover(window, ring, inner, copies, partial)

    @staticmethod
    def _stippled(ctx, ring, inner, window, copies):
        """An indexed shape's coverage dithered to 0/255: the outline where
        its own coverage beats the Bayer threshold, the fill where the two
        together do and the outline does not. Per copy, so copies at opposite
        corners share their pattern as the mirror image of each other."""
        pattern = symmetry_pattern(ctx.document.size, ctx.symmetry)
        outline = np.zeros(ring.shape, dtype=bool)
        filled = np.zeros(ring.shape, dtype=bool)
        for copy in copies:
            part = Rect(copy.x - window.x, copy.y - window.y, copy.w, copy.h).slices()
            cr = ring[part].astype(np.float32) / np.float32(255.0)
            total = cr + inner[part].astype(np.float32) / np.float32(255.0)
            outline[part] = stipple_mask(cr, copy.x, copy.y, pattern=pattern)
            filled[part] = stipple_mask(total, copy.x, copy.y, pattern=pattern) & ~outline[part]
        return outline.view(np.uint8) * np.uint8(255), filled.view(np.uint8) * np.uint8(255)

    def _values(self, ctx, style, modifiers):
        """The outline value and the fill value for one drag, in that order.

        One place rather than two, so the preview cannot show a colour the
        commit then writes differently. The secondary fills only where there
        is an outline to tell it apart from.
        """
        outline_value = ctx.value_for(modifiers)
        if style != STYLE_FILLED_OUTLINE:
            return outline_value, outline_value
        return outline_value, ctx.value_for(modifiers ^ MOD_SECONDARY)

    # ------------------------------------------------------------------
    # The live preview
    # ------------------------------------------------------------------

    def _preview(self, ctx, x, y) -> None:
        """Push the shape the drag currently describes, or clear it.

        A move with no press behind it returns without pushing anything: a
        stray event must not clear a preview it did not put up.
        """
        anchor, latched = self._anchor, self._modifiers
        if anchor is None or self._layer_uid is None:
            return
        document = ctx.document
        index = document.layer_index_by_uid(self._layer_uid)
        if index is None:
            ctx.show_floating_preview(None)
            return
        layer = document.layers[index]
        shape, style = self.option("shape"), self.option("style")
        outline_value, fill_value = self._values(ctx, style, latched)
        paint = self._paint(layer, shape, style, outline_value, fill_value)
        if paint.hard:
            built = self._build(ctx, shape, style, anchor, latched, x, y)
            ctx.show_floating_preview(
                None if built is None else self._block(ctx, style, built, latched)
            )
            return
        cover = self._cover(ctx, paint, shape, style, anchor, latched, x, y, preview=True)
        ctx.show_floating_preview(
            None
            if cover is None
            else self._cover_block(ctx, layer, paint, cover, outline_value, fill_value)
        )

    def _cover_block(self, ctx, layer, paint: _Paint, cover: _Cover, outline_value, fill_value):
        """The coverage path's preview block. Normal on truecolour shows the
        paint itself, filled packed through the window as `_block` does, with
        only the partly covered pixels adjusted; every other case shows the
        bytes the commit would land on the latched layer."""
        document = ctx.document
        window, ring, inner = cover.window, cover.ring, cover.inner
        # One style draws one array; the other is all zero.
        if paint.fill_empty:
            mask = ring > 0
        elif paint.outline_empty:
            mask = inner > 0
        else:
            mask = (ring | inner) > 0
        if paint.indexed:
            pixels = np.empty((window.h, window.w), dtype=np.uint8)
            pixels[...] = fill_value
            pixels[ring > 0] = outline_value
        elif paint.mode is BlendMode.NORMAL:
            pixels = np.empty((window.h, window.w, 4), dtype=np.uint8)
            target = pixels.view(np.uint32)[..., 0]
            # Filled through the whole window: the canvas draws nothing outside
            # a block's mask, and a masked write is the slow part.
            target[...] = _packed(outline_value if paint.fill_empty else fill_value)
            if not (paint.outline_empty or paint.fill_empty):
                target[ring > 0] = _packed(outline_value)
            partial = cover.partial
            if partial.size:
                rows = pixels.reshape(-1, 4)
                rows[partial] = _premultiplied_mix(
                    outline_value,
                    fill_value,
                    ring.reshape(-1).take(partial),
                    inner.reshape(-1).take(partial),
                )
        else:
            pixels = np.zeros((window.h, window.w, 4), dtype=np.uint8)
            region = layer.pixels[window.slices()]
            pixels[mask] = _landed(
                region[mask], outline_value, fill_value, ring[mask], inner[mask], paint.mode
            )
        return PixelBlock(
            pixels=pixels,
            kind=document.kind,
            origin=window.top_left,
            palette=document.palette,
            mask=mask,
        )

    def _block(self, ctx, style, built, modifiers):
        """The drag as a block of floating pixels, or None if none survives.

        The values are the ones the commit will write and the mask is the
        footprint it will write them through, selection included: the same
        narrowing the commit does, so the preview cannot offer pixels the
        commit is about to discard.
        """
        document = ctx.document
        window, ring, interior = built
        narrowed, coverage = _narrowed(document.selection, window, ring | interior)
        if narrowed is None:
            return None
        outline_value, fill_value = self._values(ctx, style, modifiers)
        indexed = document.kind is PixelKind.INDEX8
        shape = (window.h, window.w) if indexed else (window.h, window.w, 4)
        make = np.zeros if style == STYLE_OUTLINE else np.empty
        pixels = make(shape, dtype=np.uint8)
        if indexed:
            target = pixels
        else:
            # One packed word per pixel: a 4-tuple broadcast is ~13x slower at 5000x5000.
            target = pixels.view(np.uint32)[..., 0]
            fill_value, outline_value = _packed(fill_value), _packed(outline_value)
        # Filled through the whole window, not through the mask: the canvas draws
        # nothing outside a block's mask, and a masked write is the slow part.
        if style != STYLE_OUTLINE:
            target[...] = fill_value
        if style != STYLE_FILLED:
            target[ring & narrowed] = outline_value
        if coverage is not None:
            # Scaled in this fresh array: the canvas caches a shown block by identity.
            scaled = pixels[..., 3].astype(np.float32) * coverage / np.float32(255.0)
            pixels[..., 3] = np.rint(scaled).astype(np.uint8)
        return PixelBlock(
            pixels=pixels,
            kind=document.kind,
            origin=window.top_left,
            palette=document.palette,
            mask=narrowed,
        )

    # ------------------------------------------------------------------
    # Committing
    # ------------------------------------------------------------------

    def _commit(self, ctx, layer, index, shape, style, built, modifiers) -> None:
        """One write per mask, one invalidation per copy (or one for the
        window when the copies were folded), one history item.

        The selection is applied to the union and **both sub-masks are then
        narrowed to its result**. Narrowing only the union would still record
        the right pixels while writing the wrong ones, which is a shape that
        paints outside the selection and an undo that cannot take it back.

        Each copy's own rect is invalidated rather than the window spanning
        them all, so a shape and its twin at opposite edges recomposite two
        small rects instead of the whole gap between them. The diff still
        covers the window, as one item.
        """
        document = ctx.document
        window, ring, interior, copies = built
        narrowed, coverage = _narrowed(document.selection, window, ring | interior)
        if narrowed is None:
            return
        outline_only = ring & narrowed
        fill_only = interior & narrowed

        outline_value, fill_value = self._values(ctx, style, modifiers)

        pixels = layer.pixels[window.slices()]
        if coverage is not None:
            candidate = pixels.copy()
            candidate[fill_only] = fill_value
            candidate[outline_only] = outline_value
            written = blend_in_place(pixels, candidate, coverage)
            if written is None:
                return
            # The history mask is what the blend moved, faint tail included.
            narrowed, original = written
        else:
            if not (
                _changes_anything(pixels, layer.kind, fill_only, fill_value)
                or _changes_anything(pixels, layer.kind, outline_only, outline_value)
            ):
                # Drawing black on black should not cost an undo press.
                return
            # Taken before either write and over the whole union, in the same
            # row-major boolean-index order as the packed mask below.
            original = pixels[narrowed].copy()
            pixels[fill_only] = fill_value
            pixels[outline_only] = outline_value
        layer.touch()
        for rect in copies:
            ctx.invalidate(rect, layer)
        packed = None if narrowed.all() else pack_mask(narrowed)
        commands.record_pixel_diff(
            document,
            window,
            packed,
            original,
            index,
            description=HISTORY_DESCRIPTIONS[shape],
        )

    def _commit_cover(
        self, ctx, layer, index, shape, paint: _Paint, cover: _Cover, outline_value, fill_value
    ) -> None:
        """The coverage path's commit: what lands on each covered pixel, the
        history item holding only the pixels that moved."""
        document = ctx.document
        window, ring, inner = cover.window, cover.ring, cover.inner
        region = layer.pixels[window.slices()]
        covered = (ring | inner) > 0
        before = region[covered]
        if paint.indexed:
            out = np.where(ring[covered] > 0, np.uint8(outline_value), np.uint8(fill_value))
            moved = out != before
        else:
            out = _landed(
                before, outline_value, fill_value, ring[covered], inner[covered], paint.mode
            )
            moved = (out != before).any(axis=1)
        if not moved.any():
            # Drawing black on black should not cost an undo press.
            return
        changed = np.zeros(covered.shape, dtype=bool)
        changed[covered] = moved
        original = region[changed]
        region[changed] = out[moved]
        layer.touch()
        for rect in cover.copies:
            ctx.invalidate(rect, layer)
        packed = None if changed.all() else pack_mask(changed)
        commands.record_pixel_diff(
            document,
            window,
            packed,
            original,
            index,
            description=HISTORY_DESCRIPTIONS[shape],
        )


__all__ = [
    "ANTIALIAS_TIP",
    "HISTORY_DESCRIPTIONS",
    "MAX_WIDTH",
    "SHAPE_CHOICES",
    "SHAPE_ELLIPSE",
    "SHAPE_RECTANGLE",
    "STYLE_CHOICES",
    "STYLE_FILLED",
    "STYLE_FILLED_OUTLINE",
    "STYLE_OUTLINE",
    "ShapesTool",
    "filled_mask",
]
