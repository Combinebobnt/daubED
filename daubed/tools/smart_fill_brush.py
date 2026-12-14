"""Smart Fill Brush: paint over a spot, and on release it is filled with
patches copied from around it.

Effects > Texture > Smart Fill with the hole painted rather than selected. The
stroke is the Brush's (size, tip, mirror and tiling, always continuous), and the fill is
the effect's own engine (`ops/smart_fill.py`) handed the painted mask as its
hole, so the two give the same pixels for the same hole and values.

**The stroke only builds a mask; it never writes the layer.** Every dab
accumulates into the Brush's per-stroke coverage buffer and nothing is
flushed, touched or invalidated while dragging, so no layer copy is taken at
the press either (`_needs_scratch`). The mask shows as an uncommitted
selection through `show_selection_preview`, rebuilt once per segment.

**One stroke, one fill.** The fill runs on release, so the tool is never
live: there is nothing held for a commit to land, and Escape mid-stroke only
drops the mask.

**The hole is every pixel the stroke touches at all.** Hardness is 100,
Anti-alias off and the edge hard, whatever the Brush's own options say: a
soft rim would make a hole larger than it looks under Smart Fill's feathered
rule, and an indexed image could not carry it.

**The selection clips the hole, and a feather blends the fill.** The stroke
is clipped by the selection as any brush is, by its support under a feather,
and the fill is then blended back by the selection's coverage inside the
hole, exactly as the effect blends under that selection. A stroke wholly
outside the selection fills nothing and records nothing.

**The options are the tool's own**, built from the operation's schema so the
ranges and defaults follow it, with tips worded for a stroke. They are not
shared with the menu item: the effect is fixed here, and shared values would
be editable only through a dialog that refuses to open without a selection.

**The fill runs in a bar with Cancel**, shown once it has run long enough to
be noticed. Cancel leaves the layer as it was and records nothing. A fill
with no patch outside the hole, a hole covering the whole layer, or one too
large for the search radius cap says so in the status bar instead.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from daubed.core.geometry import Rect, bounding_rect_of_mask
from daubed.core.inpaint import SEARCH_RADIUS_RANGE, NoSourcePatch
from daubed.core.layer import BlendMode
from daubed.core.progress import Cancelled
from daubed.core.selection import Selection
from daubed.core.stamp import dab_coverage
from daubed.tools.base import BoolOption, ChoiceOption, IntOption, ToolContext
from daubed.tools.brush import MIN_SIZE, BrushTool
from daubed.tools.stroke import MAX_SIZE, tip_option

#: The operation's options this tool offers, in the operation's order.
#: Search radius is left at its default: it applies only under Whole layer,
#: and the fill raises it to fit the stroke anyway.
FILL_OPTIONS = (
    "sample_area",
    "sample_from",
    "fill_direction",
    "patch_size",
    "variation",
    "seed",
)

#: The operation's tips, reworded for a stroke; any not named keeps its own.
_TIPS = {
    "sample_area": (
        "How wide a band around the stroke patches are copied from. Ignored "
        "when Sample from is Whole layer."
    ),
    "sample_from": (
        "Which part of the band to copy from: all of it, only beside the "
        "stroke, only above and below it, or the whole layer outside the stroke."
    ),
    "fill_direction": (
        "The order the stroke fills in: from its edges toward the centre, from "
        "the centre out, or at random from the seed."
    ),
    "seed": (
        "Which random pick to make. Has no effect at Variation 0 unless Fill "
        "direction is Random. Every stroke uses it until it is changed."
    ),
}

WHOLE_LAYER_REASON = (
    "The stroke covers the whole layer, so there is nothing left to copy from."
)
NO_SOURCE_REASON = (
    "Nothing to copy from around the stroke: no whole patch fits outside it. "
    "Try a smaller Patch size or another Sample from."
)
LAYER_CHANGED_REASON = (
    "The active layer changed during the stroke, so nothing was filled."
)

HISTORY_DESCRIPTION = "Smart Fill Brush"

#: Below the effect's 50, which is sized for a selected region: around a
#: 6 px stroke, 16 fills in about a fifth of the time (0.1 s against 0.5 s
#: at 1024x1024, measured) from context nearer the spot.
DEFAULT_SAMPLE_AREA = 16


class SmartFillBrushTool(BrushTool):
    """A brush whose stroke marks a hole that Smart Fill fills on release."""

    name = "smart_fill_brush"
    title = "Smart Fill Brush"
    history_description = HISTORY_DESCRIPTION

    #: There is no second value for the other button to paint.
    wants_secondary_drag = False

    def __init__(self) -> None:
        super().__init__()
        #: Clips the stroke in place of a feathered selection: its support.
        self._clip: Selection | None = None
        #: The stroke's painted bounds so far, `[left, top, right, bottom]`.
        self._mask_box: list[int] | None = None
        #: The finished stroke's hole, kept by `_stroke_finished` for the
        #: fill that runs after the base release has reset the stroke.
        self._hole: np.ndarray | None = None

    def options_schema(self) -> tuple[IntOption | BoolOption | ChoiceOption, ...]:
        from daubed.ops.smart_fill import SmartFillOperation

        fill = {option.name: option for option in SmartFillOperation().options_schema()}
        fill_options = []
        for name in FILL_OPTIONS:
            option = fill[name]
            changes = {}
            if name in _TIPS:
                changes["tip"] = _TIPS[name]
            if getattr(option, "randomize_on_open", False):
                changes["randomize_on_open"] = False
            if name == "sample_area":
                changes["default"] = DEFAULT_SAMPLE_AREA
            fill_options.append(dataclasses.replace(option, **changes) if changes else option)
        return (
            IntOption(
                name="size",
                label="Size",
                minimum=MIN_SIZE,
                maximum=MAX_SIZE,
                default=9,
                suffix=" px",
                tip="Brush width, in pixels. Everything the stroke touches is filled.",
            ),
            tip_option(),
            *fill_options,
        )

    def fill_values(self) -> dict:
        """The fill's values as the operation takes them."""
        return {name: self.option(name) for name in FILL_OPTIONS}

    # ------------------------------------------------------------------
    # The stroke: a mask, never a write
    # ------------------------------------------------------------------

    def _hardness(self) -> int:
        return 100

    def _antialias(self) -> bool:
        return False

    def _stipple(self, layer) -> bool:
        return False

    def _blend_mode(self, layer) -> BlendMode:
        return BlendMode.NORMAL

    def _needs_coverage(self, layer, value) -> bool:
        return True

    def _spacing(self) -> int:
        # Continuous always: a gap between dabs would leave specks unfilled.
        return 1

    def _needs_scratch(self) -> bool:
        return False

    def _note_copy(self, clipped) -> None:
        # No scratch: the stroke writes nothing that would need putting back.
        pass

    def _begin_stroke(self, ctx: ToolContext) -> None:
        super()._begin_stroke(ctx)
        self._mask_box = None
        self._hole = None
        selection = ctx.document.selection
        self._clip = None
        if selection is not None and selection.coverage is not None:
            # Clipped by the support, so the hole is everything the feather
            # reaches; the coverage itself blends the fill back afterwards.
            rect = ctx.document.rect
            self._clip = Selection.from_mask(rect, selection.filled_coverage_window(rect) > 0)

    def _stamp(self, layer, x, y, size, value, selection=None, *, side):
        if self._coverage is None:
            return None
        if self._clip is not None:
            selection = self._clip
        kernel = dab_coverage(side, 100, False, self._tip())
        return self._accumulate(
            kernel, self._clipped_rect(kernel.shape[0], x, y, size), value, selection
        )

    def _end_segment(self, layer) -> None:
        # The mask is the whole product of a segment: nothing to write.
        self._pending = []

    def _finish_segment(self, ctx: ToolContext, layer, bounds) -> None:
        self._end_segment(layer)
        if not bounds:
            return
        self._painted = True
        box = self._mask_box
        for left, top, right, bottom in bounds.values():
            if box is None:
                box = [left, top, right, bottom]
            else:
                box = [min(box[0], left), min(box[1], top), max(box[2], right), max(box[3], bottom)]
        self._mask_box = box
        rect = Rect(box[0], box[1], box[2] - box[0] + 1, box[3] - box[1] + 1)
        ctx.show_selection_preview(Selection.from_mask(rect, self._coverage[rect.slices()] > 0))

    def _stroke_finished(self) -> None:
        if self._painted and self._coverage is not None:
            self._hole = self._coverage > 0

    def _reset(self) -> None:
        super()._reset()
        self._clip = None
        self._mask_box = None

    def on_cancel(self, ctx: ToolContext) -> None:
        if self._layer is not None:
            ctx.show_selection_preview(None)
        self._hole = None
        super().on_cancel(ctx)

    # ------------------------------------------------------------------
    # The fill
    # ------------------------------------------------------------------

    def on_release(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        layer = self._layer
        if layer is None:
            return
        super().on_release(ctx, x, y, modifiers)
        ctx.show_selection_preview(None)
        hole, self._hole = self._hole, None
        if hole is None:
            return
        document = ctx.document
        # The fill reads and writes the active layer; the stroke latched its own.
        if document.layers[document.active_index] is not layer:
            ctx.show_status(LAYER_CHANGED_REASON)
            return
        self._fill(ctx, layer, hole)

    def _fill(self, ctx: ToolContext, layer, hole: np.ndarray) -> None:
        from daubed.ops.smart_fill import (
            SAMPLE_LAYER,
            commit_fill,
            hole_needed_radius,
            patch_size_of,
            smart_fill_hole_render,
            too_large_reason,
        )

        document = ctx.document
        if not hole.any():
            return
        if hole.all():
            ctx.show_status(WHOLE_LAYER_REASON)
            return
        rect = bounding_rect_of_mask(hole)
        values = self.fill_values()
        if values["sample_from"] == SAMPLE_LAYER:
            patch_size = patch_size_of(values)
            if hole_needed_radius(hole, rect, patch_size) > SEARCH_RADIUS_RANGE[1]:
                ctx.show_status(too_large_reason(patch_size, "stroke"))
                return
        coverage = None
        selection = document.selection
        if selection is not None and selection.coverage is not None:
            coverage = selection.filled_coverage_window(document.rect)
            coverage[~hole] = 0
        try:
            with ctx.open_progress(self.title, cancellable=True) as progress:
                render = smart_fill_hole_render(document, rect, hole, coverage, values, progress)
                if render is None:
                    return
                # The fill runs here, inside the bar; `commit_fill` reuses it.
                render(rect)
        except Cancelled:
            return
        except NoSourcePatch:
            ctx.show_status(NO_SOURCE_REASON)
            return
        bounds = commit_fill(document, rect, render, HISTORY_DESCRIPTION)
        if bounds is not None:
            ctx.invalidate(bounds, layer)


__all__ = [
    "DEFAULT_SAMPLE_AREA",
    "FILL_OPTIONS",
    "HISTORY_DESCRIPTION",
    "LAYER_CHANGED_REASON",
    "NO_SOURCE_REASON",
    "WHOLE_LAYER_REASON",
    "SmartFillBrushTool",
]
