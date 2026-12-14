"""Eraser tool: the Brush writing "nothing" instead of a colour.

`BrushTool` already owns everything the Eraser needs: the per-stroke coverage
buffer, accumulate-by-maximum from the stroke's `before` clone, the
`dab_coverage` ramp, the selection clip and the Smooth/Stipple branch with its
indexed forcing. What differs is the one thing that separates every stroke
tool here: what a single dab writes.

**Truecolour erased means alpha zero with RGB kept.** Two incompatible
conventions for "erased" already exist in this tree: `clipboard.empty_value`
writes transparent black, whole pixel, and `ops/morphology.py`'s Erode zeroes
alpha only, RGB left alone, on the grounds that alpha 0 already makes the RGB
invisible. The Eraser has to take the second one, and not as a style
preference: a partial erase cannot zero RGB, because at alpha 128 the RGB is
still visible, and if the hard path zeroed RGB while the soft path did not,
hardness 100 and 99 would disagree about more than their edge. The preserved
RGB is in-session and single-layer only: flattening a multi-layer stack still
writes transparent black on the way out, per `core/flatten.py`'s own
straight-alpha convention.

**Indexed erasing has no per-pixel alpha to zero at all.** The only alpha in
an indexed document is `Palette.entries[:, 3]`, per index, so "erase" there
can only mean writing an index whose alpha is zero: the palette's transparent
index, exactly `clipboard.empty_value`'s indexed branch.

**Anti-alias is the Brush's own option, the same declaration**, with the same
derivation (`BrushTool._antialias`): a soft rim whatever the hardness, the
Round tip only from size 3, every tip at sizes 1 and 2. On an indexed layer
an anti-aliased rim stipples the transparent index, as a soft edge or a
partial strength already does, so it needs the coverage buffer there even at
hardness 100 (`_needs_coverage`). Zoomed in, its dabs sit between pixels
through `_stamp_fine`, which has to substitute the erase value exactly as
`_stamp` does, or an indexed rim would stipple the drawing colour's index.
Smoothing is the Brush's alone: the Eraser declares none, so its strokes
are never averaged.

**`self._empty is None` is a second guard, not the only one.** The Tools
dock greys the row when a document has no transparent index to erase to
(`availability` below), but correctness does not rest on the UI having
greyed anything: a document swapped in under an already-selected Eraser hits
this guard directly.
"""

from __future__ import annotations

import numpy as np

from daubed.core import clipboard
from daubed.core.layer import BlendMode, PixelKind
from daubed.core.stamp import composite_erase
from daubed.tools.base import (
    Availability,
    BoolOption,
    ChoiceOption,
    IntOption,
    ToolContext,
)
from daubed.tools.brush import MIN_SIZE, BrushTool
from daubed.tools.paint_options import antialias_option, edge_option, hardness_option
from daubed.tools.stroke import MAX_SIZE, MAX_SPACING, tip_option

#: Why the Eraser is unavailable on an indexed image whose palette has no
#: transparent entry. Short, because it is what the status bar shows, and a
#: message longer than about 52 characters is elided there, losing its tail.
NO_EMPTY_TO_ERASE_TO = "Cannot erase: this palette has no transparent index."

ERASER_EDGE_TIP = "How a partly covered pixel is erased. Indexed images always stipple."


class EraserTool(BrushTool):
    """The Brush's shape, writing alpha out instead of a colour in."""

    name = "eraser"
    title = "Eraser"
    history_description = "Eraser"

    def __init__(self) -> None:
        super().__init__()
        #: The value a dab writes, latched once per stroke in `on_press`.
        #: `None` means this document has nothing to erase to, the second
        #: guard the module docstring describes.
        self._empty = None

    @classmethod
    def availability(cls, document) -> Availability:
        if document is not None and not document.can_add_blank_layer():
            return Availability(False, NO_EMPTY_TO_ERASE_TO)
        return Availability(True)

    def options_schema(self) -> tuple[IntOption | BoolOption | ChoiceOption, ...]:
        return (
            IntOption(
                name="size",
                label="Size",
                minimum=MIN_SIZE,
                maximum=MAX_SIZE,
                default=7,
                suffix=" px",
                tip="Eraser width, in pixels.",
            ),
            tip_option(),
            hardness_option(100),
            IntOption(
                name="strength",
                label="Strength",
                minimum=1,
                maximum=100,
                default=100,
                suffix=" %",
                tip="How much alpha one stroke can take out. A second stroke "
                "takes out more.",
            ),
            antialias_option(),
            edge_option(tip=ERASER_EDGE_TIP),
            IntOption(
                name="spacing",
                label="Spacing",
                minimum=1,
                maximum=MAX_SPACING,
                default=1,
                suffix=" px",
                tip="Distance between dabs along the stroke. 1 is continuous.",
            ),
        )

    # ------------------------------------------------------------------
    # Pointer handling
    # ------------------------------------------------------------------

    def on_press(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        # Latched before `StrokeTool.on_press` opens the scratch: a stroke
        # that is going to write nothing must not pay for a clone first.
        try:
            self._empty = clipboard.empty_value(ctx.document)
        except ValueError:
            self._empty = None
            return
        super().on_press(ctx, x, y, modifiers)

    def _reset(self) -> None:
        super()._reset()
        self._empty = None

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def _blend_mode(self, layer) -> BlendMode:
        # Declares no `blend` option, and an erase has no colour to blend.
        return BlendMode.NORMAL

    def _needs_coverage(self, layer, value) -> bool:
        # A truecolour layer always takes the coverage path: only
        # `composite_erase` keeps RGB under a zeroed alpha. An indexed one
        # needs the buffer for a stippled hole, at strength or hardness below
        # 100 or with an anti-aliased rim. `value` plays no part: an erase
        # takes alpha out whatever colour the Brush would have painted.
        if layer.kind is not PixelKind.INDEX8:
            return True
        return (
            self._hardness() < 100
            or self._antialias()
            or int(self.option("strength")) < 100
        )

    def _stamp(self, layer, x, y, size, value, selection=None, *, side):
        if self._empty is None:
            return None
        return super()._stamp(layer, x, y, size, self._empty, selection, side=side)

    def _stamp_fine(self, layer, kernel, left, top, size, value, selection):
        # The between-pixels dab, `_stamp`'s twin: the stroke hands it the
        # drawing colour, which an indexed write would otherwise stipple.
        if self._empty is None:
            return None
        return super()._stamp_fine(layer, kernel, left, top, size, self._empty, selection)

    def _write(self, region, before, coverage, value, origin_x, origin_y, stipple):
        # Scaled after accumulation, not before: dabs accumulate by maximum
        # on the unscaled kernel, so lowering strength mid-stroke changes
        # what the rest of the stroke writes without rewriting what it
        # already did. One stroke therefore caps at `strength` percent; a
        # second stroke, recomputing from the layer as it now stands, takes
        # out more.
        coverage = coverage * (int(self.option("strength")) / 100.0)
        if before.ndim == 2:
            # Indexed: the only alpha there is belongs to the index, so a
            # stippled hole is a stippled write of the transparent index.
            painted = self._stipple_mask(coverage, origin_x, origin_y)
            region[:] = before
            region[painted] = value
        elif stipple:
            # A binary mask through the compositor, not `value` (which is
            # `(0, 0, 0, 0)` here): writing `value` on this branch would put
            # transparent black into a truecolour layer, exactly the
            # convention the module docstring rejects, and it would mean
            # Edge=Smooth kept RGB while Edge=Stipple destroyed it on the
            # same document.
            painted = self._stipple_mask(coverage, origin_x, origin_y)
            region[:] = composite_erase(before, painted.astype(np.float32))
        else:
            region[:] = composite_erase(before, coverage)


__all__ = ["EraserTool", "NO_EMPTY_TO_ERASE_TO"]
