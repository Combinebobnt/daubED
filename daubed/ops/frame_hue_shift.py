"""Hue Shift per Frame: rotate each animation frame's hue a step further than
the frame before it.

Frame `i` of `core.frames.frame_sequence` is shifted by `i * step` degrees
through `core.palette_ops.hsl_shift_rgb`, the routine Hue / Saturation uses,
so frame 0 is left alone and a hidden layer (a skipped frame) is neither
shifted nor counted. **Full cycle** sets the step to 360 divided by the frame
count, so the frame after the last would land back on frame 0's colours and
a looping animation cycles its hue seamlessly.

**Truecolour only.** An indexed document's frames share one palette, so no
frame can be given a hue of its own without requantising, which this program
never does. The refusal is its own reason rather than Hue / Saturation's
selection one, since no selection is involved.

A selection narrows every frame by the same mask. A feathered one shifts
each frame over its whole bounds and blends back through its coverage, so a
partly selected pixel lands partway to its shifted colour. All the frames it
changes are recorded as one undo step. There is no live preview: a preview
shows the active layer only, which would picture one frame's shift as if it
were the whole result.
"""

from __future__ import annotations

import numpy as np

from daubed.core.frames import TOO_FEW_FRAMES_REASON, frame_sequence
from daubed.core.history import commands
from daubed.core.options import BoolOption, IntOption
from daubed.core.palette_ops import hsl_shift_rgb
from daubed.ops.base import CATEGORY_ANIMATION, MENU_EFFECTS, Availability, Operation
from daubed.ops.kernel import masked_candidate

DESCRIPTION = "Hue Shift per Frame"

STEP_RANGE = (-180, 180)
DEFAULT_STEP = 30
DEFAULT_FULL_CYCLE = False

FRAME_PALETTE_REASON = (
    "Frames of an indexed image share one palette, so each frame cannot get "
    "its own hue. Use Image > Convert to Truecolour first."
)


def frame_step(values, frame_count: int) -> float:
    """The hue step between neighbouring frames, in degrees."""
    if bool(values.get("full_cycle", DEFAULT_FULL_CYCLE)):
        return 360.0 / frame_count
    return float(int(values.get("step", DEFAULT_STEP)))


class HueShiftPerFrameOperation(Operation):
    name = "frame_hue_shift"
    title = "Hue Shift per Frame..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_ANIMATION
    icon = "effect-frame-hue-shift"
    presets = True
    # Writes the frame sequence, not the active layer.
    per_layer = False
    status_tip = (
        "Rotate each animation frame's hue one step further than the frame "
        "before it. Truecolour only: an indexed image's frames share one "
        "palette."
    )
    # No preview hook, so no checkbox; off should a hook showing one frame appear.
    preview_default = False

    def options_schema(self):
        step_min, step_max = STEP_RANGE
        return (
            IntOption(
                name="step",
                label="Step",
                minimum=step_min,
                maximum=step_max,
                default=DEFAULT_STEP,
                suffix=" deg",
                tip=(
                    "How far each frame's hue turns past the frame before it. "
                    "The first frame is unchanged."
                ),
                slider=True,
                gradient="hue-delta",
            ),
            BoolOption(
                name="full_cycle",
                label="Full cycle",
                default=DEFAULT_FULL_CYCLE,
                tip=(
                    "Step by 360 degrees divided by the number of frames, so "
                    "a looping animation comes back round to its own colours."
                ),
            ),
        )

    def availability(self, document) -> Availability:
        if document.palette is not None:
            return Availability(False, FRAME_PALETTE_REASON)
        if len(frame_sequence(document)) < 2:
            return Availability(False, TOO_FEW_FRAMES_REASON)
        return Availability(True)

    @staticmethod
    def _written(document) -> list[int]:
        """The layer indices `apply` writes: every frame but the first."""
        return frame_sequence(document)[1:]

    def written_layers(self, document, values):
        return tuple(document.layers[index] for index in self._written(document))

    def apply(self, document, values) -> bool:
        if not self.can_run(document, values).enabled:
            return False
        frames = frame_sequence(document)
        step = frame_step(values, len(frames))
        written = self._written(document)
        selection = document.selection
        if selection is not None and selection.coverage is not None:
            return self._apply_feathered(document, written, step)
        mask = (
            document.selection.to_mask(document.size)
            if document.selection is not None
            else None
        )
        if mask is not None and not mask.any():
            return False

        # Every new frame is built before any layer is written, so a frame
        # that changes nothing never reaches the undo step.
        changed = []
        for position, index in enumerate(written, start=1):
            region = document.layers[index].pixels[:, :, :3]
            source = region if mask is None else region[mask]
            shifted = hsl_shift_rgb(source, hue=position * step)
            if not np.array_equal(shifted, source):
                changed.append((index, shifted))
        if not changed:
            return False

        befores = []
        for index, shifted in changed:
            layer = document.layers[index]
            befores.append((index, layer.clone_content()))
            if mask is None:
                layer.pixels[:, :, :3] = shifted
            else:
                layer.pixels[:, :, :3][mask] = shifted
            layer.touch()
        commands.record_snapshots(document, befores, description=DESCRIPTION)
        return True

    def _apply_feathered(self, document, written, step: float) -> bool:
        """`apply` under a feathered selection: each frame's shift over the
        selection's bounds, blended back through its coverage."""
        selection = document.selection
        rect = selection.bounds.intersect(document.rect)
        if rect.is_empty:
            return False
        changed = []
        for position, index in enumerate(written, start=1):
            original = document.layers[index].pixels[rect.slices()]
            candidate = original.copy()
            candidate[:, :, :3] = hsl_shift_rgb(original[:, :, :3], hue=position * step)
            blended = masked_candidate(original, candidate, selection, rect)
            if not np.array_equal(blended, original):
                changed.append((index, blended))
        if not changed:
            return False

        befores = []
        for index, blended in changed:
            layer = document.layers[index]
            befores.append((index, layer.clone_content()))
            layer.pixels[rect.slices()] = blended
            layer.touch()
        commands.record_snapshots(document, befores, description=DESCRIPTION)
        return True


__all__ = [
    "FRAME_PALETTE_REASON",
    "HueShiftPerFrameOperation",
    "frame_step",
]
