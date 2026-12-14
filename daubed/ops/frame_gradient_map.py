"""Gradient Map per Frame: Gradient Map over every animation frame, with Offset
stepped from each frame to the next, so one gradient cycles.

Frame `i` of `core.frames.frame_sequence` runs at `Offset + i * step`. Every
frame is written, frame 0 included: a gradient map replaces colours, so
skipping the first (as Hue Shift per Frame does, whose first frame is its zero
shift) would leave one frame unmapped. A hidden layer (a skipped frame) is
neither written nor counted. A step of 0 is Gradient Map over all the frames
as one undo step.

**Full cycle** steps by 256 divided by the frame count, so the frame after the
last would land back on frame 0 and a looping animation closes exactly. The
period is 256 because `position_map` wraps by 256, and Repeat leaves it there:
the cycle stays one trip of the whole axis, so N copies pass per loop. It runs
forwards or backwards because nothing else in the dialog says which way the
gradient travels: raising Offset moves a place on the ramp the same way with
Reverse on or off. The offsets stay fractional, since rounding them would make
the steps uneven. Multiply before dividing: `n * (256 / n)` misses 256 at n of
49, 98, 103 and more, so the loop would not close there.

**Wrap follows the cycle.** Full cycle runs with Wrap on whatever is stored,
since a cycle that clips never comes back. With Full cycle off, Wrap off with
a step is a legitimate slide into the ramp's end.

**Truecolour only.** An indexed document's frames share one palette, so no
frame can be given a place on the gradient of its own without rewriting
indices, and Gradient Map on indexed recolours the palette instead.

**Always the window path**, `rgba_region`, so preview and commit run the same
code and the alpha, Map by Alpha and dither cases need no branch. At Keep it
gives the same bytes as Gradient Map's colour path.

**The preview shows the active frame at that frame's own offset**, and is on by
default, unlike the other two Animation effects: the picture is exactly what
that frame becomes, and choosing a gradient blind defeats the dialog. The
stops histogram follows the same offset. A hidden active layer is not a frame
and will not be written, so it previews nothing. The preview shows only where
the frame does: with Frame View off, opaque frames above the active one hide
it.

**The presets are Gradient Map's own**, through `Operation.presets_from`, so an
imported Fire preset is on the list here. A preset saved here holds neither
`cycle` nor `frame_step`: a preset is a look, not a timing. The schema stays
whole, which keeps the Palette range tab, greyed, because a preset from
Gradient Map holds those keys and `preset_store.holds` needs each in the schema
or the combo sits on Custom.
"""

from __future__ import annotations

from typing import Any

from daubed.core.frames import TOO_FEW_FRAMES_REASON, frame_position, frame_sequence
from daubed.core.options import ChoiceOption, IntOption
from daubed.ops.base import CATEGORY_ANIMATION, MENU_EFFECTS, WRITES_ACTIVE, Availability
from daubed.ops.gradient_map import GradientMapOperation
from daubed.ops.rgba_space import apply_rgba_layers

DESCRIPTION = "Gradient Map per Frame"

#: One trip of the gradient: `position_map` wraps Offset by this.
CYCLE_PERIOD = 256.0

CYCLE_OFF = "off"
CYCLE_FORWARDS = "forwards"
CYCLE_BACKWARDS = "backwards"

STEP_RANGE = (-255, 255)
DEFAULT_STEP = 16
DEFAULT_CYCLE = CYCLE_FORWARDS

FRAME_PALETTE_REASON = (
    "Frames of an indexed image share one palette, so each frame cannot get "
    "its own place on the gradient. Use Image > Convert to Truecolour first."
)


def frame_shift(values, position: int, frame_count: int) -> float:
    """How far frame `position` of `frame_count` slides past Offset. `values`
    are effective ones. The cycle multiplies first, so frame `frame_count`
    lands on exactly one period. A document with no frames counts as one."""
    cycle = values["cycle"]
    if cycle == CYCLE_OFF:
        return float(position * values["frame_step"])
    shift = position * CYCLE_PERIOD / max(frame_count, 1)
    return shift if cycle == CYCLE_FORWARDS else -shift


class GradientMapPerFrameOperation(GradientMapOperation):
    name = "frame_gradient_map"
    title = "Gradient Map per Frame..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_ANIMATION
    icon = "effect-frame-gradient-map"
    status_tip = (
        "Run Gradient Map over every animation frame, sliding the gradient "
        "further each frame so it cycles. Truecolour only: an indexed image's "
        "frames share one palette."
    )
    writes = WRITES_ACTIVE
    # Writes the frame sequence, not the active layer.
    per_layer = False
    presets_from = "gradient_map"
    dialog_sections = (("Frames", ("cycle", "frame_step")), *GradientMapOperation.dialog_sections)

    def options_schema(self):
        step_min, step_max = STEP_RANGE
        return (
            *super().options_schema(),
            ChoiceOption(
                name="cycle",
                label="Full cycle",
                choices=(
                    (CYCLE_OFF, "Off"),
                    (CYCLE_FORWARDS, "Forwards"),
                    (CYCLE_BACKWARDS, "Backwards"),
                ),
                default=DEFAULT_CYCLE,
                tip=(
                    "Move each frame by 256 steps divided by the number of "
                    "frames, so a looping animation comes back round to its "
                    "own colours. Off uses Offset per frame instead."
                ),
            ),
            IntOption(
                name="frame_step",
                label="Offset per frame",
                minimum=step_min,
                maximum=step_max,
                default=DEFAULT_STEP,
                tip=(
                    "How far the gradient slides from each frame to the next. "
                    "The first frame runs at Offset itself."
                ),
                slider=True,
            ),
        )

    def availability(self, document) -> Availability:
        if document.palette is not None:
            return Availability(False, FRAME_PALETTE_REASON)
        if len(frame_sequence(document)) < 2:
            return Availability(False, TOO_FEW_FRAMES_REASON)
        return Availability(True)

    def written_layers(self, document, values):
        return tuple(document.layers[index] for index in frame_sequence(document))

    def _effective(self, values: dict[str, Any], document) -> dict:
        """Gradient Map's, with Wrap on while cycling."""
        effective = super()._effective(values, document)
        if effective["cycle"] != CYCLE_OFF:
            effective["wrap"] = True
        return effective

    @staticmethod
    def _needs_window(effective: dict, document) -> bool:
        """Any truecolour document, so preview and commit run one path. Not
        an indexed one: a window there would render garbage with no error."""
        return document is not None and document.palette is None

    @staticmethod
    def _at_frame(effective: dict, position: int, frame_count: int) -> dict:
        """`effective` with frame `position`'s offset. Set after `_effective`,
        whose clamp would truncate a fractional offset and clip it to 255."""
        shift = frame_shift(effective, position, frame_count)
        return {**effective, "offset": effective["offset"] + shift}

    def _active_effective(self, values: dict[str, Any], document) -> dict:
        """The active frame's values. A hidden active layer is not a frame,
        so it reads as frame 0, for the histogram."""
        effective = self._effective(values, document)
        if document is None:
            return effective
        position = frame_position(document, document.active_index) or 0
        return self._at_frame(effective, position, len(frame_sequence(document)))

    def preview_window(self, values: dict[str, Any], document):
        """Gradient Map's window at the active frame's offset, or None on a
        hidden active layer, which `apply` does not write."""
        if document is not None and frame_position(document, document.active_index) is None:
            return None
        return super().preview_window(values, document)

    def apply(self, document, values) -> bool:
        if not self.can_run(document, values).enabled:
            return False
        effective = self._effective(values, document)
        if effective["mix"] == 0:
            return False
        frames = frame_sequence(document)
        runs = (
            (
                index,
                *self._window_transform(self._at_frame(effective, position, len(frames)), document),
            )
            for position, index in enumerate(frames)
        )
        return apply_rgba_layers(document, runs, description=DESCRIPTION)


__all__ = [
    "CYCLE_BACKWARDS",
    "CYCLE_FORWARDS",
    "CYCLE_OFF",
    "CYCLE_PERIOD",
    "FRAME_PALETTE_REASON",
    "GradientMapPerFrameOperation",
    "frame_shift",
]
