"""Frame Jitter: nudge every Nth animation frame by a pixel or two.

A frame moves when its position in `core.frames.frame_sequence` modulo
**Every** is `every - 1`, so the default (every 2, one pixel down) moves the
odd frames and gives a sprite an idle bob. Positions count visible layers
only: a hidden layer (a skipped frame) is neither moved nor counted, so it
does not flip which frames move.

**Edges clip, never wrap.** Wrapping would carry a sprite's bottom row round
to its top. The strip a frame moves away from is filled with what Canvas Size
fills new area with, `clipboard.empty_value`: transparent black on
truecolour, the palette's transparent index on an indexed image, which is
not assumed to be 0. A palette with no transparent index has nothing to fill
with, so the operation is refused there rather than painting a colour.

Indices move as they are, so this runs on an indexed image with no palette
change. The whole layer moves and a selection is ignored, as the status tip
says. The sprite offset (`grAb`) is left alone: it belongs to the document,
not to one frame. All the frames it moves are recorded as one undo step, and
there is no live preview, since a preview shows the active layer only.
"""

from __future__ import annotations

import numpy as np

from daubed.core.clipboard import empty_value
from daubed.core.frames import TOO_FEW_FRAMES_REASON, frame_sequence
from daubed.core.history import commands
from daubed.core.options import IntOption
from daubed.ops.base import CATEGORY_ANIMATION, MENU_EFFECTS, Availability, Operation

DESCRIPTION = "Frame Jitter"

OFFSET_RANGE = (-4, 4)
DEFAULT_DX = 0
DEFAULT_DY = 1
EVERY_RANGE = (2, 8)
DEFAULT_EVERY = 2

NO_TRANSPARENT_INDEX_REASON = (
    "This palette has no transparent index, so the strip a frame moves away "
    "from would have to be filled with an opaque colour."
)


def shifted(pixels: np.ndarray, dx: int, dy: int, fill) -> np.ndarray:
    """`pixels` moved by `(dx, dy)`, clipped at the edges, with the exposed
    strip set to `fill`."""
    h, w = pixels.shape[:2]
    out = np.empty_like(pixels)
    out[...] = fill
    if abs(dx) >= w or abs(dy) >= h:
        return out
    out[max(dy, 0) : h + min(dy, 0), max(dx, 0) : w + min(dx, 0)] = pixels[
        max(-dy, 0) : h + min(-dy, 0), max(-dx, 0) : w + min(-dx, 0)
    ]
    return out


class FrameJitterOperation(Operation):
    name = "frame_jitter"
    title = "Frame Jitter..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_ANIMATION
    icon = "effect-frame-jitter"
    presets = True
    # Writes the frame sequence, not the active layer.
    per_layer = False
    status_tip = (
        "Move every Nth animation frame by a pixel or two, for an idle bob. "
        "Whole layers move: a selection is ignored."
    )
    # No preview hook, so no checkbox; off should a hook showing one frame appear.
    preview_default = False

    def options_schema(self):
        offset_min, offset_max = OFFSET_RANGE
        every_min, every_max = EVERY_RANGE
        return (
            IntOption(
                name="dx",
                label="Across",
                minimum=offset_min,
                maximum=offset_max,
                default=DEFAULT_DX,
                suffix=" px",
                tip="Positive moves right. The whole layer moves; a selection is ignored.",
                slider=True,
            ),
            IntOption(
                name="dy",
                label="Down",
                minimum=offset_min,
                maximum=offset_max,
                default=DEFAULT_DY,
                suffix=" px",
                tip="Positive moves down. The whole layer moves; a selection is ignored.",
                slider=True,
            ),
            IntOption(
                name="every",
                label="Every",
                minimum=every_min,
                maximum=every_max,
                default=DEFAULT_EVERY,
                suffix=" frames",
                tip="Move the last frame of each run of this many. 2 moves every other frame.",
                slider=True,
            ),
        )

    def availability(self, document) -> Availability:
        if len(frame_sequence(document)) < 2:
            return Availability(False, TOO_FEW_FRAMES_REASON)
        if not document.can_add_blank_layer():
            return Availability(False, NO_TRANSPARENT_INDEX_REASON)
        return Availability(True)

    @staticmethod
    def _written(document, values) -> list[int]:
        """The layer indices `apply` writes: the last frame of each run of
        `every`."""
        every = int(values.get("every", DEFAULT_EVERY))
        return [
            index
            for position, index in enumerate(frame_sequence(document))
            if position % every == every - 1
        ]

    def written_layers(self, document, values):
        return tuple(document.layers[index] for index in self._written(document, values))

    def can_open(self, document) -> Availability:
        # Every decides which frames move, so a lock is judged after the dialog.
        return self.availability(document)

    def apply(self, document, values) -> bool:
        if not self.can_run(document, values).enabled:
            return False
        dx = int(values.get("dx", DEFAULT_DX))
        dy = int(values.get("dy", DEFAULT_DY))
        if dx == 0 and dy == 0:
            return False
        fill = empty_value(document)

        # Every moved frame is built before any layer is written, so a frame
        # that changes nothing never reaches the undo step.
        changed = []
        for index in self._written(document, values):
            pixels = document.layers[index].pixels
            moved = shifted(pixels, dx, dy, fill)
            if not np.array_equal(moved, pixels):
                changed.append((index, moved))
        if not changed:
            return False

        befores = []
        for index, moved in changed:
            layer = document.layers[index]
            befores.append((index, layer.clone_content()))
            layer.pixels[...] = moved
            layer.touch()
        commands.record_snapshots(document, befores, description=DESCRIPTION)
        return True


__all__ = ["FrameJitterOperation", "NO_TRANSPARENT_INDEX_REASON", "shifted"]
