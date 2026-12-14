"""The one definition of a document's animation frame sequence.

A document has no frame dimension and no animation mode flag. Its layers are
its frames, read with three rules that every animated codec and every
frame-aware feature share:

- **The bottom layer is frame 0.** Frames run bottom-up, in layer order.
- **A hidden layer is a skipped frame.** It stays in the document and keeps
  its own delay, but no exporter writes it and no frame count includes it.
  Effective visibility therefore decides what an animated save contains;
  showing one frame on screen does not change the stack's visibility.
- **There is no mode flag.** A document is an animation when it carries
  animation data: a loop count, or a delay on any layer, hidden or not.

A loop count of `None` on an animation means "never stated", and every
animated exporter writes it as 0 (loop forever), except a GIF of one frame,
which writes it as play-once (no loop block) so a plain still stays one.
"""

from __future__ import annotations

from bisect import bisect_left

from daubed.core.document import Document
from daubed.core.layer_tree import effectively_visible

#: Why an operation across frames refuses a document with fewer than two.
TOO_FEW_FRAMES_REASON = "Needs at least two visible layers (frames)."

#: The largest loop count a document may carry: GIF's, APNG's and WebP's
#: fields all hold 16 bits, so a larger count could not be saved by any of them.
MAX_LOOP_COUNT = 0xFFFF

GROUPS_LOST = (
    "layer groups are not kept: each layer is still one frame, and a layer "
    "group's opacity and blend mode are not applied to it"
)


def frame_group_losses(doc: Document) -> tuple[str, ...]:
    """Name group compositing settings a layer-by-layer export cannot apply."""
    if any(group.opacity != 1.0 or group.blend_mode is not None for group in doc.layer_groups):
        return (GROUPS_LOST,)
    return ()


def frame_sequence(doc: Document) -> list[int]:
    """The layer indices of `doc`'s frames, bottom (frame 0) first."""
    return [i for i, layer in enumerate(doc.layers) if effectively_visible(doc, layer)]


def is_animation(doc: Document) -> bool:
    """Whether `doc` carries animation data: a loop count, or a delay on any
    layer."""
    return doc.loop_count is not None or any(
        layer.frame is not None for layer in doc.layers
    )


def frame_position(doc: Document, index: int) -> int | None:
    """Where layer `index` falls in `frame_sequence(doc)`, or `None` for a
    hidden (skipped) layer."""
    doc.check_index(index)
    sequence = frame_sequence(doc)
    position = bisect_left(sequence, index)
    return position if position < len(sequence) and sequence[position] == index else None


def frame_step(doc: Document, index: int, delta: int) -> int | None:
    """The layer `delta` frames from layer `index`, wrapping at the ends, or
    `None` with fewer than two frames.

    Walks `frame_sequence`, so a hidden layer is never landed on. From a
    hidden layer, one step forward is the nearest visible layer above it and
    one step back the nearest below.
    """
    sequence = frame_sequence(doc)
    count = len(sequence)
    if count < 2:
        return None
    doc.check_index(index)
    position = bisect_left(sequence, index)
    if position == count or sequence[position] != index:
        # Between the frames below it and the ones above: one step
        # forward lands on the first of those above.
        target = position + delta - 1 if delta > 0 else position + delta
    else:
        target = position + delta
    return sequence[target % count]
