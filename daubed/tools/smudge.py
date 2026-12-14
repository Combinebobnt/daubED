"""Smudge: drag to pull the colours under the dab along the stroke.

**The carried buffer.** Each dab picks up some of the pixels under it into a
buffer the size of the dab and lays the buffer back down, so what the stroke
started on travels with it and thins out as it goes. Per dab, with `P` the
live patch under the dab (premultiplied float RGBA), `B` the buffer, `s` the
strength as a fraction and `M` the dab's coverage kernel times the
selection's coverage:

1. Pick up: `B = s * B + (1 - s) * P`. A pixel of `B` with nothing in it yet
   takes `P` outright, so the first dab of a stroke writes nothing.
2. Deposit: `P' = P + (B - P) * M`, written back unpremultiplied.

`B` stays float across dabs and is never rounded, so a long stroke does not
drift by rounding. Strength 0 changes nothing; strength 100 at hardness 100
drags the press patch unchanged, a pixel push. The buffer is held in the dab's
own coordinates, so it moves with the pointer.

**It reads the live layer, the opposite of the Clone Stamp.** Clone reads the
stroke's press-time scratch so a stroke cannot copy its own output; a smudge
*is* a stroke carrying its own output forward, so the direction of the drag
and its path are the feature. Undo and cancel are unaffected: the shared
stroke machinery notes each copy's clipped rect before the copy is written,
and a smudge reads and writes only inside that rect.

**Mixing is premultiplied**, for the reason `core.stamp.blend_through` gives:
a straight-alpha lerp drags the RGB hidden under transparent pixels into view.
Dragging colour over transparency deposits it with partial alpha, and dragging
transparency over colour thins it, down to nothing at strength 100. A pixel
whose result rounds to alpha 0 keeps its own RGB, so one that was transparent
and stays so keeps its bytes. A pixel the kernel does not reach is never
rewritten.

**An indexed image dithers the smear instead of mixing it.** The buffer holds
indices, and both steps above become a stipple through the stroke's
document-anchored Bayer lookup: pick-up takes the live index where a uniform
`1 - s` stipples on, and deposit writes the carried index where `M` does. Every
written pixel is therefore the carried index or the one already there, so no
palette lookup happens and nothing is quantised. Mixing colours and mapping the
result back to the palette would break the rule that indices are
authoritative: a palette with a colour duplicating its transparent entry would
punch holes. Mirrored and tiled copies dither as images of each other, as a
soft Brush dab's do.

**The canvas edge.** A pixel of the buffer first sampled off the canvas holds
nothing, and deposits nothing until a later dab samples it on the canvas.
Without that, a drag starting in the overscroll would paint transparent black.

**Mirror and tiling.** Each copy `core.geometry.symmetry_copies` stamps keeps
its own buffer, keyed on its flips and lattice translation, so each mirror
image smears its own neighbourhood in its own direction, as each copy of a
Brush dab is its own dab. A copy not stamped at the previous painted point (it
left the canvas, was dropped as a duplicate on the mirror axis, or is new)
starts a fresh buffer, and every buffer not stamped at the previous point is
dropped, which bounds the memory by the copy limit rather than by the length
of the stroke. A consequence: a smear does not carry across a glued tiling
seam, since the copy entering on the far side is a different copy and starts
its own.

**Written per dab, unlike the Brush**, whose batched write is correct only
because each of its pixels depends on the stroke's original pixels and its
final coverage alone. A smudge dab depends on the one before it by design.
"""

from __future__ import annotations

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.layer import PixelKind
from daubed.core.selection import clip_coverage
from daubed.core.stamp import dab_coverage
from daubed.tools.base import ChoiceOption, IntOption
from daubed.tools.paint_options import hardness_option
from daubed.tools.stroke import MAX_SIZE, MAX_SPACING, StrokeTool, tip_option

#: The buffer key of a dab stamped outside `_paint`, which sets no copy key.
_PRIMARY = (False, False, 0, 0)


class SmudgeTool(StrokeTool):
    """Drag to carry the colours under the dab along the stroke."""

    name = "smudge"
    title = "Smudge"
    history_description = "Smudge"

    #: A smudge paints no colour, so there is no secondary value to choose.
    wants_secondary_drag = False

    def __init__(self) -> None:
        super().__init__()
        #: Copy key -> [buffer, validity, serial last stamped at]. None
        #: outside a stroke.
        self._buffers: dict | None = None
        #: Counts the painted points of a stroke, and the `_step` value the
        #: current one was seen at: `_step` is constant across one point's
        #: copies and differs between points.
        self._serial = 0
        self._serial_step: int | None = None

    def options_schema(self) -> tuple[IntOption | ChoiceOption, ...]:
        return (
            IntOption(
                name="size",
                label="Size",
                minimum=1,
                maximum=MAX_SIZE,
                default=7,
                suffix=" px",
                tip="Smudge width, in pixels.",
            ),
            tip_option(),
            hardness_option(50),
            IntOption(
                name="strength",
                label="Strength",
                minimum=0,
                maximum=100,
                slider=True,
                default=50,
                suffix=" %",
                tip="How far the colour under the dab is carried. 0 leaves "
                "the image alone.",
            ),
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
    # The stroke
    # ------------------------------------------------------------------

    def _begin_stroke(self, ctx) -> None:
        self._buffers = {}
        self._serial = 0
        self._serial_step = None

    def _reset(self) -> None:
        super()._reset()
        self._buffers = None
        self._serial = 0
        self._serial_step = None

    def _note_point(self) -> None:
        """Advance the painted-point serial when `_step` says a new point began.

        Every buffer not stamped at the point before is dropped there, so a
        copy that missed a point starts again and the dict never outgrows one
        point's copies. Asked before a dab is clipped, so a point whose copy
        lies wholly off the canvas still counts as one that copy missed.
        """
        if self._step == self._serial_step:
            return
        previous = self._serial
        self._buffers = {
            k: entry for k, entry in self._buffers.items() if entry[2] == previous
        }
        self._serial += 1
        self._serial_step = self._step

    def _buffer_for(self, key, side: int, shape: tuple[int, ...], dtype):
        """The carried buffer and validity mask of copy `key`, marked stamped
        at this point: fresh when it was not stamped at the previous one, or
        the size or the layer's kind changed."""
        entry = self._buffers.get(key)
        if entry is None or entry[0].shape != shape or entry[0].dtype != dtype:
            entry = [
                np.zeros(shape, dtype=dtype),
                np.zeros((side, side), dtype=bool),
                self._serial,
            ]
            self._buffers[key] = entry
        entry[2] = self._serial
        return entry[0], entry[1]

    def _stamp(self, layer, x, y, size, value, selection=None, *, side):
        if self._buffers is None:
            return None
        self._note_point()
        clipped = self._clipped_rect(side, x, y, size)
        if clipped is None:
            return None
        key = self._copy_key if self._copy_key is not None else _PRIMARY
        left, top, c_left, c_top, c_right, c_bottom = clipped
        box = (
            slice(c_top - top, c_bottom - top + 1),
            slice(c_left - left, c_right - left + 1),
        )
        rect = Rect(c_left, c_top, c_right - c_left + 1, c_bottom - c_top + 1)
        region = layer.pixels[rect.slices()]
        strength = int(self.option("strength")) / 100.0
        kernel = dab_coverage(side, int(self.option("hardness")), tip=self._tip())
        if layer.kind is PixelKind.INDEX8:
            buffer, valid = self._buffer_for(key, side, (side, side), np.uint8)
            weight = clip_coverage(kernel[box], selection, rect)
            if not self._dither_smear(region, buffer[box], valid[box], strength, weight, rect):
                return None
            return c_left, c_top, c_right, c_bottom
        buffer, valid = self._buffer_for(key, side, (side, side, 4), np.float32)

        live = _premultiply(region)
        carried = buffer[box]
        held = valid[box]
        # Pick up. A pixel holding nothing yet takes the patch outright.
        mixed = np.float32(strength) * carried + np.float32(1.0 - strength) * live
        carried[:] = np.where(held[..., None], mixed, live)
        held[:] = True

        weight = clip_coverage(kernel[box], selection, rect)
        if weight is None:
            return None  # picked up, but the selection leaves nowhere to deposit
        deposited = live + (carried - live) * weight[..., None]
        write = (weight > 0) & (deposited != live).any(axis=2)
        if not write.any():
            return None
        region[write] = _unpremultiply(deposited[write], region[write])
        return c_left, c_top, c_right, c_bottom

    def _dither_smear(self, region, carried, held, strength, weight, rect) -> bool:
        """The indexed dab: the same pick-up and deposit, holding indices.

        Pick-up takes the live index where the stroke's stipple of a uniform
        `1 - strength` says so, and deposit writes the carried index where
        the stipple of the kernel (the selection's coverage already folded
        in) does. So every index written is one already in the image, the
        transparent one included, and no palette lookup happens anywhere.
        Strength 100 at hardness 100 is the same exact drag as truecolour.
        True when anything was written.
        """
        live = region.copy()
        uniform = np.full(live.shape, 1.0 - strength, dtype=np.float32)
        picked = self._stipple_mask(uniform, rect.x, rect.y)
        carried[:] = np.where(~held | picked, live, carried)
        held[:] = True
        if weight is None:
            return False  # picked up, but the selection leaves nowhere to deposit
        write = self._stipple_mask(weight, rect.x, rect.y) & (carried != live)
        if not write.any():
            return False
        region[write] = carried[write]
        return True


def _premultiply(pixels: np.ndarray) -> np.ndarray:
    """Straight uint8 RGBA as premultiplied float32 in 0..1."""
    out = pixels.astype(np.float32) / np.float32(255.0)
    out[..., :3] *= out[..., 3:4]
    return out


def _unpremultiply(premultiplied: np.ndarray, original: np.ndarray) -> np.ndarray:
    """Premultiplied float pixels back to straight uint8, each keeping its
    `original` RGB where its alpha rounds to 0, so a transparent pixel left
    transparent keeps the colour hidden under it."""
    alpha = np.clip(premultiplied[..., 3], 0.0, 1.0)
    a8 = np.rint(alpha * 255.0).astype(np.uint8)
    safe = np.where(alpha > 0.0, alpha, 1.0)
    rgb = np.clip(premultiplied[..., :3] / safe[..., None], 0.0, 1.0)
    out = original.copy()
    shows = a8 > 0
    out[shows, :3] = np.rint(rgb[shows] * 255.0).astype(np.uint8)
    out[..., 3] = a8
    return out
