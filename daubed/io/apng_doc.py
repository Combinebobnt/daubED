"""Document <-> APNG bridge, mirroring `png_doc.py`'s shape:
`document_from_apng`/`document_to_apng` either side of `load`/`save`,
implementing the same four-member codec contract (`load`, `save`,
`FORMAT_NAME`, `losses`) every format in this program does.

**Layers are frames, only at this boundary.** `core.Document` itself gains no
frame dimension: one layer per frame, bottom-first (`layers[0]` is frame 0),
each carrying its delay through `Layer.frame`. A hidden layer is a skipped
frame, exactly the way it is a skipped layer for a still flatten.

**Disposal and inter-frame rectangles are recomputed, never preserved.**
`Document.validate()` requires every layer to be exactly the document's
size, so a frame that was a delta rectangle on load is composed to a full
canvas by `apng_codec.decode_frames` before it ever becomes a `Layer`; there
is no delta left to write back on save. Every frame this module writes is
therefore a complete picture, `dispose_op=NONE`, `blend_op=SOURCE`: correct
by construction, and larger on disk than a hand-optimised file. The fidelity
bar this format is held to is the rendered frame sequence, its per-frame
timing, and the loop count, not the byte-for-byte chunk stream.

**The single-exported-layer save path is deliberately identical to
`png_doc.document_to_png`'s.** A single-layer document flattens to exactly
that layer's own pixels (`core.flatten`'s single-plain-layer short circuit),
so the colour type, bit depth, palette and ancillary-chunk decisions a still
PNG save would make are exactly the ones a one-frame APNG save should make
too; reusing that function is what keeps the two from drifting apart one
edge case at a time. The multi-frame branch gathers its facts over every
frame (per-layer, all-or-nothing writeback; alpha and greyness across all
frames) but reaches its colour type through the same
`core.document.truecolour_color_type` rule, and shares every consequence of
that decision through `png_doc._save_consequences`, for the same reason.
"""

from __future__ import annotations

import dataclasses
import os
import struct
from pathlib import Path

import numpy as np

from daubed.core.color_profile import profile_from_png_chunks
from daubed.core.convert import writeback_to_source_palette
from daubed.core.document import (
    Document,
    SourceInfo,
    is_all_grey,
    truecolour_color_type,
)
from daubed.core.frames import frame_group_losses, frame_sequence
from daubed.core.geometry import Point, Size
from daubed.core.layer import BlendMode, FrameInfo, Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import png_doc
from daubed.io.apng_codec import (
    ACTL_CHUNK_TYPE,
    ANIMATION_CHUNK_TYPES,
    BLEND_SOURCE,
    DISPOSE_NONE,
    ApngFrame,
    ApngImage,
    decode_frames,
    encode_frames,
)
from daubed.io.atomic import write_bytes
from daubed.io.png_chunks import PngError
from daubed.io.refusal import SaveRefusal

#: The extension, and what the program calls a file carrying it. The dialog
#: labels are derived from this rather than written out again, so there is
#: one place a format states its own name.
EXTENSION = ".apng"
FORMAT_NAME = "Animated PNG"

#: Written as well as read, so the `save` and `losses` members below
#: are part of the contract `io/formats.py` enforces.
WRITABLE = True

#: A layer that never carried its own delay (built by hand, or loaded from a
#: non-animated source and then exported as an animation) exports at this
#: delay: a plain, unremarkable default rather than a refusal.
DEFAULT_DELAY_MS = 100

OPACITY_BLEND_LOST = (
    "per-layer opacity and blend mode have no meaning once a layer becomes "
    "an animation frame and will not be saved"
)
DISPOSAL_RECOMPUTED_WARNING = (
    "this animation's frame disposal and inter-frame rectangle optimisation "
    "are recomputed on save, not preserved: every frame is written as a "
    "complete picture, which is larger but plays back identically"
)
ALL_HIDDEN_REFUSED = (
    "every layer in this document is hidden; there is nothing to "
    "export as an animation frame"
)


class ApngRefusal(PngError, SaveRefusal):
    """A document an animated PNG cannot hold, refused before writing."""


def arrived_from_animation(doc: Document) -> bool:
    """Whether `doc` was composed from an animated file on load, of any of
    the three animated formats (APNG, GIF, WebP), which is what the
    recomputed-disposal warning is about: that file's own disposal and frame
    rectangles are what a save does not keep. `losses` here, `gif_doc.losses`
    and `webp_doc.losses` all ask this one predicate, so an animation opened
    as one format and saved as another gets the same answer from each.

    An APNG is recognised by the chunk types only an animated PNG has, kept
    in `doc.source` (a shape shared with `png_doc`'s own `_animation_chunks`,
    but a bool rather than which chunks). A GIF or WebP load keeps no
    `source`, so it sets `Document.from_animated_gif` or
    `Document.from_animated_webp` instead. A loop count alone is not
    provenance: a hand-built animation can carry one and has no source file
    whose disposal could be lost.

    **A one-frame APNG is not an animation here**, matching GIF and WebP,
    whose flags are set only for two or more frames: with one frame there is
    nothing inter-frame to lose. The count is the stored `acTL`'s own, so
    deleting layers after opening does not change the answer.
    """
    if doc.from_animated_gif or doc.from_animated_webp:
        return True
    if doc.source is None:
        return False
    for name, data in doc.source.ancillary:
        if name == ACTL_CHUNK_TYPE and len(data) >= 4:
            return struct.unpack(">I", data[:4])[0] > 1
    return any(name in ANIMATION_CHUNK_TYPES for name, _ in doc.source.ancillary)


def _without_animation_markers(doc: Document) -> Document:
    """A view of `doc` whose `source` has no acTL/fcTL/fdAT markers, for
    borrowing `png_doc.document_to_png`'s colour type, bit depth, palette and
    chunk-slot decisions without it also seeing (and wrongly warning about)
    chunks this save is not flattening away. A document loaded from a
    previous animated file still carries those markers in `doc.source`; this
    save is writing another animation, not a still, so they do not apply.

    Shares `doc.warnings` and `doc.layers` by reference with the real
    document: only `source` is replaced, so `document_to_png`'s warning
    mutations still land on the real document.
    """
    if doc.source is None:
        return doc
    if not any(name in ANIMATION_CHUNK_TYPES for name, _ in doc.source.ancillary):
        return doc
    stripped = dataclasses.replace(
        doc.source,
        ancillary=tuple(
            (n, d) for n, d in doc.source.ancillary if n not in ANIMATION_CHUNK_TYPES
        ),
        chunk_order=tuple(
            t for t in doc.source.chunk_order if t not in ANIMATION_CHUNK_TYPES
        ),
    )
    return dataclasses.replace(doc, source=stripped)


def _narrow_grey_frames(
    layers: list[Layer], color_type: int, source_depth: int
) -> tuple[list[np.ndarray], int]:
    """Every frame back to greyscale at one shared depth: IHDR has a single
    bit depth, so one frame needing 8 bits promotes them all."""
    narrowed = [
        png_doc._narrow_grayscale(layer.pixels, color_type, source_depth)
        for layer in layers
    ]
    bit_depth = max(depth for _, depth in narrowed)
    if any(depth != bit_depth for _, depth in narrowed):
        narrowed = [
            png_doc._narrow_grayscale(layer.pixels, color_type, bit_depth)
            for layer in layers
        ]
    return [pixels for pixels, _ in narrowed], bit_depth


def _frame_delay(layer: Layer) -> int:
    return layer.frame.delay_ms if layer.frame is not None else DEFAULT_DELAY_MS


def _shape_frame_pixels(pixels: np.ndarray, color_type: int, bit_depth: int) -> np.ndarray:
    """One frame's decoded pixels, reshaped exactly the way
    `png_doc.document_from_png` reshapes a still image of the same colour
    type: indexed and RGBA pass through, RGB gains an opaque alpha channel,
    grayscale (with or without alpha) expands to RGBA. The warnings for the
    colour-type-wide consequences of that are the caller's job, once per file
    rather than once per frame.
    """
    if color_type in (3, 6):
        return np.ascontiguousarray(pixels)
    if color_type == 2:
        out = np.empty((*pixels.shape[:2], 4), dtype=np.uint8)
        out[:, :, :3] = pixels
        out[:, :, 3] = 255
        return out
    if color_type in (0, 4):
        return png_doc._expand_grayscale(pixels, bit_depth, has_alpha=color_type == 4)
    raise PngError(f"unsupported colour type {color_type}")


# ----------------------------------------------------------------------
# APNG -> Document
# ----------------------------------------------------------------------


def document_from_apng(img: ApngImage, path: str | None = None) -> Document:
    """Build an editable Document from a decoded animated PNG: one layer per
    frame, bottom-first, each carrying its delay."""
    warnings = list(img.warnings)
    save_bit_depth = img.bit_depth

    if img.color_type == 3:
        if img.palette is None:
            raise PngError("indexed APNG has no palette")
        palette = Palette.from_rgb_bytes(img.palette, img.trns)
        kind = PixelKind.INDEX8
    else:
        palette = None
        kind = PixelKind.RGBA8
        save_bit_depth = 8
        if img.trns:
            warnings.append(
                png_doc.TRNS_DROPPED_WARNING.format(color_type=img.color_type)
            )
        if img.color_type not in (0, 2, 4, 6):
            raise PngError(f"unsupported colour type {img.color_type}")

    layers = [
        Layer(
            pixels=_shape_frame_pixels(frame.pixels, img.color_type, img.bit_depth),
            name=f"Frame {i + 1}",
            frame=FrameInfo(delay_ms=frame.delay_ms),
        )
        for i, frame in enumerate(img.frames)
    ]

    source = SourceInfo(
        color_type=img.color_type,
        bit_depth=img.bit_depth,
        chunk_order=tuple(img.chunk_order),
        ancillary=tuple((c.type, c.data) for c in img.ancillary),
        normalized=img.normalized,
        path=path,
        loaded_palette=palette,
    )
    color_profile, profile_warnings = profile_from_png_chunks(
        source.ancillary, greyscale=img.color_type in (0, 4)
    )
    warnings.extend(profile_warnings)

    doc = Document(
        size=Size(img.width, img.height),
        kind=kind,
        layers=layers,
        palette=palette,
        save_bit_depth=save_bit_depth,
        active_index=0,
        offsets=Point(*img.grab) if img.grab is not None else None,
        resolution=img.phys,
        color_profile=color_profile,
        source=source,
        warnings=warnings,
        loop_count=img.num_plays,
    )
    doc.validate()
    return doc


# ----------------------------------------------------------------------
# Document -> APNG
# ----------------------------------------------------------------------


def document_to_apng(doc: Document) -> ApngImage:
    """Render a Document to the `ApngImage` the codec writes: hidden layers
    skipped, every visible one becoming a full-canvas frame."""
    doc.sync_save_bit_depth()
    doc.validate()
    reason = refusal(doc)
    if reason is not None:
        raise ApngRefusal(reason)

    export_layers = [doc.layers[i] for i in frame_sequence(doc)]

    if bakes_blending(doc):
        # Exactly the still-PNG decision, reused rather than re-derived: see
        # the module docstring for why that is safe.
        frame_doc = _without_animation_markers(doc)
        if doc.layer_groups:
            # This is one animation frame, not a flatten of the group tree.
            # Keep the layer's own blending and uid for PNG format arbitration.
            frame_doc = dataclasses.replace(
                frame_doc, layers=[dataclasses.replace(export_layers[0], group_uid=None)],
                layer_groups=(), active_index=0, active_group=None,
            )
        still = png_doc.document_to_png(frame_doc)
        color_type = still.color_type
        bit_depth = still.bit_depth
        palette_bytes = still.palette
        trns_bytes = still.trns
        ancillary = list(still.ancillary)
        chunk_order = list(still.chunk_order)
        grab = still.grab
        normalized = still.normalized
        frame_arrays = [still.pixels]
    else:
        if doc.kind is PixelKind.INDEX8:
            assert doc.palette is not None  # guaranteed by validate()
            color_type = 3
            palette_bytes = doc.palette.to_rgb_bytes()
            trns_bytes = doc.palette.to_alpha_bytes()
            bit_depth = doc.save_bit_depth
            current_palette: Palette | None = doc.palette
            frame_arrays = [np.ascontiguousarray(layer.pixels) for layer in export_layers]
        else:
            writebacks = [
                # The layer travels with its own buffer, so a frame comes back
                # on the indices it arrived on rather than on first-match.
                writeback_to_source_palette(doc, layer.pixels, layer=layer)
                for layer in export_layers
            ]
            if writebacks and all(wb is not None for wb in writebacks):
                palette = writebacks[0].palette
                color_type = 3
                palette_bytes = palette.to_rgb_bytes()
                trns_bytes = palette.to_alpha_bytes()
                bit_depth = max(wb.bit_depth for wb in writebacks)
                current_palette = palette
                frame_arrays = [
                    np.ascontiguousarray(wb.indices) for wb in writebacks
                ]
            else:
                has_alpha = any(
                    bool((layer.pixels[:, :, 3] != 255).any())
                    for layer in export_layers
                )
                source_type = doc.source.color_type if doc.source is not None else None
                all_grey = source_type in (0, 4) and all(
                    is_all_grey(layer.pixels) for layer in export_layers
                )
                color_type = truecolour_color_type(source_type, has_alpha, all_grey)
                palette_bytes = None
                trns_bytes = None
                bit_depth = 8
                current_palette = None
                if color_type in (0, 4):
                    assert doc.source is not None  # only a greyscale source picks 0/4
                    frame_arrays, bit_depth = _narrow_grey_frames(
                        export_layers, color_type, doc.source.bit_depth
                    )
                elif color_type == 2:
                    frame_arrays = [
                        np.ascontiguousarray(layer.pixels[:, :, :3])
                        for layer in export_layers
                    ]
                else:
                    frame_arrays = [
                        np.ascontiguousarray(layer.pixels) for layer in export_layers
                    ]

        # The frame markers are dropped from the carried set because encode
        # writes fresh ones, not because the animation is lost: no warning.
        chunk_order, ancillary = png_doc._save_consequences(
            doc,
            color_type=color_type,
            bit_depth=bit_depth,
            written_palette=current_palette,
            trns_bytes=trns_bytes,
            frame_arrays=frame_arrays,
            extra_dropped=ANIMATION_CHUNK_TYPES,
        )

        grab = (doc.offsets.x, doc.offsets.y) if doc.offsets is not None else None
        normalized = doc.source.normalized if doc.source is not None else False

    frames = [
        ApngFrame(
            pixels=arr,
            delay_ms=_frame_delay(layer),
            dispose_op=DISPOSE_NONE,
            blend_op=BLEND_SOURCE,
        )
        for arr, layer in zip(frame_arrays, export_layers)
    ]

    return ApngImage(
        width=doc.size.w,
        height=doc.size.h,
        bit_depth=bit_depth,
        color_type=color_type,
        palette=palette_bytes,
        trns=trns_bytes,
        ancillary=ancillary,
        chunk_order=chunk_order,
        grab=grab,
        phys=doc.resolution,
        normalized=normalized,
        warnings=list(doc.warnings),
        frames=frames,
        num_plays=doc.loop_count if doc.loop_count is not None else 0,
    )


# ----------------------------------------------------------------------
# File-level entry points
# ----------------------------------------------------------------------


def bakes_blending(doc: Document) -> bool:
    """Whether an APNG save of `doc` takes the still-PNG flatten, which bakes
    each layer's opacity and blend mode into the pixels: fewer than two
    visible layers. The one rule `document_to_apng`, `losses` and the save
    dialog's header all ask. With none visible the save is refused anyway."""
    return len(frame_sequence(doc)) < 2


def losses(doc: Document) -> tuple[str, ...]:
    """What saving `doc` to `.apng` would not carry across. Empty means
    nothing.

    Part of the four-member codec contract (`load`, `save`, `FORMAT_NAME`,
    `losses`), mandatory rather than optional for the same reason it is on
    every codec here: an optional hook would let this one claim
    losslessness by omission. Never a flatten: answered from field reads,
    plus one pixel scan (the greyness check below) for a greyscale source
    carrying an ICC profile.

    **Opacity and blend mode are lost only with two or more frames.** One
    visible layer takes the still-PNG flatten, which bakes them into the
    pixels (a layer at 50 % saves with alpha 128), so nothing is lost there.

    **A colour profile the frames cannot carry** is named as the still PNG
    names it (`png_doc.profile_loss_for`): the save drops it through the same
    `_save_consequences`, and with two or more frames each layer is written
    as it is, so those are what decide whether the file goes out greyscale.
    """
    drops = []
    visible = [doc.layers[i] for i in frame_sequence(doc)]
    if not bakes_blending(doc) and any(
        layer.opacity != 1.0 or layer.blend_mode is not BlendMode.NORMAL
        for layer in visible
    ):
        drops.append(OPACITY_BLEND_LOST)
    drops.extend(frame_group_losses(doc))
    if arrived_from_animation(doc):
        drops.append(DISPOSAL_RECOMPUTED_WARNING)
    profile = png_doc.profile_loss_for(
        doc, frames=None if bakes_blending(doc) else visible
    )
    if profile is not None:
        drops.append(profile)
    return tuple(drops)


def refusal(doc: Document) -> str | None:
    """Why `doc` cannot be saved as an APNG at all, or None: only a document
    with no visible layer, which leaves no frame to write."""
    if not frame_sequence(doc):
        return ALL_HIDDEN_REFUSED
    return None


def load(path: str | os.PathLike) -> Document:
    """Read an animated PNG file into an editable Document."""
    path = Path(path)
    return document_from_apng(decode_frames(path.read_bytes()), path=str(path))


def save(doc: Document, path: str | os.PathLike) -> None:
    """Write a Document to an animated PNG file, atomically."""
    write_bytes(Path(path), encode_frames(document_to_apng(doc)))
