"""APNG frame layer built on png_chunks and png_codec: parses acTL/fcTL/fdAT,
composes every frame onto a full canvas per its own disposal and blend op,
and writes a fresh set of frame chunks back out.

Layered the way png_chunks (the container: chunk framing and CRC) and
png_codec (the still pixel codec) already are: this module is the
pixel-plus-frame layer for an animated PNG, playing the role png_codec plays
for a still one. It reuses png_codec's scanline implementation for every
frame's pixel data (`decode_pixels`/`encode_pixels`), since an APNG frame is
the same pixel format as a still image, just at its own rectangle.

**Frames are composed on load, never carried as deltas.** A `Document` layer
must be exactly the document's size, so a frame's own sub-rectangle and
disposal are resolved here into a full-canvas picture per frame; the source
`dispose_op`/`blend_op` survive on `ApngFrame` only for the duration of this
module's own composition, not as something a caller reads back out
afterward. On write, every frame is already a full canvas, so there is
nothing for disposal to decide: every frame is written `dispose_op=NONE`,
`blend_op=SOURCE`, and the file is correspondingly larger than a
hand-optimised one that used delta rectangles.

**Indexed and truecolour compose by different rules.** Indexed documents do
not blend (this program's own indices-are-authoritative model already says
so for a layer stack), so an indexed frame's `blend_op` OVER means "topmost
non-transparent index wins", exactly `core.flatten.flatten_indices`'s rule,
reimplemented locally from a `tRNS`-derived opacity lookup rather than by
importing `core.palette`, to keep this module at the same import layer as
png_codec (no `daubed.core` dependency at all).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

from daubed.core.resolution import Resolution
from daubed.io.ext_chunks import PHYS_CHUNK_TYPE, parse_grab, parse_phys
from daubed.io.png_chunks import Chunk, PngError, UnsupportedPngError, read_chunks, write_chunks
from daubed.io.png_codec import (
    CHANNELS_BY_COLOR_TYPE,
    IDAT_MARKER,
    decode_pixels,
    drop_trailing_idat_marker,
    encode_pixels,
    idat_index,
    record_chunk_position,
)

ACTL_CHUNK_TYPE = "acTL"
FCTL_CHUNK_TYPE = "fcTL"
FDAT_CHUNK_TYPE = "fdAT"

#: Every chunk type an animated PNG carries beyond a still one's IHDR/
#: PLTE/tRNS/IDAT/IEND/ancillary set. Shared with `core.document.INVALIDATED_BY`'s
#: "flattened to a still" entry by naming the same three strings, not by
#: importing it: this module has no `daubed.core` dependency to import from.
ANIMATION_CHUNK_TYPES = (ACTL_CHUNK_TYPE, FCTL_CHUNK_TYPE, FDAT_CHUNK_TYPE)

DISPOSE_NONE = 0
DISPOSE_BACKGROUND = 1
DISPOSE_PREVIOUS = 2

BLEND_SOURCE = 0
BLEND_OVER = 1


def has_animation(chunks: list[Chunk]) -> bool:
    """Whether this chunk list carries an acTL: the sniff `png_doc.load` uses
    to tell an animated PNG named `.png` from a genuine still."""
    return any(c.type == ACTL_CHUNK_TYPE for c in chunks)


@dataclass
class ApngFrame:
    """One decoded frame: full-canvas composed pixels, its own delay, and the
    *source* dispose_op/blend_op that produced it.

    The two op fields are kept only for the duration of composition: once
    every frame in a file is composed, they describe nothing about the
    pixels stored beside them (the composed picture already has disposal
    baked in), and nothing downstream of `decode_frames` reads them back.
    """

    pixels: np.ndarray
    delay_ms: int
    dispose_op: int
    blend_op: int


@dataclass
class ApngImage:
    """The still `PngImage` fields (so palette, tRNS, grAb, the ancillary set
    and chunk order all survive exactly as the still PNG path already
    proves) plus the frame sequence and loop count.
    """

    width: int
    height: int
    bit_depth: int
    color_type: int
    palette: bytes | None
    trns: bytes | None
    ancillary: list[Chunk]
    chunk_order: list[str]
    grab: tuple[int, int] | None
    phys: Resolution | None
    normalized: bool
    warnings: list[str]
    frames: list[ApngFrame]
    num_plays: int


def _delay_ms(delay_num: int, delay_den: int) -> int:
    """fcTL's delay fraction, in whole milliseconds. Per the APNG spec, a
    zero denominator is treated as if it were 100 (hundredths of a second),
    the convention some encoders rely on."""
    denominator = delay_den if delay_den != 0 else 100
    return round((delay_num / denominator) * 1000)


def _delay_fraction(delay_ms: int) -> tuple[int, int]:
    """The inverse of `_delay_ms`, for writing. Denominator 1000 keeps a
    millisecond value exact; past what a 16-bit numerator can hold at that
    precision (65.535 seconds), this falls back to whole hundredths of a
    second, which covers every realistic frame delay."""
    if delay_ms <= 65535:
        return delay_ms, 1000
    return min(delay_ms // 10, 65535), 100


def _opaque_lut_from_trns(trns: bytes | None) -> np.ndarray:
    """Which of the 256 possible indices are non-transparent (alpha != 0),
    derived straight from a tRNS payload: index i is opaque unless
    `i < len(trns) and trns[i] == 0`. Matches
    `core.flatten.opaque_mask_via_lut`'s rule without importing
    `core.palette`, keeping this module at png_codec's own layer.
    """
    lut = np.ones(256, dtype=bool)
    if trns:
        n = min(len(trns), 256)
        lut[:n] = np.frombuffer(trns, dtype=np.uint8)[:n] != 0
    return lut


def _blend_over_alpha(dst: np.ndarray, src: np.ndarray) -> np.ndarray:
    """Standard straight-alpha 'over' compositing for a truecolour-with-alpha
    frame's blend_op OVER. Single source over single destination, so this is
    simpler than `core.flatten.flatten_rgba`'s general N-layer stack; kept
    local rather than imported for the same layering reason as the indexed
    rule above.
    """
    dst_f = dst.astype(np.float64) / 255.0
    src_f = src.astype(np.float64) / 255.0
    src_a = src_f[..., 3:4]
    dst_a = dst_f[..., 3:4]
    out_a = src_a + dst_a * (1.0 - src_a)
    safe_a = np.where(out_a > 0.0, out_a, 1.0)
    out_rgb = (src_f[..., :3] * src_a + dst_f[..., :3] * dst_a * (1.0 - src_a)) / safe_a
    out = np.empty_like(dst)
    out[..., :3] = np.clip(np.rint(out_rgb * 255.0), 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(np.rint(out_a[..., 0] * 255.0), 0, 255).astype(np.uint8)
    return out


def _compose_frames(
    width: int,
    height: int,
    color_type: int,
    channels: int,
    trns: bytes | None,
    frame_specs: list[dict],
) -> list[ApngFrame]:
    """The APNG compositing algorithm: for each frame in order, blend its own
    rectangle onto the running canvas, capture that as the frame's displayed
    picture, then apply its disposal to prepare the canvas for the next one.

    Capturing happens *before* disposal is applied, because disposal
    describes what the *next* frame sees, not this one: it is what
    distinguishes "this frame's picture" from "the canvas state handed to
    the next iteration".
    """
    indexed = color_type == 3
    has_alpha_channel = color_type in (4, 6)
    opaque_lut = _opaque_lut_from_trns(trns) if indexed else None
    background_index = 0
    if indexed and opaque_lut is not None:
        transparent = np.flatnonzero(~opaque_lut)
        if transparent.size:
            background_index = int(transparent[0])

    canvas = (
        np.zeros((height, width), dtype=np.uint8)
        if channels == 1
        else np.zeros((height, width, channels), dtype=np.uint8)
    )

    frames: list[ApngFrame] = []
    for desc in frame_specs:
        x, y, w, h = desc["x"], desc["y"], desc["w"], desc["h"]
        if w == 0 or h == 0 or x + w > width or y + h > height:
            raise PngError("an fcTL frame rectangle does not fit the canvas")
        region = (slice(y, y + h), slice(x, x + w))
        src = desc["pixels"]
        previous_region = canvas[region].copy()

        if desc["blend_op"] == BLEND_OVER and indexed:
            mask = opaque_lut[src]
            np.copyto(canvas[region], src, where=mask)
        elif desc["blend_op"] == BLEND_OVER and has_alpha_channel:
            canvas[region] = _blend_over_alpha(canvas[region], src)
        else:
            # SOURCE, or OVER on a colour type with no alpha to blend
            # against: both overwrite the region unconditionally.
            canvas[region] = src

        frames.append(
            ApngFrame(
                pixels=canvas.copy(),
                delay_ms=desc["delay_ms"],
                dispose_op=desc["dispose_op"],
                blend_op=desc["blend_op"],
            )
        )

        if desc["dispose_op"] == DISPOSE_BACKGROUND:
            canvas[region] = background_index if indexed else 0
        elif desc["dispose_op"] == DISPOSE_PREVIOUS:
            canvas[region] = previous_region
        # DISPOSE_NONE: leave the canvas as rendered.

    return frames


def decode_frames(data: bytes) -> ApngImage:
    """Parse and compose a full animated PNG's bytes into an `ApngImage`."""
    chunks = read_chunks(data)
    if not chunks or chunks[0].type != "IHDR":
        raise PngError("PNG must start with an IHDR chunk")
    ihdr = chunks[0]
    if len(ihdr.data) != 13:
        raise PngError(f"IHDR must be 13 bytes, got {len(ihdr.data)}")
    width, height, bit_depth, color_type, compression, filter_method, interlace = (
        struct.unpack(">IIBBBBB", ihdr.data)
    )
    if compression != 0:
        raise UnsupportedPngError(f"unsupported compression method {compression}")
    if filter_method != 0:
        raise UnsupportedPngError(f"unsupported filter method {filter_method}")
    if color_type not in CHANNELS_BY_COLOR_TYPE:
        raise UnsupportedPngError(f"unsupported color type {color_type}")
    if interlace != 0:
        raise UnsupportedPngError("interlaced APNG frames are not supported")
    if bit_depth == 16:
        raise UnsupportedPngError("16-bit APNG frames are not supported")
    if bit_depth not in (1, 2, 4, 8):
        raise UnsupportedPngError(f"unsupported bit depth {bit_depth}")
    if bit_depth < 8 and color_type not in (0, 3):
        raise UnsupportedPngError(
            f"bit depth {bit_depth} is not valid for color type {color_type}"
        )
    channels = CHANNELS_BY_COLOR_TYPE[color_type]

    palette: bytes | None = None
    trns: bytes | None = None
    ancillary: list[Chunk] = []
    chunk_order: list[str] = []
    warnings: list[str] = []

    num_plays = 0
    declared_num_frames: int | None = None
    seen_types: set[str] = set()
    actl_payload: bytes | None = None
    first_fctl_payload: bytes | None = None
    first_fdat_payload: bytes | None = None

    frame_specs: list[dict] = []
    current: dict | None = None
    # Image data means IDAT or fdAT, not fcTL: frame 0's fcTL always precedes
    # IDAT, and a chunk between the two is still ahead of the image data.
    seen_image_data = False

    for chunk in chunks[1:]:
        if chunk.type == "IEND":
            break
        if chunk.type == "IDAT":
            if current is None:
                raise PngError("IDAT with no preceding fcTL in an animated PNG")
            current["parts"].append(chunk.data)
            seen_image_data = True
            continue
        if chunk.type == FDAT_CHUNK_TYPE:
            if current is None:
                raise PngError("fdAT with no preceding fcTL")
            if len(chunk.data) < 4:
                raise PngError("fdAT chunk shorter than its sequence number field")
            current["parts"].append(chunk.data[4:])
            seen_image_data = True
            if first_fdat_payload is None:
                first_fdat_payload = chunk.data
            seen_types.add(FDAT_CHUNK_TYPE)
            continue
        if chunk.type == ACTL_CHUNK_TYPE:
            if len(chunk.data) != 8:
                raise PngError(f"acTL must be 8 bytes, got {len(chunk.data)}")
            declared_num_frames, num_plays = struct.unpack(">II", chunk.data)
            actl_payload = chunk.data
            seen_types.add(ACTL_CHUNK_TYPE)
            continue
        if chunk.type == FCTL_CHUNK_TYPE:
            if len(chunk.data) != 26:
                raise PngError(f"fcTL must be 26 bytes, got {len(chunk.data)}")
            (
                _seq,
                f_width,
                f_height,
                x_offset,
                y_offset,
                delay_num,
                delay_den,
                dispose_op,
                blend_op,
            ) = struct.unpack(">IIIIIHHBB", chunk.data)
            if current is not None:
                frame_specs.append(current)
            current = {
                "x": x_offset,
                "y": y_offset,
                "w": f_width,
                "h": f_height,
                "delay_ms": _delay_ms(delay_num, delay_den),
                "dispose_op": dispose_op,
                "blend_op": blend_op,
                "parts": [],
            }
            if first_fctl_payload is None:
                first_fctl_payload = chunk.data
            seen_types.add(FCTL_CHUNK_TYPE)
            continue

        if not chunk.crc_ok:
            warnings.append(
                f"chunk {chunk.type!r} had a bad CRC on read; repaired on write"
            )
        if chunk.type == "PLTE":
            palette = chunk.data
        elif chunk.type == "tRNS":
            trns = chunk.data
        else:
            ancillary.append(chunk)
        record_chunk_position(chunk_order, chunk.type, after_image=seen_image_data)

    if current is not None:
        frame_specs.append(current)

    if actl_payload is None:
        raise PngError("no acTL chunk found in an animated PNG")
    if not frame_specs:
        raise PngError("acTL present but no fcTL frames were found")
    if color_type == 3 and palette is None:
        raise PngError("color type 3 (indexed) requires a PLTE chunk")
    if declared_num_frames is not None and declared_num_frames != len(frame_specs):
        warnings.append(
            f"acTL declares {declared_num_frames} frames but {len(frame_specs)} "
            "fcTL chunks were found; using what was found"
        )

    # One representative entry per animation-structural type actually
    # present, not the real per-frame fcTL/fdAT stream: with frame counts
    # running into the hundreds, carrying every one forward would bloat a
    # `.daub` re-save with data nothing reads back (see the module
    # docstring: disposal and delta rectangles are re-derived, never
    # preserved). This is only ever consulted for its chunk *names*, by
    # `core.document.INVALIDATED_BY`'s "flattened to a still" drop when the
    # document is later saved to plain PNG. They go ahead of any IDAT marker,
    # in both lists at once: encode pairs entries with payloads by walking the
    # two in step, so moving only one would hand a later entry the wrong payload.
    representatives = [
        (ACTL_CHUNK_TYPE, actl_payload),
        (FCTL_CHUNK_TYPE, first_fctl_payload or b""),
        (FDAT_CHUNK_TYPE, first_fdat_payload or b""),
    ]
    order_at = idat_index(chunk_order)
    payload_at = sum(1 for t in chunk_order[:order_at] if t not in ("PLTE", "tRNS"))
    for name, payload in representatives:
        if name in seen_types:
            chunk_order.insert(order_at, name)
            ancillary.insert(payload_at, Chunk(name, payload))
            order_at += 1
            payload_at += 1

    for desc in frame_specs:
        raw = b"".join(desc.pop("parts"))
        if not raw:
            raise PngError("an APNG frame has no image data")
        desc["pixels"] = decode_pixels(raw, desc["w"], desc["h"], bit_depth, color_type)

    frames = _compose_frames(width, height, color_type, channels, trns, frame_specs)

    grab = None
    for chunk in ancillary:
        if chunk.type == "grAb":
            grab = parse_grab(chunk.data)
            break

    # A malformed pHYs warns and is dropped rather than failing the load, the
    # same call the still-PNG decoder makes and for the same reason: pHYs is
    # universal, so refusing the file outright would be the worse bug.
    phys = None
    for chunk in list(ancillary):
        if chunk.type == PHYS_CHUNK_TYPE:
            try:
                phys = parse_phys(chunk.data)
            except ValueError as exc:
                warnings.append(f"{PHYS_CHUNK_TYPE} chunk dropped: {exc}")
                ancillary.remove(chunk)
                chunk_order.remove(PHYS_CHUNK_TYPE)
                drop_trailing_idat_marker(chunk_order)
            break

    return ApngImage(
        width=width,
        height=height,
        bit_depth=bit_depth,
        color_type=color_type,
        palette=palette,
        trns=trns,
        ancillary=ancillary,
        chunk_order=chunk_order,
        grab=grab,
        phys=phys,
        normalized=False,
        warnings=warnings,
        frames=frames,
        num_plays=num_plays,
    )


def encode_frames(img: ApngImage) -> bytes:
    """Write an `ApngImage` back out as a full animated PNG: every frame
    full-canvas, `dispose_op=NONE`, `blend_op=SOURCE`. Frame 0 goes in IDAT,
    every later frame in its own fdAT, with sequence numbers assigned across
    fcTL and fdAT in emission order, per the spec.
    """
    channels = CHANNELS_BY_COLOR_TYPE.get(img.color_type)
    if channels is None:
        raise UnsupportedPngError(f"unsupported color type {img.color_type}")
    if img.bit_depth not in (1, 2, 4, 8):
        raise UnsupportedPngError(f"unsupported bit depth {img.bit_depth} for encoding")
    if img.bit_depth < 8 and img.color_type not in (0, 3):
        raise UnsupportedPngError(
            f"bit depth {img.bit_depth} is not valid for color type {img.color_type}"
        )
    if img.color_type == 3 and img.palette is None:
        raise PngError("color type 3 (indexed) image has no palette to encode")
    if not img.frames:
        raise PngError("an animated PNG needs at least one frame")

    ihdr_data = struct.pack(
        ">IIBBBBB", img.width, img.height, img.bit_depth, img.color_type, 0, 0, 0
    )
    out_chunks = [Chunk("IHDR", ihdr_data)]

    if img.chunk_order.count(IDAT_MARKER) > 1:
        raise PngError("chunk order holds more than one IDAT position")
    split = idat_index(img.chunk_order)
    anc_iter = iter(img.ancillary)

    def emit(chunk_types: list[str]) -> None:
        for chunk_type in chunk_types:
            if chunk_type == "PLTE":
                out_chunks.append(Chunk("PLTE", img.palette))
            elif chunk_type == "tRNS":
                out_chunks.append(Chunk("tRNS", img.trns))
            else:
                chunk = next(anc_iter)
                if chunk_type in ANIMATION_CHUNK_TYPES:
                    # A leftover marker from a previous decode (see decode_frames):
                    # acTL/fcTL/fdAT are always regenerated fresh below, never
                    # re-emitted verbatim, so one reaching here is discarded
                    # rather than written a second time.
                    continue
                out_chunks.append(chunk)

    emit(img.chunk_order[:split])
    out_chunks.append(
        Chunk(ACTL_CHUNK_TYPE, struct.pack(">II", len(img.frames), img.num_plays))
    )

    sequence = 0
    max_val = (1 << img.bit_depth) - 1 if img.bit_depth < 8 else None
    for index, frame in enumerate(img.frames):
        if max_val is not None and frame.pixels.size and int(frame.pixels.max()) > max_val:
            # The same save-corruption guard png_codec.encode() applies to a
            # still image's pixels, applied per frame here.
            raise PngError(
                f"pixel value exceeds {max_val} for bit depth {img.bit_depth} "
                f"(color type {img.color_type}): would silently corrupt on save"
            )
        delay_num, delay_den = _delay_fraction(frame.delay_ms)
        out_chunks.append(
            Chunk(
                FCTL_CHUNK_TYPE,
                struct.pack(
                    ">IIIIIHHBB",
                    sequence,
                    img.width,
                    img.height,
                    0,
                    0,
                    delay_num,
                    delay_den,
                    DISPOSE_NONE,
                    BLEND_SOURCE,
                ),
            )
        )
        sequence += 1
        compressed = encode_pixels(
            frame.pixels, img.width, img.height, img.bit_depth, img.color_type
        )
        if index == 0:
            out_chunks.append(Chunk("IDAT", compressed))
        else:
            out_chunks.append(
                Chunk(FDAT_CHUNK_TYPE, struct.pack(">I", sequence) + compressed)
            )
            sequence += 1

    # Chunks read after the image data follow the last frame: frames are
    # regenerated, so one that sat between two frames cannot keep that place.
    emit(img.chunk_order[split + 1 :])
    out_chunks.append(Chunk("IEND", b""))
    return write_chunks(out_chunks)
