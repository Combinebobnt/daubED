"""Shared APNG fixture builders for the codec test suite.

Not a test module itself. Builds animated PNG bytes directly from struct and
zlib, reusing `tests/png_fixtures.py`'s own encoder-independent scanline
filtering rather than `daubed.io.apng_codec`'s, so `test_apng_codec.py`'s
decode tests are not purely tautological (decode tested only against our own
encode() output). Same reason `tests/png_fixtures.py` itself exists.
"""

from __future__ import annotations

import struct
import zlib

import numpy as np

from tests.png_fixtures import _CHANNELS, PNG_SIGNATURE, build_ihdr, pack_samples, raw_chunk

DISPOSE_NONE = 0
DISPOSE_BACKGROUND = 1
DISPOSE_PREVIOUS = 2

BLEND_SOURCE = 0
BLEND_OVER = 1


def actl_chunk(num_frames: int, num_plays: int) -> bytes:
    return raw_chunk("acTL", struct.pack(">II", num_frames, num_plays))


def fctl_chunk(
    sequence: int,
    width: int,
    height: int,
    x_offset: int,
    y_offset: int,
    delay_num: int,
    delay_den: int,
    dispose_op: int,
    blend_op: int,
) -> bytes:
    return raw_chunk(
        "fcTL",
        struct.pack(
            ">IIIIIHHBB",
            sequence,
            width,
            height,
            x_offset,
            y_offset,
            delay_num,
            delay_den,
            dispose_op,
            blend_op,
        ),
    )


def _compress_frame(
    pixels: np.ndarray, bit_depth: int, color_type: int, filter_type: int = 0
) -> bytes:
    """One frame's filtered, zlib-compressed scanlines, at the frame's own
    (possibly sub-canvas) dimensions. Mirrors `png_fixtures.build_png`'s own
    filtering rather than calling into it directly, since a frame has no PLTE/
    tRNS/IHDR of its own to build around.
    """
    channels = _CHANNELS[color_type]
    height = pixels.shape[0]
    sample_bytes, stride = pack_samples(pixels, bit_depth, channels)

    rows = bytearray()
    prev = bytes(stride)
    for r in range(height):
        row = bytearray(sample_bytes[r * stride : (r + 1) * stride])
        if filter_type == 2:
            cur = np.frombuffer(bytes(row), dtype=np.uint8)
            up = np.frombuffer(prev, dtype=np.uint8)
            row = bytearray(
                ((cur.astype(np.uint16) + up.astype(np.uint16)) & 0xFF)
                .astype(np.uint8)
                .tobytes()
            )
        elif filter_type != 0:
            raise NotImplementedError("only filter types 0 and 2 are supported here")
        rows.append(filter_type)
        rows += row
        prev = bytes(sample_bytes[r * stride : (r + 1) * stride])
    return zlib.compress(bytes(rows), level=6)


def build_apng(
    width: int,
    height: int,
    bit_depth: int,
    color_type: int,
    frames: list[dict],
    *,
    palette: bytes | None = None,
    trns: bytes | None = None,
    num_plays: int = 0,
    extra_chunks: tuple = (),
) -> bytes:
    """Hand-build a whole animated PNG.

    Each entry in `frames` is a dict: `pixels` (the frame's own ndarray,
    shaped like a still image's, at its own width/height), plus optional
    `x`, `y` (default 0), `delay_num`/`delay_den` (default 100/1000),
    `dispose_op`/`blend_op` (default NONE/SOURCE), and `filter_type`.
    Nothing here requires frame 0 to cover the full canvas: a decode test
    wanting a smaller first frame can still build one, the same way a real
    file in the wild might.

    `extra_chunks` holds (position, type, data): "before_plte",
    "between_plte_trns", "after_plte" (after tRNS when there is one),
    "before_idat" (between frame 0's fcTL and IDAT), "after_first_idat"
    (between IDAT and frame 1's fcTL) or "after_idat" (after the last frame).
    A "between_plte_trns" chunk is written right after PLTE, so ahead of tRNS
    when there is one; with no palette it raises rather than being dropped.
    """
    if palette is None and any(pos == "between_plte_trns" for pos, _, _ in extra_chunks):
        raise ValueError("a between_plte_trns chunk needs a palette")

    def place(where: str) -> None:
        parts.extend(raw_chunk(t, d) for pos, t, d in extra_chunks if pos == where)

    parts = [
        PNG_SIGNATURE,
        raw_chunk("IHDR", build_ihdr(width, height, bit_depth, color_type)),
    ]
    for pos, t, d in extra_chunks:
        if pos == "before_plte":
            parts.append(raw_chunk(t, d))
    if palette is not None:
        parts.append(raw_chunk("PLTE", palette))
        place("between_plte_trns")
    if trns is not None:
        parts.append(raw_chunk("tRNS", trns))
    for pos, t, d in extra_chunks:
        if pos == "after_plte":
            parts.append(raw_chunk(t, d))

    parts.append(actl_chunk(len(frames), num_plays))

    sequence = 0
    for index, frame in enumerate(frames):
        pixels = frame["pixels"]
        w = frame.get("w", pixels.shape[1])
        h = frame.get("h", pixels.shape[0])
        parts.append(
            fctl_chunk(
                sequence,
                w,
                h,
                frame.get("x", 0),
                frame.get("y", 0),
                frame.get("delay_num", 100),
                frame.get("delay_den", 1000),
                frame.get("dispose_op", DISPOSE_NONE),
                frame.get("blend_op", BLEND_SOURCE),
            )
        )
        sequence += 1
        compressed = _compress_frame(
            pixels, bit_depth, color_type, frame.get("filter_type", 0)
        )
        if index == 0:
            place("before_idat")
            parts.append(raw_chunk("IDAT", compressed))
            place("after_first_idat")
        else:
            parts.append(raw_chunk("fdAT", struct.pack(">I", sequence) + compressed))
            sequence += 1

    place("after_idat")
    parts.append(raw_chunk("IEND", b""))
    return b"".join(parts)
