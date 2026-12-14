"""WebP fixtures built outside daubED's own writer.

Two sources, each standing in for a file from somewhere else: Pillow's own
animated writer (libwebp's `WebPAnimEncoder`, which crops frames to the
changed rectangle and alpha-blends them over the last), and a container
assembled here byte by byte, for the one shape Pillow cannot write: an
animated file with a single frame (Pillow falls back to a still for that).
"""

from __future__ import annotations

import io
import struct

import numpy as np
from PIL import Image


def pillow_animation(frames: list[np.ndarray], durations: list[int], loop: int) -> bytes:
    """An animated WebP written by Pillow's `save_all`, lossless."""
    first, *rest = (Image.fromarray(f, "RGBA") for f in frames)
    out = io.BytesIO()
    first.save(
        out,
        format="WEBP",
        save_all=True,
        append_images=rest,
        lossless=True,
        duration=durations,
        loop=loop,
    )
    return out.getvalue()


def pillow_still(pixels: np.ndarray) -> bytes:
    out = io.BytesIO()
    Image.fromarray(pixels, "RGBA").save(out, format="WEBP", lossless=True, exact=True)
    return out.getvalue()


def _chunk(fourcc: bytes, payload: bytes) -> bytes:
    pad = b"\x00" if len(payload) & 1 else b""
    return fourcc + struct.pack("<I", len(payload)) + payload + pad


def _u24(value: int) -> bytes:
    return value.to_bytes(3, "little")


def riff(*chunks: bytes) -> bytes:
    body = b"WEBP" + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def one_frame_animation(pixels: np.ndarray, duration: int, loop: int) -> bytes:
    """A `VP8X`+`ANIM`+one `ANMF` file around a Pillow-encoded still frame."""
    height, width, _ = pixels.shape
    still = pillow_still(pixels)
    assert still[12:16] == b"VP8L", "a lossless still is one bare VP8L chunk"
    bitstream = still[12:]
    vp8x = bytes((0x02 | 0x10, 0, 0, 0)) + _u24(width - 1) + _u24(height - 1)
    anim = bytes(4) + struct.pack("<H", loop)
    anmf = (
        _u24(0) + _u24(0) + _u24(width - 1) + _u24(height - 1) + _u24(duration)
        + bytes((0x03,))
        + bitstream
    )
    return riff(_chunk(b"VP8X", vp8x), _chunk(b"ANIM", anim), _chunk(b"ANMF", anmf))


def three_changing_frames() -> list[np.ndarray]:
    """Frames an encoder will crop and blend: each changes only a small
    rectangle of the last, one with partial alpha. No pixel is fully
    transparent, since Pillow's animated writer zeroes colour under alpha 0."""
    f0 = np.zeros((8, 10, 4), np.uint8)
    f0[..., 0] = np.arange(10, dtype=np.uint8) * 20
    f0[..., 1] = 90
    f0[..., 3] = 255
    f0[0, :, 3] = 128
    f1 = f0.copy()
    f1[2:4, 3:6] = (250, 10, 10, 255)
    f2 = f1.copy()
    f2[5:7, 6:9] = (10, 250, 10, 200)
    return [f0, f1, f2]
