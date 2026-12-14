"""Quake MIPTEX lump byte format. Qt-free, `Document`-free: bytes in, a small
dataclass out, and back.

A MIPTEX lump is a 40-byte header followed by four mip levels of raw pixel
data. The header is a 16-byte NUL-padded texture name, a little-endian uint32
width and height, then four uint32 offsets (mip 0 to mip 3), each counted from
the start of the lump. Mip `n` is `(width >> n) x (height >> n)` bytes of
row-major 8-bit palette indices, top row first, with no compression.

**Only mip 0 is read.** Mips 1 to 3 are derived data, so this codec validates
that each one fits inside the lump (a truncated or corrupt lump is refused,
not half-read) and then discards it. On write they are regenerated from mip 0
by point sampling: pixel `(x, y)` of mip `n` is pixel `(x << n, y << n)` of
mip 0. That is deterministic and needs no palette, which a lump does not
carry; an averaging downsample would have to pick nearest colours from one.

Offsets are read as stored rather than assumed to be the standard
`40, 40 + w*h, ...` layout, since nothing in the format requires that order.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

from daubed.io.refusal import SaveRefusal

#: name[16], width, height, offsets[4].
_HEADER = struct.Struct("<16sII4I")
HEADER_SIZE = _HEADER.size  # 40

#: Bytes available for the name, leaving room for the terminating NUL.
NAME_BYTES = 15

MIP_LEVELS = 4

#: Quake's own rule for a texture it can mip down three times cleanly: both
#: sides a positive multiple of 16, so mip 3 is at least 2x2 and every level
#: halves exactly.
SIDE_MULTIPLE = 16


class MipTexError(Exception):
    """A lump this codec will not read, or an image it will not write."""


class MipTexRefusal(MipTexError, SaveRefusal):
    """A document a MIPTEX lump cannot hold, refused before writing."""


@dataclass(frozen=True)
class MipTexImage:
    name: bytes  # without its NUL padding, at most NAME_BYTES long
    width: int
    height: int
    indices: np.ndarray  # (h, w) uint8, mip 0


def mip_dimensions(width: int, height: int, level: int) -> tuple[int, int]:
    return width >> level, height >> level


def point_sample_mips(mip0: np.ndarray) -> list[np.ndarray]:
    """Mips 1 to 3 from mip 0: pixel `(x, y)` of mip `n` is `(x << n, y << n)`
    of mip 0, cropped to `(h >> n, w >> n)` so a side that is not a multiple
    of `2 ** n` still lands on the size the header promises."""
    height, width = mip0.shape
    out = []
    for level in range(1, MIP_LEVELS):
        w, h = mip_dimensions(width, height, level)
        step = 1 << level
        out.append(np.ascontiguousarray(mip0[::step, ::step][:h, :w]))
    return out


def decode_miptex(data: bytes) -> MipTexImage:
    if len(data) < HEADER_SIZE:
        raise MipTexError(
            f"too short to be a Quake MIPTEX lump: {len(data)} bytes, "
            f"the header alone is {HEADER_SIZE}"
        )
    raw_name, width, height, *offsets = _HEADER.unpack_from(data, 0)
    if width == 0 or height == 0:
        raise MipTexError(f"declares a {width}x{height} texture")
    for level, offset in enumerate(offsets):
        w, h = mip_dimensions(width, height, level)
        if offset < HEADER_SIZE:
            raise MipTexError(
                f"mip {level} starts at byte {offset}, inside the {HEADER_SIZE}-byte header"
            )
        if offset + w * h > len(data):
            raise MipTexError(
                f"mip {level} ({w}x{h} at byte {offset}) runs past the end of "
                f"a {len(data)}-byte lump"
            )
    name = raw_name.split(b"\0", 1)[0]
    start = offsets[0]
    indices = (
        np.frombuffer(data, dtype=np.uint8, count=width * height, offset=start)
        .reshape(height, width)
        .copy()
    )
    return MipTexImage(name=name, width=width, height=height, indices=indices)


def encode_miptex(img: MipTexImage) -> bytes:
    if not (
        img.width > 0
        and img.height > 0
        and img.width % SIDE_MULTIPLE == 0
        and img.height % SIDE_MULTIPLE == 0
    ):
        raise MipTexError(
            f"{img.width}x{img.height} is not a size this program writes as a "
            f"MIPTEX lump (both sides a positive multiple of {SIDE_MULTIPLE})"
        )
    if len(img.name) > NAME_BYTES or b"\0" in img.name:
        raise MipTexError(
            f"a texture name must be at most {NAME_BYTES} bytes with no NUL"
        )
    mip0 = np.ascontiguousarray(img.indices, dtype=np.uint8)
    if mip0.shape != (img.height, img.width):
        raise MipTexError(
            f"indices are {mip0.shape[1]}x{mip0.shape[0]} but the image "
            f"declares {img.width}x{img.height}"
        )
    levels = [mip0, *point_sample_mips(mip0)]
    offsets = []
    running = HEADER_SIZE
    for level in levels:
        offsets.append(running)
        running += level.size
    header = _HEADER.pack(img.name, img.width, img.height, *offsets)
    return header + b"".join(level.tobytes() for level in levels)
