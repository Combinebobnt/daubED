"""Doom picture (patch) and flat lump byte formats. Qt-free, `Document`-free:
bytes in, a small dataclass out, and back.

A picture lump is a column directory (one 4-byte file offset per column)
followed by per-column "posts": `topdelta, length, pad, pixels..., pad`, ended
by a `0xFF` topdelta. Two source engines (UZDoom's `patchtexture.cpp` and
SLADE's `SIFDoom.h`) agree on every rule encoded below; where they diverge
(the row-128 post split) that is SLADE's own encoder safeguard, not an id-era
convention, and is called out at the constant it drives.

A flat lump is a raw square (or, for two Heretic scrolling skies, near-square)
byte array with no header at all: row-major, top row first.

Transparency is structural in a picture (a post simply has no entry for a
row) and does not exist at all in a flat. Mapping a gap onto a palette index
is a decision for the layer above this one, so `PictureImage` carries a
`covered` plane instead of inventing an index here.
"""

# Parts of this module are adapted from two other programs:
#
# - `looks_like_picture`, `_uzdoom_raw_dump` and the offset reset in
#   `_decode_raw_dump` follow `CheckIfPatch` and
#   `FPatchTexture::DetectBadPatches` in UZDoom's
#   `src/common/textures/formats/patchtexture.cpp`, GPL-3.0-or-later (code
#   written prior to 2026 also BSD-3-Clause), whose header carries:
#
#   Copyright 2004-2016 Marisa Heit
#   Copyright 2017-2025 GZDoom Maintainers and Contributors
#   Copyright 2025-2026 UZDoom Maintainers and Contributors
#
# - `_build_column_posts` and `_slade_pleiades_hack` follow `SIFDoomGfx` in
#   SLADE's `src/Graphics/SImage/Formats/SIFDoom.h`, GPL-2.0-or-later. That
#   file has no header of its own and is covered by SLADE's repository
#   licence; the copyright line is the one in its sibling
#   `src/Graphics/SImage/SIFormat.cpp`:
#
#   Copyright(C) 2008 - 2026 Simon Judd

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

from daubed.io.refusal import SaveRefusal

#: Index this project reserves for "no post covers this pixel", on read.
#: Chosen elsewhere (the layer that owns palettes), named here only because
#: callers should not have to invent their own number.
DEFAULT_TRANSPARENT_INDEX = 247

#: UZDoom's own acceptance bound on a patch's width and height.
MAX_DIMENSION = 2048

#: Flat side lengths this format defines. 4160 bytes (64x65) is a real,
#: measured exception, handled explicitly rather than folded into this tuple.
FLAT_SIDES = (8, 16, 32, 64, 128, 256)

#: SLADE's encoder forces a post to end at this row for any patch under 256
#: pixels tall, purely to avoid a post spanning row 128 (a bug in some older
#: tools, not a format requirement). A vanilla-height patch can be re-saved
#: with different post boundaries than its source for this reason alone.
SPLIT_ROW = 128

#: The row at which a tall (height >= 256) patch's post breaks, resets to
#: relative offsets, and inserts a zero-length placeholder post. 254 rather
#: than 255 because 255 (0xFF) is the column terminator, and 256 does not fit
#: a byte at all: this is the largest row a single absolute topdelta can name.
TALL_SPLIT_ROW = 254

#: Bytes making up a post's own overhead: topdelta, length, and the two pad
#: bytes that bracket the pixel data.
_POST_OVERHEAD = 4

_HEADER = struct.Struct("<HHhh")  # width, height, left, top


class DoomLumpError(Exception):
    """A lump this codec will not read, or an image it will not write."""


class DoomLumpRefusal(DoomLumpError, SaveRefusal):
    """A document a Doom picture or flat cannot hold, refused before writing."""


@dataclass(frozen=True)
class PictureImage:
    width: int
    height: int
    left: int
    top: int
    indices: np.ndarray  # (h, w) uint8
    covered: np.ndarray  # (h, w) bool, False where a post gap left a hole


@dataclass(frozen=True)
class FlatImage:
    width: int
    height: int
    indices: np.ndarray  # (h, w) uint8


# ----------------------------------------------------------------------
# Patch detection
# ----------------------------------------------------------------------


def looks_like_picture(data: bytes) -> bool:
    """UZDoom's `CheckIfPatch` predicate: dimensions in range, a column
    genuinely starting where the directory ends, and no column pointing at or
    past the end of the file. The last two are the real discriminator; a
    plain size/shape check alone types other formats as patches too."""
    if len(data) < 8:
        return False
    width, height = struct.unpack_from("<HH", data, 0)
    filelength = len(data)
    if not (0 < width <= MAX_DIMENSION and 0 < height <= MAX_DIMENSION):
        return False
    if not (width < filelength // 4):
        return False
    table_end = 8 + width * 4
    if filelength < table_end:
        return False
    columnofs = struct.unpack_from(f"<{width}I", data, 8)
    gap_at_start = True
    for ofs in columnofs:
        if ofs == width * 4 + 8:
            gap_at_start = False
        elif ofs >= filelength:
            return False
    return not gap_at_start


# ----------------------------------------------------------------------
# The 256-tall degenerate case: two independent detectors, either is enough
# ----------------------------------------------------------------------


def _uzdoom_raw_dump(data: bytes, width: int, height: int, columnofs) -> bool:
    """UZDoom's `DetectBadPatches`: height 256, every column an empty post
    (topdelta 0, length 0) immediately followed by 256 raw bytes and a
    terminator, with no second post. Guards against declaring a genuinely
    tiny lump "bad" by requiring it be at least half the pixel count."""
    if height != 256 or len(data) < width * height / 2:
        return False
    for ofs in columnofs:
        if ofs + 2 > len(data) or data[ofs] != 0 or data[ofs + 1] != 0:
            return False
        terminator = ofs + 260
        if terminator >= len(data) or data[terminator] != 0xFF:
            return False
    return True


def _slade_pleiades_hack(data: bytes, width: int, height: int, columnofs) -> bool:
    """SLADE's detector for the same content, purely from spacing: every
    column occupies exactly 261 bytes (a 4-byte empty-post header, 256 raw
    pixels, and a terminator), with no byte-content check at all."""
    if height != 256:
        return False
    for c in range(1, width):
        if columnofs[c] - columnofs[c - 1] != 261:
            return False
    return len(data) - columnofs[width - 1] == 261


def _decode_raw_dump(data: bytes, width: int, height: int, columnofs) -> PictureImage:
    indices = np.zeros((height, width), dtype=np.uint8)
    for x in range(width):
        start = columnofs[x] + 3
        raw = data[start : start + height]
        indices[: len(raw), x] = np.frombuffer(raw, dtype=np.uint8)
    # UZDoom zeroes the offsets here: this shape is a masking workaround, and
    # a hacked texture built from it has no offset of its own to carry.
    return PictureImage(
        width=width,
        height=height,
        left=0,
        top=0,
        indices=indices,
        covered=np.ones((height, width), dtype=bool),
    )


# ----------------------------------------------------------------------
# decode_picture
# ----------------------------------------------------------------------


def decode_picture(data: bytes) -> PictureImage:
    if len(data) < 8:
        raise DoomLumpError(f"too short to be a Doom picture: {len(data)} bytes")
    width, height, left, top = _HEADER.unpack_from(data, 0)
    if width <= 0 or height <= 0:
        raise DoomLumpError(f"declares a {width}x{height} picture")
    table_end = 8 + width * 4
    if len(data) < table_end:
        raise DoomLumpError(
            f"too short to hold its own {width}-entry column offset table"
        )
    columnofs = struct.unpack_from(f"<{width}I", data, 8)

    if _uzdoom_raw_dump(data, width, height, columnofs) or _slade_pleiades_hack(
        data, width, height, columnofs
    ):
        return _decode_raw_dump(data, width, height, columnofs)

    indices = np.zeros((height, width), dtype=np.uint8)
    covered = np.zeros((height, width), dtype=bool)

    for x in range(width):
        offset = columnofs[x]
        top_row = -1
        while offset < len(data) and data[offset] != 0xFF:
            if offset + 1 >= len(data):
                break
            topdelta = data[offset]
            length = data[offset + 1]
            # The DeePsea/tall-patch rule: a topdelta no larger than the
            # running top is added to it; a larger one replaces it outright.
            if topdelta <= top_row:
                top_row += topdelta
            else:
                top_row = topdelta

            draw_len = length
            if top_row + draw_len > height:
                draw_len = height - top_row  # clip, not an error
            if draw_len > 0:
                pixel_start = offset + 3
                pixels = data[pixel_start : pixel_start + draw_len]
                indices[top_row : top_row + draw_len, x] = np.frombuffer(
                    pixels, dtype=np.uint8
                )
                covered[top_row : top_row + draw_len, x] = True

            offset += length + _POST_OVERHEAD

    return PictureImage(
        width=width, height=height, left=left, top=top, indices=indices, covered=covered
    )


# ----------------------------------------------------------------------
# encode_picture
# ----------------------------------------------------------------------


def _build_column_posts(covered: np.ndarray, indices: np.ndarray, height: int, x: int):
    """One column's posts, as (row_off, pixel_bytes) pairs, following SLADE's
    writer exactly: an absolute-offset post per run of covered rows, forced to
    break at `SPLIT_ROW` under 256 rows tall, or switched to a dummy post at
    `TALL_SPLIT_ROW` plus relative offsets from 256 rows tall up."""
    posts: list[tuple[int, bytes]] = []
    pixels: list[int] = []
    row_off = 0
    is_post = False
    relative = False
    tall = height >= 256

    def finish():
        nonlocal is_post, pixels
        if is_post:
            posts.append((post_start[0], bytes(pixels)))
            pixels = []
            is_post = False

    post_start = [0]

    for r in range(height):
        if not tall:
            if row_off == SPLIT_ROW:
                finish()
        elif row_off == TALL_SPLIT_ROW:
            finish()
            relative = True
            posts.append((TALL_SPLIT_ROW, b""))
            row_off = 0

        if covered[r, x]:
            if not is_post:
                post_start[0] = row_off
                if relative:
                    row_off = 0
                is_post = True
            pixels.append(int(indices[r, x]))
        else:
            finish()
        row_off += 1

    finish()
    return posts


def encode_picture(img: PictureImage) -> bytes:
    if not (0 < img.width <= MAX_DIMENSION and 0 < img.height <= MAX_DIMENSION):
        raise DoomLumpError(
            f"a {img.width}x{img.height} picture is outside 1..{MAX_DIMENSION}"
        )
    if not (-32768 <= img.left <= 32767 and -32768 <= img.top <= 32767):
        raise DoomLumpError(
            f"offset ({img.left}, {img.top}) does not fit the 16-bit patch header"
        )
    if img.indices.shape != (img.height, img.width) or img.covered.shape != (
        img.height,
        img.width,
    ):
        raise DoomLumpError(
            f"indices/covered are not {img.width}x{img.height} as declared"
        )

    columns = [
        _build_column_posts(img.covered, img.indices, img.height, x)
        for x in range(img.width)
    ]

    header = _HEADER.pack(img.width, img.height, img.left, img.top)
    running = len(header) + img.width * 4
    columnofs = []
    bodies = []
    for posts in columns:
        columnofs.append(running)
        buf = bytearray()
        for row_off, pixel_bytes in posts:
            n = len(pixel_bytes)
            if n > 255:
                raise DoomLumpError("a post cannot hold more than 255 pixels")
            pad_pre = pixel_bytes[0] if n else 0
            pad_post = pixel_bytes[-1] if n else 0
            buf.append(row_off)
            buf.append(n)
            buf.append(pad_pre)
            buf += pixel_bytes
            buf.append(pad_post)
        buf.append(0xFF)
        bodies.append(bytes(buf))
        running += len(buf)

    return header + struct.pack(f"<{img.width}I", *columnofs) + b"".join(bodies)


# ----------------------------------------------------------------------
# Flats
# ----------------------------------------------------------------------


def flat_size_for(nbytes: int) -> tuple[int, int] | None:
    """4160 bytes is Heretic's 64x65 scrolling-sky flat, measured against a
    real WAD: it decodes as 64 wide by 65 tall, never silently as a 64x64
    default with one row dropped."""
    if nbytes == 4160:
        return (64, 65)
    for side in FLAT_SIDES:
        if nbytes == side * side:
            return (side, side)
    return None


def decode_flat(data: bytes) -> FlatImage:
    dims = flat_size_for(len(data))
    if dims is None:
        raise DoomLumpError(
            f"a {len(data)}-byte lump is not a flat size this program reads"
        )
    width, height = dims
    indices = np.frombuffer(data, dtype=np.uint8).reshape(height, width).copy()
    return FlatImage(width=width, height=height, indices=indices)


def encode_flat(img: FlatImage) -> bytes:
    if flat_size_for(img.width * img.height) != (img.width, img.height):
        raise DoomLumpError(
            f"{img.width}x{img.height} is not a size this program writes as a flat"
        )
    pixels = np.ascontiguousarray(img.indices, dtype=np.uint8)
    if pixels.shape != (img.height, img.width):
        raise DoomLumpError(
            f"indices are {pixels.shape[1]}x{pixels.shape[0]} but the image "
            f"declares {img.width}x{img.height}"
        )
    return pixels.tobytes()
