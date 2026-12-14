"""Shared BMP fixture builders for the codec test suite.

Not a test module itself. Everything here builds BMP bytes directly from
`struct` and plain Python loops, independent of `daubed.io.bmp_codec`'s own
encoder and of numpy, so `decode()`'s tests are not tautological, checking
the decoder only against output the encoder produced. Same reason
`tests/png_fixtures.py` exists.

The bit packing here is deliberately the naive per-pixel version rather than a
vectorised one: a fixture builder that shared the codec's clever packing would
share its bugs too.
"""

from __future__ import annotations

import struct

BI_RGB = 0
BI_RLE8 = 1
BI_RLE4 = 2
BI_BITFIELDS = 3
BI_ALPHABITFIELDS = 6

LCS_SRGB = 0x73524742


def stride(width: int, bit_count: int) -> int:
    return ((width * bit_count + 31) // 32) * 4


# ----------------------------------------------------------------------
# Headers
# ----------------------------------------------------------------------


def core_header(width: int, height: int, bit_count: int) -> bytes:
    """BITMAPCOREHEADER. Unsigned dimensions, so no top-down flag exists."""
    return struct.pack("<IHHHH", 12, width, height, 1, bit_count)


def info_header(
    width: int,
    height: int,
    bit_count: int,
    *,
    compression: int = BI_RGB,
    size_image: int = 0,
    clr_used: int = 0,
    size: int = 40,
) -> bytes:
    return struct.pack(
        "<IiiHHIIiiII",
        size,
        width,
        height,
        1,
        bit_count,
        compression,
        size_image,
        0,
        0,
        clr_used,
        0,
    )


def v4_header(width, height, bit_count, masks, **kwargs) -> bytes:
    body = info_header(width, height, bit_count, size=108, **kwargs)
    return (
        body
        + struct.pack("<IIII", *masks)
        + struct.pack("<I", LCS_SRGB)
        + bytes(36)
        + struct.pack("<III", 0, 0, 0)
    )


def v5_header(width, height, bit_count, masks, *, cs_type=LCS_SRGB, **kwargs) -> bytes:
    """`cs_type` is `bV5CSType`: `LCS_sRGB` unless a test wants a profile."""
    body = info_header(width, height, bit_count, size=124, **kwargs)
    return (
        body
        + struct.pack("<IIII", *masks)
        + struct.pack("<I", cs_type)
        + bytes(36)
        + struct.pack("<III", 0, 0, 0)
        + struct.pack("<IIII", 4, 0, 0, 0)
    )


# ----------------------------------------------------------------------
# Pixel packing: naive on purpose
# ----------------------------------------------------------------------


def _file_rows(rows: list, top_down: bool) -> list:
    """BMP rows in file order. Bottom-up is the default the format was built
    around; a top-down file writes them the way they are displayed."""
    return list(rows) if top_down else list(reversed(rows))


def pack_indices(indices, bit_count: int, *, top_down: bool = False) -> bytes:
    width = len(indices[0])
    row_bytes = stride(width, bit_count)
    out = bytearray()
    for row in _file_rows(indices, top_down):
        raw = bytearray(row_bytes)
        for x, value in enumerate(row):
            bit = x * bit_count
            byte, offset = divmod(bit, 8)
            shift = 8 - bit_count - offset
            raw[byte] |= (int(value) & ((1 << bit_count) - 1)) << shift
        out += raw
    return bytes(out)


def pack_bgr(rgba, *, top_down: bool = False) -> bytes:
    width = len(rgba[0])
    row_bytes = stride(width, 24)
    out = bytearray()
    for row in _file_rows(rgba, top_down):
        raw = bytearray(row_bytes)
        for x, pixel in enumerate(row):
            r, g, b = pixel[0], pixel[1], pixel[2]
            raw[x * 3 : x * 3 + 3] = bytes((b, g, r))
        out += raw
    return bytes(out)


def pack_bgra(rgba, *, top_down: bool = False, alpha: bool = True) -> bytes:
    """32bpp rows. `alpha=False` writes the fourth byte as zero, which is what
    a writer that treats it as padding does: the case an "undeclared alpha is
    not alpha" reader has to survive."""
    out = bytearray()
    for row in _file_rows(rgba, top_down):
        for pixel in row:
            r, g, b = pixel[0], pixel[1], pixel[2]
            a = pixel[3] if alpha and len(pixel) > 3 else 0
            out += bytes((b, g, r, a))
    return bytes(out)


def pack_words(words, *, top_down: bool = False) -> bytes:
    """16bpp rows from already-packed 16-bit pixel words."""
    width = len(words[0])
    row_bytes = stride(width, 16)
    out = bytearray()
    for row in _file_rows(words, top_down):
        raw = bytearray(row_bytes)
        for x, value in enumerate(row):
            raw[x * 2 : x * 2 + 2] = struct.pack("<H", value)
        out += raw
    return bytes(out)


# ----------------------------------------------------------------------
# RLE streams, written by hand rather than by an encoder
# ----------------------------------------------------------------------


def _check_absolute(values) -> None:
    """An absolute block is 3..255 pixels. Below 3 the length byte *is* one of
    the escapes (a 2-pixel block reads back as a delta), so a fixture
    building one is silently describing a different image than it means to."""
    if not 3 <= len(values) <= 255:
        raise ValueError(
            f"an RLE absolute block holds 3..255 pixels, not {len(values)}"
        )


def rle8_stream(runs) -> bytes:
    """Assemble an RLE8 stream from tagged tuples.

    ("run", count, index) | ("absolute", [indices]) | ("delta", dx, dy)
    | ("eol",) | ("eob",)
    """
    out = bytearray()
    for item in runs:
        kind = item[0]
        if kind == "run":
            out += bytes((item[1], item[2]))
        elif kind == "absolute":
            values = item[1]
            _check_absolute(values)
            out += bytes((0, len(values))) + bytes(values)
            if len(values) & 1:
                out += b"\x00"
        elif kind == "delta":
            out += bytes((0, 2, item[1], item[2]))
        elif kind == "eol":
            out += b"\x00\x00"
        elif kind == "eob":
            out += b"\x00\x01"
        else:
            raise ValueError(f"unknown RLE item {kind!r}")
    return bytes(out)


def rle4_stream(runs) -> bytes:
    """The RLE4 twin. A run alternates the two nibbles of its byte, and an
    absolute block packs two indices per byte, padded to a word."""
    out = bytearray()
    for item in runs:
        kind = item[0]
        if kind == "run":
            _, count, first, second = item
            out += bytes((count, (first << 4) | second))
        elif kind == "absolute":
            values = list(item[1])
            _check_absolute(values)
            packed = bytearray()
            for i in range(0, len(values), 2):
                high = values[i] << 4
                low = values[i + 1] if i + 1 < len(values) else 0
                packed.append(high | low)
            out += bytes((0, len(values))) + bytes(packed)
            if len(packed) & 1:
                out += b"\x00"
        elif kind == "delta":
            out += bytes((0, 2, item[1], item[2]))
        elif kind == "eol":
            out += b"\x00\x00"
        elif kind == "eob":
            out += b"\x00\x01"
        else:
            raise ValueError(f"unknown RLE item {kind!r}")
    return bytes(out)


# ----------------------------------------------------------------------
# Whole files
# ----------------------------------------------------------------------


def build_bmp(
    header: bytes,
    body: bytes,
    *,
    palette=None,
    entry_size: int = 4,
    extra_masks: tuple[int, ...] = (),
    gap: int = 0,
    off_bits: int | None = None,
) -> bytes:
    """A whole BMP: file header, DIB header, optional masks, palette, pixels.

    `gap` inserts dead bytes between the palette and the pixel data, which is
    legal and which a reader computing the pixel offset from the header size
    rather than reading `bfOffBits` gets wrong.
    """
    table = bytearray()
    for entry in palette or ():
        r, g, b = entry[0], entry[1], entry[2]
        table += bytes((b, g, r)) if entry_size == 3 else bytes((b, g, r, 0))

    masks = b"".join(struct.pack("<I", m) for m in extra_masks)
    prefix = header + masks + bytes(table) + bytes(gap)
    offset = 14 + len(prefix)
    file_header = struct.pack(
        "<2sIHHI",
        b"BM",
        14 + len(prefix) + len(body),
        0,
        0,
        offset if off_bits is None else off_bits,
    )
    return file_header + prefix + body


def indexed_bmp(
    indices,
    bit_count: int,
    palette,
    *,
    header_size: int = 40,
    top_down: bool = False,
    clr_used: int | None = None,
    gap: int = 0,
) -> bytes:
    """An uncompressed indexed BMP at 1, 4 or 8 bits per pixel."""
    height, width = len(indices), len(indices[0])
    if header_size == 12:
        head = core_header(width, height, bit_count)
        entry_size = 3
    else:
        head = info_header(
            width,
            -height if top_down else height,
            bit_count,
            clr_used=len(palette) if clr_used is None else clr_used,
        )
        entry_size = 4
    body = pack_indices(indices, bit_count, top_down=top_down)
    return build_bmp(
        head, body, palette=palette, entry_size=entry_size, gap=gap
    )
