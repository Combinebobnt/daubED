"""Shared TGA fixture builders for the codec test suite.

Not a test module itself. Everything here builds TGA bytes directly from
`struct` and plain Python loops, independent of `daubed.io.tga_codec`'s own
encoder and of numpy, so `decode()`'s tests are not tautological, checking the
decoder only against output the encoder produced. Same reason
`tests/bmp_fixtures.py` and `tests/png_fixtures.py` exist.

The packing here is deliberately the naive per-pixel version rather than a
vectorised one: a fixture builder that shared the codec's clever packing would
share its bugs too.
"""

from __future__ import annotations

import struct

TYPE_COLOURMAP = 1
TYPE_TRUECOLOUR = 2
TYPE_GREYSCALE = 3
TYPE_RLE_COLOURMAP = 9
TYPE_RLE_TRUECOLOUR = 10
TYPE_RLE_GREYSCALE = 11

RIGHT_TO_LEFT = 0x10
TOP_DOWN = 0x20

#: The 26-byte TGA 2.0 footer, both area offsets zero.
FOOTER = bytes(8) + b"TRUEVISION-XFILE." + bytes(1)


def header(
    image_type: int,
    width: int,
    height: int,
    pixel_depth: int,
    *,
    colour_map_type: int = 0,
    map_first: int = 0,
    map_length: int = 0,
    map_entry_size: int = 0,
    descriptor: int = 0,
    id_length: int = 0,
) -> bytes:
    """The 18-byte header, field by field. `descriptor`'s low nibble counts
    attribute bits, bit 4 puts the origin on the right and bit 5 at the top."""
    return struct.pack(
        "<BBBHHBHHHHBB",
        id_length,
        colour_map_type,
        image_type,
        map_first,
        map_length,
        map_entry_size,
        0,
        0,
        width,
        height,
        pixel_depth,
        descriptor,
    )


def colour_map(entries, *, entry_size: int = 24) -> bytes:
    """A colour map at 15, 16, 24 or 32 bits per entry, blue first.

    Entries are (r, g, b) or (r, g, b, a). At 15 and 16 bits each channel is
    truncated to its top 5 bits, which is what the format stores; a fixture
    wanting an exact round trip should use channel values that survive that.
    """
    out = bytearray()
    for entry in entries:
        r, g, b = entry[0], entry[1], entry[2]
        alpha = entry[3] if len(entry) > 3 else 255
        if entry_size == 24:
            out += bytes((b, g, r))
        elif entry_size == 32:
            out += bytes((b, g, r, alpha))
        else:
            word = ((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3)
            if entry_size == 16 and alpha:
                word |= 0x8000
            out += struct.pack("<H", word)
    return bytes(out)


# ----------------------------------------------------------------------
# Pixel packing: naive on purpose
# ----------------------------------------------------------------------


def _file_rows(rows, top_down: bool) -> list:
    """TGA rows in file order. A bottom-up origin is the historical default,
    so it is the default here; a top-down file writes them as displayed."""
    return list(rows) if top_down else list(reversed(rows))


def pack_indices(indices, *, top_down: bool = False) -> bytes:
    """8-bit indices, one byte each. TGA rows carry no padding at all."""
    out = bytearray()
    for row in _file_rows(indices, top_down):
        for value in row:
            out.append(int(value) & 0xFF)
    return bytes(out)


def pack_bgr(rgba, *, top_down: bool = False) -> bytes:
    out = bytearray()
    for row in _file_rows(rgba, top_down):
        for pixel in row:
            out += bytes((pixel[2], pixel[1], pixel[0]))
    return bytes(out)


def pack_bgra(rgba, *, top_down: bool = False, alpha: bool = True) -> bytes:
    """32bpp rows. `alpha=False` writes the fourth byte as zero, which is what
    a writer treating it as padding does: the case an "undeclared alpha is not
    alpha" reader has to survive."""
    out = bytearray()
    for row in _file_rows(rgba, top_down):
        for pixel in row:
            value = pixel[3] if alpha and len(pixel) > 3 else 0
            out += bytes((pixel[2], pixel[1], pixel[0], value))
    return bytes(out)


def pack_words(words, *, top_down: bool = False) -> bytes:
    """15/16bpp rows from already-packed 16-bit pixel words."""
    out = bytearray()
    for row in _file_rows(words, top_down):
        for value in row:
            out += struct.pack("<H", value)
    return bytes(out)


def pack_grey(values, alphas=None, *, top_down: bool = False) -> bytes:
    """Greyscale rows: one byte per pixel, or two when `alphas` is given."""
    rows = _file_rows(list(range(len(values))), top_down)
    out = bytearray()
    for y in rows:
        for x, value in enumerate(values[y]):
            out.append(int(value))
            if alphas is not None:
                out.append(int(alphas[y][x]))
    return bytes(out)


def word_1555(r: int, g: int, b: int, attribute: int = 0) -> int:
    """One 16-bit pixel word, built the way the format stores it."""
    word = ((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3)
    return word | (0x8000 if attribute else 0)


# ----------------------------------------------------------------------
# RLE streams, written by hand rather than by an encoder
# ----------------------------------------------------------------------


def rle_stream(packets) -> bytes:
    """Packets as ('run', (count, pixel)) or ('raw', [pixel, ...]).

    Each pixel is the raw bytes of one pixel, so the same builder serves every
    depth. Both packet kinds hold 1..128 pixels, since the count is stored
    minus one in seven bits; a fixture outside that range is describing a
    different stream than it means to.
    """
    out = bytearray()
    for kind, payload in packets:
        if kind == "run":
            count, pixel = payload
            if not 1 <= count <= 128:
                raise ValueError(f"an RLE run packet holds 1..128 pixels, not {count}")
            out.append(0x80 | (count - 1))
            out += bytes(pixel)
        else:
            if not 1 <= len(payload) <= 128:
                raise ValueError(
                    f"an RLE raw packet holds 1..128 pixels, not {len(payload)}"
                )
            out.append(len(payload) - 1)
            for pixel in payload:
                out += bytes(pixel)
    return bytes(out)


# ----------------------------------------------------------------------
# Whole files
# ----------------------------------------------------------------------


def build_tga(
    head: bytes,
    body: bytes,
    *,
    table: bytes = b"",
    image_id: bytes = b"",
    footer: bool = True,
) -> bytes:
    """A whole TGA: header, image ID, colour map, pixels, optional footer.

    The image ID sits *between* the header and the colour map, so a reader
    that skips it in the wrong order reads the map as pixels.
    """
    return head + image_id + table + body + (FOOTER if footer else b"")


def indexed_tga(
    indices,
    palette,
    *,
    top_down: bool = False,
    rle: bool = False,
    entry_size: int = 24,
    map_first: int = 0,
    map_length: int | None = None,
    descriptor: int = 0,
    image_id: bytes = b"",
) -> bytes:
    """An 8-bit colour-mapped TGA, uncompressed or RLE.

    The RLE form is written as one run packet per pixel rather than
    compressed properly: what the decoder is being asked is whether it
    expands the stream, not whether the fixture is efficient.
    """
    height, width = len(indices), len(indices[0])
    flags = descriptor | (TOP_DOWN if top_down else 0)
    head = header(
        TYPE_RLE_COLOURMAP if rle else TYPE_COLOURMAP,
        width,
        height,
        8,
        colour_map_type=1,
        map_first=map_first,
        map_length=len(palette) if map_length is None else map_length,
        map_entry_size=entry_size,
        descriptor=flags,
        id_length=len(image_id),
    )
    if rle:
        body = rle_stream(
            [
                ("run", (1, bytes([int(value)])))
                for row in _file_rows(indices, top_down)
                for value in row
            ]
        )
    else:
        body = pack_indices(indices, top_down=top_down)
    return build_tga(
        head, body, table=colour_map(palette, entry_size=entry_size), image_id=image_id
    )


def truecolour_tga(
    rgba,
    depth: int,
    *,
    top_down: bool = False,
    alpha: bool = True,
    declare_alpha: bool | None = None,
) -> bytes:
    """A 24 or 32-bit truecolour TGA.

    `declare_alpha` sets the descriptor's attribute-bit nibble independently of
    what the pixels actually carry, which is the whole point of the
    "undeclared alpha is not alpha" cases: the two disagree in real files.
    """
    height, width = len(rgba), len(rgba[0])
    declared = (depth == 32 and alpha) if declare_alpha is None else declare_alpha
    flags = (8 if declared else 0) | (TOP_DOWN if top_down else 0)
    head = header(TYPE_TRUECOLOUR, width, height, depth, descriptor=flags)
    if depth == 24:
        body = pack_bgr(rgba, top_down=top_down)
    else:
        body = pack_bgra(rgba, top_down=top_down, alpha=alpha)
    return build_tga(head, body)
