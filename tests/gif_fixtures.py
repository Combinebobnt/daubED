"""Shared GIF fixture builders for the codec test suite.

Not a test module itself. Builds GIF bytes directly from `struct` and a
from-scratch LZW encoder, independent of `daubed.io.gif_codec`'s own
LZW encoder, so `test_gif_codec.py`'s decode tests are not purely tautological
(decode tested only against our own encode() output). Same discipline
`tests/apng_fixtures.py` and `tests/bmp_fixtures.py` already follow, for the
same reason: a decoder and an encoder sharing one bug pass every round trip
and hide the bug from every test that only checks encode-then-decode.

`_lzw_encode` here is deliberately a second, differently-shaped
implementation of the same GIF LZW algorithm `gif_codec.lzw_encode`
implements: it tracks the code table as a plain list of tuples rather than a
`bytes -> int` dict, and grows it via index scanning rather than membership
testing. Two implementations of the same spec sharing a bug is possible but
far less likely than one implementation's bug hiding behind itself.
"""

from __future__ import annotations

import struct

DISPOSAL_UNSPECIFIED = 0
DISPOSAL_NONE = 1
DISPOSAL_BACKGROUND = 2
DISPOSAL_PREVIOUS = 3


def _lzw_encode(indices: list[int], min_code_size: int) -> bytes:
    """A from-scratch GIF LZW encoder, independent of `gif_codec.lzw_encode`.

    The code table is a plain list `[(prefix_tuple)] -> code`, found each time
    by linear scan rather than a hash lookup, and code-width growth is
    computed from the table's length directly rather than a separately
    tracked counter. Slower and structured differently from the production
    encoder on purpose.
    """
    clear_code = 1 << min_code_size
    end_code = clear_code + 1

    def reset_table() -> list[tuple[int, ...] | None]:
        # Two placeholder slots reserve the Clear and End code values, so the
        # first *real* new entry is assigned `clear_code + 2`, matching the
        # decoder's own numbering. Omitting them (an earlier version of this
        # function did) assigns new entries starting at `clear_code`, which
        # collides with the Clear code itself.
        return [(i,) for i in range(clear_code)] + [None, None]

    table = reset_table()
    code_size = min_code_size + 1
    bitbuf = 0
    bitcount = 0
    out = bytearray()

    def emit(code: int, width: int) -> None:
        nonlocal bitbuf, bitcount
        bitbuf |= code << bitcount
        bitcount += width
        while bitcount >= 8:
            out.append(bitbuf & 0xFF)
            bitbuf >>= 8
            bitcount -= 8

    def find(sequence: tuple[int, ...]) -> int | None:
        for i, entry in enumerate(table):
            if entry == sequence:
                return i
        return None

    emit(clear_code, code_size)
    w: tuple[int, ...] = ()
    for value in indices:
        candidate = w + (value,)
        if find(candidate) is not None:
            w = candidate
            continue
        emit(find(w), code_size)
        if len(table) < 4096:
            # Checked against the code the *new* entry is about to receive
            # (`len(table)`, before appending), not after: the decoder does
            # not learn of a new entry until decoding the code *following*
            # this one, so growing the width here, one code earlier than a
            # naive post-append check, is what keeps encoder and decoder
            # packing/reading the same code at the same width. Verified by
            # forcing a mismatch and watching `gif_codec.lzw_decode` desync:
            # see the module docstring's cross-reference in `gif_codec.py`.
            if len(table) == (1 << code_size) and code_size < 12:
                code_size += 1
            table.append(candidate)
        else:
            emit(clear_code, code_size)
            table = reset_table()
            code_size = min_code_size + 1
        w = (value,)
    if w:
        emit(find(w), code_size)
    emit(end_code, code_size)
    if bitcount:
        out.append(bitbuf & 0xFF)
    return bytes(out)


def sub_blocks(data: bytes) -> bytes:
    out = bytearray()
    for i in range(0, len(data), 255):
        chunk = data[i : i + 255]
        out.append(len(chunk))
        out += chunk
    out.append(0)
    return bytes(out)


def min_code_size_for(color_count: int) -> int:
    bits = max(2, (color_count - 1).bit_length()) if color_count > 1 else 2
    return bits


def color_table_field(entry_count: int) -> tuple[int, bytes]:
    """The 3-bit "size of colour table" field for a table holding
    `entry_count` real colours, padded to the next power of two, plus the
    entry count actually padded to. Returns (field_value, padded_entry_count)
    packed as (field, size) for callers building the packed byte themselves."""
    size = 2
    while size < entry_count:
        size *= 2
    field_value = size.bit_length() - 2
    return field_value, size


def pack_palette(colors: list[tuple[int, int, int]], size: int) -> bytes:
    out = bytearray()
    for r, g, b in colors:
        out += bytes((r, g, b))
    out += bytes(3 * (size - len(colors)))
    return bytes(out)


def graphic_control_extension(
    *, disposal: int = DISPOSAL_UNSPECIFIED, delay_cs: int = 0, transparent_index: int | None = None
) -> bytes:
    packed = (disposal & 0x07) << 2
    index = 0
    if transparent_index is not None:
        packed |= 0x01
        index = transparent_index
    return bytes((0x21, 0xF9, 4, packed)) + struct.pack("<H", delay_cs) + bytes((index, 0))


def netscape_loop_extension(loop_count: int) -> bytes:
    return (
        bytes((0x21, 0xFF, 11))
        + b"NETSCAPE2.0"
        + bytes((3, 1))
        + struct.pack("<H", loop_count)
        + b"\x00"
    )


def comment_extension(text: bytes = b"hello") -> bytes:
    return bytes((0x21, 0xFE)) + sub_blocks(text)


def image_block(
    rows: list[list[int]],
    *,
    x: int = 0,
    y: int = 0,
    local_palette: list[tuple[int, int, int]] | None = None,
    interlace: bool = False,
    min_code_size: int | None = None,
    color_count_for_code_size: int | None = None,
) -> bytes:
    """One image descriptor plus its LZW-encoded data, in *stored* row order:
    `rows` is handed in already interlaced if `interlace=True` is requested,
    since building the interlaced row permutation is the caller's fixture
    concern, not this helper's.
    """
    height = len(rows)
    width = len(rows[0])
    packed = 0
    local_size = 0
    palette_bytes = b""
    if local_palette is not None:
        field_value, local_size = color_table_field(len(local_palette))
        palette_bytes = pack_palette(local_palette, local_size)
        packed |= 0x80 | field_value
    if interlace:
        packed |= 0x40

    if min_code_size is None:
        color_count = color_count_for_code_size or local_size or 2
        min_code_size = min_code_size_for(color_count)

    flat = [value for row in rows for value in row]
    lzw = _lzw_encode(flat, min_code_size)

    out = bytearray()
    out.append(0x2C)
    out += struct.pack("<HHHHB", x, y, width, height, packed)
    out += palette_bytes
    out.append(min_code_size)
    out += sub_blocks(lzw)
    return bytes(out)


def deinterlaced_to_stored(rows: list[list[int]]) -> list[list[int]]:
    """Reorder plain top-to-bottom rows into GIF's 4-pass interlaced storage
    order, the inverse of `gif_codec._deinterlace`."""
    height = len(rows)
    order = (
        list(range(0, height, 8))
        + list(range(4, height, 8))
        + list(range(2, height, 4))
        + list(range(1, height, 2))
    )
    return [rows[i] for i in order]


def build_gif(
    width: int,
    height: int,
    *,
    global_palette: list[tuple[int, int, int]] | None = None,
    background_index: int = 0,
    loop_count: int | None = None,
    blocks: list[bytes] = (),
    version: bytes = b"GIF89a",
) -> bytes:
    """Assemble a whole GIF file from a logical screen descriptor and a list
    of already-built block byte strings (graphic control extensions, image
    blocks, the loop extension, comments), in the order given."""
    out = bytearray()
    out += version
    packed = 0
    global_size = 0
    palette_bytes = b""
    if global_palette is not None:
        field_value, global_size = color_table_field(len(global_palette))
        palette_bytes = pack_palette(global_palette, global_size)
        packed |= 0x80 | field_value
    out += struct.pack("<HHBBB", width, height, packed, background_index, 0)
    out += palette_bytes
    if loop_count is not None:
        out += netscape_loop_extension(loop_count)
    for block in blocks:
        out += block
    out.append(0x3B)
    return bytes(out)
