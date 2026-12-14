"""Shared Doom picture/flat fixture builders, and an independent reference
decoder, for the codec test suite.

Not a test module itself. The builders assemble lump bytes directly from
`struct` and plain loops, independent of `daubed.io.doom_codec`'s own
`encode_picture`/`encode_flat`, and `reference_decode_picture`/
`reference_decode_flat` are a second, independently-written implementation of
the read side, so a decode test checks the real codec against the format
itself rather than against its own encoder. Same reason `bmp_fixtures.py`
exists for BMP.
"""

from __future__ import annotations

import struct

FLAT_SIDES = (8, 16, 32, 64, 128, 256)

# ----------------------------------------------------------------------
# Picture byte builders
# ----------------------------------------------------------------------


def pack_post(
    row_off: int, pixels, *, pad_pre: int | None = None, pad_post: int | None = None
) -> bytes:
    """One post: row_off, length, pad, pixels, pad. `pad_pre`/`pad_post`
    default to duplicating the post's own first/last pixel, matching what a
    conforming writer emits; a caller can override either to build a fixture
    with wrong pad bytes, since the decoder must ignore them either way."""
    values = list(pixels)
    n = len(values)
    pre = (values[0] if n else 0) if pad_pre is None else pad_pre
    post = (values[-1] if n else 0) if pad_post is None else pad_post
    return bytes((row_off & 0xFF, n, pre)) + bytes(values) + bytes((post,))


def pack_column(posts) -> bytes:
    """Concatenated posts plus the 0xFF terminator. `posts` is a sequence of
    `(row_off, pixels)` pairs, or already-packed bytes (for a hand-built post
    a `pack_post` call can't express, e.g. a corrupt length)."""
    body = bytearray()
    for post in posts:
        body += post if isinstance(post, (bytes, bytearray)) else pack_post(*post)
    body += b"\xff"
    return bytes(body)


def build_picture(width, height, left, top, columns, *, column_offsets=None, trailing=b"") -> bytes:
    """A whole picture lump. `columns` is one entry per column: a sequence of
    posts as `pack_column` accepts. `column_offsets`, given explicitly, lets a
    test place columns non-contiguously (a gap, or a deliberately wrong
    directory entry) instead of the natural packed layout."""
    header = struct.pack("<HHhh", width, height, left, top)
    bodies = [pack_column(posts) for posts in columns]
    if column_offsets is None:
        running = len(header) + width * 4
        column_offsets = []
        for body in bodies:
            column_offsets.append(running)
            running += len(body)
    return (
        header
        + struct.pack(f"<{width}I", *column_offsets)
        + b"".join(bodies)
        + trailing
    )


def raw_dump_column(pixel_bytes) -> bytes:
    """A column in the 256-tall "bad patch" shape both UZDoom and SLADE
    detect: an empty-looking post header (topdelta 0, length 0), 256 raw
    pixel bytes with no per-post framing, a pad byte, and the terminator.
    Always 261 bytes."""
    if len(pixel_bytes) != 256:
        raise ValueError(f"a raw dump column is exactly 256 pixels, not {len(pixel_bytes)}")
    return bytes((0, 0, 0)) + bytes(pixel_bytes) + bytes((0, 0xFF))


# ----------------------------------------------------------------------
# Flat byte builders
# ----------------------------------------------------------------------


def build_flat(width: int, height: int, rows) -> bytes:
    """Raw row-major bytes, top row first, no header. `rows` is `height`
    sequences of `width` index values."""
    out = bytearray()
    for row in rows:
        if len(row) != width:
            raise ValueError(f"a flat row is {width} pixels, not {len(row)}")
        out += bytes(row)
    if len(out) != width * height:
        raise ValueError(f"{len(rows)} rows given, {height} expected")
    return bytes(out)


# ----------------------------------------------------------------------
# Independent reference decoder: struct and loops, never doom_codec
# ----------------------------------------------------------------------


def _reference_flat_size(nbytes: int):
    if nbytes == 4160:
        return (64, 65)
    for side in FLAT_SIDES:
        if nbytes == side * side:
            return (side, side)
    return None


def reference_decode_flat(data: bytes):
    """Return `(width, height, grid)`, `grid` a list of `height` rows of
    `width` ints. Raises `ValueError` on an unrecognised byte count."""
    dims = _reference_flat_size(len(data))
    if dims is None:
        raise ValueError(f"not a recognised flat size: {len(data)} bytes")
    width, height = dims
    grid = [list(data[y * width : (y + 1) * width]) for y in range(height)]
    return width, height, grid


def _is_raw_dump(data: bytes, width: int, height: int, columnofs) -> bool:
    if height != 256:
        return False

    uzdoom_shape = len(data) >= width * height / 2
    if uzdoom_shape:
        for ofs in columnofs:
            if ofs + 260 >= len(data) or data[ofs] != 0 or data[ofs + 1] != 0:
                uzdoom_shape = False
                break
            if data[ofs + 260] != 0xFF:
                uzdoom_shape = False
                break

    slade_shape = True
    for c in range(1, width):
        if columnofs[c] - columnofs[c - 1] != 261:
            slade_shape = False
            break
    if slade_shape and len(data) - columnofs[width - 1] != 261:
        slade_shape = False

    return uzdoom_shape or slade_shape


def reference_decode_picture(data: bytes):
    """Return `(width, height, left, top, grid)`, `grid` a list of `height`
    rows of `width` entries: an int index, or `None` where no post covers
    that pixel. Implements the format from the byte spec directly (topdelta,
    length, pad, pixels, pad; the DeePsea cumulative-topdelta rule; the
    256-tall raw-dump shape), not by re-using `doom_codec`'s own decoder."""
    width, height, left, top = struct.unpack_from("<HHhh", data, 0)
    columnofs = struct.unpack_from(f"<{width}I", data, 8)
    grid = [[None] * width for _ in range(height)]

    if _is_raw_dump(data, width, height, columnofs):
        for x in range(width):
            base = columnofs[x] + 3
            for y in range(height):
                grid[y][x] = data[base + y]
        return width, height, 0, 0, grid

    for x in range(width):
        pos = columnofs[x]
        top_row = -1
        while data[pos] != 0xFF:
            topdelta = data[pos]
            length = data[pos + 1]
            if topdelta <= top_row:
                top_row = top_row + topdelta
            else:
                top_row = topdelta
            for i in range(length):
                y = top_row + i
                if y >= height:
                    break
                grid[y][x] = data[pos + 3 + i]
            pos = pos + length + 4

    return width, height, left, top, grid
