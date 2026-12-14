"""Build Engine tile file fixture builders for the `.art` tests.

Not a test module itself. Written from `struct` and the format's own layout,
independent of `daubed.io.art_codec`, so a test compares the codec against the
format rather than against itself. Hostile fixtures declare sizes in their
headers without ever allocating them.
"""

from __future__ import annotations

import struct


def picanm(
    *, frames: int = 0, kind: int = 0, xoff: int = 0, yoff: int = 0, speed: int = 0, extra: int = 0
) -> int:
    """A packed picanm, offsets as signed bytes."""
    return (
        (frames & 63)
        | (kind & 192)
        | ((xoff & 255) << 8)
        | ((yoff & 255) << 16)
        | ((speed & 15) << 24)
        | ((extra & 15) << 28)
    )


def column_major(rows: list[list[int]]) -> bytes:
    """A tile's bytes from its rows: down the first column, then the next."""
    height = len(rows)
    width = len(rows[0]) if rows else 0
    return bytes(rows[y][x] for x in range(width) for y in range(height))


def build_art(
    tiles: list,
    *,
    start: int = 0,
    end: int | None = None,
    numtiles: int | None = None,
    version: int = 1,
    signature: bool = False,
    data: bytes | None = None,
) -> bytes:
    """A tile file. Each tile is `(rows, picanm)` with rows a list of lists,
    or `(width, height, picanm)` to declare a size with no pixels written.
    `data` replaces the pixel bytes the tiles would produce."""
    sizes, anims, body = [], [], b""
    for tile in tiles:
        if len(tile) == 2:
            rows, anim = tile
            height = len(rows)
            width = len(rows[0]) if rows else 0
            sizes.append((width, height))
            body += column_major(rows)
        else:
            width, height, anim = tile
            sizes.append((width, height))
        anims.append(anim)
    last = start + len(tiles) - 1 if end is None else end
    count = len(tiles) if numtiles is None else numtiles
    out = b"BUILDART" if signature else b""
    out += struct.pack("<iiii", version, count, start, last)
    out += b"".join(struct.pack("<h", w) for w, _h in sizes)
    out += b"".join(struct.pack("<h", h) for _w, h in sizes)
    out += b"".join(struct.pack("<I", a) for a in anims)
    return out + (body if data is None else data)


def solid(width: int, height: int, value: int) -> list[list[int]]:
    return [[value] * width for _ in range(height)]


def build_palette_dat(rgb: list[tuple[int, int, int]], *, tail: bytes = b"\x20\x00") -> bytes:
    """A PALETTE.DAT: 256 six-bit RGB triples (the rest zero), then `tail`
    standing in for the shade count and tables a reader ignores."""
    triples = list(rgb) + [(0, 0, 0)] * (256 - len(rgb))
    return bytes(v for t in triples for v in t) + tail
