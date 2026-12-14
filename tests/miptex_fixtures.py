"""Quake MIPTEX fixture builders for the codec test suite.

Not a test module itself. Everything here is written from `struct` and plain
loops, independent of `daubed.io.miptex_codec`, so a test compares the codec
against the format itself rather than against its own encoder. Same reason
`doom_fixtures.py` exists for the Doom lumps.
"""

from __future__ import annotations

import struct


def pattern_rows(width: int, height: int, seed: int = 0) -> list[list[int]]:
    """A mip 0 where every pixel differs from its neighbours, so a sampler
    reading the wrong source pixel produces a different byte."""
    return [[(seed + x * 7 + y * 31 + x * y) % 256 for x in range(width)] for y in range(height)]


def reference_mip(rows: list[list[int]], level: int) -> list[list[int]]:
    """Point sampling written out longhand: pixel (x, y) of mip `level` is
    pixel (x << level, y << level) of mip 0."""
    height = len(rows)
    width = len(rows[0])
    out = []
    for y in range(height >> level):
        row = []
        for x in range(width >> level):
            row.append(rows[y << level][x << level])
        out.append(row)
    return out


def flatten_rows(rows: list[list[int]]) -> bytes:
    out = bytearray()
    for row in rows:
        for value in row:
            out.append(value)
    return bytes(out)


def build_miptex(
    name: bytes,
    rows: list[list[int]],
    *,
    mips: list[bytes] | None = None,
    offsets: list[int] | None = None,
    body: bytes | None = None,
) -> bytes:
    """A MIPTEX lump in the standard layout: header, then mips 0 to 3 in
    order, with 1 to 3 point-sampled by `reference_mip` unless `mips` gives
    their bytes. `offsets` and `body` override the header's offsets and
    everything after the header, for fixtures with a non-standard layout."""
    height = len(rows)
    width = len(rows[0])
    levels = [flatten_rows(rows)]
    if mips is None:
        for level in range(1, 4):
            levels.append(flatten_rows(reference_mip(rows, level)))
    else:
        levels.extend(mips)
    if offsets is None:
        offsets = []
        running = 40
        for level in levels:
            offsets.append(running)
            running += len(level)
    if body is None:
        body = b"".join(levels)
    padded_name = name + b"\0" * (16 - len(name))
    header = padded_name + struct.pack("<II", width, height) + struct.pack("<4I", *offsets)
    return header + body
