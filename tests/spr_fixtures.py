"""Quake sprite fixture builders for the `.spr` tests.

Not a test module itself. Written from `struct` and the format's own layout,
independent of `daubed.io.spr_codec`, so a test compares the codec against the
format rather than against itself. Hostile fixtures declare sizes in their
headers without ever allocating them.
"""

from __future__ import annotations

import struct

SINGLE, GROUP, ANGLED = 0, 1, 2


def frame(origin_x: int, origin_y: int, rows: list[list[int]]) -> bytes:
    """One frame: origin, size, then its index bytes row-major, top row first."""
    height = len(rows)
    width = len(rows[0])
    body = bytes(v for row in rows for v in row)
    return struct.pack("<iiii", origin_x, origin_y, width, height) + body


def frame_header(origin_x: int, origin_y: int, width: int, height: int) -> bytes:
    """A frame header alone, for a hostile size with no pixels behind it."""
    return struct.pack("<iiii", origin_x, origin_y, width, height)


def single(frame_bytes: bytes) -> bytes:
    return struct.pack("<i", SINGLE) + frame_bytes


def group(intervals: list[float], frames: list[bytes], *, kind: int = GROUP, count=None) -> bytes:
    n = len(frames) if count is None else count
    out = struct.pack("<ii", kind, n)
    out += b"".join(struct.pack("<f", t) for t in intervals)
    return out + b"".join(frames)


def build_spr(
    entries: list[bytes],
    *,
    ident: bytes = b"IDSP",
    version: int = 1,
    sprite_type: int = 2,
    sync_type: int = 0,
    numframes: int | None = None,
    width: int = 0,
    height: int = 0,
) -> bytes:
    """A sprite file: the 36-byte header, then the entries as given."""
    n = len(entries) if numframes is None else numframes
    header = ident + struct.pack(
        "<iifiiifi", version, sprite_type, 1.0, width, height, n, 0.0, sync_type
    )
    return header + b"".join(entries)


def solid(width: int, height: int, value: int) -> list[list[int]]:
    return [[value] * width for _ in range(height)]
