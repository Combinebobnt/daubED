"""Reading a WAD's lump directory: a 12-byte header (`IWAD`/`PWAD`, lump
count, directory offset) and 16-byte entries (offset, size, 8-byte name).

Shared by the palette reader (PLAYPAL) and the colormap reader (COLORMAP,
FOGMAP, the `C_START`/`C_END` range). Read-only: every function takes the
file's bytes and never sees a path it could write to.

**Written from the published directory-format description, not ported from
an existing WAD library.** Copying one would drag its attribution obligation
into this GPL-3.0 repo for forty lines of struct unpacking.

Errors are `WadFormatError`, worded as the tail of a sentence ("not a WAD
file (magic is ...)"), so each caller puts its own path in front and raises
its own error type.
"""

from __future__ import annotations

import struct

WAD_HEADER_SIZE = 12
WAD_ENTRY_SIZE = 16


class WadFormatError(ValueError):
    """The bytes are not a readable WAD, or a lump runs past their end."""


def read_directory(data: bytes) -> list[tuple[str, int, int]]:
    """Every directory entry as `(name, offset, size)`, in file order. A
    lump's bounds are checked when it is read, not here: a marker or a lump
    nobody asks for need not be valid."""
    if len(data) < WAD_HEADER_SIZE:
        raise WadFormatError("too short to be a WAD (no header)")
    magic, lump_count, dir_offset = struct.unpack("<4sII", data[:WAD_HEADER_SIZE])
    if magic not in (b"IWAD", b"PWAD"):
        raise WadFormatError(f"not a WAD file (magic is {magic!r})")
    if dir_offset + lump_count * WAD_ENTRY_SIZE > len(data):
        raise WadFormatError("lump directory runs past end of file")
    entries = []
    for i in range(lump_count):
        start = dir_offset + i * WAD_ENTRY_SIZE
        offset, size, raw_name = struct.unpack(
            "<II8s", data[start : start + WAD_ENTRY_SIZE]
        )
        name = raw_name.split(b"\x00", 1)[0].decode("ascii", errors="replace")
        entries.append((name, offset, size))
    return entries


def _body(data: bytes, name: str, offset: int, size: int) -> bytes:
    if offset + size > len(data):
        raise WadFormatError(f"{name} lump runs past end of file")
    return data[offset : offset + size]


def lump(data: bytes, name: str) -> bytes | None:
    """The first lump called `name` (exact, upper case as stored), or None."""
    for entry_name, offset, size in read_directory(data):
        if entry_name == name:
            return _body(data, entry_name, offset, size)
    return None


def between(data: bytes, start: str, end: str) -> list[tuple[str, bytes]]:
    """`(name, bytes)` for every lump strictly between the first `start`
    marker and the next `end` marker after it. Empty with no such range."""
    found: list[tuple[str, bytes]] = []
    inside = False
    for name, offset, size in read_directory(data):
        if not inside:
            inside = name == start
            continue
        if name == end:
            return found
        found.append((name, _body(data, name, offset, size)))
    # An unterminated range is read to the end of the directory.
    return found
