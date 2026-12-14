"""Build Engine tile file (`.art`) byte format. Qt-free, `Document`-free:
bytes in, a small dataclass out. Read only; nothing here writes a tile file.

An `.art` file is a tileset, not one picture: Duke Nukem 3D, Shadow Warrior,
Blood and the other Build games keep their walls, sprites and font glyphs as
numbered tiles spread over several such files. Little-endian throughout.

The header is four int32s: `artversion` (always 1), `numtiles` (unreliable,
and ignored here, as the engine ignores it), then the first and last global
tile numbers this file holds. EDuke32's tools may write an 8-byte `BUILDART`
signature in front of it, which the EDuke32 and NBlood loaders skip, so this
reader skips it too.

For the `n` tiles in that range come three arrays: every width (int16), every
height (int16), then every `picanm` (a packed 32-bit field). Tile pixels
follow back to back with no padding, in tile order, an empty tile (either
side 0) taking no bytes at all.

**Pixels are column-major**: a tile's bytes run down its first column, then
its second, as the engine reads them (`waloff[tile] + x * height + y`). Index
255 is see-through on masked walls and sprites. There is no palette in the
file; the game's `PALETTE.DAT` holds it.

`picanm` packs, low bit first: the animation's tile count past this one
(6 bits), its type (2 bits: oscillating, forward or backward), the x and y
offsets (a signed byte each), the speed (4 bits, a shift of the game clock)
and 4 bits EDuke32 calls `extra` (Blood keeps a sprite's rotation count in
them).

Every size is checked against the bytes in the file before anything is
allocated, and the check is done in Python integers, so a hostile header fails
with a sentence rather than a `MemoryError` or a wrapped sum.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

SIGNATURE = b"BUILDART"
VERSION = 1

_HEADER = struct.Struct("<iiii")
HEADER_SIZE = _HEADER.size  # 16
#: Width, height and picanm per tile.
META_BYTES_PER_TILE = 8

#: The same bound the other codecs put on one image, so a later truecolour
#: conversion of the tile stays bounded too.
MAX_PIXELS = 1 << 28

TRANSPARENT_INDEX = 255

#: Above every engine's tile limit (EDuke32 and NBlood stop at 30720), so a
#: hostile header cannot declare a million tiny tiles for the picker to list.
MAX_TILE_NUMBER = 32767

ANIM_NONE, ANIM_OSCILLATING, ANIM_FORWARD, ANIM_BACKWARD = 0, 64, 128, 192
ANIM_TYPE_NAMES = {
    ANIM_OSCILLATING: "oscillating",
    ANIM_FORWARD: "forward",
    ANIM_BACKWARD: "backward",
}


class ArtError(Exception):
    """A tile file this codec will not read, or a tile it does not hold."""


@dataclass(frozen=True)
class ArtTile:
    number: int  # the global tile number, as Mapster32 and a .con file name it
    width: int
    height: int
    anim_frames: int  # tiles past this one the animation runs over
    anim_type: int  # ANIM_NONE, ANIM_OSCILLATING, ANIM_FORWARD or ANIM_BACKWARD
    anim_speed: int
    xoff: int
    yoff: int
    extra: int
    data_offset: int

    @property
    def is_empty(self) -> bool:
        return self.width == 0 or self.height == 0


@dataclass(frozen=True)
class ArtFile:
    version: int
    tilestart: int
    tiles: tuple[ArtTile, ...]  # every tile in the range, empty ones included

    @property
    def tileend(self) -> int:
        return self.tilestart + len(self.tiles) - 1

    def nonempty(self) -> tuple[ArtTile, ...]:
        return tuple(t for t in self.tiles if not t.is_empty)

    def tile(self, number: int) -> ArtTile:
        """The tile numbered `number`, refusing one outside the file or empty."""
        count = len(self.nonempty())
        holds = (
            f"this file holds tiles {self.tilestart} to {self.tileend}, "
            f"{count} of them with pixels"
        )
        if not self.tilestart <= number <= self.tileend:
            raise ArtError(f"tile {number} is not in this file: {holds}")
        found = self.tiles[number - self.tilestart]
        if found.is_empty:
            raise ArtError(
                f"tile {number} is empty ({found.width}x{found.height}); {holds}"
            )
        return found


def _signed_byte(value: int) -> int:
    return value - 256 if value > 127 else value


def unpack_picanm(picanm: int) -> tuple[int, int, int, int, int, int]:
    """(frames, type, xoff, yoff, speed, extra) from a packed `picanm`."""
    return (
        picanm & 63,
        picanm & 192,
        _signed_byte((picanm >> 8) & 255),
        _signed_byte((picanm >> 16) & 255),
        (picanm >> 24) & 15,
        (picanm >> 28) & 15,
    )


def animation_text(tile: ArtTile) -> str:
    """The tile's animation in a phrase a user reads, or "none"."""
    name = ANIM_TYPE_NAMES.get(tile.anim_type)
    if name is None or tile.anim_frames == 0:
        return "none"
    k, n = tile.anim_frames, tile.number
    # A backward run counts down from this tile, the other two count up.
    span = f"{n} down to {n - k}" if tile.anim_type == ANIM_BACKWARD else f"{n} to {n + k}"
    return f"{name} over tiles {span}, speed {tile.anim_speed}"


def decode_art(data: bytes) -> ArtFile:
    """Header and bounds work only: no tile's pixels are read here."""
    base = len(SIGNATURE) if data[: len(SIGNATURE)] == SIGNATURE else 0
    if len(data) - base < HEADER_SIZE:
        raise ArtError(
            f"too short to be a Build Engine tile file: {len(data)} bytes, the "
            f"header alone is {HEADER_SIZE}"
        )
    version, _numtiles, start, end = _HEADER.unpack_from(data, base)
    if version != VERSION:
        raise ArtError(f"not a Build Engine tile file: version is {version}")
    if start < 0:
        raise ArtError(f"its first tile number is {start}; tile numbers start at 0")
    n = end - start + 1
    if n < 1:
        raise ArtError(f"its last tile number, {end}, is before its first, {start}")
    if end > MAX_TILE_NUMBER:
        raise ArtError(
            f"its last tile number, {end}, is past {MAX_TILE_NUMBER}; no Build "
            "engine numbers tiles that high"
        )

    meta_at = base + HEADER_SIZE
    meta_size = n * META_BYTES_PER_TILE
    if len(data) - meta_at < meta_size:
        raise ArtError(
            f"its header declares {n} tiles, whose sizes and animation data need "
            f"{meta_size} bytes, but only {len(data) - meta_at} are left in the file"
        )
    widths = struct.unpack_from(f"<{n}h", data, meta_at)
    heights = struct.unpack_from(f"<{n}h", data, meta_at + 2 * n)
    picanms = struct.unpack_from(f"<{n}I", data, meta_at + 4 * n)

    for i, (w, h) in enumerate(zip(widths, heights)):
        if w < 0 or h < 0:
            raise ArtError(f"tile {start + i} has a negative size, {w}x{h}")
        if w * h > MAX_PIXELS:
            raise ArtError(
                f"tile {start + i} is {w}x{h}, more than the {MAX_PIXELS} pixels "
                "this program will allocate for one image"
            )
    pixels_at = meta_at + meta_size
    # Python ints from struct, so no product or sum can wrap.
    total = sum(w * h for w, h in zip(widths, heights))
    if total > len(data) - pixels_at:
        raise ArtError(
            f"its tiles need {total} bytes of pixels, but only "
            f"{len(data) - pixels_at} are left in the file"
        )

    tiles = []
    offset = pixels_at
    for i, (w, h, p) in enumerate(zip(widths, heights, picanms)):
        frames, kind, xoff, yoff, speed, extra = unpack_picanm(p)
        tiles.append(
            ArtTile(start + i, w, h, frames, kind, speed, xoff, yoff, extra, offset)
        )
        offset += w * h
    return ArtFile(version=version, tilestart=start, tiles=tuple(tiles))


def thumbnail_indices(data: bytes, tile: ArtTile, side: int) -> np.ndarray:
    """The tile's indices fitted into `side` x `side` by nearest sampling,
    up or down, as an owned `(rows, columns)` array. Only the sampled bytes
    are copied, so a large tile costs no more than a small one."""
    w, h = tile.width, tile.height
    scale = min(side / w, side / h)
    tw, th = max(1, min(side, round(w * scale))), max(1, min(side, round(h * scale)))
    cols = np.arange(tw) * w // tw
    rows = np.arange(th) * h // th
    column_major = np.frombuffer(
        data, dtype=np.uint8, count=w * h, offset=tile.data_offset
    ).reshape(w, h)
    return column_major[np.ix_(cols, rows)].T.copy()


def tile_pixels(data: bytes, tile: ArtTile) -> np.ndarray:
    """One tile's indices as an owned, writeable `(height, width)` array."""
    w, h = tile.width, tile.height
    column_major = np.frombuffer(data, dtype=np.uint8, count=w * h, offset=tile.data_offset)
    # copy(), not ascontiguousarray: a one-row or one-column transpose is
    # already contiguous, and ascontiguousarray would hand back the read-only view.
    return column_major.reshape(w, h).T.copy()
