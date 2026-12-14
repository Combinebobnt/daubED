"""Quake sprite (`.spr`) byte format. Qt-free, `Document`-free: bytes in, a
small dataclass out. Read only; nothing here writes a sprite.

All fields are little-endian 32-bit. The 36-byte header is `ident` (`IDSP`),
`version` (1), `type` (how the engine orients the sprite), `boundingradius`
(float), `width` and `height` (the largest frame's size), `numframes`,
`beamlength` (float) and `synctype` (0 sync, 1 random). There is no palette:
the pixels are indices into Quake's `palette.lmp`, and index 255 is drawn
see-through, since the engine uploads every sprite frame with alpha enabled
on its default palette, whose entry 255 has alpha 0.

`numframes` entries follow, each starting with a `frametype`. A single (0) is
one frame. A group (1) or an angled group (2) is a count, that many float
intervals, then that many frames. A group's intervals are cumulative end
times, not per-frame durations: the engine takes the last one as the cycle
length. An angled group holds 8 frames picked by view angle, not an animation.

A frame is `origin[2]`, `width`, `height`, then `width * height` index bytes,
row-major, top row first. The origin is the frame's top-left corner relative
to the sprite's own origin, **with y increasing upward**: the frame spans
columns `origin_x .. origin_x + width` and rows `origin_y` down to
`origin_y - height`.

Half-Life (version 2) and DarkPlaces (version 32) sprites share the ident and
are refused by name. Every size and count is checked against the bytes left
before anything is allocated, and the union canvas every frame is placed on
is bounded here too, so a hostile file fails with a sentence rather than a
`MemoryError`.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

import numpy as np

IDENT = b"IDSP"
VERSION = 1
HALF_LIFE_VERSION = 2
DARKPLACES_VERSION = 32

_HEADER = struct.Struct("<4siifiiifi")
HEADER_SIZE = _HEADER.size  # 36
_INT = struct.Struct("<i")
_FLOAT = struct.Struct("<f")
_FRAME_HEADER = struct.Struct("<iiii")

#: The smallest an entry can be: a frametype plus one frame header. A group
#: member is no smaller (an interval plus a frame header), so a count is
#: checked against the bytes left at this rate before anything is read.
MIN_ENTRY_BYTES = 20

#: Sprite types, as the engine numbers them.
TYPE_NAMES = {
    0: "parallel upright",
    1: "facing upright",
    2: "parallel",
    3: "oriented",
    4: "parallel oriented",
}
DEFAULT_TYPE = 2
SYNC_DEFAULT = 0
SYNC_RANDOM = 1

SINGLE, GROUP, ANGLED = 0, 1, 2
ANGLED_COUNT = 8

#: The largest union canvas side, the same figure as a Doom picture's
#: `MAX_DIMENSION` for the same kind of asset.
MAX_SIDE = 2048
#: Every frame becomes a full-canvas layer, so the bound is on the sum over
#: layers, at the same figure the other codecs' `MAX_PIXELS` use for one image.
MAX_TOTAL_BYTES = 1 << 28
#: Sprite offsets are saved as signed 32-bit values (a PNG's `grAb`).
OFFSET_RANGE = range(-(2**31), 2**31)
#: The longest frame delay carried: GIF's 16-bit field in centiseconds, the
#: widest any writer here keeps. A longer one fails the interval check, since a
#: delay past 2**31 ms overflows Qt's own spin box and timer.
MAX_DELAY_MS = 0xFFFF * 10

TRANSPARENT_INDEX = 255


class SprError(Exception):
    """A sprite this codec will not read."""


@dataclass(frozen=True)
class SprFrame:
    origin_x: int
    origin_y: int  # y up: the frame's top edge
    width: int
    height: int
    pixels: np.ndarray  # (height, width) uint8
    entry: int  # which top-level entry, from 0, in file order
    kind: int  # SINGLE, GROUP or ANGLED
    position: int | None  # place within its group, None for a single
    interval: float | None  # the group's cumulative end time, None for a single


@dataclass(frozen=True)
class SprLayout:
    """The union of every frame's rectangle, in y-up sprite coordinates."""

    left: int  # min origin_x
    top: int  # max origin_y
    width: int
    height: int


@dataclass(frozen=True)
class SprFile:
    sprite_type: int
    sync_type: int
    entry_count: int
    frames: tuple[SprFrame, ...]  # leaf frames, groups flattened in place
    layout: SprLayout

    def entry_kinds(self) -> list[int]:
        kinds: dict[int, int] = {}
        for frame in self.frames:
            kinds.setdefault(frame.entry, frame.kind)
        return [kinds[i] for i in range(self.entry_count)]


class _Reader:
    def __init__(self, data: bytes, offset: int) -> None:
        self.data = data
        self.pos = offset

    @property
    def left(self) -> int:
        return len(self.data) - self.pos

    def take(self, s: struct.Struct, what: str):
        if self.left < s.size:
            raise SprError(
                f"the file ends inside {what}, at byte {self.pos} of {len(self.data)}"
            )
        values = s.unpack_from(self.data, self.pos)
        self.pos += s.size
        return values


def _check_count(count: int, reader: _Reader, what: str) -> None:
    if count < 1:
        noun = "a sprite" if what == "the header" else "a group"
        raise SprError(f"{what} declares {count} frames; {noun} needs at least 1")
    if count * MIN_ENTRY_BYTES > reader.left:
        raise SprError(
            f"{what} declares {count} frames, more than the {reader.left} bytes "
            "left in the file can hold"
        )


def _read_frame(reader: _Reader, entry: int, kind: int, position, interval) -> SprFrame:
    ox, oy, w, h = reader.take(_FRAME_HEADER, f"the header of entry {entry}")
    if w < 1 or h < 1:
        raise SprError(f"entry {entry} has a {w}x{h} frame; a side must be at least 1")
    if w * h > reader.left:
        raise SprError(
            f"entry {entry}'s {w}x{h} frame needs {w * h} bytes, but only "
            f"{reader.left} are left in the file"
        )
    pixels = (
        np.frombuffer(reader.data, dtype=np.uint8, count=w * h, offset=reader.pos)
        .reshape(h, w)
        .copy()
    )
    reader.pos += w * h
    return SprFrame(ox, oy, w, h, pixels, entry, kind, position, interval)


def _layout(frames: list[SprFrame]) -> SprLayout:
    left = min(f.origin_x for f in frames)
    right = max(f.origin_x + f.width for f in frames)
    top = max(f.origin_y for f in frames)
    bottom = min(f.origin_y - f.height for f in frames)
    width, height = right - left, top - bottom
    if -left not in OFFSET_RANGE or top not in OFFSET_RANGE:
        raise SprError(
            f"its origin sits at ({-left}, {top}) from the frames' top-left, "
            "outside the range sprite offsets can be saved with"
        )
    if width > MAX_SIDE or height > MAX_SIDE:
        raise SprError(
            f"its frames span {width}x{height} once placed around the sprite's "
            f"origin, larger than the {MAX_SIDE} pixels a side this program opens"
        )
    if len(frames) * width * height > MAX_TOTAL_BYTES:
        raise SprError(
            f"its {len(frames)} frames, each a full {width}x{height} layer, would "
            f"need more than the {MAX_TOTAL_BYTES >> 20} MiB this program "
            "allows one sprite"
        )
    return SprLayout(left, top, width, height)


def decode_spr(data: bytes) -> SprFile:
    if len(data) < HEADER_SIZE:
        raise SprError(
            f"too short to be a Quake sprite: {len(data)} bytes, the header "
            f"alone is {HEADER_SIZE}"
        )
    ident, version, sprite_type, _radius, _w, _h, numframes, _beam, sync = (
        _HEADER.unpack_from(data, 0)
    )
    if ident != IDENT:
        raise SprError(f"not a Quake sprite: it starts with {ident!r}, not {IDENT!r}")
    if version == HALF_LIFE_VERSION:
        raise SprError("this is a Half-Life sprite (version 2), which daubED does not read")
    if version == DARKPLACES_VERSION:
        raise SprError(
            "this is a DarkPlaces 32-bit sprite (version 32), which daubED does not read"
        )
    if version != VERSION:
        raise SprError(f"sprite version {version} is not one daubED reads (only {VERSION})")

    reader = _Reader(data, HEADER_SIZE)
    _check_count(numframes, reader, "the header")
    frames: list[SprFrame] = []
    for entry in range(numframes):
        (frametype,) = reader.take(_INT, f"entry {entry}'s frame type")
        if frametype == SINGLE:
            frames.append(_read_frame(reader, entry, SINGLE, None, None))
        elif frametype in (GROUP, ANGLED):
            (count,) = reader.take(_INT, f"entry {entry}'s group count")
            _check_count(count, reader, f"entry {entry}'s group")
            intervals = [reader.take(_FLOAT, f"entry {entry}'s intervals")[0] for _ in range(count)]
            for i in range(count):
                frames.append(_read_frame(reader, entry, frametype, i, intervals[i]))
        else:
            raise SprError(f"entry {entry} has frame type {frametype}, which is not 0, 1 or 2")
    return SprFile(
        sprite_type=sprite_type,
        sync_type=sync,
        entry_count=numframes,
        frames=tuple(frames),
        layout=_layout(frames),
    )


def cumulative_delays_ms(intervals: list[float]) -> list[int] | None:
    """Per-frame delays from a group's cumulative end times, or None when the
    times are not finite and strictly rising from 0, or a delay would exceed
    `MAX_DELAY_MS`. Never raises."""
    times = [0.0, *intervals]
    # A trailing infinity is still "rising", and round() of it raises.
    if not all(math.isfinite(t) for t in times):
        return None
    if not all(b > a for a, b in zip(times, times[1:])):
        return None
    delays = [max(1, round((b - a) * 1000)) for a, b in zip(times, times[1:])]
    return delays if max(delays) <= MAX_DELAY_MS else None
