"""Doom sprite lump names, parsed far enough to find a frame's neighbour.

A sprite lump name is a 4-character sprite prefix, then one or two
(frame, rotation) pairs: `TROOA1`, `TROOA2A8`. The Sprite Offsets dialog uses
this to pick "the previous frame" of the image being edited from whatever
else is open, so each frame of an animation can be lined up against the one
before it.

**Only the first pair is ever matched or ordered on.** In `TROOA2A8` the
second pair means frame A at rotation 8 drawn *mirrored*. A reference drawn
unmirrored with an unmirrored origin would show a silently wrong alignment,
so a name is only ever found through its first pair.

Qt-free and over plain `(name, key)` pairs, so it tests without documents.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: ZDoom allows these in a lump name; the frame set adds `[ \ ] ^` as frames
#: 26 to 29, and rotations run 0-9 then A-G for the 16-rotation set.
_NAME = re.compile(
    r"^(?P<prefix>[A-Z0-9_\-\[\]\\^]{4})"
    r"(?P<frame>[A-Z\[\\\]^])(?P<rotation>[0-9A-G])"
    r"(?:(?P<frame2>[A-Z\[\\\]^])(?P<rotation2>[0-9A-G]))?$"
)


@dataclass(frozen=True)
class SpriteName:
    prefix: str
    frame: str
    rotation: str
    #: The mirrored second pair, or None. Never matched on.
    second: tuple[str, str] | None = None


def parse(stem: str | None) -> SpriteName | None:
    """`stem` as a sprite lump name, case-insensitively, or None."""
    if not stem:
        return None
    match = _NAME.match(stem.upper())
    if match is None:
        return None
    second = (
        (match["frame2"], match["rotation2"]) if match["frame2"] is not None else None
    )
    return SpriteName(match["prefix"], match["frame"], match["rotation"], second)


def previous_frame(active: str | None, candidates):
    """The key of the candidate to compare `active` against, or None.

    `candidates` is `(name, key)` pairs in strip order. A candidate qualifies
    when it shares `active`'s prefix and its first pair has the same rotation;
    of those, the nearest frame strictly earlier wins, else the nearest
    strictly later (so frame A compares against B rather than against
    nothing). A tie goes to the first in order.
    """
    me = parse(active)
    if me is None:
        return None
    mine = ord(me.frame)
    earlier = later = None
    for name, key in candidates:
        other = parse(name)
        if other is None or other.prefix != me.prefix or other.rotation != me.rotation:
            continue
        frame = ord(other.frame)
        if frame < mine and (earlier is None or frame > earlier[0]):
            earlier = (frame, key)
        elif frame > mine and (later is None or frame < later[0]):
            later = (frame, key)
    chosen = earlier or later
    return chosen[1] if chosen is not None else None


__all__ = ["SpriteName", "parse", "previous_frame"]
