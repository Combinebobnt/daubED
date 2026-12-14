"""Non-standard PNG chunks that specific engines understand but the PNG spec
does not define, currently just grAb (paletted sprite offset metadata).

Parse/serialise only; no offset-transform logic. The flip and rotate
transforms live in `core/geometry.py`.
"""

from __future__ import annotations

import struct
from fractions import Fraction

from daubed.core.resolution import PHYS_CHUNK_TYPE, Resolution, ResolutionUnit

GRAB_CHUNK_TYPE = "grAb"

#: Re-exported so this module stays the one place the codecs ask for a chunk
#: type by name, beside `GRAB_CHUNK_TYPE`. It is *defined* in
#: `core/resolution.py` because the history tier needs it and `core/`
#: importing `io/` would run dependencies the wrong way.
__all__ = [
    "GRAB_CHUNK_TYPE",
    "PHYS_CHUNK_TYPE",
    "build_grab",
    "build_phys",
    "parse_grab",
    "parse_phys",
]

#: `pHYs`' unit byte, which is 0 (aspect ratio only) or 1 (metre). Anything
#: else is malformed rather than a unit this program has not learned yet.
_PHYS_UNITS = {0: ResolutionUnit.UNKNOWN, 1: ResolutionUnit.METRE}
_PHYS_UNIT_BYTES = {unit: byte for byte, unit in _PHYS_UNITS.items()}


def parse_grab(data: bytes) -> tuple[int, int]:
    """Parse a grAb chunk payload: two big-endian signed 32-bit ints, (x, y)."""
    if len(data) != 8:
        raise ValueError(f"grAb chunk must be 8 bytes, got {len(data)}")
    x, y = struct.unpack(">ii", data)
    return x, y


def build_grab(x: int, y: int) -> bytes:
    """Serialise an (x, y) offset pair to an 8-byte grAb chunk payload."""
    return struct.pack(">ii", x, y)


def parse_phys(data: bytes) -> Resolution:
    """Parse a `pHYs` payload: two big-endian uint32 and a unit byte.

    Raises `ValueError` on anything malformed. Unlike `parse_grab`, the caller
    is expected to catch that and carry on: `grAb` is a Doom-specific private
    chunk, while `pHYs` is universal, and refusing to open a file every other
    viewer opens would be a worse bug than losing the metadata.
    """
    if len(data) != 9:
        raise ValueError(f"pHYs chunk must be 9 bytes, got {len(data)}")
    x, y, unit_byte = struct.unpack(">IIB", data)
    if unit_byte not in _PHYS_UNITS:
        raise ValueError(f"pHYs unit must be 0 or 1, got {unit_byte}")
    if x == 0 or y == 0:
        raise ValueError(f"pHYs resolution must be positive, got {x}x{y}")
    return Resolution(x=Fraction(x), y=Fraction(y), unit=_PHYS_UNITS[unit_byte])


def build_phys(resolution: Resolution) -> bytes:
    """Serialise a `Resolution` to a 9-byte `pHYs` payload.

    **Refuses rather than rounds.** `pHYs` holds two uint32 and a unit byte
    that can only say metre or unknown, so a non-metre unit or a `Fraction`
    with a denominator has nowhere to go. Writing a converted approximation
    would put a physical size in the file that the document never claimed,
    which is the unrequested rewrite this program exists to prevent.
    """
    if resolution.unit not in _PHYS_UNIT_BYTES:
        raise ValueError(
            f"pHYs can only express metre or unknown units, not "
            f"{resolution.unit.value}"
        )
    if resolution.x.denominator != 1 or resolution.y.denominator != 1:
        raise ValueError(
            f"pHYs holds whole pixels per unit, so {resolution.x}x{resolution.y} "
            "has nowhere to put its remainder"
        )
    return struct.pack(
        ">IIB",
        int(resolution.x),
        int(resolution.y),
        _PHYS_UNIT_BYTES[resolution.unit],
    )
