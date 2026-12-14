"""Real-lump decoding leg: `DAUBED_DOOM_LUMPS` names a WAD, and every sprite,
patch and flat lump in it is decoded and cross-checked against
`doom_fixtures`'s independent reference decoder, then re-encoded and
re-decoded for pixel identity.

This is the primary correctness signal for the Doom lump codec, not the
corpus round-trip leg: a corpus leg only proves the encoder and decoder agree
with each other, which cannot catch a wrong pad convention (pads do not
affect decode) or a wrong row-128 split (semantically identical either way).
Only real lumps, produced by real tools, can catch those.

**Read only, never written**: this module only ever calls `.read_bytes()` on
the WAD, per this project's hard rule against writing into a `.wad`/`.pk3`.

**The skip-count invariant**: `_collect_cases()` enumerates at collection
time and returns an empty list when the env var is unset, so an unset
`DAUBED_DOOM_LUMPS` yields zero parametrize cases rather than a runtime
`pytest.skip`, and the full gate's skip count is untouched by this file's
mere presence.

The WAD-directory reader below is intentionally minimal: this repo has no WAD
library and gains no pip dependency for a test-only need. It reads the
header, the lump directory, and slices lump bytes out between two named
markers, nothing more.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np
import pytest

from daubed.io.doom_codec import (
    decode_flat,
    decode_picture,
    encode_flat,
    encode_picture,
    flat_size_for,
)
from tests.doom_fixtures import reference_decode_flat, reference_decode_picture

_HEADER = struct.Struct("<4sii")
_ENTRY = struct.Struct("<ii8s")


class WadLump:
    __slots__ = ("name", "filepos", "size")

    def __init__(self, name: str, filepos: int, size: int):
        self.name = name
        self.filepos = filepos
        self.size = size


class WadDirectory:
    """A minimal, read-only Doom WAD directory: header, lump table, and
    slicing lump bytes out between two named markers. Not a general WAD
    library, just enough for this module's own real-lump leg."""

    def __init__(self, data: bytes):
        self._data = data
        magic, numlumps, infotableofs = _HEADER.unpack_from(data, 0)
        if magic not in (b"IWAD", b"PWAD"):
            raise ValueError(f"not a WAD file: magic is {magic!r}")
        self.lumps: list[WadLump] = []
        for i in range(numlumps):
            filepos, size, raw_name = _ENTRY.unpack_from(data, infotableofs + i * 16)
            name = raw_name.split(b"\x00", 1)[0].decode("latin1")
            self.lumps.append(WadLump(name, filepos, size))

    def bytes_for(self, lump: WadLump) -> bytes:
        return self._data[lump.filepos : lump.filepos + lump.size]

    def between(self, start_name: str, end_name: str) -> list[WadLump]:
        """Lumps strictly between a start/end marker pair, skipping any
        nested marker lump (name ending _START or _END): both real WADs
        measured for this leg nest P1_START/P1_END (and P2/P3) inside an
        outer P_START/P_END, and F1/F2/F3 inside F_START/F_END the same way.
        """
        try:
            start = next(i for i, lump in enumerate(self.lumps) if lump.name == start_name)
            end = next(i for i, lump in enumerate(self.lumps) if lump.name == end_name)
        except StopIteration:
            return []
        return [
            lump
            for lump in self.lumps[start + 1 : end]
            if not (lump.name.endswith("_START") or lump.name.endswith("_END"))
        ]


def _patch_lumps(wad: WadDirectory) -> list[WadLump]:
    """P_START/P_END if present, else fall back to P1_START/P1_END alone.

    Measured against two real IWADs: both wrap P1 (and P2,
    P3 in Freedoom) inside an outer P_START/P_END, and neither has any
    PP_START/PP_END marker, so that hypothetical form is not handled here.
    """
    if any(lump.name == "P_START" for lump in wad.lumps):
        return wad.between("P_START", "P_END")
    return wad.between("P1_START", "P1_END")


def _grid_to_indices_covered(width: int, height: int, grid):
    indices = np.zeros((height, width), dtype=np.uint8)
    covered = np.zeros((height, width), dtype=bool)
    for y in range(height):
        for x in range(width):
            value = grid[y][x]
            if value is not None:
                indices[y, x] = value
                covered[y, x] = True
    return indices, covered


def _collect_cases() -> list[tuple[str, str, bytes]]:
    """Every sprite, patch and flat lump in `DAUBED_DOOM_LUMPS`, at
    collection time. Flats sized outside anything `flat_size_for` recognises
    (Heretic's own `F_SKY1`, a 4-byte dummy lump, measured directly against
    `HERETIC.WAD`) are left out here rather than fed to a decoder guaranteed
    to refuse them.
    """
    wad_path = os.environ.get("DAUBED_DOOM_LUMPS")
    if not wad_path:
        return []
    path = Path(wad_path).expanduser()
    if not path.exists():
        return []
    wad = WadDirectory(path.read_bytes())

    cases: list[tuple[str, str, bytes]] = []
    for lump in wad.between("S_START", "S_END"):
        if lump.size > 0:
            cases.append(("sprite", lump.name, wad.bytes_for(lump)))
    for lump in _patch_lumps(wad):
        if lump.size > 0:
            cases.append(("patch", lump.name, wad.bytes_for(lump)))
    for lump in wad.between("F_START", "F_END"):
        data = wad.bytes_for(lump)
        if flat_size_for(len(data)) is not None:
            cases.append(("flat", lump.name, data))
    return cases


CASES = _collect_cases()
CASE_IDS = [f"{kind}:{name}" for kind, name, _data in CASES]


def _check_one(kind, name, data):
    if kind == "flat":
        width, height, grid = reference_decode_flat(data)
        img = decode_flat(data)

        assert (img.width, img.height) == (width, height)
        assert img.indices.tolist() == grid

        reencoded = encode_flat(img)
        redecoded = decode_flat(reencoded)
        assert np.array_equal(redecoded.indices, img.indices)
        return

    # Sprites and patches are the same picture format.
    width, height, left, top, grid = reference_decode_picture(data)
    img = decode_picture(data)

    assert (img.width, img.height, img.left, img.top) == (width, height, left, top)
    ref_indices, ref_covered = _grid_to_indices_covered(width, height, grid)
    assert np.array_equal(img.indices, ref_indices)
    assert np.array_equal(img.covered, ref_covered)

    reencoded = encode_picture(img)
    redecoded = decode_picture(reencoded)
    # A re-encode is not required to be byte-identical to the source (the
    # row-128 split is SLADE's own safeguard, not a format requirement), so
    # this checks pixel identity at every covered position, not raw bytes.
    assert np.array_equal(redecoded.covered, img.covered)
    assert np.array_equal(redecoded.indices[redecoded.covered], img.indices[img.covered])
    assert (redecoded.left, redecoded.top) == (img.left, img.top)


# A bare `@pytest.mark.parametrize(..., [])` does not collect zero tests: pytest
# synthesizes one skipped node for an empty parameter set, which would raise
# the full gate's skip count by one. So the parametrized test is only defined
# at all when there is at least one real case, giving a genuine zero-node
# collection when `DAUBED_DOOM_LUMPS` is unset.
if CASES:

    @pytest.mark.parametrize("kind,name,data", CASES, ids=CASE_IDS)
    def test_real_lump_matches_reference_decoder_and_round_trips(kind, name, data):
        _check_one(kind, name, data)
