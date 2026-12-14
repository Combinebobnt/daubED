"""Chunk-level PNG reader/writer: CRC, chunk order, verbatim passthrough of ancillary
chunks.

This module has no pixel knowledge: it only knows about the PNG container
format (the 8-byte signature, length-prefixed chunks, CRC-32 trailers). Pixel
decoding lives in png_codec.py.

CRC policy: a bad CRC on a critical chunk (IHDR/PLTE/IDAT/IEND) is a hard
error: there is no safe way to use pixel or palette data that failed its
own integrity check. A bad CRC on an ancillary chunk is accepted with
Chunk.crc_ok = False; the caller decides what to do with that (png_codec
turns it into a warning and repairs the CRC on re-encode). Why: real sprites
can carry a corrupt CRC on their grAb chunk from an upstream tool, and Pillow
refuses to open them at all as a result.
"""

from __future__ import annotations

import binascii
import struct
from dataclasses import dataclass

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

CRITICAL_CHUNK_TYPES = frozenset({"IHDR", "PLTE", "IDAT", "IEND"})


class PngError(Exception):
    """Raised for a malformed or corrupt PNG that cannot be safely read."""


class UnsupportedPngError(PngError):
    """Raised for a structurally valid PNG using a feature this codec does not
    implement (see png_codec.py for what's supported vs. Pillow-fallback)."""


@dataclass
class Chunk:
    """One PNG chunk: 4-character type, raw payload, and whether its stored
    CRC matched the payload on read. A chunk built for writing (not read from
    a file) should set crc_ok=True; write_chunks() always recomputes the CRC
    from type+data regardless, so crc_ok on write is purely documentation of
    intent, never trusted as authoritative.
    """

    type: str
    data: bytes
    crc_ok: bool = True

    @property
    def is_critical(self) -> bool:
        return self.type in CRITICAL_CHUNK_TYPES


def read_chunks(data: bytes) -> list[Chunk]:
    """Parse a full PNG file's bytes into an ordered list of Chunk.

    Raises PngError on a bad signature, a length that runs past the buffer,
    a truncated chunk, trailing bytes after IEND, or a bad CRC on a critical
    chunk. A bad CRC on an ancillary chunk is recorded on the Chunk rather
    than raised (see module docstring).
    """
    if len(data) < len(PNG_SIGNATURE) or data[: len(PNG_SIGNATURE)] != PNG_SIGNATURE:
        raise PngError("not a PNG file: bad signature")

    chunks: list[Chunk] = []
    offset = len(PNG_SIGNATURE)
    seen_iend = False

    while offset < len(data):
        if seen_iend:
            raise PngError(f"trailing data after IEND at offset {offset}")
        if offset + 8 > len(data):
            raise PngError(f"truncated chunk header at offset {offset}")

        length = struct.unpack(">I", data[offset : offset + 4])[0]
        type_bytes = data[offset + 4 : offset + 8]
        try:
            type_str = type_bytes.decode("ascii")
        except UnicodeDecodeError as exc:
            raise PngError(f"non-ASCII chunk type at offset {offset}") from exc

        body_start = offset + 8
        body_end = body_start + length
        crc_end = body_end + 4
        if crc_end > len(data):
            raise PngError(
                f"chunk {type_str!r} at offset {offset} runs past end of file"
            )

        body = data[body_start:body_end]
        stored_crc = struct.unpack(">I", data[body_end:crc_end])[0]
        computed_crc = binascii.crc32(type_bytes + body) & 0xFFFFFFFF
        crc_ok = stored_crc == computed_crc

        if not crc_ok and type_str in CRITICAL_CHUNK_TYPES:
            raise PngError(f"bad CRC on critical chunk {type_str!r} at offset {offset}")

        chunks.append(Chunk(type=type_str, data=body, crc_ok=crc_ok))
        offset = crc_end
        if type_str == "IEND":
            seen_iend = True

    if not seen_iend:
        raise PngError("missing IEND chunk")

    return chunks


def write_chunks(chunks: list[Chunk]) -> bytes:
    """Serialise a list of Chunk back to full PNG file bytes, in the given
    order. Always recomputes the CRC: a chunk that came in with a bad CRC
    (e.g. the grAb repair case) always goes out with a correct one.
    """
    # Join once, without copying a large IDAT into a bytearray or CRC buffer.
    parts = [PNG_SIGNATURE]
    for chunk in chunks:
        type_bytes = chunk.type.encode("ascii")
        crc = binascii.crc32(chunk.data, binascii.crc32(type_bytes))
        parts.extend(
            (struct.pack(">I", len(chunk.data)), type_bytes, chunk.data, struct.pack(">I", crc))
        )
    return b"".join(parts)
