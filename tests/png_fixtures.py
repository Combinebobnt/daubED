"""Shared PNG fixture builders for the codec test suite.

Not a test module itself. build_png() constructs PNG bytes directly from
struct/zlib, independent of daubed.io.png_codec's own encoder, so
test_png_codec.py's decode() tests aren't purely tautological (decode tested
only against our own encode() output). It intentionally supports only filter
types None (0) and Up (2); Sub/Average/Paeth fidelity is checked by
test_png_codec.py, which diffs the codec's vectorized _unfilter_scanlines
against reference_unfilter below.
"""

from __future__ import annotations

import binascii
import struct
import zlib

import numpy as np

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}


def raw_chunk(type_str: str, data: bytes) -> bytes:
    type_bytes = type_str.encode("ascii")
    crc = binascii.crc32(type_bytes + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + type_bytes + data + struct.pack(">I", crc)


def raw_chunk_bad_crc(type_str: str, data: bytes) -> bytes:
    type_bytes = type_str.encode("ascii")
    return (
        struct.pack(">I", len(data)) + type_bytes + data + struct.pack(">I", 0xDEADBEEF)
    )


def build_ihdr(
    width: int, height: int, bit_depth: int, color_type: int, interlace: int = 0
) -> bytes:
    return struct.pack(
        ">IIBBBBB", width, height, bit_depth, color_type, 0, 0, interlace
    )


def _stride(width: int, channels: int, bit_depth: int) -> int:
    return (width * channels * bit_depth + 7) // 8


def pack_samples(
    pixels: np.ndarray, bit_depth: int, channels: int
) -> tuple[bytes, int]:
    """Pack a (h,w) or (h,w,channels) array into raw scanline sample bytes
    (no filtering), independent of png_codec's own bit packer.

    Depth 16 takes uint16 samples, written big-endian. Below 8 bits, the
    padding bits at the end of each row are zero."""
    h, w = pixels.shape[0], pixels.shape[1]
    if bit_depth == 16:
        flat = pixels.reshape(h, w * channels).astype(">u2")
        return flat.tobytes(), w * channels * 2
    if bit_depth == 8:
        flat = pixels.reshape(h, w * channels).astype(np.uint8)
        return flat.tobytes(), w * channels

    assert channels == 1, "sub-8-bit fixtures only need to cover ct0/ct3"
    per_byte = 8 // bit_depth
    stride = _stride(w, channels, bit_depth)
    samples = np.zeros((h, stride * per_byte), dtype=np.uint8)
    samples[:, :w] = pixels.reshape(h, w).astype(np.uint8) & ((1 << bit_depth) - 1)
    groups = samples.reshape(h, stride, per_byte)
    shifts = np.arange(per_byte - 1, -1, -1, dtype=np.uint8) * bit_depth
    packed = (groups << shifts).sum(axis=2, dtype=np.uint16).astype(np.uint8)
    return packed.tobytes(), stride


def build_png(
    width: int,
    height: int,
    bit_depth: int,
    color_type: int,
    pixels: np.ndarray,
    *,
    palette: bytes | None = None,
    trns: bytes | None = None,
    extra_chunks: tuple = (),
    filter_type: int = 0,
    split_idat: int = 1,
    interlace: int = 0,
) -> bytes:
    """Hand-build PNG bytes for a single image.

    extra_chunks: iterable of (position, type, data) where position is
    "before_plte", "between_plte_trns", "after_plte" (after tRNS when there is
    one) or "after_idat" (after the last IDAT), inserted in the given relative
    order. A "between_plte_trns" chunk is written right after PLTE, so ahead
    of tRNS when there is one; with no palette it raises rather than being
    dropped.
    """
    if palette is None and any(pos == "between_plte_trns" for pos, _, _ in extra_chunks):
        raise ValueError("a between_plte_trns chunk needs a palette")
    channels = _CHANNELS[color_type]
    sample_bytes, stride = pack_samples(pixels, bit_depth, channels)

    rows = bytearray()
    prev = bytes(stride)
    for r in range(height):
        row = bytearray(sample_bytes[r * stride : (r + 1) * stride])
        if filter_type == 2:
            cur = np.frombuffer(bytes(row), dtype=np.uint8)
            up = np.frombuffer(prev, dtype=np.uint8)
            row = bytearray(
                ((cur.astype(np.uint16) + up.astype(np.uint16)) & 0xFF)
                .astype(np.uint8)
                .tobytes()
            )
        elif filter_type != 0:
            raise NotImplementedError("build_png only supports filter types 0 and 2")
        rows.append(filter_type)
        rows += row
        prev = bytes(sample_bytes[r * stride : (r + 1) * stride])
    compressed = zlib.compress(bytes(rows), level=6)

    parts = [
        PNG_SIGNATURE,
        raw_chunk("IHDR", build_ihdr(width, height, bit_depth, color_type, interlace)),
    ]
    for pos, t, d in extra_chunks:
        if pos == "before_plte":
            parts.append(raw_chunk(t, d))
    if palette is not None:
        parts.append(raw_chunk("PLTE", palette))
        for pos, t, d in extra_chunks:
            if pos == "between_plte_trns":
                parts.append(raw_chunk(t, d))
    if trns is not None:
        parts.append(raw_chunk("tRNS", trns))
    for pos, t, d in extra_chunks:
        if pos == "after_plte":
            parts.append(raw_chunk(t, d))

    n = max(1, split_idat)
    chunk_size = max(1, len(compressed) // n)
    offset = 0
    for i in range(n):
        end = (
            len(compressed) if i == n - 1 else min(len(compressed), offset + chunk_size)
        )
        parts.append(raw_chunk("IDAT", compressed[offset:end]))
        offset = end
    for pos, t, d in extra_chunks:
        if pos == "after_idat":
            parts.append(raw_chunk(t, d))

    parts.append(raw_chunk("IEND", b""))
    return b"".join(parts)


ADAM7_PASSES = [
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
]


def build_interlaced_rgba(pixels: np.ndarray) -> bytes:
    """Hand-build a minimal Adam7-interlaced 8-bit RGBA PNG. Only used to
    exercise the Pillow-fallback dispatch path: Pillow can decode Adam7 but
    not write it, so it is the only oracle available and a hand-built file is
    the only way to reach that code path.
    """
    return build_interlaced(pixels, 8, 6)


def build_interlaced(
    pixels: np.ndarray,
    bit_depth: int,
    color_type: int,
    *,
    before_palette: tuple = (),
    palette: bytes | None = None,
    trns: bytes | None = None,
) -> bytes:
    """Hand-build an Adam7-interlaced PNG, filter None throughout.

    before_palette: (type, data) chunks written ahead of PLTE, in order.
    """
    height, width = pixels.shape[0], pixels.shape[1]
    channels = _CHANNELS[color_type]
    raw = bytearray()
    for sx, sy, dx, dy in ADAM7_PASSES:
        sub = pixels[sy::dy, sx::dx]
        if sub.shape[0] == 0 or sub.shape[1] == 0:
            continue
        sample_bytes, stride = pack_samples(sub, bit_depth, channels)
        for row in range(sub.shape[0]):
            raw.append(0)
            raw += sample_bytes[row * stride : (row + 1) * stride]
    parts = [
        PNG_SIGNATURE,
        raw_chunk("IHDR", build_ihdr(width, height, bit_depth, color_type, interlace=1)),
    ]
    parts += [raw_chunk(t, d) for t, d in before_palette]
    if palette is not None:
        parts.append(raw_chunk("PLTE", palette))
    if trns is not None:
        parts.append(raw_chunk("tRNS", trns))
    parts += [
        raw_chunk("IDAT", zlib.compress(bytes(raw), level=6)),
        raw_chunk("IEND", b""),
    ]
    return b"".join(parts)


def reference_unfilter(raw: bytes, height: int, stride: int, bpp: int) -> bytes:
    """The slow, obviously correct PNG unfilter, one byte at a time, straight
    from the spec. It is the permanent oracle the codec's vectorized
    unfiltering is diffed against: do not optimise it, and do not share code
    with the codec, or the comparison proves only that the codec agrees with
    itself. Truncation and bad filter bytes are the codec's own tests' job."""
    out = bytearray()
    prev = bytes(stride)
    for r in range(height):
        pos = r * (stride + 1)
        ftype = raw[pos]
        row = bytearray(raw[pos + 1 : pos + 1 + stride])
        for i in range(stride):
            a = row[i - bpp] if i >= bpp else 0
            b = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            if ftype == 0:
                pred = 0
            elif ftype == 1:
                pred = a
            elif ftype == 2:
                pred = b
            elif ftype == 3:
                pred = (a + b) // 2
            else:
                p = a + b - c
                pa = abs(p - a)
                pb = abs(p - b)
                pc = abs(p - c)
                pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
            row[i] = (row[i] + pred) & 0xFF
        out += row
        prev = bytes(row)
    return bytes(out)
