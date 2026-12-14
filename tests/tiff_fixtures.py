"""Shared TIFF fixture builders for the codec test suite.

Not a test module itself. Everything here builds TIFF bytes directly from
`struct`, `zlib` and plain Python loops, independent of `daubed.io.tiff_codec`'s
encoder, of numpy and of Pillow, so `decode()`'s tests are not tautological and
the encoder's are not checked against a mirror of itself. Same reason
`tests/bmp_fixtures.py` exists.

The bit packing is deliberately the naive per-pixel version rather than a
vectorised one: a fixture builder that shared the codec's clever packing would
share its bugs too.
"""

from __future__ import annotations

import struct
import zlib

BYTE, ASCII, SHORT, LONG, RATIONAL = 1, 2, 3, 4, 5
_TYPE_SIZE = {BYTE: 1, ASCII: 1, SHORT: 2, LONG: 4, RATIONAL: 8}

NONE, DEFLATE, PACKBITS = 1, 8, 32773

WHITE_IS_ZERO, BLACK_IS_ZERO, RGB, PALETTE, CMYK = 0, 1, 2, 3, 5


def pack_row(samples: list[int], bits: int, order: str) -> bytes:
    """One row of samples (already flattened across channels), MSB first."""
    if bits == 16:
        return b"".join(struct.pack(order + "H", s) for s in samples)
    if bits == 8:
        return bytes(samples)
    out = bytearray()
    acc = nacc = 0
    for s in samples:
        acc = (acc << bits) | s
        nacc += bits
        while nacc >= 8:
            nacc -= 8
            out.append((acc >> nacc) & 0xFF)
            acc &= (1 << nacc) - 1
    if nacc:
        out.append((acc << (8 - nacc)) & 0xFF)
    return bytes(out)


def packbits(data: bytes) -> bytes:
    """The naive PackBits encoder: every byte a literal run of one."""
    out = bytearray()
    for i in range(0, len(data), 128):
        chunk = data[i : i + 128]
        out.append(len(chunk) - 1)
        out += chunk
    return bytes(out)


def colormap(entries: list[tuple[int, int, int]], bits: int, scale: int = 257) -> list[int]:
    """A ColorMap of exactly 2**bits entries: every red, then every green, then
    every blue, each channel widened to 16 bits by `scale`. Entries beyond the
    list are black."""
    n = 1 << bits
    full = list(entries) + [(0, 0, 0)] * (n - len(entries))
    return [c[ch] * scale for ch in range(3) for c in full]


def page(
    rows: list[list],
    *,
    bits: int | tuple[int, ...] = 8,
    samples: int = 1,
    photometric: int = BLACK_IS_ZERO,
    compression: int = NONE,
    cmap: list[int] | None = None,
    extra_samples: tuple[int, ...] | None = None,
    sample_format: tuple[int, ...] | None = None,
    rows_per_strip: int | None = None,
    planar: int | None = None,
    omit: tuple[int, ...] = (),
    extra_tags: tuple[tuple[int, int, tuple], ...] = (),
    order: str = "<",
    predictor: int | None = None,
) -> dict:
    """A page spec for `build`. `rows` holds one list per pixel row, each pixel
    an int (one sample) or a tuple (several); `bits` is per sample."""
    return dict(locals())


def _entries(spec: dict, width: int, height: int, strips: list[bytes]) -> list:
    bits = spec["bits"]
    bps = tuple(bits) if isinstance(bits, tuple) else (bits,) * spec["samples"]
    tags = {
        256: (LONG, (width,)),
        257: (LONG, (height,)),
        258: (SHORT, bps),
        259: (SHORT, (spec["compression"],)),
        262: (SHORT, (spec["photometric"],)),
        277: (SHORT, (spec["samples"],)),
        278: (LONG, (spec["rows_per_strip"] or height,)),
        279: (LONG, tuple(len(s) for s in strips)),
    }
    if spec["cmap"] is not None:
        tags[320] = (SHORT, tuple(spec["cmap"]))
    if spec["extra_samples"] is not None:
        tags[338] = (SHORT, tuple(spec["extra_samples"]))
    if spec["sample_format"] is not None:
        tags[339] = (SHORT, tuple(spec["sample_format"]))
    if spec["planar"] is not None:
        tags[284] = (SHORT, (spec["planar"],))
    if spec["predictor"] is not None:
        tags[317] = (SHORT, (spec["predictor"],))
    for tag, typ, values in spec["extra_tags"]:
        tags[tag] = (typ, values)
    for tag in spec["omit"]:
        tags.pop(tag, None)
    return sorted(tags.items())


def build(pages: list[dict], *, big_endian: bool = False) -> bytes:
    """Assemble a classic TIFF from page specs. Each page's `order` is ignored
    in favour of the file's own, so a page spec cannot disagree with its header."""
    order = ">" if big_endian else "<"
    buf = bytearray(b"MM\x00\x2a" if big_endian else b"II\x2a\x00")
    buf += struct.pack(order + "I", 0)  # patched to the first IFD below
    link_at = 4
    for spec in pages:
        spec = dict(spec, order=order)
        rows = spec["rows"]
        height, width = len(rows), len(rows[0])
        bits = spec["bits"]
        depth = bits[0] if isinstance(bits, tuple) else bits
        per_strip = spec["rows_per_strip"] or height
        strips = []
        for top in range(0, height, per_strip):
            raw = b""
            for row in rows[top : top + per_strip]:
                flat = []
                for px in row:
                    flat += list(px) if isinstance(px, tuple) else [px]
                raw += pack_row(flat, depth, order)
            if spec["compression"] == DEFLATE:
                raw = zlib.compress(raw)
            elif spec["compression"] == PACKBITS:
                raw = packbits(raw)
            strips.append(raw)

        strip_offsets = []
        for s in strips:
            if len(buf) % 2:
                buf += b"\x00"
            strip_offsets.append(len(buf))
            buf += s

        entries = _entries(spec, width, height, strips)
        entries = sorted(entries + [(273, (LONG, tuple(strip_offsets)))])
        if 273 in spec["omit"]:
            entries = [e for e in entries if e[0] != 273]

        # Values larger than four bytes go in a block after the strips.
        placed = []
        for tag, (typ, values) in entries:
            size = _TYPE_SIZE[typ] * len(values)
            if typ == ASCII:
                blob = bytes(values)
            elif typ == RATIONAL:
                blob = b"".join(struct.pack(order + "II", n, d) for n, d in values)
            else:
                fmt = {BYTE: "B", SHORT: "H", LONG: "I"}[typ]
                blob = b"".join(struct.pack(order + fmt, v) for v in values)
            count = len(values)
            if size <= 4:
                placed.append((tag, typ, count, blob.ljust(4, b"\x00")))
            else:
                if len(buf) % 2:
                    buf += b"\x00"
                at = len(buf)
                buf += blob
                placed.append((tag, typ, count, struct.pack(order + "I", at)))

        if len(buf) % 2:
            buf += b"\x00"
        ifd_at = len(buf)
        struct.pack_into(order + "I", buf, link_at, ifd_at)
        buf += struct.pack(order + "H", len(placed))
        for tag, typ, count, value in placed:
            buf += struct.pack(order + "HHI", tag, typ, count) + value
        link_at = len(buf)
        buf += struct.pack(order + "I", 0)
    return bytes(buf)


def simple(
    rows: list[list], **kw
) -> bytes:
    """One page, little-endian, the common case."""
    big = kw.pop("big_endian", False)
    return build([page(rows, **kw)], big_endian=big)


def read_tags(data: bytes) -> dict[int, tuple[int, ...]]:
    """The first IFD's tags as `{tag: values}`, parsed with `struct` alone.

    Independent of Pillow and of the encoder, so a test can assert on what was
    actually written (a `ColorMap`'s length, a `BitsPerSample`) rather than on
    what some reader made of it. Little-endian files only, which is all the
    encoder writes.
    """
    assert data[:4] == b"II\x2a\x00"
    (at,) = struct.unpack_from("<I", data, 4)
    (count,) = struct.unpack_from("<H", data, at)
    tags = {}
    last = -1
    for i in range(count):
        tag, typ, n = struct.unpack_from("<HHI", data, at + 2 + 12 * i)
        assert tag > last, "IFD entries must be in ascending tag order"
        last = tag
        size = _TYPE_SIZE[typ] * n
        where = at + 2 + 12 * i + 8
        if size > 4:
            (where,) = struct.unpack_from("<I", data, where)
            assert where % 2 == 0, "out-of-line values must be word aligned"
        fmt = {BYTE: "B", SHORT: "H", LONG: "I"}[typ]
        tags[tag] = struct.unpack_from(f"<{n}{fmt}", data, where)
    return tags
