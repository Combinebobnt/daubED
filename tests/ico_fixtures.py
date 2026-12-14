"""Shared ICO/CUR fixture builders for the codec test suite.

Not a test module itself. Everything here is built from `struct` and plain
Python loops, independent of `daubed.io.ico_codec` and of Pillow. Pillow writes
PNG-payload entries only, so it *cannot* generate the bare-DIB icons that are
the majority of real ones, which is why these are hand-built: a fixture that
went through our own reader, or through a writer that shares its assumptions,
could not catch an inverted flip or a mis-split XOR/AND boundary.

The bit packing is the naive per-pixel version on purpose.
"""

from __future__ import annotations

import struct


def xor_stride(width: int, bit_count: int) -> int:
    return ((width * bit_count + 31) // 32) * 4


def mask_stride(width: int) -> int:
    return ((width + 31) // 32) * 4


def _pack_indices(row: list[int], bit_count: int) -> bytes:
    out = bytearray()
    acc = nacc = 0
    for v in row:
        acc = (acc << bit_count) | v
        nacc += bit_count
        while nacc >= 8:
            nacc -= 8
            out.append((acc >> nacc) & 0xFF)
            acc &= (1 << nacc) - 1
    if nacc:
        out.append((acc << (8 - nacc)) & 0xFF)
    return bytes(out)


def dib(
    rows: list[list],
    bit_count: int,
    *,
    palette: list[tuple[int, int, int]] | None = None,
    mask: list[list[int]] | None = None,
    clr_used: int = 0,
    compression: int = 0,
    height_field: int | None = None,
    header_size: int = 40,
    omit_mask: bool = False,
) -> bytes:
    """A bare DIB payload as an icon stores it.

    `rows` is top-down: ints for indexed depths, `(r, g, b)` or `(r, g, b, a)`
    tuples for 24 and 32. `mask` is top-down too, 1 meaning transparent; the
    default is all opaque. Both are written bottom-up. `height_field` overrides
    the (doubled) height the header declares.
    """
    height, width = len(rows), len(rows[0])
    header = struct.pack(
        "<IiiHHIIiiII",
        header_size,
        width,
        height_field if height_field is not None else height * 2,
        1,
        bit_count,
        compression,
        0,
        0,
        0,
        clr_used,
        0,
    ) + bytes(max(0, header_size - 40))

    table = b""
    if bit_count <= 8:
        n = clr_used or (1 << bit_count)
        entries = list(palette or [])[:n]
        entries += [(0, 0, 0)] * (n - len(entries))
        table = b"".join(bytes((b, g, r, 0)) for r, g, b in entries)

    stride = xor_stride(width, bit_count)
    xor = b""
    for row in reversed(rows):
        if bit_count <= 8:
            raw = _pack_indices(row, bit_count)
        elif bit_count == 24:
            raw = b"".join(bytes((b, g, r)) for r, g, b in row)
        else:
            raw = b"".join(bytes((b, g, r, a)) for r, g, b, a in row)
        xor += raw.ljust(stride, b"\x00")

    and_mask = b""
    if not omit_mask:
        mask = mask or [[0] * width for _ in range(height)]
        for row in reversed(mask):
            and_mask += _pack_indices(list(row), 1).ljust(mask_stride(width), b"\x00")
    return header + table + xor + and_mask


def entry_spec(
    payload: bytes,
    width: int,
    height: int,
    *,
    bits: int = 32,
    hotspot: tuple[int, int] | None = None,
    width_field: int | None = None,
    height_field: int | None = None,
) -> dict:
    return dict(**locals())


def container(entries: list[dict], *, cursor: bool = False) -> bytes:
    """An ICONDIR, its entries and their payloads, in the order given."""
    out = struct.pack("<HHH", 0, 2 if cursor else 1, len(entries))
    offset = 6 + 16 * len(entries)
    body = b""
    for e in entries:
        w = e["width_field"] if e["width_field"] is not None else e["width"] % 256
        h = e["height_field"] if e["height_field"] is not None else e["height"] % 256
        if cursor:
            hx, hy = e["hotspot"] or (0, 0)
            word_a, word_b = hx, hy
        else:
            word_a, word_b = 1, e["bits"]
        out += struct.pack(
            "<BBBBHHII", w, h, 0, 0, word_a, word_b, len(e["payload"]), offset + len(body)
        )
        body += e["payload"]
    return out + body


def single(rows, bit_count, *, cursor=False, hotspot=None, **kw) -> bytes:
    """One-entry file around one `dib`."""
    payload = dib(rows, bit_count, **kw)
    return container(
        [entry_spec(payload, len(rows[0]), len(rows), bits=bit_count, hotspot=hotspot)],
        cursor=cursor,
    )
