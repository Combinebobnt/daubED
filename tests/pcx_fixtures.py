"""Shared PCX fixture builders for the codec test suite.

Not a test module itself. Everything here builds PCX bytes directly from
`struct` and plain Python loops, independent of `daubed.io.pcx_codec`'s own
encoder and of numpy, so `decode()`'s tests are not tautological, checking the
decoder only against output the encoder produced. Same reason
`tests/tga_fixtures.py` and `tests/bmp_fixtures.py` exist.

The packing here is deliberately the naive per-pixel version rather than a
vectorised one: a fixture builder that shared the codec's clever packing would
share its bugs too. The RLE writer here is the naive one for the same reason,
emitting one packet per byte run with no attempt to be efficient, which is
what makes a fixture's compressed and uncompressed twins comparable.
"""

from __future__ import annotations

import struct

MANUFACTURER = 0x0A
ENCODING_NONE = 0
ENCODING_RLE = 1
RLE_MARKER = 0xC0
VGA_MARKER = 0x0C
#: The marker plus its 256 entries, which is how far from the end of a file a
#: reader has to look for it.
VGA_BLOCK = 769


def header(
    width: int,
    height: int,
    *,
    version: int = 5,
    encoding: int = ENCODING_RLE,
    bits_per_pixel: int = 8,
    nplanes: int = 1,
    bytes_per_line: int | None = None,
    ega_palette: bytes = b"",
    manufacturer: int = MANUFACTURER,
    xmin: int = 0,
    ymin: int = 0,
    palette_info: int = 1,
) -> bytes:
    """The 128-byte header, field by field.

    `bytes_per_line` defaults to the minimum rounded up to even, which is what
    the format requires; passing a larger one is how the padding cases are
    built. The corners are inclusive and `xmin`/`ymin` need not be zero, so
    the maxima are derived from both rather than from the size alone.
    """
    if bytes_per_line is None:
        minimum = -(-width * bits_per_pixel // 8)
        bytes_per_line = minimum + minimum % 2
    ega = (ega_palette + bytes(48))[:48]
    return struct.pack(
        "<BBBBHHHHHH48sBBHHHH54s",
        manufacturer,
        version,
        encoding,
        bits_per_pixel,
        xmin,
        ymin,
        xmin + width - 1,
        ymin + height - 1,
        72,
        72,
        ega,
        0,
        nplanes,
        bytes_per_line,
        palette_info,
        0,
        0,
        bytes(54),
    )


def ega_block(entries) -> bytes:
    """The header's own 16-colour palette, as (r, g, b) triples."""
    out = bytearray()
    for r, g, b in entries:
        out += bytes((r, g, b))
    return bytes(out)


def vga_block(entries) -> bytes:
    """The 256-colour palette that sits at the end of the file, marker
    included. Short input is padded with black, which is what a writer with
    fewer than 256 colours has to do: the block is a fixed size."""
    out = bytearray([VGA_MARKER])
    for r, g, b in entries:
        out += bytes((r, g, b))
    return bytes(out) + bytes(768 - 3 * len(entries))


# ----------------------------------------------------------------------
# Scanline packing: naive on purpose
# ----------------------------------------------------------------------


def pad_row(row: bytes, bytes_per_line: int, fill: int = 0) -> bytes:
    """A scanline padded to the length the header declares. The padding is
    what a reader has to discard, so a fixture that wants to prove it does
    passes a `fill` that would be visible if it leaked into the image."""
    return row + bytes((fill,)) * (bytes_per_line - len(row))


def pack_indices_8(indices, bytes_per_line: int, fill: int = 0) -> list[bytes]:
    """One scanline per row, one byte per pixel."""
    return [
        pad_row(bytes(int(v) & 0xFF for v in row), bytes_per_line, fill)
        for row in indices
    ]


def pack_planar(indices, bits_per_pixel: int, nplanes: int, bytes_per_line: int):
    """The planar EGA arrangement: `nplanes` scanlines per row.

    Plane `n` carries bit `n` of every index (or, at more than one bit per
    plane, the `n`-th group of bits), most significant pixel first within each
    byte. Written pixel by pixel rather than with a shift table, so it shares
    nothing with the decoder's own unpacking.
    """
    per_byte = 8 // bits_per_pixel
    mask = (1 << bits_per_pixel) - 1
    out = []
    for row in indices:
        for plane in range(nplanes):
            line = bytearray(bytes_per_line)
            for x, value in enumerate(row):
                part = (int(value) >> (plane * bits_per_pixel)) & mask
                shift = (per_byte - 1 - (x % per_byte)) * bits_per_pixel
                line[x // per_byte] |= part << shift
            out.append(bytes(line))
    return out


def pack_rgb(rgb, bytes_per_line: int, fill: int = 0) -> list[bytes]:
    """Three scanlines per row, red then green then blue. A truecolour PCX is
    planar too, which is what makes an interleaved reader produce a
    plausible-looking wrong image rather than an obvious one."""
    out = []
    for row in rgb:
        for channel in range(3):
            out.append(
                pad_row(bytes(int(p[channel]) for p in row), bytes_per_line, fill)
            )
    return out


# ----------------------------------------------------------------------
# RLE, written by hand rather than by an encoder
# ----------------------------------------------------------------------


def rle_line(line: bytes) -> bytes:
    """One scanline compressed the naive way: a packet per run of equal bytes,
    and a one-length run for anything from 0xC0 up, which cannot be written
    raw because a reader would take it for the head of a packet."""
    out = bytearray()
    at = 0
    while at < len(line):
        value = line[at]
        run = 1
        while at + run < len(line) and line[at + run] == value and run < 63:
            run += 1
        if run == 1 and value < RLE_MARKER:
            out.append(value)
        else:
            out.append(RLE_MARKER | run)
            out.append(value)
        at += run
    return bytes(out)


def rle_packets(packets) -> bytes:
    """Packets as ('run', (count, value)) or ('raw', [value, ...]), for the
    cases that need a stream no sane compressor would emit: a run crossing a
    scanline boundary, a zero-length packet, a stream that just stops."""
    out = bytearray()
    for kind, payload in packets:
        if kind == "run":
            count, value = payload
            if not 0 <= count <= 63:
                raise ValueError(f"a PCX run packet holds 0..63 pixels, not {count}")
            out.append(RLE_MARKER | count)
            out.append(value)
        else:
            for value in payload:
                if value >= RLE_MARKER:
                    raise ValueError(
                        f"{value} cannot be written raw; use a run packet"
                    )
                out.append(value)
    return bytes(out)


# ----------------------------------------------------------------------
# Whole files
# ----------------------------------------------------------------------


def build_pcx(head: bytes, lines, *, compress: bool = True, tail: bytes = b"") -> bytes:
    """A whole PCX: header, scanlines, and whatever trails them.

    `lines` is the list of already-padded scanlines in file order, one per
    plane per row. `tail` is the VGA palette block when there is one.
    """
    body = b"".join(rle_line(line) if compress else line for line in lines)
    return head + body + tail


def indexed_pcx(
    indices,
    palette,
    *,
    compress: bool = True,
    bytes_per_line: int | None = None,
    padding_fill: int = 0,
    vga: bool = True,
    version: int = 5,
) -> bytes:
    """An 8-bit single-plane PCX with a 256-colour palette at the end.

    `vga=False` drops that block, which is the case a reader has to survive by
    falling back to the header's own 16 colours rather than by refusing.
    """
    height, width = len(indices), len(indices[0])
    if bytes_per_line is None:
        bytes_per_line = width + width % 2
    head = header(
        width,
        height,
        version=version,
        encoding=ENCODING_RLE if compress else ENCODING_NONE,
        bits_per_pixel=8,
        nplanes=1,
        bytes_per_line=bytes_per_line,
        ega_palette=ega_block(palette[:16]) if not vga else b"",
    )
    lines = pack_indices_8(indices, bytes_per_line, padding_fill)
    return build_pcx(
        head, lines, compress=compress, tail=vga_block(palette) if vga else b""
    )


def planar_pcx(
    indices,
    palette,
    *,
    bits_per_pixel: int = 1,
    nplanes: int = 4,
    compress: bool = True,
    bytes_per_line: int | None = None,
) -> bytes:
    """A sub-8-bit planar PCX: 1-bit mono, 4-plane EGA, or 4-bit packed."""
    height, width = len(indices), len(indices[0])
    if bytes_per_line is None:
        minimum = -(-width * bits_per_pixel // 8)
        bytes_per_line = minimum + minimum % 2
    head = header(
        width,
        height,
        encoding=ENCODING_RLE if compress else ENCODING_NONE,
        bits_per_pixel=bits_per_pixel,
        nplanes=nplanes,
        bytes_per_line=bytes_per_line,
        ega_palette=ega_block(palette),
    )
    lines = pack_planar(indices, bits_per_pixel, nplanes, bytes_per_line)
    return build_pcx(head, lines, compress=compress)


def truecolour_pcx(
    rgb,
    *,
    compress: bool = True,
    bytes_per_line: int | None = None,
    padding_fill: int = 0,
) -> bytes:
    """A 24-bit PCX: 8 bits per plane, three planes."""
    height, width = len(rgb), len(rgb[0])
    if bytes_per_line is None:
        bytes_per_line = width + width % 2
    head = header(
        width,
        height,
        encoding=ENCODING_RLE if compress else ENCODING_NONE,
        bits_per_pixel=8,
        nplanes=3,
        bytes_per_line=bytes_per_line,
    )
    return build_pcx(head, pack_rgb(rgb, bytes_per_line, padding_fill), compress=compress)
