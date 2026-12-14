"""Pixel-level PCX decode/encode: bytes <-> a `PcxImage`, no Document, no Qt.

Two tiers rather than PNG's three, the same split `bmp_codec.py` and
`tga_codec.py` use and for the same reason: PCX's 128-byte header *is* its
container, so a chunk tier underneath would be an empty file.

**Own codec rather than Pillow.** Measured against Pillow 12.3.0 in the same
way the WebP and TGA decisions were, not assumed. Its 8-bit `P`-mode path is
faithful: indices and the 256-entry palette both came back byte-exact. Its
truecolour path is not, and the failures are the silent-rewrite class this
program exists to prevent:

- A 3-pixel-wide 24-bit PCX written by Pillow reloads through Pillow with its
  colour planes shifted against each other, no error and no warning: the row
  (10,20,30), (40,50,60), (70,80,90) came back as (10,0,80), (40,20,0),
  (70,50,30).
- A 1-pixel-wide one cannot be reopened at all: `OSError: image file is
  truncated`.
- It writes no 4-bit PCX under any circumstances. A 16-colour `P` image comes
  out 8-bit single-plane.

**`decode` normalises; nothing about the source encoding survives.** RLE is
expanded, the planar EGA modes are combined into one index per pixel, and the
per-scanline padding `bytes_per_line` names is discarded. What is lost that way
(the compression, the padding, the DPI fields) carries no content, so it is
reported as a warning rather than kept in a provenance field.

Two shapes come out and only two, which is the invariant everything downstream
reads:

- `bit_depth` 1, 2, 4 or 8: `pixels` is (h,w) uint8 indices and `palette` is set.
- `bit_depth` 24: `pixels` is (h,w,4) straight RGBA and `palette` is None.

The format has no alpha channel in either shape, at any depth, so the RGBA one
always comes back fully opaque and there is no per-index transparency to read.

**A scanline is `bytes_per_line` bytes per plane, not `width`.** The two differ
whenever a row needs padding to an even length, which the format requires, and
a decoder that reads `width` bytes per row instead drifts one byte further into
the image on every scanline. The padding is discarded on read and written as
zeroes on save.

**`encode` writes version 5 only**, 8-bit single-plane with a 256-entry VGA
palette behind the `0x0C` marker, or 24-bit as three 8-bit planes. The
sub-8-bit planar modes are read and not written, the same narrowing
`bmp_codec` refuses for 16bpp: 4-bit EGA would cap a palette at 16 entries.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

#: manufacturer, version, encoding, bits per pixel per plane, xmin, ymin,
#: xmax, ymax, horizontal and vertical DPI, the 48-byte EGA palette, one
#: reserved byte, plane count, bytes per line, palette info, screen width and
#: height, and 54 bytes of filler. Every field little-endian, 128 bytes total.
HEADER = struct.Struct("<BBBBHHHHHH48sBBHHHH54s")

MANUFACTURER = 0x0A
WRITTEN_VERSION = 5

#: Version 2 is the only one with no palette of its own at all (it borrows the
#: display's), which is why it is named rather than lumped in.
READABLE_VERSIONS = (0, 2, 3, 4, 5)

ENCODING_NONE = 0
ENCODING_RLE = 1

#: The top two bits of a packet byte mark it as a run, and the low six carry
#: the count, so a run holds at most 63 pixels and any byte from 0xC0 up has to
#: be written as a one-length run rather than raw.
RLE_MARKER = 0xC0
RUN_MASK = 0x3F
MAX_RUN = 63

#: The 256-entry VGA palette sits at the very end of the file behind this
#: marker byte: 1 + 768 bytes.
VGA_MARKER = 0x0C
VGA_PALETTE_BYTES = 768
VGA_BLOCK = VGA_PALETTE_BYTES + 1

#: The 16-entry palette in the header itself, used by every mode below 8 bits.
EGA_ENTRIES = 16

#: Depths `encode` writes, as the normalised `bit_depth` rather than as the
#: format's own (bits per plane, plane count) pair. 1, 2 and 4 are readable and
#: not writable on purpose: writing 4-bit EGA would cap a palette at 16
#: entries, which is a narrowing this program does not do on the user's behalf.
WRITABLE_DEPTHS = (8, 24)

#: Said when a compressed file is read. Unlike BMP's and TGA's, saying the file
#: will grow would be wrong: `encode` writes RLE too, so what this reports is
#: only that the compression is redone rather than preserved.
RLE_WARNING = (
    "this PCX was RLE-compressed; saving compresses it again from scratch, so "
    "the file will not be byte-identical"
)

#: Said when an 8-bit file carries no VGA palette block. Named so the Document
#: bridge and its tests can match on it without repeating the wording.
NO_VGA_PALETTE_WARNING = (
    "this 8-bit PCX carries no 256-colour palette, so the 16 colours in its "
    "header were used and the rest of the palette filled with black"
)

#: A refusal to allocate rather than a refusal to parse: a corrupt header can
#: name dimensions no real image has, and the first thing that would notice is
#: a multi-gigabyte allocation.
MAX_PIXELS = 1 << 28


class PcxError(Exception):
    """A PCX this codec will not read, or a PcxImage it will not write."""


@dataclass
class PcxImage:
    """What `decode` produces and `encode` consumes.

    No `palette_alphas` counterpart to `TgaImage`'s and no `normalized` flag:
    PCX has no per-index alpha to read and no channel layout to widen, so
    every colour value in a file is already 8 bits.
    """

    width: int
    height: int
    bit_depth: int  # 1, 2, 4, 8 or 24: the depth of `pixels` as normalised
    pixels: np.ndarray  # (h,w) uint8 indices, or (h,w,4) straight RGBA
    palette: bytes | None  # packed RGB triples
    warnings: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------
# Header parsing
# ----------------------------------------------------------------------


@dataclass
class _Header:
    version: int
    encoding: int
    bits_per_pixel: int
    width: int
    height: int
    ega_palette: bytes
    nplanes: int
    bytes_per_line: int

    @property
    def truecolour(self) -> bool:
        return self.bits_per_pixel == 8 and self.nplanes == 3

    @property
    def depth(self) -> int:
        """The normalised depth: the format's own bits-per-plane times its
        plane count, which is what one pixel's index is worth."""
        return self.bits_per_pixel * self.nplanes


def _parse_header(data: bytes, warnings: list[str]) -> _Header:
    if len(data) < HEADER.size:
        raise PcxError(f"too short to be a PCX: {len(data)} bytes")
    (
        manufacturer,
        version,
        encoding,
        bits_per_pixel,
        xmin,
        ymin,
        xmax,
        ymax,
        _hdpi,
        _vdpi,
        ega_palette,
        _reserved,
        nplanes,
        bytes_per_line,
        _palette_info,
        _hscreen,
        _vscreen,
        _filler,
    ) = HEADER.unpack_from(data, 0)

    if manufacturer != MANUFACTURER:
        raise PcxError(
            f"this file starts with {manufacturer:#04x} rather than the "
            f"{MANUFACTURER:#04x} every PCX begins with"
        )
    if version not in READABLE_VERSIONS:
        raise PcxError(
            f"PCX version {version} is not one this program reads "
            f"(it reads {', '.join(str(v) for v in READABLE_VERSIONS)})"
        )
    if encoding not in (ENCODING_NONE, ENCODING_RLE):
        raise PcxError(
            f"PCX encoding {encoding} is not one this program reads (it reads "
            "0, uncompressed, and 1, run-length encoded)"
        )
    if bits_per_pixel not in (1, 2, 4, 8):
        raise PcxError(
            f"{bits_per_pixel} bits per plane is not a PCX mode this program "
            "reads (it reads 1, 2, 4 and 8)"
        )
    if not 1 <= nplanes <= 4:
        raise PcxError(f"this PCX declares {nplanes} colour planes, not 1 to 4")

    # The corners are inclusive, so a one-pixel image has xmax == xmin. A
    # non-zero origin is legal and appears in the wild, hence the subtraction
    # rather than a read of xmax alone.
    width = xmax - xmin + 1
    height = ymax - ymin + 1
    if width <= 0 or height <= 0:
        raise PcxError(f"PCX declares a {width}x{height} image")
    if width * height > MAX_PIXELS:
        raise PcxError(
            f"PCX declares {width}x{height} pixels, past the {MAX_PIXELS} this "
            "program will allocate for one image"
        )

    depth = bits_per_pixel * nplanes
    if not (depth <= 8 or (bits_per_pixel == 8 and nplanes == 3)):
        raise PcxError(
            f"a PCX of {nplanes} planes at {bits_per_pixel} bits each is not a "
            "mode this program reads (it reads up to 8 bits of index, and "
            "8-bit 3-plane truecolour)"
        )

    minimum = -(-width * bits_per_pixel // 8)
    if bytes_per_line < minimum:
        if bytes_per_line:
            warnings.append(
                f"this PCX declares {bytes_per_line} bytes per scanline, too "
                f"few for {width} pixels at {bits_per_pixel} bits; "
                f"{minimum + minimum % 2} were read instead"
            )
        bytes_per_line = minimum + minimum % 2
    elif bytes_per_line % 2:
        warnings.append(
            f"this PCX declares an odd scanline length ({bytes_per_line} "
            "bytes), which the format does not allow; it was read as written"
        )
    if bytes_per_line * nplanes * height > MAX_PIXELS * 4:
        # The second refusal-to-allocate guard, and a separate one from the
        # pixel count above: the scanline length is its own 16-bit field, so a
        # corrupt one names a buffer far larger than the image it describes.
        raise PcxError(
            f"PCX declares {bytes_per_line}-byte scanlines for a "
            f"{width}x{height} image, which is more data than this program "
            "will allocate for one"
        )

    return _Header(
        version=version,
        encoding=encoding,
        bits_per_pixel=bits_per_pixel,
        width=width,
        height=height,
        ega_palette=ega_palette,
        nplanes=nplanes,
        bytes_per_line=bytes_per_line,
    )


# ----------------------------------------------------------------------
# Palette
# ----------------------------------------------------------------------


def _has_vga_palette(header: _Header) -> bool:
    """Whether this file's mode is one the 256-colour block is defined for.

    **Asked before the marker is looked for, never after.** `0x0C` is an
    ordinary pixel byte, so a file whose 769th-from-last byte happens to be one
    would otherwise have its image cut short by 768 bytes: about one truecolour
    file in 256, silently, with only a "stream ended short" warning to show for
    it. Version 5 at 8 bits on one plane is the only mode the block was ever
    written for, and it is the same gate Pillow's own reader applies.
    """
    return (
        header.version == WRITTEN_VERSION
        and header.bits_per_pixel == 8
        and header.nplanes == 1
    )


def _find_vga_palette(data: bytes) -> tuple[bytes | None, int]:
    """The 256-entry palette and where the pixel data has to stop.

    Located from the end of the file rather than from the end of the decoded
    stream, which is the only way round that works: the pixel data's length is
    not known until it has been decoded, and decoding it needs to know where to
    stop or a `0x0C` inside the palette gets read as a run packet.
    """
    if len(data) >= HEADER.size + VGA_BLOCK and data[-VGA_BLOCK] == VGA_MARKER:
        return data[-VGA_PALETTE_BYTES:], len(data) - VGA_BLOCK
    return None, len(data)


def _ega_palette(header: _Header, entries: int, warnings: list[str]) -> bytes:
    """The header's own 16 colours, cut or padded to `entries`.

    An all-zero block means the writer left it blank rather than that the
    image is 16 shades of black, so a grey ramp stands in: black on black is
    an image the user cannot see at all, and every index in it is still
    recoverable from the palette editor afterwards.
    """
    raw = header.ega_palette
    if not any(raw):
        ramp = np.zeros((entries, 3), dtype=np.uint8)
        if entries > 1:
            steps = np.arange(entries, dtype=np.uint32) * 255 // (entries - 1)
            ramp[:] = steps.astype(np.uint8)[:, None]
        else:
            ramp[:] = 255
        warnings.append(
            f"this PCX's {EGA_ENTRIES}-colour header palette is entirely "
            "black, so a grey ramp was used instead of an invisible image"
        )
        return ramp.tobytes()
    if entries <= EGA_ENTRIES:
        return raw[: entries * 3]
    return raw + bytes(3 * (entries - EGA_ENTRIES))


def _read_palette(
    data: bytes, header: _Header, warnings: list[str]
) -> tuple[bytes | None, int]:
    """Return packed RGB triples and where the pixel data ends."""
    if header.truecolour:
        return None, len(data)
    if _has_vga_palette(header):
        vga, pixels_end = _find_vga_palette(data)
        if vga is not None:
            return vga, pixels_end
    entries = 1 << header.depth
    if entries > EGA_ENTRIES:
        # Either a version below 5, where the block does not exist at all, or
        # a version 5 file that simply has none.
        warnings.append(NO_VGA_PALETTE_WARNING)
    return _ega_palette(header, entries, warnings), len(data)


# ----------------------------------------------------------------------
# Pixel data
# ----------------------------------------------------------------------


def _decode_rle(
    data: bytes, offset: int, end: int, total: int, warnings: list[str]
) -> np.ndarray:
    """Expand PCX's byte-level RLE into exactly `total` bytes.

    Decoded as one flat stream rather than scanline by scanline: the format
    says a packet should not cross a scanline boundary and real writers cross
    it anyway, so a row-at-a-time decoder drops content from those files.
    """
    out = bytearray(total)
    at = offset
    written = 0

    while written < total and at < end:
        byte = data[at]
        at += 1
        if byte & RLE_MARKER == RLE_MARKER:
            count = byte & RUN_MASK
            if at >= end:
                break
            value = data[at]
            at += 1
        else:
            count, value = 1, byte
        take = min(count, total - written)
        if take:
            out[written : written + take] = bytes((value,)) * take
            written += take

    if written < total:
        warnings.append(
            f"this PCX's RLE stream ended {total - written} bytes short of the "
            "image; the missing part was read as zeroes"
        )
    warnings.append(RLE_WARNING)
    return np.frombuffer(bytes(out), dtype=np.uint8)


def _read_raw(
    data: bytes, offset: int, end: int, total: int, warnings: list[str]
) -> np.ndarray:
    out = np.zeros(total, dtype=np.uint8)
    usable = min(max(0, end - offset), total)
    if usable:
        out[:usable] = np.frombuffer(data, dtype=np.uint8, count=usable, offset=offset)
    if usable < total:
        warnings.append(
            f"this PCX's pixel data is {total - usable} bytes short; the "
            "missing part was read as zeroes"
        )
    return out


def _unpack_planes(rows: np.ndarray, header: _Header) -> np.ndarray:
    """(h, nplanes, bytes_per_line) bytes to (h, nplanes, width) values.

    The trim to `width` is what discards the scanline padding, and it happens
    after the bit unpacking rather than before it: at 1 bit per pixel the last
    byte of a row can hold both real pixels and padding at once.
    """
    if header.bits_per_pixel == 8:
        return rows[:, :, : header.width]

    per_byte = 8 // header.bits_per_pixel
    mask = (1 << header.bits_per_pixel) - 1
    needed = -(-header.width // per_byte)
    shifts = (
        np.arange(per_byte - 1, -1, -1, dtype=np.uint8) * header.bits_per_pixel
    )
    expanded = (rows[:, :, :needed, None] >> shifts) & mask
    flat = expanded.reshape(rows.shape[0], header.nplanes, needed * per_byte)
    return flat[:, :, : header.width]


def _combine_planes(planes: np.ndarray, header: _Header) -> np.ndarray:
    """The planar EGA arrangement into one index per pixel. Plane 0 holds the
    low bits, so plane `n` shifts up by `n` times the bits-per-plane."""
    out = np.zeros((planes.shape[0], planes.shape[2]), dtype=np.uint8)
    for plane in range(header.nplanes):
        out |= planes[:, plane, :] << (plane * header.bits_per_pixel)
    return out


# ----------------------------------------------------------------------
# decode
# ----------------------------------------------------------------------


def decode(data: bytes) -> PcxImage:
    """Read PCX bytes into the normalised form the Document bridge consumes."""
    warnings: list[str] = []
    header = _parse_header(data, warnings)
    palette, pixels_end = _read_palette(data, header, warnings)

    stride = header.bytes_per_line * header.nplanes
    total = stride * header.height
    if header.encoding == ENCODING_RLE:
        raw = _decode_rle(data, HEADER.size, pixels_end, total, warnings)
    else:
        raw = _read_raw(data, HEADER.size, pixels_end, total, warnings)

    rows = raw.reshape(header.height, header.nplanes, header.bytes_per_line)
    planes = _unpack_planes(rows, header)

    if header.truecolour:
        pixels = np.empty((header.height, header.width, 4), dtype=np.uint8)
        pixels[:, :, :3] = planes.transpose(0, 2, 1)
        pixels[:, :, 3] = 255
        bit_depth = 24
    else:
        pixels = _combine_planes(planes, header)
        bit_depth = header.depth

    # No index-past-the-palette rescue, unlike `tga_codec`'s: TGA's colour map
    # declares its own length and can be shorter than the indices need, while
    # every PCX palette is exactly as long as the depth allows, so there is no
    # such file to rescue.
    pixels = np.ascontiguousarray(pixels)

    return PcxImage(
        width=header.width,
        height=header.height,
        bit_depth=bit_depth,
        pixels=pixels,
        palette=palette,
        warnings=warnings,
    )


# ----------------------------------------------------------------------
# encode
# ----------------------------------------------------------------------


def _encode_rle(row: np.ndarray) -> bytes:
    """One scanline's worth of one plane, run-length encoded.

    Runs are found with numpy and only the packets are looped over, so the
    cost is per run rather than per byte. Every value from `RLE_MARKER` up
    goes out as a one-length run even when it stands alone: written raw it
    would be read back as the head of a packet, which corrupts the whole rest
    of the scanline rather than one pixel.
    """
    if row.size == 0:
        return b""
    starts = np.concatenate(([0], np.flatnonzero(np.diff(row)) + 1))
    lengths = np.diff(np.concatenate((starts, [row.size])))
    out = bytearray()
    for value, length in zip(row[starts].tolist(), lengths.tolist()):
        while length > 0:
            take = min(length, MAX_RUN)
            if take == 1 and value < RLE_MARKER:
                out.append(value)
            else:
                out.append(RLE_MARKER | take)
                out.append(value)
            length -= take
    return bytes(out)


def _plane_rows(pixels: np.ndarray, bit_depth: int) -> np.ndarray:
    """(h, nplanes, width) bytes ready for padding and compression."""
    if bit_depth == 8:
        return pixels[:, None, :]
    return np.ascontiguousarray(pixels[:, :, :3].transpose(0, 2, 1))


def encode(img: PcxImage) -> bytes:
    """Write a `PcxImage` out as version 5, RLE-compressed PCX bytes.

    Compressed always, unlike `bmp_codec.encode` and `tga_codec.encode`: PCX's
    RLE is the format's normal state rather than an option, an uncompressed
    file declares a different `encoding` byte that older readers do not all
    handle, and the compressor is a dozen lines rather than a second codec.
    """
    if img.bit_depth not in WRITABLE_DEPTHS:
        raise PcxError(
            f"this program writes {', '.join(str(d) for d in WRITABLE_DEPTHS)}"
            f"-bit PCXs, not {img.bit_depth}-bit"
        )
    indexed = img.bit_depth == 8
    pixels = np.ascontiguousarray(img.pixels, dtype=np.uint8)

    if indexed:
        if img.palette is None:
            raise PcxError("an 8-bit PCX needs a palette")
        if pixels.ndim != 2:
            raise PcxError(f"an 8-bit PCX needs (h,w) indices, got {pixels.shape}")
        entries = len(img.palette) // 3
        if entries > 256:
            raise PcxError(
                f"{entries} palette entries do not fit the 8-bit indices this "
                "program writes (limit 256)"
            )
    elif pixels.ndim != 3 or pixels.shape[2] != 4:
        raise PcxError(
            f"a {img.bit_depth}-bit PCX needs (h,w,4) RGBA, got {pixels.shape}"
        )

    if pixels.shape[0] != img.height or pixels.shape[1] != img.width:
        raise PcxError(
            f"pixels are {pixels.shape[1]}x{pixels.shape[0]} but the image "
            f"declares {img.width}x{img.height}"
        )
    if not 0 < img.width <= 0xFFFF or not 0 < img.height <= 0xFFFF:
        raise PcxError(
            f"a PCX is at most 65535 pixels each way, not {img.width}x{img.height}"
        )

    nplanes = 1 if indexed else 3
    # Required to be even by the format, which is why this rounds up rather
    # than using the width directly.
    bytes_per_line = img.width + img.width % 2
    padding = bytes_per_line - img.width

    header = HEADER.pack(
        MANUFACTURER,
        WRITTEN_VERSION,
        ENCODING_RLE,
        8,
        0,
        0,
        img.width - 1,
        img.height - 1,
        72,
        72,
        bytes(48),
        0,
        nplanes,
        bytes_per_line,
        1,  # colour rather than greyscale, which is what palette info 1 means
        0,
        0,
        bytes(54),
    )

    body = bytearray()
    rows = _plane_rows(pixels, img.bit_depth)
    pad = np.zeros(padding, dtype=np.uint8)
    for y in range(img.height):
        for plane in range(nplanes):
            row = rows[y, plane]
            body += _encode_rle(np.concatenate((row, pad)) if padding else row)

    if not indexed:
        return bytes(header) + bytes(body)

    # Always 256 entries behind the marker: the block is a fixed size, so a
    # shorter palette is padded with black rather than the file being written
    # without one.
    table = img.palette + bytes(VGA_PALETTE_BYTES - len(img.palette))
    return bytes(header) + bytes(body) + bytes((VGA_MARKER,)) + table
