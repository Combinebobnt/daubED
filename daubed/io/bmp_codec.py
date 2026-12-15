"""Pixel-level BMP decode/encode: bytes <-> a `BmpImage`, no Document, no Qt.

Two tiers rather than PNG's three. PNG needs `png_chunks.py` underneath its
codec because it has a chunk container with CRCs, ordering rules and ancillary
payloads to carry through; BMP's header *is* its container, so a third tier
would be an empty file.

**Own codec rather than Pillow.** Measured against Pillow 12.3.0: it cannot
write 4-bit BMP at all, its `P`-mode save pads every palette to 256 entries,
and its RGBA save emits 32bpp under a plain 40-byte header with the alpha
channel undeclared. All three are the class of silent rewrite this program
exists to prevent.

**`decode` normalises; nothing about the source encoding survives.** RLE is
expanded, bottom-up rows are flipped to the model's top-down convention, 16bpp
is widened to 8 bits per channel, bitfield masks are resolved. What is lost
that way (header version, row order, RLE compression) carries no content,
unlike a PNG ancillary chunk, so it is reported as a warning rather than kept
in a provenance field. Re-saving an RLE-compressed file therefore produces a
larger one, which is a decision rather than a surprise.

Two shapes come out and only two, which is the invariant everything downstream
reads:

- `bit_depth` 1, 4 or 8: `pixels` is (h,w) uint8 indices and `palette` is set.
- `bit_depth` 24 or 32: `pixels` is (h,w,4) straight RGBA and `palette` is None.

16bpp input lands in the second shape with `normalized=True`; there is no
16bpp *output*, so keeping 16 as a `bit_depth` value would name a state
`encode` refuses.

**Undeclared alpha is not alpha.** A 32bpp file under a plain 40-byte `BI_RGB`
header has an undefined fourth byte, and a great many writers leave it zero;
read literally, the whole image loads fully transparent. So an undeclared
alpha channel that is entirely zero is read as opaque. Alpha that is
*declared* (a V4/V5 header with a non-zero alpha mask, or
`BI_ALPHABITFIELDS` naming one) is honoured verbatim, including a genuinely
all-transparent image.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

#: 'BM', file size, two reserved words, offset to the pixel data.
FILE_HEADER = struct.Struct("<2sIHHI")
#: BITMAPCOREHEADER: size, width, height, planes, bit count. Note the widths:
#: this header predates the signed dimensions later ones use.
CORE_HEADER = struct.Struct("<IHHHH")
#: BITMAPINFOHEADER, and the leading 40 bytes of every later version.
INFO_HEADER = struct.Struct("<IiiHHIIiiII")

BI_RGB = 0
BI_RLE8 = 1
BI_RLE4 = 2
BI_BITFIELDS = 3
BI_JPEG = 4
BI_PNG = 5
BI_ALPHABITFIELDS = 6

#: Header sizes this codec reads. 52 (V2) and 56 (V3) are deliberately absent:
#: they are undocumented Adobe extensions rather than anything Microsoft ever
#: specified, and refusing them by name is more useful than half-reading one.
CORE_SIZE = 12
INFO_SIZE = 40
V4_SIZE = 108
V5_SIZE = 124
READABLE_HEADERS = (CORE_SIZE, INFO_SIZE, V4_SIZE, V5_SIZE)

#: Depths `encode` writes. 16bpp is readable and not writable on purpose: it
#: is a narrowing, and this program does not narrow a document's content to
#: suit a format when a wider mode is available in the same format.
WRITABLE_DEPTHS = (1, 4, 8, 24, 32)

#: The default 5-5-5 layout a 16bpp `BI_RGB` file uses when it names no masks.
DEFAULT_16BPP_MASKS = (0x7C00, 0x03E0, 0x001F, 0)
#: The default BGRX/BGRA layout at 32bpp.
DEFAULT_32BPP_MASKS = (0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000)

#: Said when a compressed file is read, because saving it writes it out
#: uncompressed and the file gets bigger. Named so the Document bridge and its
#: tests can match on it without repeating the wording.
RLE_WARNING = (
    "this BMP was RLE-compressed; saving writes it uncompressed, so the file "
    "will be larger"
)

#: A V5 header's `bV5CSType` values naming an ICC profile, embedded after the
#: pixels or linked by file name. Neither is kept: carrying one would need a
#: BMP writer for profiles, which this format is not worth.
PROFILE_EMBEDDED = 0x4D424544  # 'MBED'
PROFILE_LINKED = 0x4C494E4B  # 'LINK'
PROFILE_NOT_KEPT_WARNING = (
    "this BMP {how} a colour profile, which daubED does not keep, so the "
    "image opens untagged"
)
_PROFILE_HOW = {PROFILE_EMBEDDED: "embeds", PROFILE_LINKED: "links to"}

#: A pixel index past the end of a short colour table, which decode pads with
#: black. Named so the writer's tests and the corpus harness can match on it.
SHORT_TABLE_WARNING = (
    "this BMP uses index {largest} but its colour table has only {entries} "
    "entries; the table was padded with black rather than the pixels being "
    "remapped"
)

#: A refusal to allocate rather than a refusal to parse: a corrupt header can
#: name dimensions no real image has, and the first thing that would notice is
#: a multi-gigabyte allocation.
MAX_PIXELS = 1 << 28


class BmpError(Exception):
    """A BMP this codec will not read, or a BmpImage it will not write."""


@dataclass
class BmpImage:
    """What `decode` produces and `encode` consumes.

    Deliberately smaller than `PngImage`: there is no chunk set, no recorded
    order and no provenance, because BMP has none of those to preserve.
    """

    width: int
    height: int
    bit_depth: int  # 1, 4, 8, 24 or 32: the depth of `pixels` as normalised
    pixels: np.ndarray  # (h,w) uint8 indices, or (h,w,4) straight RGBA
    palette: bytes | None  # packed RGB triples, repacked from BMP's BGRX quads
    normalized: bool = False  # 16bpp widened to 8 bits per channel
    warnings: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------
# Header parsing
# ----------------------------------------------------------------------


@dataclass
class _Header:
    size: int
    width: int
    height: int  # as written: negative means top-down
    bit_count: int
    compression: int
    clr_used: int
    masks: tuple[int, int, int, int] | None  # R, G, B, A; None means "default"
    alpha_declared: bool
    extra_bytes: int  # mask words sitting between the header and the palette
    cs_type: int | None = None  # a V4/V5 header's colour-space word

    @property
    def top_down(self) -> bool:
        return self.height < 0

    @property
    def rows(self) -> int:
        return abs(self.height)

    @property
    def palette_entry_size(self) -> int:
        """3 for the 12-byte header's `RGBTRIPLE`, 4 for every later header's
        `RGBQUAD`. Reading one as the other shifts every colour and produces a
        plausible-looking wrong image rather than an error."""
        return 3 if self.size == CORE_SIZE else 4


def _parse_header(data: bytes) -> _Header:
    if len(data) < FILE_HEADER.size + 4:
        raise BmpError(f"too short to be a BMP: {len(data)} bytes")
    size = struct.unpack_from("<I", data, FILE_HEADER.size)[0]

    if size == 64:
        raise BmpError(
            "this is an OS/2 version 2 BMP (64-byte header), which this "
            "program does not read"
        )
    if size not in READABLE_HEADERS:
        raise BmpError(
            f"BMP header version {size} is not one this program reads "
            f"(it reads {', '.join(str(s) for s in READABLE_HEADERS)})"
        )
    if len(data) < FILE_HEADER.size + size:
        raise BmpError(
            f"BMP header claims {size} bytes but the file has "
            f"{len(data) - FILE_HEADER.size} left"
        )

    at = FILE_HEADER.size
    if size == CORE_SIZE:
        _, width, height, planes, bit_count = CORE_HEADER.unpack_from(data, at)
        compression, clr_used = BI_RGB, 0
    else:
        (
            _,
            width,
            height,
            planes,
            bit_count,
            compression,
            _size_image,
            _xppm,
            _yppm,
            clr_used,
            _clr_important,
        ) = INFO_HEADER.unpack_from(data, at)

    if planes != 1:
        raise BmpError(f"BMP declares {planes} colour planes; only 1 is legal")
    if compression == BI_JPEG:
        raise BmpError(
            "this BMP embeds a JPEG (BI_JPEG), which this program does not read"
        )
    if compression == BI_PNG:
        raise BmpError(
            "this BMP embeds a PNG (BI_PNG), which this program does not read"
        )
    if compression not in (BI_RGB, BI_RLE8, BI_RLE4, BI_BITFIELDS, BI_ALPHABITFIELDS):
        raise BmpError(f"BMP compression {compression} is not one this program reads")
    if bit_count == 2:
        raise BmpError("2-bit BMPs are not a mode this program reads")
    if bit_count not in (1, 4, 8, 16, 24, 32):
        raise BmpError(f"{bit_count}-bit BMPs are not a mode this program reads")
    if compression == BI_RLE8 and bit_count != 8:
        raise BmpError(f"BI_RLE8 needs 8 bits per pixel, not {bit_count}")
    if compression == BI_RLE4 and bit_count != 4:
        raise BmpError(f"BI_RLE4 needs 4 bits per pixel, not {bit_count}")
    if compression in (BI_BITFIELDS, BI_ALPHABITFIELDS) and bit_count not in (16, 32):
        raise BmpError(f"bitfield BMPs are 16- or 32-bit, not {bit_count}")
    if width <= 0 or height == 0:
        raise BmpError(f"BMP declares a {width}x{height} image")
    if height < 0 and compression in (BI_RLE4, BI_RLE8):
        raise BmpError("a top-down BMP cannot be RLE-compressed")
    if width * abs(height) > MAX_PIXELS:
        raise BmpError(
            f"BMP declares {width}x{abs(height)} pixels, past the "
            f"{MAX_PIXELS} this program will allocate for one image"
        )

    masks: tuple[int, int, int, int] | None = None
    extra = 0
    cs_type = None
    if size >= V4_SIZE:
        masks = struct.unpack_from("<IIII", data, at + INFO_SIZE)
        cs_type = struct.unpack_from("<I", data, at + INFO_SIZE + 16)[0]
    elif compression in (BI_BITFIELDS, BI_ALPHABITFIELDS):
        # A 40-byte header carries its masks *after* itself rather than inside
        # itself: three words for BI_BITFIELDS, four for BI_ALPHABITFIELDS.
        extra = 16 if compression == BI_ALPHABITFIELDS else 12
        if len(data) < at + size + extra:
            raise BmpError(
                "BMP declares bitfield masks that run past the end of the file"
            )
        words = struct.unpack_from("<" + "I" * (extra // 4), data, at + size)
        masks = (words[0], words[1], words[2], words[3] if extra == 16 else 0)

    if masks is not None and masks[:3] == (0, 0, 0):
        # A V4/V5 header written alongside BI_RGB routinely leaves its mask
        # words zero; that is "no masks", not "every channel is empty".
        masks = None

    return _Header(
        size=size,
        width=width,
        height=height,
        bit_count=bit_count,
        compression=compression,
        clr_used=clr_used,
        masks=masks,
        alpha_declared=masks is not None and masks[3] != 0,
        extra_bytes=extra,
        cs_type=cs_type,
    )


# ----------------------------------------------------------------------
# Palette
# ----------------------------------------------------------------------


def _read_palette(
    data: bytes, header: _Header, off_bits: int, warnings: list[str]
) -> tuple[bytes | None, int]:
    """Return packed RGB triples and where the palette ended in the file.

    A declared table longer than `1 << bit_count` is **clamped, never used to
    promote the depth**: pixel values out of a 4-bit-packed stream can never
    exceed 15 however long the table is, so the extra entries are unreachable
    rather than content, and promoting would inflate a well-formed 4-bit image
    to 8-bit for metadata that is not real.

    The table also stops at `bfOffBits` when the file names one. A header with
    `biClrUsed == 0` means "the full 2**depth table", and a file that writes a
    short one anyway would otherwise have its own pixel data read as colours.
    """
    start = FILE_HEADER.size + header.size + header.extra_bytes
    if header.bit_count > 8:
        return None, start

    entry_size = header.palette_entry_size
    declared = header.clr_used or (1 << header.bit_count)
    end = start + declared * entry_size
    if start <= off_bits <= len(data):
        # Equality included deliberately: pixels starting exactly where the
        # table would means there is no table, not a table of unknown length.
        end = min(end, off_bits)
    raw = data[start:end]
    count = len(raw) // entry_size

    if count == 0:
        # A file with no colour table at all is malformed at these depths. A
        # grey ramp at least renders as something recognisable, and the warning
        # says the colours are invented rather than read.
        count = 1 << header.bit_count
        levels = np.linspace(0, 255, count).astype(np.uint8)
        entries = np.repeat(levels[:, None], 3, axis=1)
        warnings.append(
            f"this {header.bit_count}-bit BMP carries no colour table; a grey "
            "ramp was substituted, so the colours are invented rather than read"
        )
        return entries.tobytes(), start

    if count < declared:
        warnings.append(
            f"this BMP declares {declared} palette entries but only {count} "
            "are present in the file"
        )

    limit = 1 << header.bit_count
    if count > limit:
        warnings.append(
            f"this BMP declares {count} palette entries at {header.bit_count} "
            f"bits per pixel, where only {limit} are addressable; the extra "
            "entries were dropped"
        )
        count = limit

    quads = np.frombuffer(raw, dtype=np.uint8, count=count * entry_size)
    rgb = quads.reshape(count, entry_size)[:, [2, 1, 0]]  # BMP stores blue first
    return np.ascontiguousarray(rgb).tobytes(), start + count * entry_size


# ----------------------------------------------------------------------
# Pixel data
# ----------------------------------------------------------------------


def _row_stride(width: int, bit_count: int) -> int:
    """Rows are padded to a 4-byte boundary. Width 3 at 24bpp is 9 bytes
    padded to 12, and reading the padding as pixels shifts every later row."""
    return ((width * bit_count + 31) // 32) * 4


def _read_rows(
    data: bytes, offset: int, rows: int, stride: int, warnings: list[str]
) -> np.ndarray:
    out = np.zeros((rows, stride), dtype=np.uint8)
    available = max(0, len(data) - offset)
    needed = rows * stride
    usable = min(available, needed)
    if usable:
        out.reshape(-1)[:usable] = np.frombuffer(
            data, dtype=np.uint8, count=usable, offset=offset
        )
    if usable < needed:
        warnings.append(
            f"this BMP's pixel data is {needed - usable} bytes short; the "
            "missing part was read as zeroes"
        )
    return out


def _unpack_indices(rows: np.ndarray, width: int, bit_count: int) -> np.ndarray:
    if bit_count == 8:
        return np.ascontiguousarray(rows[:, :width])
    if bit_count == 4:
        packed = rows[:, : (width + 1) // 2]
        out = np.empty((rows.shape[0], packed.shape[1] * 2), dtype=np.uint8)
        out[:, 0::2] = packed >> 4
        out[:, 1::2] = packed & 0x0F
        return np.ascontiguousarray(out[:, :width])
    bits = np.unpackbits(rows, axis=1)
    return np.ascontiguousarray(bits[:, :width])


def _channel_from_mask(values: np.ndarray, mask: int) -> np.ndarray:
    """One channel out of a packed pixel word, scaled to a full 0..255 byte.

    Scaled rather than shifted: a 5-bit channel shifted left by 3 tops out at
    248, so a nominally white pixel comes out faintly grey and stays that way
    through every later save.
    """
    shift = (mask & -mask).bit_length() - 1
    top = mask >> shift
    raw = (values & mask) >> shift
    if top == 255:
        return raw.astype(np.uint8)
    return ((raw.astype(np.uint32) * 255 + top // 2) // top).astype(np.uint8)


def _rgba_from_words(
    words: np.ndarray, masks: tuple[int, int, int, int]
) -> np.ndarray:
    out = np.empty((*words.shape, 4), dtype=np.uint8)
    for channel in range(3):
        out[:, :, channel] = _channel_from_mask(words, masks[channel])
    if masks[3]:
        out[:, :, 3] = _channel_from_mask(words, masks[3])
    else:
        out[:, :, 3] = 255
    return out


def _decode_truecolour(
    rows: np.ndarray, header: _Header, warnings: list[str]
) -> np.ndarray:
    width = header.width
    if header.bit_count == 24:
        bgr = rows[:, : width * 3].reshape(rows.shape[0], width, 3)
        out = np.empty((rows.shape[0], width, 4), dtype=np.uint8)
        out[:, :, :3] = bgr[:, :, ::-1]
        out[:, :, 3] = 255
        return out

    if header.bit_count == 16:
        pairs = rows[:, : width * 2].reshape(rows.shape[0], width, 2).astype(np.uint32)
        words = pairs[:, :, 0] | (pairs[:, :, 1] << 8)
        return _rgba_from_words(words, header.masks or DEFAULT_16BPP_MASKS)

    quad = rows[:, : width * 4].reshape(rows.shape[0], width, 4).astype(np.uint32)
    words = (
        quad[:, :, 0]
        | (quad[:, :, 1] << 8)
        | (quad[:, :, 2] << 16)
        | (quad[:, :, 3] << 24)
    )
    if header.masks is not None:
        out = _rgba_from_words(words, header.masks)
        if not header.alpha_declared:
            out[:, :, 3] = 255
        return out

    out = _rgba_from_words(words, DEFAULT_32BPP_MASKS)
    # Undeclared alpha is not alpha. Read literally, a file whose fourth byte
    # is always zero, which many writers emit, loads fully transparent.
    if not out[:, :, 3].any():
        out[:, :, 3] = 255
        warnings.append(
            "this 32-bit BMP declares no alpha channel and every alpha byte is "
            "zero, so it was read as fully opaque"
        )
    return out


def _decode_rle(
    data: bytes, offset: int, header: _Header, warnings: list[str]
) -> np.ndarray:
    """Expand an RLE4/RLE8 stream into bottom-up (rows, width) indices.

    Anything the stream skips (a delta, or a row that ends early) stays at
    index 0, which is what the format means by it.
    """
    width, rows = header.width, header.rows
    four_bit = header.compression == BI_RLE4
    out = np.zeros((rows, width), dtype=np.uint8)
    x = y = 0
    at = offset
    end = len(data)
    ended = False

    while at + 1 < end:
        count = data[at]
        value = data[at + 1]
        at += 2
        if count:
            if 0 <= y < rows:
                n = max(0, min(count, width - x))
                if n:
                    if four_bit:
                        run = np.empty(n, dtype=np.uint8)
                        run[0::2] = value >> 4
                        run[1::2] = value & 0x0F
                        out[y, x : x + n] = run
                    else:
                        out[y, x : x + n] = value
            x = min(x + count, width)
            continue
        if value == 0:  # end of line
            x = 0
            y += 1
        elif value == 1:  # end of bitmap
            ended = True
            break
        elif value == 2:  # delta
            if at + 1 >= end:
                break
            x = min(x + data[at], width)
            y += data[at + 1]
            at += 2
        else:  # absolute mode: `value` literal pixels, padded to a word
            run_bytes = (value + 1) // 2 if four_bit else value
            chunk = data[at : at + run_bytes]
            at += run_bytes + (run_bytes & 1)
            if len(chunk) < run_bytes:
                break
            raw = np.frombuffer(chunk, dtype=np.uint8)
            if four_bit:
                nibbles = np.empty(raw.size * 2, dtype=np.uint8)
                nibbles[0::2] = raw >> 4
                nibbles[1::2] = raw & 0x0F
                raw = nibbles[:value]
            if 0 <= y < rows:
                n = max(0, min(value, width - x))
                if n:
                    out[y, x : x + n] = raw[:n]
            x = min(x + value, width)

    if not ended:
        warnings.append(
            "this BMP's RLE stream has no end-of-bitmap marker; it was read as "
            "far as it went"
        )
    warnings.append(RLE_WARNING)
    return out


# ----------------------------------------------------------------------
# decode
# ----------------------------------------------------------------------


def decode(data: bytes) -> BmpImage:
    """Read BMP bytes into the normalised form the Document bridge consumes."""
    if data[:2] != b"BM":
        raise BmpError(f"not a BMP: the file starts {data[:2]!r}, not b'BM'")
    _magic, _file_size, _r1, _r2, off_bits = FILE_HEADER.unpack_from(data, 0)

    warnings: list[str] = []
    header = _parse_header(data)
    if header.size == V5_SIZE and header.cs_type in _PROFILE_HOW:
        how = _PROFILE_HOW[header.cs_type]
        warnings.append(PROFILE_NOT_KEPT_WARNING.format(how=how))
    palette, palette_end = _read_palette(data, header, off_bits, warnings)

    # **Trust `bfOffBits` for where the pixels start** rather than computing it:
    # a legal file may leave a gap between the palette and the pixel data. Only
    # fall back when the recorded offset cannot be true.
    if palette_end <= off_bits <= len(data):
        pixel_offset = off_bits
    else:
        pixel_offset = palette_end
        if off_bits:
            warnings.append(
                f"this BMP says its pixel data starts at byte {off_bits}, which "
                f"cannot be right; byte {palette_end} was used instead"
            )

    if header.compression in (BI_RLE4, BI_RLE8):
        pixels = _decode_rle(data, pixel_offset, header, warnings)
    else:
        rows = _read_rows(
            data,
            pixel_offset,
            header.rows,
            _row_stride(header.width, header.bit_count),
            warnings,
        )
        if header.bit_count <= 8:
            pixels = _unpack_indices(rows, header.width, header.bit_count)
        else:
            pixels = _decode_truecolour(rows, header, warnings)

    if not header.top_down:
        pixels = np.ascontiguousarray(pixels[::-1])

    bit_depth = header.bit_count
    normalized = False
    if bit_depth == 16:
        # No 16bpp output exists, so keeping 16 here would name a state
        # `encode` refuses. It widens to whichever shape holds what was read.
        bit_depth = 32 if header.alpha_declared else 24
        normalized = True
        warnings.append(
            "this BMP is 16 bits per pixel; its channels were widened to 8 bits "
            f"each, and saving writes {bit_depth}-bit"
        )

    if palette is not None and pixels.size:
        # The opposite malformation to an oversized table: an index past the end
        # of a short one. Padding keeps the indices authoritative. The
        # alternative, remapping them into range, is the requantisation this
        # program refuses everywhere else.
        entries = len(palette) // 3
        largest = int(pixels.max())
        if largest >= entries:
            palette = palette + bytes(3 * (largest + 1 - entries))
            warnings.append(SHORT_TABLE_WARNING.format(largest=largest, entries=entries))

    return BmpImage(
        width=header.width,
        height=header.rows,
        bit_depth=bit_depth,
        pixels=pixels,
        palette=palette,
        normalized=normalized,
        warnings=warnings,
    )


# ----------------------------------------------------------------------
# encode
# ----------------------------------------------------------------------


def _pack_rows(pixels: np.ndarray, width: int, bit_depth: int) -> bytes:
    """Pack a top-down array into bottom-up, 4-byte-aligned BMP rows."""
    stride = _row_stride(width, bit_depth)
    out = np.zeros((pixels.shape[0], stride), dtype=np.uint8)
    if bit_depth == 1:
        packed = np.packbits(pixels & 1, axis=1)
        out[:, : packed.shape[1]] = packed
    elif bit_depth == 4:
        even = width + (width & 1)
        vals = np.zeros((pixels.shape[0], even), dtype=np.uint8)
        vals[:, :width] = pixels & 0x0F
        packed = (vals[:, 0::2] << 4) | vals[:, 1::2]
        out[:, : packed.shape[1]] = packed
    elif bit_depth == 8:
        out[:, :width] = pixels
    elif bit_depth == 24:
        bgr = pixels[:, :, [2, 1, 0]]
        out[:, : width * 3] = bgr.reshape(pixels.shape[0], width * 3)
    else:
        bgra = pixels[:, :, [2, 1, 0, 3]]
        out[:, : width * 4] = bgra.reshape(pixels.shape[0], width * 4)
    return out[::-1].tobytes()


def _v5_header(width: int, height: int, image_bytes: int) -> bytes:
    """A 124-byte BITMAPV5HEADER naming its BGRA channels explicitly.

    Written for the 32bpp case only, and the reason is the read path's own
    rule: a 32bpp file under a plain 40-byte header has an *undeclared* fourth
    byte, so a careful reader is entitled to throw the alpha away. Declaring
    the masks is what makes the alpha this program writes survive being read
    back by something else.
    """
    red, green, blue, alpha = DEFAULT_32BPP_MASKS
    return (
        INFO_HEADER.pack(
            V5_SIZE, width, height, 1, 32, BI_RGB, image_bytes, 0, 0, 0, 0
        )
        + struct.pack("<IIII", red, green, blue, alpha)
        + struct.pack("<I", 0x73524742)  # LCS_sRGB
        + bytes(36)  # CIE endpoints, ignored under LCS_sRGB
        + struct.pack("<III", 0, 0, 0)  # channel gammas, ignored likewise
        + struct.pack("<IIII", 4, 0, 0, 0)  # LCS_GM_IMAGES, no embedded profile
    )


def encode(img: BmpImage) -> bytes:
    """Write a `BmpImage` out as `BI_RGB` BMP bytes.

    Uncompressed and bottom-up, always. RLE would only ever shrink a file this
    program had already decided to write, and bottom-up is what every reader
    handles without qualification.
    """
    if img.bit_depth not in WRITABLE_DEPTHS:
        raise BmpError(
            f"this program writes {', '.join(str(d) for d in WRITABLE_DEPTHS)}"
            f"-bit BMPs, not {img.bit_depth}-bit"
        )
    indexed = img.bit_depth <= 8
    pixels = np.ascontiguousarray(img.pixels, dtype=np.uint8)

    if indexed:
        if img.palette is None:
            raise BmpError(f"a {img.bit_depth}-bit BMP needs a colour table")
        if pixels.ndim != 2:
            raise BmpError(
                f"a {img.bit_depth}-bit BMP needs (h,w) indices, got {pixels.shape}"
            )
        entries = len(img.palette) // 3
        limit = 1 << img.bit_depth
        if entries > limit:
            raise BmpError(
                f"{entries} palette entries do not fit {img.bit_depth} bits "
                f"per pixel (limit {limit})"
            )
        if pixels.size and int(pixels.max()) >= limit:
            raise BmpError(
                f"index {int(pixels.max())} does not fit {img.bit_depth} bits "
                "per pixel"
            )
    elif pixels.ndim != 3 or pixels.shape[2] != 4:
        raise BmpError(
            f"a {img.bit_depth}-bit BMP needs (h,w,4) RGBA, got {pixels.shape}"
        )

    if pixels.shape[0] != img.height or pixels.shape[1] != img.width:
        raise BmpError(
            f"pixels are {pixels.shape[1]}x{pixels.shape[0]} but the image "
            f"declares {img.width}x{img.height}"
        )

    body = _pack_rows(pixels, img.width, img.bit_depth)

    if indexed:
        rgb = np.frombuffer(img.palette, dtype=np.uint8).reshape(-1, 3)
        quads = np.zeros((rgb.shape[0], 4), dtype=np.uint8)
        quads[:, :3] = rgb[:, ::-1]  # BMP stores blue first; the fourth byte
        table = quads.tobytes()  # is reserved and must be zero
        # `biClrUsed` is the palette's own length, never padded to 256. A
        # 5-entry table stays 5 entries: rewriting it because it *could* be
        # bigger is the helpful rewrite this program exists to prevent.
        header = INFO_HEADER.pack(
            INFO_SIZE,
            img.width,
            img.height,
            1,
            img.bit_depth,
            BI_RGB,
            len(body),
            0,
            0,
            rgb.shape[0],
            0,
        )
    elif img.bit_depth == 24:
        table = b""
        header = INFO_HEADER.pack(
            INFO_SIZE, img.width, img.height, 1, 24, BI_RGB, len(body), 0, 0, 0, 0
        )
    else:
        table = b""
        header = _v5_header(img.width, img.height, len(body))

    offset = FILE_HEADER.size + len(header) + len(table)
    file_header = FILE_HEADER.pack(b"BM", offset + len(body), 0, 0, offset)
    return file_header + header + table + body
