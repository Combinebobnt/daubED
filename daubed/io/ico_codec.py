"""Windows icon and cursor container: bytes to one chosen image and back, no
Document, no Qt.

An `.ico` or `.cur` is a multi-resolution container, and this program opens
**the largest entry only**, with a warning naming the sizes that were not
opened. That is the answer DDS already settled for mip levels. **Writing is
one entry at the image's own size**, never a set of sizes: making the smaller
ones means downscaling, and downscaling hard-edged pixel art is exactly the
silent quality loss this program exists to prevent (nearest-neighbour is the
only resampler it has).

**The write path always emits a bare DIB with a 40-byte header, never a PNG
payload.** Every icon reader takes a DIB, and it keeps this module's encoder
independent of Pillow, which writes PNG payloads only and so can read these
files back as an outside check.

**There is no single `decode(data)` returning one type.** An entry's payload is
either a bare DIB (no file header, `biHeight` doubled, a 1bpp AND mask after the
pixels) or a whole PNG file (Vista and later). The PNG kind goes to
`png_codec` in `ico_doc`, which keeps its `tRNS` and original palette length;
forcing both through one type here would throw that away.

**The DIB half reuses `bmp_codec.decode`** by synthesising a `BM` file header in
front of the payload's header, palette and XOR pixel bytes, rather than
refactoring a DIB tier out of a save path this project treats as a release
blocker. That buys the whole depth matrix (1/4/8/16/24/32 bpp, palette reading,
short-palette padding, the bottom-up flip) without rewriting it.

**Cursor-ness comes from `ICONDIR.type`, never from the extension.** For a
cursor the directory entry's `planes` and `bit_count` words hold the hotspot's
x and y, so reading them as a bit count on a type-2 file would mangle both.
"""

from __future__ import annotations

import os
import re
import stat
import struct
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from daubed.io import bmp_codec
from daubed.io.refusal import SaveRefusal

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

#: ICONDIR: reserved, type, count. ICONDIRENTRY: width, height, colour count,
#: reserved, planes (or hotspot x), bit count (or hotspot y), payload size,
#: payload offset.
DIR_HEADER = struct.Struct("<HHH")
DIR_ENTRY = struct.Struct("<BBBBHHII")

TYPE_ICON = 1
TYPE_CURSOR = 2

#: DIB header sizes read here. A core (12-byte) header is refused by name: no
#: icon in the wild carries one.
DIB_HEADER_SIZES = (bmp_codec.INFO_SIZE, bmp_codec.V4_SIZE, bmp_codec.V5_SIZE)

SIZES_WARNING = (
    "this file holds {count} other size{plural} ({sizes}); only the {chosen} "
    "image was opened"
)
MASK_MISSING_WARNING = (
    "this icon's transparency mask is missing or short, so it was read as opaque "
    "where the mask was absent"
)


class IcoError(Exception):
    """An icon or cursor this codec will not read, or an image it will not write."""


class IcoRefusal(IcoError, SaveRefusal):
    """A document an icon or cursor cannot hold, refused before writing."""


@dataclass
class IcoEntry:
    """One ICONDIRENTRY. `width` and `height` are already resolved: a stored
    zero means 256."""

    width: int
    height: int
    bit_count: int  # 0 for a cursor, whose bit-count word is a hotspot
    byte_size: int
    offset: int
    hotspot: tuple[int, int] | None = None


@dataclass
class IcoSelection:
    """The entry chosen from a container, its payload bytes, and what was said
    about the rest."""

    is_cursor: bool
    entry: IcoEntry
    payload: bytes
    warnings: list[str] = field(default_factory=list)
    # (width, height) of every entry not chosen, in directory order: the sizes
    # the warning names. No depth: a cursor's bit-count word is its hotspot.
    other_sizes: tuple[tuple[int, int], ...] = ()

    @property
    def is_png(self) -> bool:
        return self.payload[:8] == PNG_MAGIC


@dataclass
class IcoImage:
    """One decoded DIB entry, shaped like `BmpImage` plus what only an icon has."""

    width: int
    height: int
    bit_depth: int  # 1, 4 or 8 (indexed), 24 or 32 (truecolour)
    pixels: np.ndarray  # (h,w) uint8 indices, or (h,w,4) straight RGBA
    palette: bytes | None
    # (h,w) bool, top-down, True where the AND mask says transparent. None when
    # the payload carries no mask at all.
    and_mask: np.ndarray | None
    # True only when the pixels' own alpha channel is authoritative: a 32bpp
    # entry whose alpha bytes are not uniformly zero. Otherwise the mask is.
    has_alpha: bool
    hotspot: tuple[int, int] | None = None
    warnings: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------
# The container
# ----------------------------------------------------------------------


def parse_directory(data: bytes) -> tuple[bool, list[IcoEntry]]:
    """(is_cursor, entries) from an ICONDIR and its entries."""
    if len(data) < DIR_HEADER.size:
        raise IcoError(f"too short to be an icon or cursor: {len(data)} bytes")
    reserved, kind, count = DIR_HEADER.unpack_from(data, 0)
    if reserved != 0:
        raise IcoError("this is not an icon or cursor file (non-zero reserved word)")
    if kind not in (TYPE_ICON, TYPE_CURSOR):
        raise IcoError(f"this is not an icon or cursor file (type {kind})")
    if count == 0:
        raise IcoError("this icon or cursor file holds no images")
    end = DIR_HEADER.size + count * DIR_ENTRY.size
    if len(data) < end:
        raise IcoError(
            f"this file declares {count} images but its directory is cut short"
        )

    is_cursor = kind == TYPE_CURSOR
    entries = []
    for i in range(count):
        w, h, _colours, _res, word_a, word_b, size, offset = DIR_ENTRY.unpack_from(
            data, DIR_HEADER.size + i * DIR_ENTRY.size
        )
        entries.append(
            IcoEntry(
                width=w or 256,
                height=h or 256,
                bit_count=0 if is_cursor else word_b,
                byte_size=size,
                offset=offset,
                hotspot=(word_a, word_b) if is_cursor else None,
            )
        )
    return is_cursor, entries


def choose_entry(entries: list[IcoEntry]) -> IcoEntry:
    """Largest pixel area, breaking a tie on the higher declared bit count.

    Compared, never index 0: writers list sizes in either order.
    """
    return max(entries, key=lambda e: (e.width * e.height, e.bit_count))


def peek_directory(path: str | os.PathLike) -> list[IcoEntry] | None:
    """The directory entries of the icon or cursor at `path`, or None.

    Reads the 6-byte header and then the 16 bytes per entry it declares, so
    at most 6 + 16 * 65535 bytes, and never a payload: this runs before every
    save over an existing file. None for a missing or unreadable file and for
    anything `parse_directory` refuses, since a file this program cannot read
    has no sizes it could have named.

    Only a regular file is opened: a named pipe at the destination would
    block the open forever, and the save itself never opens the target. The
    header is checked before the entries are read, so a PNG named `.ico`
    costs 6 bytes rather than whatever its bytes 4-5 happen to declare.
    """
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            return None
        with open(path, "rb") as f:
            head = f.read(DIR_HEADER.size)
            if len(head) < DIR_HEADER.size:
                return None
            reserved, kind, count = DIR_HEADER.unpack_from(head, 0)
            if reserved != 0 or kind not in (TYPE_ICON, TYPE_CURSOR) or not count:
                return None
            data = head + f.read(count * DIR_ENTRY.size)
        return parse_directory(data)[1]
    except (OSError, IcoError):
        return None


def describe_entries(
    entries: Sequence[tuple[int, int, int]], opened: tuple[int, int] | None
) -> str:
    """`(width, height, bits)` triples as the comma-separated list a sentence names.

    A size alone says enough unless it collides, with `opened` (the image
    being kept) or with another entry in the list. Then a known depth tells
    the two apart ("16x16 at 4-bit"), and an unknown one (`bits` 0: a cursor,
    whose bit-count word is its hotspot, or a document, which keeps sizes
    only) at least says it is a different image ("another 16x16").
    """
    counts = Counter((w, h) for w, h, _bits in entries)
    parts = []
    for w, h, bits in entries:
        if (w, h) != opened and counts[(w, h)] < 2:
            parts.append(f"{w}x{h}")
        elif bits:
            parts.append(f"{w}x{h} at {bits}-bit")
        else:
            parts.append(f"another {w}x{h}")
    return ", ".join(parts)


def read_container(data: bytes) -> IcoSelection:
    """Parse the directory, choose the largest entry and slice out its payload."""
    is_cursor, entries = parse_directory(data)
    entry = choose_entry(entries)
    warnings: list[str] = []
    others = [e for e in entries if e is not entry]
    if others:
        opened = (entry.width, entry.height)
        chosen = f"{entry.width}x{entry.height}"
        if entry.bit_count and any((e.width, e.height) == opened for e in others):
            chosen += f" at {entry.bit_count}-bit"
        warnings.append(
            SIZES_WARNING.format(
                count=len(others),
                plural="" if len(others) == 1 else "s",
                sizes=describe_entries(
                    [(e.width, e.height, e.bit_count) for e in others], opened
                ),
                chosen=chosen,
            )
        )
    if entry.offset >= len(data):
        raise IcoError("the image this file points at lies past the end of the file")
    payload = data[entry.offset : entry.offset + entry.byte_size]
    if len(payload) < entry.byte_size or not payload:
        # A wrong recorded size is common; the rest of the file is the best guess.
        payload = data[entry.offset :]
    other_sizes = tuple((e.width, e.height) for e in others)
    return IcoSelection(is_cursor, entry, payload, warnings, other_sizes)


# ----------------------------------------------------------------------
# The DIB payload
# ----------------------------------------------------------------------

_BMP_WORD = re.compile(r"\bBMP\b")
_NO_ALPHA_WARNING = "declares no alpha channel"


def decode_dib(payload: bytes, entry: IcoEntry | None = None) -> IcoImage:
    """Decode a bare-DIB payload: the XOR image plus its AND mask."""
    if len(payload) < bmp_codec.INFO_SIZE:
        raise IcoError(f"an icon image of {len(payload)} bytes is too short to hold a DIB")
    size = struct.unpack_from("<I", payload, 0)[0]
    if size not in DIB_HEADER_SIZES:
        raise IcoError(
            f"this icon's image has a {size}-byte DIB header, which is not one "
            f"this program reads (it reads "
            f"{', '.join(str(s) for s in DIB_HEADER_SIZES)})"
        )
    (
        _size,
        width,
        double_height,
        planes,
        bit_count,
        compression,
        _size_image,
        xppm,
        yppm,
        clr_used,
        clr_important,
    ) = bmp_codec.INFO_HEADER.unpack_from(payload, 0)

    if compression == bmp_codec.BI_PNG:
        raise IcoError(
            "this icon's image claims BI_PNG compression inside a DIB header, which "
            "is not how a PNG icon is stored"
        )
    if compression == bmp_codec.BI_JPEG:
        raise IcoError(
            "this icon's image embeds a JPEG (BI_JPEG), which this program does not read"
        )
    if compression != bmp_codec.BI_RGB:
        raise IcoError(
            f"this icon's image uses DIB compression {compression}, which this "
            "program does not read (icons are uncompressed)"
        )
    if double_height <= 0 or double_height % 2:
        raise IcoError(
            f"this icon's DIB height is {double_height}, but an icon's is "
            "doubled (image plus mask) and so must be even and positive"
        )
    height = double_height // 2
    if width <= 0:
        raise IcoError(f"this icon's DIB declares a width of {width}")
    if bit_count not in (1, 4, 8, 16, 24, 32):
        raise IcoError(f"a {bit_count}-bit icon is not a mode this program reads")
    if width * height > bmp_codec.MAX_PIXELS:
        raise IcoError(f"a {width}x{height} icon is too large to open")

    table_at = size
    table_bytes = 0
    if bit_count <= 8:
        table_bytes = (clr_used or (1 << bit_count)) * 4
    pixels_at = table_at + table_bytes
    xor_len = bmp_codec._row_stride(width, bit_count) * height
    xor_bytes = payload[pixels_at : pixels_at + xor_len]
    and_bytes = payload[pixels_at + xor_len :]

    # `biSizeImage` in an icon covers the XOR image *and* the mask, so it no
    # longer matches the buffer handed on; BI_RGB permits 0.
    header = bmp_codec.INFO_HEADER.pack(
        size, width, height, planes, bit_count, compression, 0, xppm, yppm,
        clr_used, clr_important,
    ) + payload[bmp_codec.INFO_SIZE : size]
    body = header + payload[table_at:pixels_at] + xor_bytes
    off_bits = bmp_codec.FILE_HEADER.size + len(header) + table_bytes
    file = (
        bmp_codec.FILE_HEADER.pack(b"BM", bmp_codec.FILE_HEADER.size + len(body), 0, 0, off_bits)
        + body
    )
    bmp = bmp_codec.decode(file)

    warnings = []
    for w in bmp.warnings:
        if _NO_ALPHA_WARNING in w:
            continue  # said about a BMP; the mask fallback below covers it
        warnings.append(_BMP_WORD.sub("icon", w))

    has_alpha = False
    if bit_count == 32:
        alpha = np.frombuffer(xor_bytes, dtype=np.uint8)[3::4]
        has_alpha = bool(alpha.size and alpha.any())

    mask_stride = ((width + 31) // 32) * 4
    mask_len = mask_stride * height
    and_mask: np.ndarray | None = None
    if len(and_bytes) >= mask_len:
        rows = np.frombuffer(and_bytes, dtype=np.uint8, count=mask_len).reshape(height, mask_stride)
        and_mask = np.ascontiguousarray(
            np.unpackbits(rows, axis=1)[:, :width][::-1].astype(bool)
        )
    elif bit_count != 32 or not has_alpha:
        warnings.append(MASK_MISSING_WARNING)

    return IcoImage(
        width=bmp.width,
        height=bmp.height,
        bit_depth=bmp.bit_depth,
        pixels=bmp.pixels,
        palette=bmp.palette,
        and_mask=and_mask,
        has_alpha=has_alpha,
        hotspot=entry.hotspot if entry is not None else None,
        warnings=warnings,
    )


# ----------------------------------------------------------------------
# Writing: one DIB entry in a one-entry container
# ----------------------------------------------------------------------

#: Depths `encode_dib` writes: indexed 1/4/8, and 32bpp BGRA for truecolour.
WRITABLE_DEPTHS = (1, 4, 8, 32)
#: A directory entry stores each side in one byte, with 0 meaning 256.
MAX_SIDE = 256


def mask_stride(width: int) -> int:
    """The AND mask is 1bpp with rows padded to 4 bytes, at every depth."""
    return ((width + 31) // 32) * 4


def encode_dib(
    width: int,
    height: int,
    bit_depth: int,
    pixels: np.ndarray,
    palette: bytes | None,
    and_mask: np.ndarray,
) -> bytes:
    """A bare-DIB icon payload: header, colour table, XOR rows, AND mask.

    `pixels` is top-down, (h,w) indices or (h,w,4) straight RGBA. `palette` is
    packed RGB. `and_mask` is top-down (h,w) bool, True where transparent,
    the inverse of `decode_dib`'s unpack.
    """
    if bit_depth not in WRITABLE_DEPTHS:
        raise IcoError(f"this program writes 1, 4, 8 and 32-bit icons, not {bit_depth}-bit")
    if not (1 <= width <= MAX_SIDE and 1 <= height <= MAX_SIDE):
        raise IcoError(f"a {width}x{height} icon image is outside 1..256 on a side")
    pixels = np.ascontiguousarray(pixels, dtype=np.uint8)
    and_mask = np.ascontiguousarray(and_mask, dtype=bool)
    if and_mask.shape != (height, width):
        raise IcoError(f"an AND mask of {and_mask.shape} does not fit {width}x{height}")

    table = b""
    clr_used = 0
    if bit_depth <= 8:
        if palette is None:
            raise IcoError(f"a {bit_depth}-bit icon needs a colour table")
        if pixels.shape != (height, width):
            raise IcoError(f"a {bit_depth}-bit icon needs (h,w) indices, got {pixels.shape}")
        limit = 1 << bit_depth
        entries = len(palette) // 3
        if entries > limit:
            raise IcoError(f"{entries} palette entries do not fit {bit_depth} bits (limit {limit})")
        if pixels.size and int(pixels.max()) >= limit:
            raise IcoError(f"an index of {int(pixels.max())} does not fit {bit_depth} bits")
        # Padded to the full 2^bits table, unlike a BMP's `biClrUsed`, since the
        # directory's colour count and some readers assume one.
        rgb = np.zeros((limit, 3), dtype=np.uint8)
        rgb[:entries] = np.frombuffer(palette, dtype=np.uint8, count=entries * 3).reshape(-1, 3)
        quads = np.zeros((limit, 4), dtype=np.uint8)
        quads[:, :3] = rgb[:, ::-1]
        table = quads.tobytes()
        clr_used = limit
    elif pixels.shape != (height, width, 4):
        raise IcoError(f"a 32-bit icon needs (h,w,4) RGBA, got {pixels.shape}")

    xor = bmp_codec._pack_rows(pixels, width, bit_depth)
    stride = mask_stride(width)
    mask_rows = np.zeros((height, stride), dtype=np.uint8)
    packed = np.packbits(and_mask, axis=1)
    mask_rows[:, : packed.shape[1]] = packed
    mask = mask_rows[::-1].tobytes()

    header = bmp_codec.INFO_HEADER.pack(
        bmp_codec.INFO_SIZE,
        width,
        height * 2,  # doubled: the XOR image and the AND mask stacked
        1,
        bit_depth,
        bmp_codec.BI_RGB,
        len(xor) + len(mask),
        0,
        0,
        clr_used,
        0,
    )
    return header + table + xor + mask


def encode_container(
    entry_bytes: bytes,
    width: int,
    height: int,
    *,
    bit_count: int,
    colour_count: int,
    hotspot: tuple[int, int] | None = None,
) -> bytes:
    """An ICONDIR holding exactly one entry, then its payload.

    A `hotspot` makes it a cursor (type 2), whose planes and bit-count words
    hold the hotspot's x and y instead. A side of 256 is stored as 0.
    """
    if not (1 <= width <= MAX_SIDE and 1 <= height <= MAX_SIDE):
        raise IcoError(f"a {width}x{height} icon image is outside 1..256 on a side")
    if hotspot is None:
        kind, word_a, word_b = TYPE_ICON, 1, bit_count
    else:
        hx, hy = hotspot
        if not (0 <= hx < width and 0 <= hy < height):
            raise IcoError(f"a hotspot at ({hx}, {hy}) lies outside a {width}x{height} cursor")
        kind, word_a, word_b = TYPE_CURSOR, hx, hy
    offset = DIR_HEADER.size + DIR_ENTRY.size
    return (
        DIR_HEADER.pack(0, kind, 1)
        + DIR_ENTRY.pack(
            width % MAX_SIDE,
            height % MAX_SIDE,
            colour_count,
            0,
            word_a,
            word_b,
            len(entry_bytes),
            offset,
        )
        + entry_bytes
    )
