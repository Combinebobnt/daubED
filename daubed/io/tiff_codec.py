"""Pixel-level TIFF decode/encode: bytes <-> a `TiffImage`, no Document, no Qt.

Two tiers, like BMP: a TIFF here carries nothing through a round trip above
the pixel level but its ICC profile (Pillow parses the IFD on read, and the
writer emits a fixed set of at most fourteen tags), so a tag-container tier
would hold one helper and nothing else. `_pack_ifd` lives in this file instead.

**Asymmetric on purpose: Pillow reads, this module writes.** Pillow reads
everything a real TIFF is likely to be (LZW, PackBits, Deflate, CCITT,
tiled and stripped layouts, planar config, predictors, both byte orders,
BigTIFF), so the read half is a normalising wrapper over it, lazily imported
the way `png_codec` reaches it for 16-bit and interlaced input. It cannot
*write* a sub-8-bit palette TIFF, though: measured against Pillow 12.3.0, a
16-colour indexed document comes out 8 bits per sample with its `ColorMap`
padded to 256 entries, and forcing `BitsPerSample` through a `tiffinfo`
directory is silently ignored. That is the class of silent rewrite this
program exists to prevent, so the encoder is this module's own.

**`decode` normalises; nothing about the source encoding survives.**
Compression, tiling, byte order, planar layout and page count are resolved
away. The one place pages are counted for a save is `peek_page_count`, which
reads the file a save would replace. Two shapes come out and only two:

- `bit_depth` 1, 2, 4 or 8: `pixels` is (h,w) uint8 indices and `palette` is set.
- `bit_depth` 24 or 32: `pixels` is (h,w,4) straight RGBA and `palette` is None.

`bit_depth` on an indexed image is read from the file's own `BitsPerSample`,
never inferred from the highest index used: Pillow hands a 4-bit palette file
back with its indices already widened to 8 bits, so the pixel data cannot say.
A `ColorMap` is *mandated* to hold exactly `3 * 2**BitsPerSample` entries, so
the palette length is that count, whatever the artwork uses.
"""

from __future__ import annotations

import io as std_io
import os
import stat
import struct
import warnings
import zlib
from dataclasses import dataclass, field

import numpy as np

BYTE_TYPE, SHORT_TYPE, LONG_TYPE, UNDEFINED_TYPE = 1, 3, 4, 7

#: Written with `Compression` = 8 (Adobe Deflate), the one compression every
#: reader this program's users have will also open.
COMPRESSION_DEFLATE = 8

#: Each strip aims at this many uncompressed bytes, the TIFF 6.0 recommendation.
#: One strip over a 5000x5000 RGBA document would hand `zlib` a 100 MB buffer.
STRIP_TARGET_BYTES = 64 * 1024

#: Depths `encode` writes for an indexed image. 2 is readable but not writable,
#: the same arrangement as BMP: the document bridge widens it to 4.
WRITABLE_INDEXED_DEPTHS = (1, 4, 8)

#: Every dimension a corrupt header could name is refused before allocating.
MAX_PIXELS = 1 << 28


class TiffError(Exception):
    """A TIFF this codec will not read, or a TiffImage it will not write."""


@dataclass
class TiffImage:
    """What `decode` produces and `encode` consumes."""

    width: int
    height: int
    bit_depth: int  # 1, 2, 4 or 8 (indexed), or 24 or 32 (truecolour)
    pixels: np.ndarray  # (h,w) uint8 indices, or (h,w,4) straight RGBA
    palette: bytes | None  # packed RGB triples, exactly 2**bit_depth entries
    normalized: bool = False  # something was widened or converted on the way in
    warnings: list[str] = field(default_factory=list)
    # The embedded ICC profile (tag 34675) verbatim, read and written, and
    # whether the samples were greyscale, the one case a greyscale profile
    # describes (read only: this codec writes no greyscale TIFF).
    icc: bytes | None = None
    greyscale: bool = False


# ----------------------------------------------------------------------
# decode
# ----------------------------------------------------------------------

#: Tag numbers the reader consults.
BITS_PER_SAMPLE = 258
PHOTOMETRIC = 262
X_RESOLUTION = 282
ICC_PROFILE = 34675

WHITE_IS_ZERO = 0

#: Modes Pillow widens to RGBA with `convert`, and what to call each in the
#: warning. `RGBa` is associated (premultiplied) alpha, which `convert` undoes.
_CONVERTED = {
    "1": "bilevel",
    "L": "grayscale",
    "LA": "grayscale with alpha",
    "PA": "palette-with-alpha",
    "CMYK": "CMYK",
    "YCbCr": "YCbCr",
    "LAB": "Lab",
    "RGBa": "premultiplied-alpha RGB",
}

#: 16-bit grayscale modes. `convert("RGBA")` *clips* these rather than scaling
#: (measured: 60000 and 300 both come out 255), so they are scaled by hand.
_SIXTEEN_BIT = ("I;16", "I;16L", "I;16B", "I;16N")


def _tag(im, number: int, default):
    """A tag's value, or its spec default when the file left it out.

    Pillow omits tags that hold their default, and a bilevel TIFF it wrote has
    no `BitsPerSample` at all (the default is 1). Reading a missing one as 8
    would get every bilevel file wrong, so nothing indexes `tag_v2` directly.
    """
    return im.tag_v2.get(number, default)


def _open(data: bytes):
    from PIL import Image

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            im = Image.open(std_io.BytesIO(data))
    except Exception as exc:
        raise TiffError(f"this is not a TIFF daubED can read ({exc})") from exc
    if im.format != "TIFF":
        raise TiffError("this is not a TIFF file")
    return im


def _readable_pages(data: bytes) -> int:
    """How many pages Pillow reaches before the chain breaks, at least 1.

    Counted by Pillow rather than by `peek_page_count`'s walk, which reads only
    the entry count and link and so takes a zero-entry IFD for one more page,
    and may do the same for a link landing mid-IFD. Stops at `MAX_PEEK_PAGES`,
    like the walk.
    """
    im = _open(data)
    pages = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        while pages < MAX_PEEK_PAGES:
            try:
                im.seek(pages)
            except Exception:
                break
            pages += 1
    return pages


def decode(data: bytes) -> TiffImage:
    """Read the first page of a TIFF into a `TiffImage`."""
    im = _open(data)
    if im.width * im.height > MAX_PIXELS:
        raise TiffError(f"a {im.width}x{im.height} TIFF is too large to open")
    damaged = False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            pages = getattr(im, "n_frames", 1)
    except Exception:
        # `n_frames` raising leaves `im` on a later page, whose pixels would
        # load as page 1 without a word, so page 1 is reopened instead.
        pages, damaged = _readable_pages(data), True
        im = _open(data)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            im.load()
    except Exception as exc:
        raise TiffError(f"this TIFF could not be decoded ({exc})") from exc

    notes: list[str] = []
    if _tag(im, X_RESOLUTION, None) is not None:
        notes.append(
            "this TIFF's resolution (DPI) is not kept; the image will be "
            "saved without one"
        )
    if damaged:
        notes.append(
            f"this TIFF's page list is damaged after page {pages}; only the "
            "first page was opened"
        )
    elif pages > 1:
        notes.append(
            f"this TIFF has {pages} pages; only the first was opened"
        )

    mode = im.mode
    icc = _tag(im, ICC_PROFILE, None)
    icc = bytes(icc) if isinstance(icc, (bytes, bytearray)) and icc else None
    greyscale = mode in ("1", "L", "LA") or mode in _SIXTEEN_BIT
    depths = _tag(im, BITS_PER_SAMPLE, (1,))
    if isinstance(depths, int):
        depths = (depths,)
    normalized = False
    palette: bytes | None = None

    if mode == "P":
        depth = depths[0]
        if depth not in (1, 2, 4, 8):
            raise TiffError(f"a {depth}-bit palette TIFF is not supported")
        pixels = np.array(im, dtype=np.uint8)
        entries = 1 << depth
        raw = bytes((im.getpalette() or [])[: 3 * entries])
        palette = raw.ljust(3 * entries, b"\x00")
        return TiffImage(
            width=im.width,
            height=im.height,
            bit_depth=depth,
            pixels=pixels,
            palette=palette,
            normalized=False,
            warnings=notes,
            icc=icc,
        )

    if mode in ("RGB", "RGBA"):
        rgba = np.array(im.convert("RGBA"), dtype=np.uint8)
        bit_depth = 24 if mode == "RGB" else 32
        if max(depths) > 8:
            normalized = True
            notes.append(
                f"this TIFF has {max(depths)} bits per channel; it was "
                "reduced to 8 bits per channel"
            )
    elif mode in _SIXTEEN_BIT:
        arr = np.asarray(im).astype(np.uint16)
        if _tag(im, PHOTOMETRIC, 1) == WHITE_IS_ZERO:
            # Pillow inverts white-is-zero for 8-bit modes but not for this one.
            arr = np.uint16(0xFFFF) - arr
        grey = (arr >> 8).astype(np.uint8)
        rgba = np.empty(grey.shape + (4,), dtype=np.uint8)
        rgba[..., :3] = grey[..., None]
        rgba[..., 3] = 255
        bit_depth, normalized = 32, True
        notes.append(
            "this 16-bit grayscale TIFF was scaled to 8 bits and opened as "
            "RGB; saving writes RGB or RGBA, not grayscale"
        )
    elif mode in _CONVERTED:
        rgba = np.array(im.convert("RGBA"), dtype=np.uint8)
        bit_depth, normalized = 32, True
        notes.append(
            f"this TIFF stores {_CONVERTED[mode]} pixels; it was opened as "
            "RGBA, and saving writes RGB or RGBA, not that colour model"
        )
    else:
        raise TiffError(
            f"a TIFF with {mode!r} samples (integer or floating-point "
            "data) is not supported: there is no defined 8-bit mapping for it"
        )

    return TiffImage(
        width=im.width,
        height=im.height,
        bit_depth=bit_depth,
        pixels=rgba,
        palette=None,
        normalized=normalized,
        warnings=notes,
        icc=icc,
        greyscale=greyscale,
    )


#: Where `peek_page_count` stops counting: a longer chain still reports this
#: many, and a pathological one costs at most a few thousand small reads.
MAX_PEEK_PAGES = 4096


def peek_page_count(path: str | os.PathLike) -> int | None:
    """How many pages the TIFF at `path` holds, or None.

    Walks the main IFD chain reading two fields per page, the entry count and
    the next-IFD offset, and never a tag value or a pixel: this runs before
    every save over an existing file. Pillow's `n_frames` would load every
    page's tag table on the way. SubIFDs (thumbnails, reduced-resolution
    copies) are not pages and are not followed, which is how `n_frames`, and
    so the open warning, counts too.

    Only a regular file is opened: a named pipe at the destination would block
    the open forever, and the save itself never opens the target. None for a
    missing or unreadable file, for a header that is neither classic nor
    BigTIFF, and when the first IFD cannot be read. A chain that loops back,
    points past the end of the file or is cut short stops there with the pages
    read so far, and one longer than `MAX_PEEK_PAGES` stops at that count.
    """
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            return None
        # Unbuffered, or every seek-then-read would refill an 8 KiB buffer.
        with open(path, "rb", buffering=0) as f:
            size = os.fstat(f.fileno()).st_size
            head = f.read(16)
            if len(head) < 8 or head[:2] not in (b"II", b"MM"):
                return None
            order = "<" if head[:2] == b"II" else ">"
            (version,) = struct.unpack_from(order + "H", head, 2)
            if version == 42:
                count_code, entry_size, link_code, first_at = "H", 12, "I", 4
            elif version == 43 and len(head) == 16:
                offset_size, reserved = struct.unpack_from(order + "HH", head, 4)
                if offset_size != 8 or reserved != 0:
                    return None
                count_code, entry_size, link_code, first_at = "Q", 20, "Q", 8
            else:
                return None
            count_field = struct.Struct(order + count_code)
            link_field = struct.Struct(order + link_code)
            (offset,) = link_field.unpack_from(head, first_at)

            pages = 0
            visited: set[int] = set()
            while offset and offset not in visited and pages < MAX_PEEK_PAGES:
                visited.add(offset)
                if offset + count_field.size > size:
                    break
                f.seek(offset)
                raw = f.read(count_field.size)
                if len(raw) < count_field.size:
                    break
                (entries,) = count_field.unpack(raw)
                # Checked against the size before seeking, so a BigTIFF entry
                # count near 2**64 cannot ask `seek` for an impossible offset.
                link_at = offset + count_field.size + entries * entry_size
                if link_at + link_field.size > size:
                    break
                f.seek(link_at)
                raw = f.read(link_field.size)
                if len(raw) < link_field.size:
                    break
                pages += 1
                (offset,) = link_field.unpack(raw)
    except OSError:
        return None
    return pages or None


# ----------------------------------------------------------------------
# encode
# ----------------------------------------------------------------------

_FORMATS = {BYTE_TYPE: "B", SHORT_TYPE: "H", LONG_TYPE: "I"}
_SIZES = {BYTE_TYPE: 1, SHORT_TYPE: 2, LONG_TYPE: 4}

#: An IFD entry's values: integers to pack by the entry's type, or, for an
#: UNDEFINED entry such as the ICC profile, the bytes themselves.
IfdValues = list[int] | bytes


def _pack_ifd(entries: list[tuple[int, int, IfdValues]], ifd_offset: int) -> bytes:
    """One little-endian IFD followed by its value block.

    Tags are sorted, as the spec requires. A value that fits four bytes goes
    inline in its entry and a larger one goes in the block after the directory,
    so the same tag takes either path depending on its count.
    """
    entries = sorted(entries, key=lambda entry: entry[0])
    table_size = 2 + 12 * len(entries) + 4
    block = bytearray()
    out = bytearray(struct.pack("<H", len(entries)))
    for tag, typ, values in entries:
        if isinstance(values, bytes):
            payload = values
        else:
            payload = b"".join(struct.pack("<" + _FORMATS[typ], v) for v in values)
        if len(payload) <= 4:
            out += struct.pack("<HHI", tag, typ, len(values)) + payload.ljust(4, b"\x00")
        else:
            if len(block) % 2:
                block += b"\x00"
            out += struct.pack("<HHII", tag, typ, len(values), ifd_offset + table_size + len(block))
            block += payload
    out += struct.pack("<I", 0)
    return bytes(out) + bytes(block)


def _pack_rows(pixels: np.ndarray, depth: int) -> np.ndarray:
    """Top-down indexed rows packed MSB first, each row ending on a byte
    boundary (TIFF pads rows to a byte, not to four as BMP does)."""
    if depth == 8:
        return pixels
    height, width = pixels.shape
    per_byte = 8 // depth
    padded = -(-width // per_byte) * per_byte
    vals = np.zeros((height, padded), dtype=np.uint8)
    vals[:, :width] = pixels
    if depth == 1:
        return np.packbits(vals, axis=1, bitorder="big")
    return (vals[:, 0::2] << 4) | vals[:, 1::2]


def encode(img: TiffImage) -> bytes:
    """Write a `TiffImage` out as a single-page, little-endian, Deflate TIFF.

    Classic (version 42) header always, one IFD, no predictor: horizontal
    differencing helps photographic RGB and actively hurts palette indices,
    which are labels rather than a gradient.
    """
    indexed = img.bit_depth in WRITABLE_INDEXED_DEPTHS
    if not indexed and img.bit_depth not in (24, 32):
        raise TiffError(
            "this program writes 1, 4 and 8-bit indexed and 24 and 32-bit "
            f"TIFFs, not {img.bit_depth}-bit"
        )
    pixels = np.ascontiguousarray(img.pixels, dtype=np.uint8)
    if pixels.shape[:2] != (img.height, img.width):
        raise TiffError(
            f"pixels are {pixels.shape[1]}x{pixels.shape[0]} but the image "
            f"declares {img.width}x{img.height}"
        )

    tags: list[tuple[int, int, IfdValues]] = [
        (256, LONG_TYPE, [img.width]),
        (257, LONG_TYPE, [img.height]),
        (259, SHORT_TYPE, [COMPRESSION_DEFLATE]),
        (284, SHORT_TYPE, [1]),
        (339, SHORT_TYPE, [1]),
    ]

    if indexed:
        if img.palette is None:
            raise TiffError(f"a {img.bit_depth}-bit TIFF needs a colour table")
        if pixels.ndim != 2:
            raise TiffError(
                f"a {img.bit_depth}-bit TIFF needs (h,w) indices, got {pixels.shape}"
            )
        limit = 1 << img.bit_depth
        entries = len(img.palette) // 3
        if entries > limit:
            raise TiffError(
                f"{entries} palette entries do not fit {img.bit_depth} bits "
                f"per pixel (limit {limit})"
            )
        if pixels.size and int(pixels.max()) >= limit:
            raise TiffError(
                f"index {int(pixels.max())} does not fit {img.bit_depth} bits per pixel"
            )
        rgb = np.zeros((limit, 3), dtype=np.uint16)
        rgb[:entries] = np.frombuffer(img.palette, dtype=np.uint8).reshape(-1, 3)
        # v * 257, not v << 8: the latter cannot reach 65535, so white would
        # be written as 65280. All reds, then all greens, then all blues.
        colormap = (rgb * 257).T.reshape(-1)
        rows = _pack_rows(pixels, img.bit_depth)
        tags += [
            (258, SHORT_TYPE, [img.bit_depth]),
            (262, SHORT_TYPE, [3]),
            (277, SHORT_TYPE, [1]),
            (320, SHORT_TYPE, [int(v) for v in colormap]),
        ]
    else:
        if pixels.ndim != 3 or pixels.shape[2] != 4:
            raise TiffError(
                f"a {img.bit_depth}-bit TIFF needs (h,w,4) RGBA, got {pixels.shape}"
            )
        samples = 3 if img.bit_depth == 24 else 4
        rows = pixels[:, :, :samples].reshape(img.height, img.width * samples)
        tags += [
            (258, SHORT_TYPE, [8] * samples),
            (262, SHORT_TYPE, [2]),
            (277, SHORT_TYPE, [samples]),
        ]
        if samples == 4:
            tags.append((338, SHORT_TYPE, [2]))  # unassociated alpha

    row_bytes = max(1, rows.shape[1])
    per_strip = max(1, min(img.height, STRIP_TARGET_BYTES // row_bytes))
    strips = [
        zlib.compress(rows[top : top + per_strip].tobytes())
        for top in range(0, img.height, per_strip)
    ]

    # Strip data goes first, so its offsets are known before the directory that
    # holds them is laid out (they would otherwise depend on the size of the
    # block that contains them once there is more than one strip).
    body = bytearray()
    offsets = []
    for strip in strips:
        offsets.append(8 + len(body))
        body += strip
        if len(body) % 2:
            body += b"\x00"
    tags += [
        (273, LONG_TYPE, offsets),
        (278, LONG_TYPE, [per_strip]),
        (279, LONG_TYPE, [len(s) for s in strips]),
    ]
    if img.icc:
        tags.append((ICC_PROFILE, UNDEFINED_TYPE, bytes(img.icc)))
    ifd_offset = 8 + len(body)
    return b"II\x2a\x00" + struct.pack("<I", ifd_offset) + bytes(body) + _pack_ifd(tags, ifd_offset)
