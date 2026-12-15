"""Pixel-level TGA decode/encode: bytes <-> a `TgaImage`, no Document, no Qt.

Two tiers rather than PNG's three, the same split `bmp_codec.py` uses and for
the same reason: TGA's 18-byte header *is* its container, so a chunk tier
underneath would be an empty file.

**Own codec rather than Pillow.** Measured against Pillow 12.3.0 in the same
way the WebP decision was, not assumed. It gets the two things this program
cares about most right: a `P`-mode save keeps the indices byte-exact and does
not pad a short colour map to 256 entries, unlike its BMP writer. Two others
it does not, and both are the silent-rewrite class:

- A TGA with a 32-bit colour map (per-index alpha, which is the one thing TGA
  can carry that BMP cannot) does not load at all: `ValueError: unrecognized
  raw mode`. Read here, so a transparent index in such a file arrives in the
  document as a transparent index.
- A 16-bit image's attribute bit is read as transparency directly, so a file
  whose descriptor declares *no* attribute bits and whose pixels all set the
  high bit loads fully transparent. That is exactly `bmp_codec`'s "undeclared
  alpha is not alpha" hazard, with no seam to correct it from outside.

**`decode` normalises; nothing about the source encoding survives.** RLE is
expanded, bottom-up rows are flipped to the model's top-down convention,
right-to-left rows are flipped horizontally, 15/16bpp is widened to 8 bits per
channel and greyscale is widened to full colour. What is lost that way (row
order, RLE compression, the image ID and developer areas) carries no content,
so it is reported as a warning rather than kept in a provenance field.
Re-saving an RLE-compressed file therefore produces a larger one, which is a
decision rather than a surprise.

Two shapes come out and only two, which is the invariant everything downstream
reads:

- `bit_depth` 8: `pixels` is (h,w) uint8 indices and `palette` is set.
- `bit_depth` 24 or 32: `pixels` is (h,w,4) straight RGBA, `palette` is None.

There is no sub-8-bit indexed mode in the format at all, so 1, 2 and 4-bit
documents widen on the way out; the Document bridge is where that is reported.
15/16bpp truecolour and both greyscale modes land in the second shape with
`normalized=True`, since there is no 16bpp or greyscale *output*: keeping
either as a `bit_depth` would name a state `encode` refuses.

**Undeclared alpha is not alpha**, the same rule `bmp_codec` states for a
32bpp `BI_RGB` file. TGA's image descriptor names how many attribute bits a
pixel carries, and a great many writers leave that nibble zero while writing a
real alpha channel anyway, so the channel is read either way; but an
*undeclared* one that is zero on every pixel is read as opaque, because
otherwise the whole image loads invisible. Declared alpha is honoured
verbatim, including a genuinely all-transparent image.

**A colour map is read at 15, 16, 24 or 32 bits per entry and written at 24.**
Writing a 32-bit map would carry a palette's alpha, but it emits a file Pillow
itself cannot open, so per-index alpha is a documented loss on save rather
than a compatibility gamble taken on the user's behalf.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

#: id length, colour map type, image type, colour map first entry, colour map
#: length, colour map entry size, x and y origin, width, height, pixel depth,
#: image descriptor. Every field little-endian, and the whole thing 18 bytes.
HEADER = struct.Struct("<BBBHHBHHHHBB")

TYPE_NONE = 0
TYPE_COLOURMAP = 1
TYPE_TRUECOLOUR = 2
TYPE_GREYSCALE = 3
TYPE_RLE_COLOURMAP = 9
TYPE_RLE_TRUECOLOUR = 10
TYPE_RLE_GREYSCALE = 11
TYPE_HUFFMAN = 32
TYPE_HUFFMAN_QUADTREE = 33

#: Image types this codec reads. The RLE ones are the uncompressed ones plus
#: 8, which is the format's own arrangement rather than a coincidence.
READABLE_TYPES = (
    TYPE_COLOURMAP,
    TYPE_TRUECOLOUR,
    TYPE_GREYSCALE,
    TYPE_RLE_COLOURMAP,
    TYPE_RLE_TRUECOLOUR,
    TYPE_RLE_GREYSCALE,
)
RLE_TYPES = (TYPE_RLE_COLOURMAP, TYPE_RLE_TRUECOLOUR, TYPE_RLE_GREYSCALE)

#: A pixel index past the end of a short colour map, which decode pads with
#: black. Named so the writer's tests and the corpus harness can match on it.
SHORT_MAP_WARNING = (
    "this TGA uses index {largest} but its colour map has only {entries} "
    "entries; the map was padded with black rather than the pixels being "
    "remapped"
)

#: Depths `encode` writes: 8-bit colour-mapped, 24-bit BGR, 32-bit BGRA. 15,
#: 16 and greyscale are readable and not writable on purpose, the same
#: narrowing `bmp_codec` refuses for 16bpp BMP.
WRITABLE_DEPTHS = (8, 24, 32)

#: Colour map entry sizes this codec reads.
READABLE_MAP_ENTRY_SIZES = (15, 16, 24, 32)
#: The one it writes. See the module docstring for why not 32.
WRITTEN_MAP_ENTRY_SIZE = 24

#: Image descriptor bits: the low nibble counts attribute (alpha) bits, bit 4
#: puts the origin on the right and bit 5 puts it at the top.
ATTRIBUTE_BITS = 0x0F
RIGHT_TO_LEFT_BIT = 0x10
TOP_DOWN_BIT = 0x20

#: The 26-byte TGA 2.0 footer: extension area offset, developer area offset,
#: signature. Written with both offsets zero, which is what "this file has
#: neither area" means.
FOOTER = struct.Struct("<II18s")
FOOTER_SIGNATURE = b"TRUEVISION-XFILE.\x00"

#: Said when a compressed file is read, because saving it writes it out
#: uncompressed and the file gets bigger. Named so the Document bridge and its
#: tests can match on it without repeating the wording.
RLE_WARNING = (
    "this TGA was RLE-compressed; saving writes it uncompressed, so the file "
    "will be larger"
)

#: A refusal to allocate rather than a refusal to parse: a corrupt header can
#: name dimensions no real image has, and the first thing that would notice is
#: a multi-gigabyte allocation.
MAX_PIXELS = 1 << 28


class TgaError(Exception):
    """A TGA this codec will not read, or a TgaImage it will not write."""


@dataclass
class TgaImage:
    """What `decode` produces and `encode` consumes.

    `palette_alphas` is the one field with no `BmpImage` counterpart: a TGA
    colour map can be 32 bits per entry and carry real per-index alpha, which
    a BMP colour table cannot. `encode` refuses an image that has one rather
    than dropping it silently, so the decision to lose it is made in the
    Document bridge where there is a sentence to show the user.
    """

    width: int
    height: int
    bit_depth: int  # 8, 24 or 32: the depth of `pixels` as normalised
    pixels: np.ndarray  # (h,w) uint8 indices, or (h,w,4) straight RGBA
    palette: bytes | None  # packed RGB triples, repacked from TGA's BGR order
    palette_alphas: bytes | None = None  # one byte per entry, or None
    normalized: bool = False  # 15/16bpp or greyscale widened to 8-bit RGBA
    warnings: list[str] = field(default_factory=list)


# ----------------------------------------------------------------------
# Header parsing
# ----------------------------------------------------------------------


@dataclass
class _Header:
    id_length: int
    colour_map_type: int
    image_type: int
    map_first: int
    map_length: int
    map_entry_size: int
    width: int
    height: int
    pixel_depth: int
    descriptor: int

    @property
    def rle(self) -> bool:
        return self.image_type in RLE_TYPES

    @property
    def colour_mapped(self) -> bool:
        return self.image_type in (TYPE_COLOURMAP, TYPE_RLE_COLOURMAP)

    @property
    def greyscale(self) -> bool:
        return self.image_type in (TYPE_GREYSCALE, TYPE_RLE_GREYSCALE)

    @property
    def top_down(self) -> bool:
        return bool(self.descriptor & TOP_DOWN_BIT)

    @property
    def right_to_left(self) -> bool:
        return bool(self.descriptor & RIGHT_TO_LEFT_BIT)

    @property
    def alpha_declared(self) -> bool:
        return bool(self.descriptor & ATTRIBUTE_BITS)

    @property
    def pixel_bytes(self) -> int:
        """2 at 15 bits per pixel, which is stored in a 16-bit word with its
        top bit unused rather than in 15 bits of anything."""
        return (self.pixel_depth + 7) // 8


def _parse_header(data: bytes) -> _Header:
    if len(data) < HEADER.size:
        raise TgaError(f"too short to be a TGA: {len(data)} bytes")
    (
        id_length,
        colour_map_type,
        image_type,
        map_first,
        map_length,
        map_entry_size,
        _x_origin,
        _y_origin,
        width,
        height,
        pixel_depth,
        descriptor,
    ) = HEADER.unpack_from(data, 0)

    if image_type == TYPE_NONE:
        raise TgaError("this TGA declares no image data at all (image type 0)")
    if image_type in (TYPE_HUFFMAN, TYPE_HUFFMAN_QUADTREE):
        raise TgaError(
            f"this TGA is Huffman/Delta compressed (image type {image_type}), "
            "which this program does not read"
        )
    if image_type not in READABLE_TYPES:
        raise TgaError(
            f"TGA image type {image_type} is not one this program reads "
            f"(it reads {', '.join(str(t) for t in READABLE_TYPES)})"
        )
    if colour_map_type not in (0, 1):
        raise TgaError(f"TGA colour map type {colour_map_type} is not 0 or 1")
    if width <= 0 or height <= 0:
        raise TgaError(f"TGA declares a {width}x{height} image")
    if width * height > MAX_PIXELS:
        raise TgaError(
            f"TGA declares {width}x{height} pixels, past the {MAX_PIXELS} this "
            "program will allocate for one image"
        )

    if image_type in (TYPE_COLOURMAP, TYPE_RLE_COLOURMAP):
        if pixel_depth == 16:
            raise TgaError(
                "this TGA is colour-mapped with 16-bit indices, which this "
                "program does not read"
            )
        if pixel_depth != 8:
            raise TgaError(
                f"a colour-mapped TGA carries 8-bit indices, not {pixel_depth}-bit"
            )
    elif image_type in (TYPE_TRUECOLOUR, TYPE_RLE_TRUECOLOUR):
        if pixel_depth not in (15, 16, 24, 32):
            raise TgaError(
                f"{pixel_depth}-bit truecolour TGAs are not a mode this program reads"
            )
    elif pixel_depth not in (8, 16):
        raise TgaError(
            f"{pixel_depth}-bit greyscale TGAs are not a mode this program reads"
        )

    if colour_map_type and map_entry_size not in READABLE_MAP_ENTRY_SIZES:
        raise TgaError(
            f"a {map_entry_size}-bit TGA colour map is not one this program "
            f"reads (it reads {', '.join(str(s) for s in READABLE_MAP_ENTRY_SIZES)})"
        )

    return _Header(
        id_length=id_length,
        colour_map_type=colour_map_type,
        image_type=image_type,
        map_first=map_first,
        map_length=map_length,
        map_entry_size=map_entry_size,
        width=width,
        height=height,
        pixel_depth=pixel_depth,
        descriptor=descriptor,
    )


# ----------------------------------------------------------------------
# Colour map
# ----------------------------------------------------------------------


def _five_to_eight(values: np.ndarray) -> np.ndarray:
    """A 5-bit channel scaled to a full byte rather than shifted left by 3,
    which would top out at 248 and turn white into a faint grey."""
    return ((values.astype(np.uint32) * 255 + 15) // 31).astype(np.uint8)


def _rgba_from_15(words: np.ndarray, alpha_bit: bool) -> np.ndarray:
    """ARGB1555 words to straight RGBA. `alpha_bit` False means the top bit is
    padding rather than an attribute bit, which is what 15-bit depth means."""
    out = np.empty((*words.shape, 4), dtype=np.uint8)
    out[..., 0] = _five_to_eight((words >> 10) & 0x1F)
    out[..., 1] = _five_to_eight((words >> 5) & 0x1F)
    out[..., 2] = _five_to_eight(words & 0x1F)
    if alpha_bit:
        out[..., 3] = np.where((words >> 15) & 1, 255, 0).astype(np.uint8)
    else:
        out[..., 3] = 255
    return out


def _read_colour_map(
    data: bytes, header: _Header, at: int, warnings: list[str]
) -> tuple[bytes | None, bytes | None, int]:
    """Return packed RGB triples, per-entry alpha, and where the map ended.

    The map is *skipped* rather than used when the image type is not
    colour-mapped: a truecolour TGA is allowed to carry one, and reading its
    bytes as pixels would produce a plausible-looking wrong image.

    The colour map's first-entry field is honoured by front-padding with
    black, so an index means the same number it meant in the file. Remapping
    the indices down instead would be the requantisation this program refuses
    everywhere else.
    """
    if not header.colour_map_type:
        if header.colour_mapped:
            raise TgaError("this TGA is colour-mapped but carries no colour map")
        return None, None, at

    entry_bytes = (header.map_entry_size + 7) // 8
    end = at + header.map_length * entry_bytes
    if not header.colour_mapped:
        return None, None, min(end, len(data))

    raw = data[at:end]
    count = len(raw) // entry_bytes
    if count < header.map_length:
        warnings.append(
            f"this TGA declares {header.map_length} colour map entries but only "
            f"{count} are present in the file"
        )
    if count == 0:
        raise TgaError("this TGA's colour map is declared but empty")

    values = np.frombuffer(raw, dtype=np.uint8, count=count * entry_bytes).reshape(
        count, entry_bytes
    )
    if header.map_entry_size in (15, 16):
        words = values[:, 0].astype(np.uint32) | (values[:, 1].astype(np.uint32) << 8)
        entries = _rgba_from_15(words, alpha_bit=header.map_entry_size == 16)
    else:
        entries = np.empty((count, 4), dtype=np.uint8)
        entries[:, :3] = values[:, [2, 1, 0]]  # TGA stores blue first
        entries[:, 3] = values[:, 3] if entry_bytes == 4 else 255

    if entries.shape[0] and not entries[:, 3].any():
        # The same rule the pixel path follows: a colour map every one of whose
        # entries is transparent would make the whole image invisible, which is
        # never what the writer meant by it.
        entries[:, 3] = 255
        warnings.append(
            "every entry in this TGA's colour map is fully transparent, so the "
            "map was read as opaque"
        )

    if header.map_first:
        pad = np.zeros((header.map_first, 4), dtype=np.uint8)
        pad[:, 3] = 255
        entries = np.concatenate([pad, entries], axis=0)
        warnings.append(
            f"this TGA's colour map starts at entry {header.map_first}; the "
            "entries below it were filled with black so the indices still mean "
            "what the file says"
        )

    rgb = np.ascontiguousarray(entries[:, :3]).tobytes()
    alphas = entries[:, 3]
    return rgb, (alphas.tobytes() if (alphas != 255).any() else None), end


# ----------------------------------------------------------------------
# Pixel data
# ----------------------------------------------------------------------


def _read_pixels(
    data: bytes, offset: int, count: int, unit: int, warnings: list[str]
) -> np.ndarray:
    total = count * unit
    out = np.zeros(total, dtype=np.uint8)
    usable = min(max(0, len(data) - offset), total)
    if usable:
        out[:usable] = np.frombuffer(data, dtype=np.uint8, count=usable, offset=offset)
    if usable < total:
        warnings.append(
            f"this TGA's pixel data is {total - usable} bytes short; the missing "
            "part was read as zeroes"
        )
    return out


def _decode_rle(
    data: bytes, offset: int, count: int, unit: int, warnings: list[str]
) -> np.ndarray:
    """Expand an RLE stream into `count` pixels of `unit` bytes each.

    Decoded as one flat pixel stream rather than row by row on purpose: TGA
    1.0 lets a packet run past the end of a scanline and 2.0 forbids it, and
    real files do both, so a row-at-a-time decoder drops content from the
    older ones.
    """
    total = count * unit
    out = bytearray(total)
    at = offset
    end = len(data)
    written = 0

    while written < total and at < end:
        packet = data[at]
        at += 1
        length = (packet & 0x7F) + 1
        if packet & 0x80:
            if at + unit > end:
                break
            run = data[at : at + unit] * length
            at += unit
        else:
            run = data[at : at + length * unit]
            at += length * unit
            if not run:
                break
        take = min(len(run), total - written)
        out[written : written + take] = run[:take]
        written += take

    if written < total:
        warnings.append(
            f"this TGA's RLE stream ended {total - written} bytes short of the "
            "image; the missing part was read as zeroes"
        )
    warnings.append(RLE_WARNING)
    return np.frombuffer(bytes(out), dtype=np.uint8)


def _decode_truecolour(
    raw: np.ndarray, header: _Header, warnings: list[str]
) -> np.ndarray:
    rows, width = header.height, header.width
    if header.pixel_depth in (15, 16):
        pairs = raw.reshape(rows, width, 2).astype(np.uint32)
        words = pairs[:, :, 0] | (pairs[:, :, 1] << 8)
        out = _rgba_from_15(words, alpha_bit=header.pixel_depth == 16)
        if header.pixel_depth == 16:
            _rescue_undeclared_alpha(out, header, warnings)
        return out

    if header.pixel_depth == 24:
        bgr = raw.reshape(rows, width, 3)
        out = np.empty((rows, width, 4), dtype=np.uint8)
        out[:, :, :3] = bgr[:, :, ::-1]
        out[:, :, 3] = 255
        return out

    bgra = raw.reshape(rows, width, 4)
    out = np.empty((rows, width, 4), dtype=np.uint8)
    out[:, :, :3] = bgra[:, :, 2::-1]
    out[:, :, 3] = bgra[:, :, 3]
    _rescue_undeclared_alpha(out, header, warnings)
    return out


def _decode_greyscale(
    raw: np.ndarray, header: _Header, warnings: list[str]
) -> np.ndarray:
    rows, width = header.height, header.width
    out = np.empty((rows, width, 4), dtype=np.uint8)
    if header.pixel_depth == 8:
        grey = raw.reshape(rows, width)
        out[:, :, 3] = 255
    else:
        pairs = raw.reshape(rows, width, 2)
        grey = pairs[:, :, 0]
        out[:, :, 3] = pairs[:, :, 1]
    out[:, :, 0] = grey
    out[:, :, 1] = grey
    out[:, :, 2] = grey
    if header.pixel_depth == 16:
        _rescue_undeclared_alpha(out, header, warnings)
    return out


def _rescue_undeclared_alpha(
    rgba: np.ndarray, header: _Header, warnings: list[str]
) -> None:
    """Undeclared alpha that is zero everywhere is read as opaque, in place.

    Only when the descriptor's attribute nibble is zero. A file that *declares*
    its alpha is honoured verbatim, all-transparent included, the same split
    `bmp_codec` makes between a bitfield-declared alpha channel and a plain
    `BI_RGB` fourth byte.
    """
    if header.alpha_declared or rgba[:, :, 3].any():
        return
    rgba[:, :, 3] = 255
    warnings.append(
        f"this {header.pixel_depth}-bit TGA declares no attribute bits and every "
        "pixel's alpha is zero, so it was read as fully opaque"
    )


# ----------------------------------------------------------------------
# decode
# ----------------------------------------------------------------------


def decode(data: bytes) -> TgaImage:
    """Read TGA bytes into the normalised form the Document bridge consumes.

    There is no magic number to check first: TGA's header starts with three
    single-byte fields and nothing else, which is why `_parse_header` refuses
    on field values rather than on a signature.
    """
    warnings: list[str] = []
    header = _parse_header(data)
    at = HEADER.size + header.id_length
    if header.id_length:
        warnings.append(
            f"this TGA carries a {header.id_length}-byte image ID field, which "
            "has no place in the document and will not be saved"
        )
    palette, palette_alphas, at = _read_colour_map(data, header, at, warnings)

    count = header.width * header.height
    unit = header.pixel_bytes
    if header.rle:
        raw = _decode_rle(data, at, count, unit, warnings)
    else:
        raw = _read_pixels(data, at, count, unit, warnings)

    if header.colour_mapped:
        pixels = np.ascontiguousarray(raw.reshape(header.height, header.width))
        bit_depth, normalized = 8, False
    elif header.greyscale:
        pixels = _decode_greyscale(raw, header, warnings)
        bit_depth = 32 if header.pixel_depth == 16 else 24
        normalized = True
        warnings.append(
            "this TGA is greyscale; it was widened to full colour, and saving "
            f"writes {bit_depth}-bit"
        )
    else:
        pixels = _decode_truecolour(raw, header, warnings)
        if header.pixel_depth in (15, 16):
            # No 15 or 16bpp output exists, so keeping either here would name a
            # state `encode` refuses. It widens to whichever shape holds what
            # was read.
            bit_depth = 32 if (pixels[:, :, 3] != 255).any() else 24
            normalized = True
            warnings.append(
                f"this TGA is {header.pixel_depth} bits per pixel; its channels "
                "were widened to 8 bits each, and saving writes "
                f"{bit_depth}-bit"
            )
        else:
            bit_depth, normalized = header.pixel_depth, False

    if not header.top_down:
        pixels = pixels[::-1]
    if header.right_to_left:
        pixels = pixels[:, ::-1]
    pixels = np.ascontiguousarray(pixels)

    if palette is not None and pixels.size:
        # An index past the end of a short colour map. Padding keeps the indices
        # authoritative; remapping them into range is the requantisation this
        # program refuses everywhere else.
        entries = len(palette) // 3
        largest = int(pixels.max())
        if largest >= entries:
            palette = palette + bytes(3 * (largest + 1 - entries))
            if palette_alphas is not None:
                palette_alphas = palette_alphas + bytes(
                    [255] * (largest + 1 - entries)
                )
            warnings.append(SHORT_MAP_WARNING.format(largest=largest, entries=entries))

    return TgaImage(
        width=header.width,
        height=header.height,
        bit_depth=bit_depth,
        pixels=pixels,
        palette=palette,
        palette_alphas=palette_alphas,
        normalized=normalized,
        warnings=warnings,
    )


# ----------------------------------------------------------------------
# encode
# ----------------------------------------------------------------------


def _pack_rows(pixels: np.ndarray, bit_depth: int) -> bytes:
    """Pack a top-down array into the bottom-up rows `encode` writes. TGA rows
    carry no padding at all, unlike BMP's 4-byte alignment."""
    if bit_depth == 8:
        body = pixels
    elif bit_depth == 24:
        body = pixels[:, :, 2::-1]
    else:
        body = pixels[:, :, [2, 1, 0, 3]]
    return np.ascontiguousarray(body[::-1]).tobytes()


def encode(img: TgaImage) -> bytes:
    """Write a `TgaImage` out as uncompressed TGA bytes.

    Uncompressed and bottom-up, always, the same two choices `bmp_codec.encode`
    makes: RLE would only ever shrink a file this program had already decided
    to write, and a bottom-up origin is what every reader handles without
    qualification.
    """
    if img.bit_depth not in WRITABLE_DEPTHS:
        raise TgaError(
            f"this program writes {', '.join(str(d) for d in WRITABLE_DEPTHS)}"
            f"-bit TGAs, not {img.bit_depth}-bit"
        )
    indexed = img.bit_depth == 8
    pixels = np.ascontiguousarray(img.pixels, dtype=np.uint8)

    if indexed:
        if img.palette is None:
            raise TgaError("an 8-bit TGA needs a colour map")
        if pixels.ndim != 2:
            raise TgaError(f"an 8-bit TGA needs (h,w) indices, got {pixels.shape}")
        entries = len(img.palette) // 3
        if entries > 256:
            raise TgaError(
                f"{entries} colour map entries do not fit the 8-bit indices this "
                "program writes (limit 256)"
            )
        if img.palette_alphas is not None:
            # Refused rather than dropped here: the Document bridge is where a
            # loss becomes a sentence the user reads before the save happens.
            raise TgaError(
                "this program writes 24-bit colour maps, which have no alpha; "
                "drop the palette alpha before encoding"
            )
    elif pixels.ndim != 3 or pixels.shape[2] != 4:
        raise TgaError(
            f"a {img.bit_depth}-bit TGA needs (h,w,4) RGBA, got {pixels.shape}"
        )

    if pixels.shape[0] != img.height or pixels.shape[1] != img.width:
        raise TgaError(
            f"pixels are {pixels.shape[1]}x{pixels.shape[0]} but the image "
            f"declares {img.width}x{img.height}"
        )
    if not 0 < img.width <= 0xFFFF or not 0 < img.height <= 0xFFFF:
        raise TgaError(
            f"a TGA is at most 65535 pixels each way, not {img.width}x{img.height}"
        )

    if indexed:
        rgb = np.frombuffer(img.palette, dtype=np.uint8).reshape(-1, 3)
        # The map's own length, never padded to 256: a 5-entry map stays 5
        # entries, the same rule `bmp_codec` follows for `biClrUsed`.
        table = np.ascontiguousarray(rgb[:, ::-1]).tobytes()
        header = HEADER.pack(
            0,
            1,
            TYPE_COLOURMAP,
            0,
            rgb.shape[0],
            WRITTEN_MAP_ENTRY_SIZE,
            0,
            0,
            img.width,
            img.height,
            8,
            0,
        )
    else:
        table = b""
        # The attribute-bit count is the declaration that makes the alpha this
        # program writes survive being read back by something else.
        descriptor = 8 if img.bit_depth == 32 else 0
        header = HEADER.pack(
            0,
            0,
            TYPE_TRUECOLOUR,
            0,
            0,
            0,
            0,
            0,
            img.width,
            img.height,
            img.bit_depth,
            descriptor,
        )

    body = _pack_rows(pixels, img.bit_depth)
    footer = FOOTER.pack(0, 0, FOOTER_SIGNATURE)
    return header + table + body + footer
