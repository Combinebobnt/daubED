"""DDS (DirectDraw Surface) decoding: bytes to a `DdsImage`. Read only.

**This program reads DDS and never writes it.** Some ZDoom-family source ports
accept DDS directly for hi-res texture replacement and it is the interchange
format of most modern game asset pipelines, so importing one is worth doing;
writing one would mean choosing a block compressor on the user's behalf, which
is exactly the silent rewrite this program exists to prevent.

**The header is parsed here, and only the pixels are Pillow's.** Same division
as `png_codec.py`'s lazy fallback, and for three measured reasons rather than
on principle (all against Pillow 12.3.0):

- A cubemap decodes silently as face +X: no error, no warning, a
  correct-looking image, five faces gone. A volume texture, a DX10 array
  texture, a 1D texture and BC6H (HDR) all decode silently the same way. A
  wrong answer that looks right is worse than a refusal.
- The refusals that do happen carry no name: `NotImplementedError:
  Unimplemented pixel format 844388420` for DXT2, and `Unknown pixel format
  flags 2` for an alpha-only file. Neither is something a user can act on.
- Mip count, source pixel format and sRGB tagging are facts the document
  should carry as warnings, and Pillow discards or buries all three.

So `_parse_header` decides accept-or-refuse over the 124-byte header and the
optional 20-byte DX10 header, and only an accepted file reaches Pillow.

**Top mip only.** A mip chain is the same picture at smaller sizes, so
dropping it is a reportable loss; the count is named in a warning. Cubemaps,
arrays and volumes are refused instead, because returning one of six faces is
not a lossy answer but a wrong one.

**The read matrix is what was measured to work, not what the format allows.**
Pillow implements none of the sRGB block formats except BC7 (`BC1_UNORM_SRGB`
and friends raise), and none of the `B8G8R8A8` DX10 family, so those are
refused by name here rather than reaching Pillow to fail namelessly.
"""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass, field

import numpy as np

MAGIC = b"DDS "
HEADER_SIZE = 124
DX10_HEADER_SIZE = 20

#: ddspf.dwFlags.
DDPF_ALPHAPIXELS = 0x1
DDPF_ALPHA = 0x2
DDPF_FOURCC = 0x4
DDPF_PALETTEINDEXED8 = 0x20
DDPF_RGB = 0x40
DDPF_YUV = 0x200
DDPF_LUMINANCE = 0x20000
DDPF_BUMPDUDV = 0x80000

#: dwCaps2, and the DX10 header's own equivalents.
DDSCAPS2_CUBEMAP = 0x200
DDSCAPS2_VOLUME = 0x200000
DX10_MISC_TEXTURECUBE = 0x4
RESOURCE_DIMENSION_TEXTURE1D = 2
RESOURCE_DIMENSION_TEXTURE3D = 4

#: Legacy fourCCs this program reads, mapped to the block-compression family
#: named in the warning. ATI1/ATI2 are the older spelling of BC4U/BC5U.
READABLE_FOURCCS = {
    b"DXT1": "DXT1",
    b"DXT3": "DXT3",
    b"DXT5": "DXT5",
    b"ATI1": "BC4",
    b"BC4U": "BC4",
    b"ATI2": "BC5",
    b"BC5U": "BC5",
    b"BC5S": "BC5S",
}

#: Refused rather than un-premultiplied: dividing by alpha is lossy and
#: unrecoverable wherever alpha is low.
PREMULTIPLIED_FOURCCS = (b"DXT2", b"DXT4")

#: A fourCC field holding a small integer is a D3DFMT enum rather than four
#: characters. 36 is A16B16G16R16; 110 to 117 are the signed-16-bit and
#: floating-point family. None has an 8-bit-per-channel meaning to import.
LEGACY_NUMERIC_FOURCCS = frozenset({36, *range(110, 118)})

#: dxgiFormat -> its name, for every DX10 format measured to decode here.
#: `BC1_UNORM_SRGB`, `BC2_UNORM_SRGB`, `BC3_UNORM_SRGB` and `BC4_SNORM` are
#: deliberately absent: Pillow raises on all four, so they fall through to the
#: unsupported-format refusal below with their own name attached.
READABLE_DXGI = {
    27: "R8G8B8A8_TYPELESS",
    28: "R8G8B8A8_UNORM",
    29: "R8G8B8A8_UNORM_SRGB",
    70: "BC1_TYPELESS",
    71: "BC1_UNORM",
    73: "BC2_TYPELESS",
    74: "BC2_UNORM",
    76: "BC3_TYPELESS",
    77: "BC3_UNORM",
    79: "BC4_TYPELESS",
    80: "BC4_UNORM",
    82: "BC5_TYPELESS",
    83: "BC5_UNORM",
    84: "BC5_SNORM",
    97: "BC7_TYPELESS",
    98: "BC7_UNORM",
    99: "BC7_UNORM_SRGB",
}

#: The block-compression family each readable DX10 format belongs to, or
#: absent for the uncompressed ones.
DXGI_COMPRESSION = {
    70: "BC1",
    71: "BC1",
    73: "BC2",
    74: "BC2",
    76: "BC3",
    77: "BC3",
    79: "BC4",
    80: "BC4",
    82: "BC5",
    83: "BC5",
    84: "BC5",
    97: "BC7",
    98: "BC7",
    99: "BC7",
}

#: Tagged sRGB and read anyway. A gamma tag is reportable where an HDR range
#: is not, and sRGB-tagged BC7 is a large share of modern game textures.
SRGB_DXGI = frozenset({29, 99})

#: HDR. Refused: this program has no HDR representation, so Pillow's 8-bit
#: output would be an unspecified tonemap, which is neither the file's content
#: nor anything the user chose.
BC6H_DXGI = frozenset({94, 95, 96})

#: Measured unimplemented by Pillow, every one of them. Uncompressed DDS in
#: the wild overwhelmingly takes the legacy `DDPF_RGB` path instead, which is
#: fully covered, so this is refused by name rather than given a second pixel
#: path of its own.
BGRA_DXGI = frozenset({87, 88, 90, 91, 92, 93})

#: One channel widened to grey, and two widened with a blue channel Pillow
#: fills in. Named in a warning because the extra channels are invented.
SINGLE_CHANNEL = frozenset({"BC4"})
TWO_CHANNEL = frozenset({"BC5", "BC5S"})

#: The four `DDPF_RGB` bit counts measured working, and the two of them whose
#: channels have to be widened to reach 8 bits each.
READABLE_RGB_BIT_COUNTS = (8, 16, 24, 32)
NARROW_RGB_BIT_COUNTS = (8, 16)

#: `(bit_count, r, g, b, a)` -> the name the format is usually called by. Only
#: for the warning text: the masks themselves are what Pillow decodes from, so
#: an unlisted mask set still reads, under a plainer name.
RGB_FORMAT_NAMES = {
    (32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000): "A8R8G8B8",
    (32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0x00000000): "X8R8G8B8",
    (32, 0x000000FF, 0x0000FF00, 0x00FF0000, 0xFF000000): "A8B8G8R8",
    (32, 0x000000FF, 0x0000FF00, 0x00FF0000, 0x00000000): "X8B8G8R8",
    (24, 0x00FF0000, 0x0000FF00, 0x000000FF, 0x00000000): "R8G8B8",
    (16, 0x0000F800, 0x000007E0, 0x0000001F, 0x00000000): "R5G6B5",
    (16, 0x00007C00, 0x000003E0, 0x0000001F, 0x00008000): "A1R5G5B5",
    (16, 0x00007C00, 0x000003E0, 0x0000001F, 0x00000000): "X1R5G5B5",
    (16, 0x00000F00, 0x000000F0, 0x0000000F, 0x0000F000): "A4R4G4B4",
    (16, 0x00000F00, 0x000000F0, 0x0000000F, 0x00000000): "X4R4G4B4",
    (8, 0x000000E0, 0x0000001C, 0x00000003, 0x00000000): "R3G3B2",
}

#: The same pre-allocation guard `bmp_codec` carries, for the same reason:
#: width and height come from a header a hostile file controls.
MAX_PIXELS = 1 << 28

#: Warned about and carried on with, never refused. Each names the format so
#: the sentence says what happened to this file rather than what the format
#: is capable of.
MIP_WARNING = (
    "this file has {count} mip levels, and only the full-size top level was "
    "imported"
)
COMPRESSED_WARNING = (
    "the pixels in this file were produced by {format} block compression, so "
    "they are the compressor's output rather than an original image"
)
SRGB_WARNING = (
    "this file is tagged sRGB, and daubED does not apply gamma, so the "
    "colours are the stored values"
)
SINGLE_CHANNEL_WARNING = (
    "{format} holds one channel, so this image was widened to grey with full "
    "alpha"
)
TWO_CHANNEL_WARNING = (
    "{format} holds two channels, so this image was widened with a third "
    "channel and full alpha that the file does not contain"
)
WIDENED_WARNING = (
    "this file stores {bits} bits per pixel, so its colour channels were "
    "widened to 8 bits each"
)

#: The header's three blocks and their file offsets, past the 4-byte magic:
#: seven dwords, 44 reserved bytes, the 32-byte pixel format block, then the
#: caps block. Offsets are named rather than added up at each call site.
_HEADER = struct.Struct("<7I")
_PIXEL_FORMAT = struct.Struct("<2I4s5I")
_CAPS = struct.Struct("<5I")
_DX10 = struct.Struct("<5I")
_HEADER_AT = 4
_PIXEL_FORMAT_AT = 76
_CAPS_AT = 108


class DdsError(Exception):
    """A DDS this program will not read, with the reason named."""


@dataclass
class DdsImage:
    """One decoded surface: the file's top mip level and nothing else."""

    width: int
    height: int
    #: `(h, w)` uint8 indices for a palettised file, `(h, w, 4)` straight
    #: (non-premultiplied) RGBA for every other one.
    pixels: np.ndarray
    #: 768 packed RGB triples and 256 alpha bytes, both `None` unless the
    #: source was `DDPF_PALETTEINDEXED8`.
    palette: bytes | None = None
    palette_alphas: bytes | None = None
    #: What the file called its pixels, for the warning text: "A8R8G8B8",
    #: "DXT5", "BC7_UNORM", "P8", "L8".
    pixel_format: str = ""
    mip_count: int = 1
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _Header:
    width: int
    height: int
    mip_count: int
    pixel_format: str
    indexed: bool
    warnings: tuple[str, ...]


def _fourcc_name(fourcc: bytes) -> str:
    """The four characters when they are printable, the integer otherwise.
    A fourCC field holding 116 is a D3DFMT enum, and printing it as bytes
    gives a user four control characters to look up."""
    if all(0x20 <= byte < 0x7F for byte in fourcc):
        return fourcc.decode("ascii")
    return str(struct.unpack("<I", fourcc)[0])


def _rgb_format_name(bit_count: int, masks: tuple[int, int, int, int]) -> str:
    name = RGB_FORMAT_NAMES.get((bit_count, *masks))
    if name is not None:
        return name
    return f"{bit_count}-bit RGB" + ("A" if masks[3] else "")


def _parse_header(data: bytes) -> _Header:
    """Accept or refuse, before a single pixel is decoded.

    Ordered so the structural refusals (cubemap, volume, array) come before
    the pixel-format ones: a cubemap in a format this program reads is still
    six faces, and naming the pixel format first would answer the wrong
    question.
    """
    if len(data) < _HEADER_AT + HEADER_SIZE or data[:4] != MAGIC:
        raise DdsError("this file does not start with a DDS header")
    (size, _flags, height, width, _pitch, depth, mip_count) = _HEADER.unpack_from(
        data, _HEADER_AT
    )
    if size != HEADER_SIZE:
        raise DdsError(
            f"this DDS header declares a size of {size} bytes rather than "
            f"{HEADER_SIZE}, so it is not a DDS this program can read"
        )
    if width < 1 or height < 1:
        raise DdsError(f"this DDS declares an empty image ({width}x{height})")
    if width * height > MAX_PIXELS:
        raise DdsError(
            f"this DDS declares {width}x{height}, which is more pixels than "
            f"the {MAX_PIXELS} this program will allocate for one image"
        )

    pf_size, pf_flags, fourcc, bit_count, r, g, b, a = _PIXEL_FORMAT.unpack_from(
        data, _PIXEL_FORMAT_AT
    )
    _caps, caps2, _caps3, _caps4, _reserved = _CAPS.unpack_from(data, _CAPS_AT)
    if pf_size != 32:
        raise DdsError(
            f"this DDS declares a {pf_size}-byte pixel format block rather "
            f"than 32, so it is not a DDS this program can read"
        )
    masks = (r, g, b, a if pf_flags & DDPF_ALPHAPIXELS else 0)

    dxgi_format: int | None = None
    misc_flag = 0
    array_size = 1
    dimension = 0
    if pf_flags & DDPF_FOURCC and fourcc == b"DX10":
        start = _HEADER_AT + HEADER_SIZE
        if len(data) < start + DX10_HEADER_SIZE:
            raise DdsError(
                "this DDS claims a DX10 header that the file is too short to "
                "contain"
            )
        dxgi_format, dimension, misc_flag, array_size, _misc2 = _DX10.unpack_from(
            data, start
        )

    if caps2 & DDSCAPS2_CUBEMAP or misc_flag & DX10_MISC_TEXTURECUBE:
        raise DdsError(
            "this is a cubemap DDS (6 faces), which this program does not "
            "read: importing one face of six would be a wrong answer rather "
            "than a lossy one"
        )
    if caps2 & DDSCAPS2_VOLUME or depth > 1 or dimension == RESOURCE_DIMENSION_TEXTURE3D:
        raise DdsError(
            f"this is a volume DDS ({width}x{height}x{max(depth, 1)}), which "
            f"this program does not read"
        )
    if array_size > 1:
        raise DdsError(
            f"this is a DX10 array DDS ({array_size} textures), which this "
            f"program does not read"
        )
    if dimension == RESOURCE_DIMENSION_TEXTURE1D:
        raise DdsError(
            "this is a DX10 1D texture, which this program does not read"
        )

    warnings: list[str] = []
    if mip_count > 1:
        warnings.append(MIP_WARNING.format(count=mip_count))

    if pf_flags & DDPF_BUMPDUDV:
        raise DdsError(
            "this DDS holds a bump/normal displacement map (DDPF_BUMPDUDV) "
            "rather than colour, which this program does not read"
        )
    if pf_flags & DDPF_YUV:
        raise DdsError(
            "this DDS holds YUV data rather than colour, which this program "
            "does not read"
        )
    readable_flags = DDPF_RGB | DDPF_LUMINANCE | DDPF_PALETTEINDEXED8 | DDPF_FOURCC
    if pf_flags & DDPF_ALPHA and not pf_flags & readable_flags:
        raise DdsError(
            "this DDS holds an alpha channel and no colour (DDPF_ALPHA), "
            "which this program does not read"
        )

    # The branch order mirrors Pillow's own, so the format named in a warning
    # is the one it will actually decode from.
    if pf_flags & DDPF_RGB:
        if bit_count not in READABLE_RGB_BIT_COUNTS:
            raise DdsError(
                f"this DDS stores {bit_count} bits per pixel, and this "
                f"program reads "
                f"{', '.join(str(n) for n in READABLE_RGB_BIT_COUNTS)}"
            )
        if bit_count in NARROW_RGB_BIT_COUNTS:
            warnings.append(WIDENED_WARNING.format(bits=bit_count))
        return _Header(
            width, height, mip_count, _rgb_format_name(bit_count, masks), False,
            tuple(warnings),
        )

    if pf_flags & DDPF_LUMINANCE:
        if bit_count == 8:
            name = "L8"
        elif bit_count == 16 and pf_flags & DDPF_ALPHAPIXELS:
            name = "L8A8"
        else:
            raise DdsError(
                f"this DDS stores {bit_count}-bit luminance, and this program "
                f"reads 8-bit (L8) and 16-bit with alpha (L8A8)"
            )
        warnings.append(SINGLE_CHANNEL_WARNING.format(format=name))
        return _Header(width, height, mip_count, name, False, tuple(warnings))

    if pf_flags & DDPF_PALETTEINDEXED8:
        return _Header(width, height, mip_count, "P8", True, tuple(warnings))

    if not pf_flags & DDPF_FOURCC:
        raise DdsError(
            f"this DDS declares pixel format flags {pf_flags:#x}, which name "
            f"no colour layout this program reads"
        )

    if fourcc in PREMULTIPLIED_FOURCCS:
        raise DdsError(
            f"this is a {fourcc.decode('ascii')} DDS, whose colours are "
            f"premultiplied by alpha; this program does not read one, because "
            f"dividing that back out is lossy wherever alpha is low"
        )
    numeric = struct.unpack("<I", fourcc)[0]
    if numeric in LEGACY_NUMERIC_FOURCCS:
        raise DdsError(
            f"this DDS holds a high-precision or floating-point format "
            f"(D3DFMT {numeric}), which this program does not read"
        )

    if fourcc == b"DX10":
        assert dxgi_format is not None
        if dxgi_format in BC6H_DXGI:
            raise DdsError(
                "this is an HDR (BC6H) DDS, which this program does not read: "
                "it has no HDR representation, so the colours it imported "
                "would be an unspecified tonemap rather than the file"
            )
        if dxgi_format in BGRA_DXGI:
            raise DdsError(
                f"this DDS holds a DX10 B8G8R8A8-family format "
                f"(dxgiFormat {dxgi_format}), which this program does not read"
            )
        if dxgi_format not in READABLE_DXGI:
            raise DdsError(
                f"this DDS holds dxgiFormat {dxgi_format}, which this program "
                f"does not read"
            )
        name = READABLE_DXGI[dxgi_format]
        compression = DXGI_COMPRESSION.get(dxgi_format)
        if dxgi_format in SRGB_DXGI:
            warnings.append(SRGB_WARNING)
    elif fourcc in READABLE_FOURCCS:
        name = fourcc.decode("ascii")
        compression = READABLE_FOURCCS[fourcc]
    else:
        raise DdsError(
            f"this DDS holds a {_fourcc_name(fourcc)} surface, which this "
            f"program does not read"
        )

    if compression is not None:
        warnings.append(COMPRESSED_WARNING.format(format=compression))
        if compression in SINGLE_CHANNEL:
            warnings.append(SINGLE_CHANNEL_WARNING.format(format=compression))
        elif compression in TWO_CHANNEL:
            warnings.append(TWO_CHANNEL_WARNING.format(format=compression))
    return _Header(width, height, mip_count, name, False, tuple(warnings))


def _split_palette(entries: list[int]) -> tuple[bytes, bytes]:
    """Pillow's RGBA palette, split into the two blocks `Palette.from_rgb_bytes`
    takes. A flat `[:768]` slice would take the first 192 entries whole."""
    rgb = bytes(value for n, value in enumerate(entries) if n % 4 != 3)
    return rgb, bytes(entries[3::4])


def decode(data: bytes) -> DdsImage:
    """Read a DDS file's top mip level, or raise `DdsError` naming why not.

    Pillow is imported here rather than at module scope, the same way
    `png_codec` imports it for its own fallback: nothing else in `io/` needs
    it at import time, and the header refusals above run without it.
    """
    header = _parse_header(data)

    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            if header.indexed:
                pixels = np.array(img, dtype=np.uint8)
                entries = img.getpalette("RGBA")
                if not entries:
                    raise DdsError(
                        "this DDS says it is palettised but carries no palette"
                    )
                rgb, alphas = _split_palette(entries)
            else:
                pixels = np.array(img.convert("RGBA"), dtype=np.uint8)
                rgb = alphas = None
    except DdsError:
        raise
    except Exception as exc:
        raise DdsError(
            f"this DDS names a {header.pixel_format} surface its pixel data "
            f"could not be read as ({type(exc).__name__}: {exc})"
        ) from exc

    if pixels.shape[:2] != (header.height, header.width):
        raise DdsError(
            f"this DDS declares {header.width}x{header.height} and decoded to "
            f"{pixels.shape[1]}x{pixels.shape[0]}"
        )

    return DdsImage(
        width=header.width,
        height=header.height,
        pixels=np.ascontiguousarray(pixels),
        palette=rgb,
        palette_alphas=alphas,
        pixel_format=header.pixel_format,
        mip_count=max(header.mip_count, 1),
        warnings=list(header.warnings),
    )
