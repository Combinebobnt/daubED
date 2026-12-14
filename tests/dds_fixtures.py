"""Shared DDS fixture builders for the codec test suite.

Not a test module itself. Everything here writes the 128-byte header (and the
optional 20-byte DX10 header) field by field from `struct`, independent of
`daubed.io.dds_codec`'s own parser, so the refusal tests are not checking the
parser against constants the parser itself supplied. Same reason
`tests/tga_fixtures.py` and `tests/bmp_fixtures.py` exist.

**One builder with a valid default for every field**, so a refusal fixture can
differ from a file that loads in exactly the field under test and nothing
else. "It raised" is not "it raised for the named reason": a refusal test
passes just as green when the file was malformed some other way, so each
refusal case here has a counterpart that flips only the field back.

There is no encoder to be independent *of*: this program never writes DDS.
The block-compressed bodies below are therefore hand-packed, with endpoints
and index words chosen so the decoded colours are arithmetic rather than
whatever a compressor happened to pick.
"""

from __future__ import annotations

import struct

MAGIC = b"DDS "

DDPF_ALPHAPIXELS = 0x1
DDPF_ALPHA = 0x2
DDPF_FOURCC = 0x4
DDPF_PALETTEINDEXED8 = 0x20
DDPF_RGB = 0x40
DDPF_YUV = 0x200
DDPF_LUMINANCE = 0x20000
DDPF_BUMPDUDV = 0x80000

DDSCAPS_TEXTURE = 0x1000
DDSCAPS_COMPLEX = 0x8
DDSCAPS_MIPMAP = 0x400000

#: The cubemap bit plus the six face bits a real writer sets alongside it.
DDSCAPS2_CUBEMAP = 0x200
DDSCAPS2_ALL_FACES = 0xFC00
DDSCAPS2_VOLUME = 0x200000

#: DDSD_CAPS | HEIGHT | WIDTH | PITCH | PIXELFORMAT, the set an uncompressed
#: writer sets, plus MIPMAPCOUNT where there is a chain.
FLAGS_TEXTURE = 0x0000100F
DDSD_MIPMAPCOUNT = 0x20000

#: A8R8G8B8, which is what the ordinary uncompressed DDS in the wild is.
A8R8G8B8_MASKS = (0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000)

RESOURCE_DIMENSION_TEXTURE1D = 2
RESOURCE_DIMENSION_TEXTURE2D = 3
RESOURCE_DIMENSION_TEXTURE3D = 4
DX10_MISC_TEXTURECUBE = 0x4


def dds(
    width: int = 4,
    height: int = 4,
    *,
    header_size: int = 124,
    flags: int = FLAGS_TEXTURE,
    pitch: int = 0,
    depth: int = 0,
    mip_count: int = 0,
    pf_size: int = 32,
    pf_flags: int = DDPF_RGB | DDPF_ALPHAPIXELS,
    fourcc: bytes = b"\0\0\0\0",
    bit_count: int = 32,
    masks: tuple[int, int, int, int] = A8R8G8B8_MASKS,
    caps: int = DDSCAPS_TEXTURE,
    caps2: int = 0,
    dx10: tuple[int, int, int, int, int] | None = None,
    palette: bytes = b"",
    body: bytes | None = None,
) -> bytes:
    """A DDS file, every field defaulting to one that loads.

    `dx10` is `(dxgiFormat, resourceDimension, miscFlag, arraySize,
    miscFlags2)`, written only when given. `body` defaults to a solid
    `width * height` A8R8G8B8 surface, so a caller changing one header field
    changes only that field.
    """
    if body is None:
        body = bgra(width, height)
    out = bytearray(MAGIC)
    out += struct.pack(
        "<7I", header_size, flags, height, width, pitch, depth, mip_count
    )
    out += bytes(44)  # dwReserved1[11]
    out += struct.pack("<2I", pf_size, pf_flags)
    out += fourcc
    out += struct.pack("<5I", bit_count, *masks)
    out += struct.pack("<5I", caps, caps2, 0, 0, 0)
    if dx10 is not None:
        out += struct.pack("<5I", *dx10)
    out += palette
    out += body
    return bytes(out)


def bgra(
    width: int = 4, height: int = 4, colour: tuple[int, int, int, int] = (200, 100, 50, 255)
) -> bytes:
    """A solid A8R8G8B8 surface. The masks put blue lowest, so the bytes go
    B, G, R, A in file order while the argument reads R, G, B, A."""
    r, g, b, a = colour
    return bytes((b, g, r, a)) * (width * height)


def palette_rgba(transparent_index: int = 5) -> bytes:
    """A 1024-byte D3D8 palette, one distinct colour per entry.

    The transparent entry is deliberately not index 0: every other indexed
    fixture in this suite puts it there, which makes a blank `np.zeros` layer
    accidentally correct and hides the exact bug of painting index 0 over
    everything.
    """
    out = bytearray()
    for n in range(256):
        alpha = 0 if n == transparent_index else 255
        out += bytes((n, (255 - n) % 256, (n * 7) % 256, alpha))
    return bytes(out)


def bc1_block(
    colour_0: int = 0xF800, colour_1: int = 0x001F, rows: tuple[int, ...] = (0, 1, 2, 3)
) -> bytes:
    """One 8-byte BC1 block: two RGB565 endpoints then 16 two-bit indices.

    `rows` gives one index for each of the four rows, so the decoded colours
    are checkable by hand: with `colour_0 > colour_1` the block is in
    four-colour mode, where index 2 is `(2*c0 + c1) / 3` and index 3 is
    `(c0 + 2*c1) / 3`.
    """
    packed = bytes(index * 0b01010101 for index in rows)
    return struct.pack("<HH", colour_0, colour_1) + packed


def bc4_block(red_0: int = 255, red_1: int = 0, indices: int = 0) -> bytes:
    """One 8-byte BC4 block: two endpoints then 16 three-bit indices packed
    into six bytes. `indices` is the whole 48-bit field, so 0 selects `red_0`
    for every texel."""
    return bytes((red_0, red_1)) + indices.to_bytes(6, "little")


def mip_chain(top: int = 8, colour: tuple[int, int, int, int] = (77, 0, 0, 255)) -> bytes:
    """A full A8R8G8B8 mip chain from `top` down to 1x1, each level a
    different colour so importing the wrong one is visible rather than
    merely the wrong size."""
    out = bytearray()
    side = top
    shade = colour
    while side >= 1:
        out += bgra(side, side, shade)
        shade = (max(shade[0] - 20, 0), shade[1], shade[2], shade[3])
        side //= 2
    return bytes(out)
