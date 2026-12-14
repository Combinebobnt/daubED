"""What `dds_codec.decode` accepts, what it refuses, and what it warns about.

**Every refusal case here is paired with a file that differs from it in
exactly the field under test and loads.** A refusal test goes green just as
readily when the fixture was malformed some other way, so `pytest.raises` on
its own would pin almost nothing: the pairing is what makes "it raised" mean
"it raised for the named reason". The message fragment asserted alongside is
the second half of that.

The refusals matter more here than in any other codec in this program because
the wrong implementation of most of them returns a correct-*looking* image:
measured against Pillow 12.3.0, a cubemap, a volume texture, a DX10 array, a
1D texture and an HDR BC6H file all decode silently, and a cubemap gives back
face +X with five faces gone and nothing said.
"""

from __future__ import annotations

import io
import struct

import numpy as np
import pytest

from daubed.io import dds_codec
from daubed.io.dds_codec import DdsError, decode
from tests.dds_fixtures import (
    A8R8G8B8_MASKS,
    DDPF_ALPHA,
    DDPF_ALPHAPIXELS,
    DDPF_BUMPDUDV,
    DDPF_FOURCC,
    DDPF_LUMINANCE,
    DDPF_PALETTEINDEXED8,
    DDPF_RGB,
    DDPF_YUV,
    DDSCAPS2_ALL_FACES,
    DDSCAPS2_CUBEMAP,
    DDSCAPS2_VOLUME,
    DDSCAPS_COMPLEX,
    DDSCAPS_MIPMAP,
    DDSCAPS_TEXTURE,
    DDSD_MIPMAPCOUNT,
    FLAGS_TEXTURE,
    RESOURCE_DIMENSION_TEXTURE1D,
    RESOURCE_DIMENSION_TEXTURE2D,
    RESOURCE_DIMENSION_TEXTURE3D,
    bc1_block,
    bc4_block,
    bgra,
    dds,
    mip_chain,
    palette_rgba,
)

#: A DX10 header for a plain uncompressed 2D texture, which every DX10 case
#: below varies one field of.
DX10_RGBA = (28, RESOURCE_DIMENSION_TEXTURE2D, 0, 1, 0)
#: DX10 BC7_UNORM, the compressed counterpart, one 16-byte block.
DX10_BC7 = (98, RESOURCE_DIMENSION_TEXTURE2D, 0, 1, 0)

SIX_FACES = bgra() * 6
ONE_BLOCK = bytes(16)
FOUR_BY_FOUR_RGBA = bytes(64)

#: `(label, refused kwargs, kwargs that differ only in the field under test
#: and load, the fragment the message must name)`.
REFUSALS = [
    (
        "legacy cubemap",
        dict(caps=DDSCAPS_TEXTURE | DDSCAPS_COMPLEX,
             caps2=DDSCAPS2_CUBEMAP | DDSCAPS2_ALL_FACES, body=SIX_FACES),
        dict(caps=DDSCAPS_TEXTURE | DDSCAPS_COMPLEX, caps2=0, body=SIX_FACES),
        "cubemap",
    ),
    (
        "dx10 cubemap",
        dict(pf_flags=DDPF_FOURCC, fourcc=b"DX10", bit_count=0,
             dx10=(28, RESOURCE_DIMENSION_TEXTURE2D, 4, 1, 0), body=SIX_FACES),
        dict(pf_flags=DDPF_FOURCC, fourcc=b"DX10", bit_count=0,
             dx10=DX10_RGBA, body=SIX_FACES),
        "cubemap",
    ),
    (
        "volume by caps2",
        dict(caps2=DDSCAPS2_VOLUME),
        dict(caps2=0),
        "volume",
    ),
    (
        "volume by depth",
        dict(depth=2, body=bgra() * 2),
        dict(depth=1, body=bgra() * 2),
        "volume",
    ),
    (
        "dx10 volume",
        dict(pf_flags=DDPF_FOURCC, fourcc=b"DX10", bit_count=0,
             dx10=(28, RESOURCE_DIMENSION_TEXTURE3D, 0, 1, 0),
             body=FOUR_BY_FOUR_RGBA),
        dict(pf_flags=DDPF_FOURCC, fourcc=b"DX10", bit_count=0,
             dx10=DX10_RGBA, body=FOUR_BY_FOUR_RGBA),
        "volume",
    ),
    (
        "dx10 array",
        dict(pf_flags=DDPF_FOURCC, fourcc=b"DX10", bit_count=0,
             dx10=(28, RESOURCE_DIMENSION_TEXTURE2D, 0, 3, 0),
             body=FOUR_BY_FOUR_RGBA * 3),
        dict(pf_flags=DDPF_FOURCC, fourcc=b"DX10", bit_count=0,
             dx10=DX10_RGBA, body=FOUR_BY_FOUR_RGBA * 3),
        "array",
    ),
    (
        "dx10 1d texture",
        dict(pf_flags=DDPF_FOURCC, fourcc=b"DX10", bit_count=0,
             dx10=(28, RESOURCE_DIMENSION_TEXTURE1D, 0, 1, 0),
             body=FOUR_BY_FOUR_RGBA),
        dict(pf_flags=DDPF_FOURCC, fourcc=b"DX10", bit_count=0,
             dx10=DX10_RGBA, body=FOUR_BY_FOUR_RGBA),
        "1D texture",
    ),
    (
        "bc6h",
        dict(pf_flags=DDPF_FOURCC, fourcc=b"DX10", bit_count=0,
             dx10=(95, RESOURCE_DIMENSION_TEXTURE2D, 0, 1, 0), body=ONE_BLOCK),
        dict(pf_flags=DDPF_FOURCC, fourcc=b"DX10", bit_count=0,
             dx10=DX10_BC7, body=ONE_BLOCK),
        "BC6H",
    ),
    (
        "dx10 bgra family",
        dict(pf_flags=DDPF_FOURCC, fourcc=b"DX10", bit_count=0,
             dx10=(87, RESOURCE_DIMENSION_TEXTURE2D, 0, 1, 0),
             body=FOUR_BY_FOUR_RGBA),
        dict(pf_flags=DDPF_FOURCC, fourcc=b"DX10", bit_count=0,
             dx10=DX10_RGBA, body=FOUR_BY_FOUR_RGBA),
        "B8G8R8A8",
    ),
    (
        "dx10 srgb block format pillow lacks",
        dict(pf_flags=DDPF_FOURCC, fourcc=b"DX10", bit_count=0,
             dx10=(72, RESOURCE_DIMENSION_TEXTURE2D, 0, 1, 0), body=ONE_BLOCK),
        dict(pf_flags=DDPF_FOURCC, fourcc=b"DX10", bit_count=0,
             dx10=(71, RESOURCE_DIMENSION_TEXTURE2D, 0, 1, 0), body=ONE_BLOCK),
        "dxgiFormat 72",
    ),
    (
        "dxt2 premultiplied",
        dict(pf_flags=DDPF_FOURCC, fourcc=b"DXT2", bit_count=0, body=ONE_BLOCK),
        dict(pf_flags=DDPF_FOURCC, fourcc=b"DXT3", bit_count=0, body=ONE_BLOCK),
        "premultiplied",
    ),
    (
        "dxt4 premultiplied",
        dict(pf_flags=DDPF_FOURCC, fourcc=b"DXT4", bit_count=0, body=ONE_BLOCK),
        dict(pf_flags=DDPF_FOURCC, fourcc=b"DXT5", bit_count=0, body=ONE_BLOCK),
        "premultiplied",
    ),
    (
        "legacy numeric d3dfmt",
        dict(pf_flags=DDPF_FOURCC, fourcc=struct.pack("<I", 113), bit_count=0,
             body=ONE_BLOCK),
        dict(pf_flags=DDPF_FOURCC, fourcc=b"DXT1", bit_count=0, body=ONE_BLOCK),
        "floating-point",
    ),
    (
        "unknown fourcc",
        dict(pf_flags=DDPF_FOURCC, fourcc=b"ABCD", bit_count=0, body=ONE_BLOCK),
        dict(pf_flags=DDPF_FOURCC, fourcc=b"DXT1", bit_count=0, body=ONE_BLOCK),
        "ABCD",
    ),
    (
        "alpha only",
        dict(pf_flags=DDPF_ALPHA, bit_count=8, masks=(0, 0, 0, 0xFF),
             body=bytes(16)),
        dict(pf_flags=DDPF_RGB | DDPF_ALPHAPIXELS, bit_count=8,
             masks=(0, 0, 0, 0xFF), body=bytes(16)),
        "DDPF_ALPHA",
    ),
    (
        "bump map",
        dict(pf_flags=DDPF_BUMPDUDV, bit_count=16, masks=(0xFF, 0xFF00, 0, 0),
             body=bytes(32)),
        dict(pf_flags=DDPF_RGB, bit_count=16, masks=(0xFF, 0xFF00, 0, 0),
             body=bytes(32)),
        "DDPF_BUMPDUDV",
    ),
    (
        "yuv",
        dict(pf_flags=DDPF_YUV, bit_count=16, masks=(0xFF, 0xFF00, 0, 0),
             body=bytes(32)),
        dict(pf_flags=DDPF_RGB, bit_count=16, masks=(0xFF, 0xFF00, 0, 0),
             body=bytes(32)),
        "YUV",
    ),
    (
        "16-bit luminance with no alpha",
        dict(pf_flags=DDPF_LUMINANCE, bit_count=16, masks=(0xFFFF, 0, 0, 0),
             body=bytes(32)),
        dict(pf_flags=DDPF_LUMINANCE | DDPF_ALPHAPIXELS, bit_count=16,
             masks=(0xFFFF, 0, 0, 0), body=bytes(32)),
        "luminance",
    ),
    (
        "rgb bit count outside the matrix",
        dict(pf_flags=DDPF_RGB, bit_count=4, masks=(0xC, 0x2, 0x1, 0),
             body=bytes(16)),
        dict(pf_flags=DDPF_RGB, bit_count=8, masks=(0xC, 0x2, 0x1, 0),
             body=bytes(16)),
        "bits per pixel",
    ),
    (
        "no colour flag at all",
        dict(pf_flags=0, bit_count=32),
        dict(pf_flags=DDPF_RGB, bit_count=32),
        "pixel format flags",
    ),
    ("header size", dict(header_size=120), dict(header_size=124), "124"),
    ("pixel format block size", dict(pf_size=24), dict(pf_size=32), "32"),
]


@pytest.mark.parametrize(
    "refused,accepted,fragment",
    [pytest.param(r, a, f, id=label) for label, r, a, f in REFUSALS],
)
def test_a_refused_dds_names_the_feature_it_refuses(refused, accepted, fragment):
    with pytest.raises(DdsError, match=fragment):
        decode(dds(**refused))


@pytest.mark.parametrize(
    "refused,accepted",
    [pytest.param(r, a, id=label) for label, r, a, _f in REFUSALS],
)
def test_the_same_file_with_only_that_field_valid_loads(refused, accepted):
    """The half that makes the refusals above mean anything. A refusal test
    passes just as green on a fixture that was malformed some other way, so
    each case's counterpart differs in exactly the field under test: the
    six-face cubemap body, the three-surface array body and the compressed
    block are all carried over unchanged."""
    image = decode(dds(**accepted))
    assert image.width == 4 and image.height == 4


def test_a_file_that_is_not_a_dds_at_all_is_refused():
    with pytest.raises(DdsError, match="does not start with a DDS header"):
        decode(b"BM" + bytes(200))


def test_a_truncated_header_is_refused_rather_than_unpacked():
    with pytest.raises(DdsError, match="does not start with a DDS header"):
        decode(dds()[:60])


def test_a_dx10_header_the_file_is_too_short_for_is_refused():
    whole = dds(pf_flags=DDPF_FOURCC, fourcc=b"DX10", bit_count=0,
                dx10=DX10_BC7, body=ONE_BLOCK)
    with pytest.raises(DdsError, match="too short"):
        decode(whole[:132])


def test_a_hostile_size_is_refused_by_this_program_rather_than_by_pillow():
    """`DdsError`, not Pillow's `DecompressionBombError`: the guard has to be
    ours and has to run before anything allocates, since width and height come
    from a header a hostile file controls.

    Asserting the *type* is what makes this discriminating. Pillow refuses
    65535x65535 too, so a bare `pytest.raises(Exception)` would stay green
    with the guard deleted.
    """
    with pytest.raises(DdsError, match="more pixels than"):
        decode(dds(width=65535, height=65535, body=b""))


def test_a_zero_sized_dds_is_refused():
    with pytest.raises(DdsError, match="empty image"):
        decode(dds(width=0, height=4, body=b""))


# ----------------------------------------------------------------------
# The read matrix
# ----------------------------------------------------------------------


def test_an_a8r8g8b8_dds_reads_as_straight_rgba():
    image = decode(dds(body=bgra(4, 4, (200, 100, 50, 128))))

    assert image.pixel_format == "A8R8G8B8"
    assert image.pixels.shape == (4, 4, 4)
    assert image.pixels[0, 0].tolist() == [200, 100, 50, 128]
    assert image.palette is None
    assert image.warnings == []


def test_an_x8r8g8b8_dds_without_the_alpha_flag_reads_opaque():
    """The alpha mask is set in the file, but `DDPF_ALPHAPIXELS` is not, and
    the flag is what decides. Measured: the same bytes come back RGB rather
    than RGBA from Pillow, so a codec reading the mask alone would report an
    alpha channel the file does not claim."""
    image = decode(dds(pf_flags=DDPF_RGB, body=bgra(4, 4, (200, 100, 50, 0))))

    assert image.pixel_format == "X8R8G8B8"
    assert (image.pixels[:, :, 3] == 255).all()


@pytest.mark.parametrize(
    "bit_count,masks,body,name",
    [
        (8, (0xE0, 0x1C, 0x03, 0), bytes(16), "R3G3B2"),
        (16, (0xF800, 0x07E0, 0x001F, 0), b"\x1f\xf8" * 16, "R5G6B5"),
        (24, (0xFF0000, 0xFF00, 0xFF, 0), b"\x10\x20\x30" * 16, "R8G8B8"),
        (32, A8R8G8B8_MASKS, bgra(), "X8R8G8B8"),
    ],
)
def test_every_readable_rgb_bit_count_decodes(bit_count, masks, body, name):
    image = decode(dds(pf_flags=DDPF_RGB, bit_count=bit_count, masks=masks,
                       body=body))

    assert image.pixel_format == name
    assert image.pixels.shape == (4, 4, 4)


def test_a_narrow_rgb_source_warns_that_its_channels_were_widened():
    image = decode(dds(pf_flags=DDPF_RGB, bit_count=16,
                       masks=(0xF800, 0x07E0, 0x001F, 0), body=b"\x1f\xf8" * 16))

    assert any("widened to 8 bits" in w for w in image.warnings)


@pytest.mark.parametrize(
    "pf_flags,bit_count,body,name",
    [
        (DDPF_LUMINANCE, 8, bytes(range(16)), "L8"),
        (DDPF_LUMINANCE | DDPF_ALPHAPIXELS, 16, b"\x40\x80" * 16, "L8A8"),
    ],
)
def test_luminance_reads_and_says_it_was_widened(pf_flags, bit_count, body, name):
    image = decode(dds(pf_flags=pf_flags, bit_count=bit_count,
                       masks=(0xFF, 0, 0, 0xFF00), body=body))

    assert image.pixel_format == name
    assert image.pixels.shape == (4, 4, 4)
    assert any("one channel" in w for w in image.warnings)


@pytest.mark.parametrize("fourcc", [b"DXT1", b"DXT3", b"DXT5", b"ATI1", b"BC4U",
                                    b"ATI2", b"BC5U", b"BC5S"])
def test_every_readable_legacy_fourcc_decodes(fourcc):
    image = decode(dds(pf_flags=DDPF_FOURCC, fourcc=fourcc, bit_count=0,
                       body=ONE_BLOCK))

    assert image.pixels.shape == (4, 4, 4)
    assert image.pixel_format == fourcc.decode("ascii")


@pytest.mark.parametrize("dxgi_format", sorted(dds_codec.READABLE_DXGI))
def test_every_readable_dx10_format_decodes(dxgi_format):
    body = ONE_BLOCK if dxgi_format >= 70 else FOUR_BY_FOUR_RGBA
    image = decode(dds(pf_flags=DDPF_FOURCC, fourcc=b"DX10", bit_count=0,
                       dx10=(dxgi_format, RESOURCE_DIMENSION_TEXTURE2D, 0, 1, 0),
                       body=body))

    assert image.pixels.shape == (4, 4, 4)
    assert image.pixel_format == dds_codec.READABLE_DXGI[dxgi_format]


def test_a_block_compressed_load_says_the_pixels_are_a_compressors_output():
    image = decode(dds(pf_flags=DDPF_FOURCC, fourcc=b"DXT5", bit_count=0,
                       body=ONE_BLOCK))

    assert any("DXT5 block compression" in w for w in image.warnings)


def test_an_uncompressed_load_says_no_such_thing():
    """The other half of the pair: a warning that fires on every load is a
    warning that gets trained away."""
    image = decode(dds())

    assert not any("block compression" in w for w in image.warnings)


def test_bc6h_is_refused_but_srgb_tagged_bc7_loads_and_warns_about_gamma():
    """The pair that pins the decision taken over these two: one refused, one
    warned, not both alike. BC6H is HDR and this program has no HDR
    representation, so its 8-bit output would be an unspecified tonemap; a
    gamma tag is reportable where an HDR range is not, and sRGB-tagged BC7 is
    a large share of modern game textures."""
    with pytest.raises(DdsError, match="BC6H"):
        decode(dds(pf_flags=DDPF_FOURCC, fourcc=b"DX10", bit_count=0,
                   dx10=(95, RESOURCE_DIMENSION_TEXTURE2D, 0, 1, 0),
                   body=ONE_BLOCK))

    image = decode(dds(pf_flags=DDPF_FOURCC, fourcc=b"DX10", bit_count=0,
                       dx10=(99, RESOURCE_DIMENSION_TEXTURE2D, 0, 1, 0),
                       body=ONE_BLOCK))

    assert image.pixel_format == "BC7_UNORM_SRGB"
    assert any("tagged sRGB" in w for w in image.warnings)


def test_an_untagged_bc7_does_not_claim_to_be_srgb():
    image = decode(dds(pf_flags=DDPF_FOURCC, fourcc=b"DX10", bit_count=0,
                       dx10=DX10_BC7, body=ONE_BLOCK))

    assert not any("sRGB" in w for w in image.warnings)


# ----------------------------------------------------------------------
# Values, from hand-packed blocks
# ----------------------------------------------------------------------


def test_a_hand_packed_bc1_block_decodes_to_the_arithmetic_colours():
    """Endpoints chosen so the four colours are checkable without a
    compressor: pure red and pure blue in RGB565, `c0 > c1` so the block is in
    four-colour mode, where index 2 is `(2*c0 + c1)/3` and index 3 is
    `(c0 + 2*c1)/3`. One index per row."""
    image = decode(dds(pf_flags=DDPF_FOURCC, fourcc=b"DXT1", bit_count=0,
                       body=bc1_block(0xF800, 0x001F, (0, 1, 2, 3))))

    assert image.pixels[0, 0].tolist() == [255, 0, 0, 255]
    assert image.pixels[1, 0].tolist() == [0, 0, 255, 255]
    assert image.pixels[2, 0].tolist() == [170, 0, 85, 255]
    assert image.pixels[3, 0].tolist() == [85, 0, 170, 255]


def test_a_hand_packed_bc4_block_widens_its_one_channel_to_grey():
    """BC4 holds one channel. Two blocks with the same endpoints and opposite
    index fields, so a decoder that ignored the indices would give the same
    answer twice."""
    high = decode(dds(pf_flags=DDPF_FOURCC, fourcc=b"BC4U", bit_count=0,
                      body=bc4_block(255, 0, 0)))
    low = decode(dds(pf_flags=DDPF_FOURCC, fourcc=b"BC4U", bit_count=0,
                     body=bc4_block(255, 0, 0x249249249249)))

    assert high.pixels[0, 0].tolist() == [255, 255, 255, 255]
    assert low.pixels[0, 0].tolist() == [0, 0, 0, 255]
    assert any("one channel" in w for w in high.warnings)


def test_bc5_says_its_third_channel_was_invented():
    image = decode(dds(pf_flags=DDPF_FOURCC, fourcc=b"ATI2", bit_count=0,
                       body=bc4_block(255, 0, 0) + bc4_block(0, 0, 0)))

    assert any("two channels" in w for w in image.warnings)


# ----------------------------------------------------------------------
# What real writers emit
# ----------------------------------------------------------------------


@pytest.mark.parametrize("pixel_format,fourcc", [("DXT1", b"DXT1"), ("DXT3", b"DXT3"),
                                                 ("DXT5", b"DXT5")])
def test_the_header_parser_accepts_what_a_real_writer_emits(pixel_format, fourcc):
    """Pillow's own DDS writer, as an outside oracle for the header layout
    rather than for the pixels. Only these three: its `BC2`/`BC3`/`BC5`
    settings write a DX10 header instead of a legacy fourCC, and it has no
    encoder for BC1, BC4 or BC7 at all."""
    from PIL import Image

    source = Image.fromarray(
        np.full((8, 8, 4), (200, 100, 50, 255), dtype=np.uint8), "RGBA"
    )
    buffer = io.BytesIO()
    source.save(buffer, format="DDS", pixel_format=pixel_format)
    data = buffer.getvalue()
    assert data[84:88] == fourcc

    image = decode(data)

    assert (image.width, image.height) == (8, 8)
    assert image.pixel_format == pixel_format


def test_pillows_bc5_writer_takes_the_dx10_path_and_is_read_that_way():
    from PIL import Image

    source = Image.fromarray(
        np.full((8, 8, 3), (200, 100, 50), dtype=np.uint8), "RGB"
    )
    buffer = io.BytesIO()
    source.save(buffer, format="DDS", pixel_format="BC5")
    data = buffer.getvalue()
    assert data[84:88] == b"DX10"

    image = decode(data)

    # Measured on Pillow 12.3.0: its BC5 DDS writer emits dxgiFormat 82
    # (BC5_TYPELESS), not 83 (BC5_UNORM). Both are in the BC5 family and
    # DXGI_COMPRESSION maps either to "BC5", so this is what a real writer's
    # output actually looks like rather than a guess at the spec.
    assert image.pixel_format == "BC5_TYPELESS"
    assert any("BC5 block compression" in w for w in image.warnings)


# ----------------------------------------------------------------------
# Mips, and the palettised shape
# ----------------------------------------------------------------------


def test_a_four_mip_dds_imports_the_top_level_at_full_size_and_names_the_count():
    """Fails on a loader that imports a mip level (the sizes differ), and on
    one that drops the chain silently (no warning). Each level in the fixture
    is a different colour, so importing the wrong one is a value mismatch
    rather than only a size one."""
    image = decode(dds(width=8, height=8, mip_count=4,
                       flags=FLAGS_TEXTURE | DDSD_MIPMAPCOUNT,
                       caps=DDSCAPS_TEXTURE | DDSCAPS_COMPLEX | DDSCAPS_MIPMAP,
                       body=mip_chain(8)))

    assert (image.width, image.height) == (8, 8)
    assert image.pixels.shape == (8, 8, 4)
    assert image.pixels[0, 0].tolist() == [77, 0, 0, 255]
    assert image.mip_count == 4
    assert any("4 mip levels" in w for w in image.warnings)


def test_a_single_level_dds_says_nothing_about_mips():
    assert not any("mip" in w for w in decode(dds()).warnings)


def test_a_palettised_dds_keeps_its_indices_and_its_palette_alpha():
    """The one DDS shape carrying indices, and this program's central
    invariant. Fails on a loader that flattens it to RGBA, which is the
    requantisation the project refuses everywhere. The transparent entry is
    index 5, not 0, so a blank `np.zeros` layer is not accidentally right."""
    indices = bytes(range(16))
    image = decode(dds(pf_flags=DDPF_PALETTEINDEXED8, bit_count=8,
                       masks=(0, 0, 0, 0), palette=palette_rgba(5),
                       body=indices))

    assert image.pixel_format == "P8"
    assert image.pixels.shape == (4, 4)
    assert image.pixels.tobytes() == indices
    assert image.palette is not None and len(image.palette) == 768
    assert image.palette_alphas is not None and len(image.palette_alphas) == 256
    assert image.palette[15:18] == bytes((5, 250, 35))
    assert image.palette_alphas[5] == 0
    assert set(image.palette_alphas) - {0} == {255}


def test_the_palette_split_does_not_slice_the_first_192_entries():
    """`getpalette("RGBA")` hands back 1024 interleaved values, so a flat
    `[:768]` slice takes 192 whole RGBA quads and calls them 256 RGB triples.
    That produces a palette which is the right length and wrong throughout."""
    entries = [n % 256 for n in range(1024)]

    rgb, alphas = dds_codec._split_palette(entries)

    assert len(rgb) == 768 and len(alphas) == 256
    assert list(rgb[:6]) == [0, 1, 2, 4, 5, 6]
    assert list(alphas[:2]) == [3, 7]


def test_pixel_data_too_short_for_the_surface_is_refused_by_name():
    """Pillow raises `ValueError: not enough image data` here, which says
    nothing about the file. Wrapped so the window shows a sentence naming the
    format instead."""
    with pytest.raises(DdsError, match="A8R8G8B8"):
        decode(dds(body=bgra()[:20]))
