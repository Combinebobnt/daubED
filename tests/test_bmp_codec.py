"""The BMP read matrix: header versions 12/40/108/124, depths 1/4/8/16/24/32,
BI_RGB/BI_BITFIELDS/BI_RLE4/BI_RLE8, and both row orders.

Every fixture here is hand-built in `tests/bmp_fixtures.py` from `struct`
rather than by our own encoder, so nothing in this file can pass by the
decoder and the encoder sharing a mistake.

The cases are chosen because each one *fails on a plausible wrong
implementation* rather than passing tautologically: a 3-byte palette entry
read as 4 bytes, row padding read as pixels, a symmetric test image hiding a
row-order bug, an undeclared alpha byte read as alpha.
"""

from __future__ import annotations

import struct

import numpy as np
import pytest

from daubed.io import bmp_codec
from daubed.io.bmp_codec import BmpError, decode
from tests import bmp_fixtures as fx

RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

#: Deliberately not vertically symmetric, and not horizontally either. A
#: symmetric image decodes identically whichever way the rows were read, which
#: is how a row-order bug survives a test suite.
ASYMMETRIC = [
    [0, 1, 1, 2],
    [0, 0, 1, 2],
    [3, 0, 0, 1],
]
FOUR_COLOURS = [BLACK, RED, GREEN, BLUE]


def rgb_at(img, y, x):
    return tuple(int(v) for v in img.pixels[y, x, :3])


def palette_entries(img):
    raw = np.frombuffer(img.palette, dtype=np.uint8)
    return [tuple(int(v) for v in entry) for entry in raw.reshape(-1, 3)]


# ----------------------------------------------------------------------
# Indexed depths
# ----------------------------------------------------------------------


@pytest.mark.parametrize("bit_count", [1, 4, 8])
def test_indexed_depths_round_trip_their_indices_and_palette(bit_count):
    """Indices are what an indexed document is made of, so they are what is
    asserted, not the colours they happen to resolve to."""
    limit = 1 << bit_count
    indices = [[(x + y) % limit for x in range(5)] for y in range(3)]
    palette = [(i * 7 % 256, i, 255 - i) for i in range(limit)]

    img = decode(fx.indexed_bmp(indices, bit_count, palette))

    assert img.bit_depth == bit_count
    assert (img.width, img.height) == (5, 3)
    assert np.array_equal(img.pixels, np.array(indices, dtype=np.uint8))
    assert palette_entries(img) == palette


def test_a_four_bit_file_stays_four_bit_with_a_sixteen_entry_palette():
    """**4bpp in, 4bpp out.** Fails if the codec promotes to 8bpp or pads the
    palette to 256 entries, which is precisely Pillow's behaviour and the
    reason this program has its own codec."""
    palette = [(i * 16, 255 - i * 16, i) for i in range(16)]
    img = decode(fx.indexed_bmp([[15, 0], [3, 9]], 4, palette))

    assert img.bit_depth == 4
    assert len(img.palette) == 16 * 3
    assert palette_entries(img) == palette


def test_the_twelve_byte_header_uses_three_byte_palette_entries():
    """The BITMAPCOREHEADER's `RGBTRIPLE` has no reserved byte. Reading it as
    the 4-byte `RGBQUAD` every later header uses shifts every colour along and
    produces a plausible-looking wrong image rather than an error."""
    img = decode(fx.indexed_bmp(ASYMMETRIC, 8, FOUR_COLOURS, header_size=12))

    assert palette_entries(img) == FOUR_COLOURS
    assert np.array_equal(img.pixels, np.array(ASYMMETRIC, dtype=np.uint8))


def test_a_top_down_file_and_its_bottom_up_twin_decode_identically():
    """Asserted on an asymmetric image on purpose: a symmetric one decodes the
    same either way and hides the bug entirely."""
    palette = FOUR_COLOURS
    bottom_up = decode(fx.indexed_bmp(ASYMMETRIC, 8, palette))
    top_down = decode(fx.indexed_bmp(ASYMMETRIC, 8, palette, top_down=True))

    expected = np.array(ASYMMETRIC, dtype=np.uint8)
    assert np.array_equal(bottom_up.pixels, expected)
    assert np.array_equal(top_down.pixels, expected)


def test_a_gap_between_the_palette_and_the_pixels_is_legal_and_followed():
    """`bfOffBits` says where the pixels are. Computing it from the header size
    instead reads the gap as the first row."""
    img = decode(fx.indexed_bmp(ASYMMETRIC, 8, FOUR_COLOURS, gap=13))
    assert np.array_equal(img.pixels, np.array(ASYMMETRIC, dtype=np.uint8))


# ----------------------------------------------------------------------
# Palette malformations
# ----------------------------------------------------------------------


def test_an_oversized_palette_is_clamped_rather_than_promoting_the_depth():
    """A 4-bit file declaring 32 entries is malformed but occurs in the wild.
    Pixel values out of a 4-bit-packed stream can never exceed 15, so the extra
    entries are unreachable rather than content: clamping is lossless, and
    promoting would inflate a well-formed 4-bit image to 8-bit."""
    palette = [(i, i, i) for i in range(32)]
    img = decode(fx.indexed_bmp([[15, 0], [3, 9]], 4, palette, clr_used=32))

    assert img.bit_depth == 4
    assert len(img.palette) == 16 * 3
    assert palette_entries(img) == palette[:16]
    assert any("only 16 are addressable" in w for w in img.warnings)


def test_an_index_past_the_end_of_a_short_palette_pads_rather_than_remapping():
    """The opposite malformation. Remapping the pixels into range would be the
    requantisation this program refuses everywhere else, so the table grows
    instead and the indices are left alone."""
    img = decode(fx.indexed_bmp([[0, 5], [2, 1]], 8, FOUR_COLOURS))

    assert np.array_equal(img.pixels, np.array([[0, 5], [2, 1]], dtype=np.uint8))
    assert palette_entries(img) == FOUR_COLOURS + [BLACK, BLACK]
    assert any("padded with black" in w for w in img.warnings)


def test_a_palette_shorter_than_the_header_declares_is_read_and_reported():
    img = decode(fx.indexed_bmp([[0, 1]], 8, FOUR_COLOURS, clr_used=0))
    assert palette_entries(img) == FOUR_COLOURS
    assert any("only 4" in w for w in img.warnings)


# ----------------------------------------------------------------------
# Truecolour depths
# ----------------------------------------------------------------------


def test_twenty_four_bit_rows_are_padded_to_four_bytes():
    """Width 3 at 24bpp is 9 bytes of pixels in a 12-byte row, with distinct
    edge pixels so reading the padding as a pixel shifts the image visibly
    rather than hiding in a stride that happens to be aligned."""
    rgba = [
        [(1, 2, 3), (4, 5, 6), (7, 8, 9)],
        [(10, 20, 30), (40, 50, 60), (70, 80, 90)],
    ]
    data = fx.build_bmp(fx.info_header(3, 2, 24), fx.pack_bgr(rgba))

    img = decode(data)

    assert img.bit_depth == 24
    assert rgb_at(img, 0, 0) == (1, 2, 3)
    assert rgb_at(img, 0, 2) == (7, 8, 9)
    assert rgb_at(img, 1, 2) == (70, 80, 90)
    assert (img.pixels[:, :, 3] == 255).all()
    assert img.palette is None


def test_thirty_two_bit_with_no_declared_alpha_and_all_zero_bytes_is_opaque():
    """**Undeclared alpha is not alpha.** A plain 40-byte BI_RGB header leaves
    the fourth byte undefined and a great many writers leave it zero; read
    literally the image loads fully transparent. Pillow is not a valid oracle
    here (it decodes 32bpp BI_RGB as RGBA), so this is pinned against a
    hand-built fixture and an explicit assertion."""
    rgba = [[(10, 20, 30, 0), (40, 50, 60, 0)]]
    data = fx.build_bmp(fx.info_header(2, 1, 32), fx.pack_bgra(rgba, alpha=False))

    img = decode(data)

    assert (img.pixels[:, :, 3] == 255).all()
    assert rgb_at(img, 0, 0) == (10, 20, 30)
    assert any("read as fully opaque" in w for w in img.warnings)


def test_the_same_pixels_under_a_declared_alpha_mask_stay_transparent():
    """The twin of the case above, and the reason the rule is about the
    *declaration* rather than about the bytes: a V5 header naming an alpha mask
    means a fully transparent image is content, not an accident."""
    rgba = [[(10, 20, 30, 0), (40, 50, 60, 0)]]
    header = fx.v5_header(2, 1, 32, bmp_codec.DEFAULT_32BPP_MASKS)
    img = decode(fx.build_bmp(header, fx.pack_bgra(rgba)))

    assert (img.pixels[:, :, 3] == 0).all()
    assert rgb_at(img, 0, 0) == (10, 20, 30)
    assert not any("fully opaque" in w for w in img.warnings)


def test_thirty_two_bit_alpha_bitfields_under_a_forty_byte_header_are_honoured():
    """BI_ALPHABITFIELDS puts four mask words *after* the 40-byte header rather
    than inside it. A reader that looked inside finds pixel data."""
    rgba = [[(9, 8, 7, 128)]]
    data = fx.build_bmp(
        fx.info_header(1, 1, 32, compression=fx.BI_ALPHABITFIELDS),
        fx.pack_bgra(rgba),
        extra_masks=bmp_codec.DEFAULT_32BPP_MASKS,
    )

    img = decode(data)
    assert tuple(int(v) for v in img.pixels[0, 0]) == (9, 8, 7, 128)


def test_a_v5_header_whose_masks_are_all_zero_falls_back_to_the_default_layout():
    """A V5 header alongside BI_RGB routinely leaves its mask words zero. That
    is "no masks", not "every channel is empty". Reading it literally
    produces a black image."""
    rgba = [[(10, 20, 30, 255)]]
    img = decode(fx.build_bmp(fx.v5_header(1, 1, 32, (0, 0, 0, 0)), fx.pack_bgra(rgba)))
    assert tuple(int(v) for v in img.pixels[0, 0]) == (10, 20, 30, 255)


@pytest.mark.parametrize(
    "masks,word,expected",
    [
        (bmp_codec.DEFAULT_16BPP_MASKS, 0x7C00, RED),
        (bmp_codec.DEFAULT_16BPP_MASKS, 0x03E0, GREEN),
        (bmp_codec.DEFAULT_16BPP_MASKS, 0x001F, BLUE),
        (bmp_codec.DEFAULT_16BPP_MASKS, 0x7FFF, WHITE),
        ((0xF800, 0x07E0, 0x001F, 0), 0xFFFF, WHITE),
    ],
)
def test_sixteen_bit_channels_are_scaled_to_a_full_byte_not_shifted(
    masks, word, expected
):
    """A 5-bit channel shifted left by 3 tops out at 248, so a nominally white
    pixel comes out faintly grey, and stays grey through every later save."""
    if masks == bmp_codec.DEFAULT_16BPP_MASKS:
        data = fx.build_bmp(fx.info_header(1, 1, 16), fx.pack_words([[word]]))
    else:
        data = fx.build_bmp(
            fx.info_header(1, 1, 16, compression=fx.BI_BITFIELDS),
            fx.pack_words([[word]]),
            extra_masks=masks[:3],
        )

    img = decode(data)

    assert rgb_at(img, 0, 0) == expected
    assert img.normalized is True
    assert img.bit_depth == 24
    assert any("16 bits per pixel" in w for w in img.warnings)


# ----------------------------------------------------------------------
# RLE
# ----------------------------------------------------------------------


def test_an_rle8_file_decodes_to_the_same_pixels_as_its_uncompressed_twin():
    """Including the delta and absolute-mode escapes, which is where an RLE
    decoder that only handles runs still looks correct on simple input."""
    indices = [
        [1, 1, 1, 2],
        [0, 0, 3, 2],
        [1, 2, 3, 0],
    ]
    stream = fx.rle8_stream(
        [
            # Rows arrive bottom-up, so this is row 2 of the image. Three
            # pixels, which is an odd count and so pads to a word boundary:
            # the fourth pixel is left at 0 by ending the row early.
            ("absolute", [1, 2, 3]),
            ("eol",),
            ("delta", 2, 0),  # skips two pixels, leaving them at index 0
            ("run", 1, 3),
            ("run", 1, 2),
            ("eol",),
            ("run", 3, 1),
            ("run", 1, 2),
            ("eob",),
        ]
    )
    data = fx.build_bmp(
        fx.info_header(4, 3, 8, compression=fx.BI_RLE8), stream, palette=FOUR_COLOURS
    )

    img = decode(data)

    assert np.array_equal(img.pixels, np.array(indices, dtype=np.uint8))
    assert bmp_codec.RLE_WARNING in img.warnings


def test_an_rle4_file_decodes_to_the_same_pixels_as_its_uncompressed_twin():
    """A 4-bit run alternates the two nibbles of its byte, so a decoder that
    repeats one nibble passes on a solid run and fails here."""
    indices = [
        [5, 6, 5, 6],
        [1, 2, 3, 4],
    ]
    stream = fx.rle4_stream(
        [
            ("absolute", [1, 2, 3, 4]),
            ("eol",),
            ("run", 4, 5, 6),
            ("eob",),
        ]
    )
    palette = [(i * 16, i, 255 - i) for i in range(16)]
    data = fx.build_bmp(
        fx.info_header(4, 2, 4, compression=fx.BI_RLE4), stream, palette=palette
    )

    img = decode(data)

    assert img.bit_depth == 4
    assert np.array_equal(img.pixels, np.array(indices, dtype=np.uint8))


def test_an_rle_stream_that_just_stops_is_read_as_far_as_it_went():
    stream = fx.rle8_stream([("run", 2, 1)])
    data = fx.build_bmp(
        fx.info_header(2, 1, 8, compression=fx.BI_RLE8), stream, palette=FOUR_COLOURS
    )

    img = decode(data)

    assert np.array_equal(img.pixels, np.array([[1, 1]], dtype=np.uint8))
    assert any("no end-of-bitmap marker" in w for w in img.warnings)


# ----------------------------------------------------------------------
# Refusals: each one names what it refused
# ----------------------------------------------------------------------


def test_a_file_that_is_not_a_bmp_at_all_says_so():
    with pytest.raises(BmpError, match="not a BMP"):
        decode(b"\x89PNG\r\n\x1a\n" + bytes(40))


@pytest.mark.parametrize(
    "header,message",
    [
        (fx.info_header(1, 1, 24, compression=bmp_codec.BI_JPEG), "BI_JPEG"),
        (fx.info_header(1, 1, 24, compression=bmp_codec.BI_PNG), "BI_PNG"),
        (fx.info_header(1, 1, 2), "2-bit"),
        (struct.pack("<I", 64) + bytes(60), "OS/2 version 2"),
        (struct.pack("<I", 52) + bytes(48), "header version 52"),
    ],
)
def test_a_refused_variant_names_what_it_refused(header, message):
    """Rather than failing with a struct error from somewhere deep inside, or
    worse, half-reading it."""
    with pytest.raises(BmpError, match=message):
        decode(fx.build_bmp(header, bytes(64)))


def test_rle_and_a_mismatched_depth_are_refused_together():
    with pytest.raises(BmpError, match="BI_RLE8 needs 8 bits"):
        decode(fx.build_bmp(fx.info_header(1, 1, 4, compression=fx.BI_RLE8), b""))


def test_a_top_down_rle_file_is_refused_because_the_format_forbids_it():
    with pytest.raises(BmpError, match="top-down BMP cannot be RLE"):
        decode(fx.build_bmp(fx.info_header(1, -1, 8, compression=fx.BI_RLE8), b""))


def test_absurd_dimensions_are_refused_before_anything_is_allocated():
    with pytest.raises(BmpError, match="this program will allocate"):
        decode(fx.build_bmp(fx.info_header(70000, 70000, 24), b""))


def test_truncated_pixel_data_is_read_as_far_as_it_goes_and_reported():
    """A short file is common enough that refusing it outright would lose
    recoverable content, but it must not pass silently."""
    data = fx.build_bmp(fx.info_header(4, 4, 8), b"\x01\x02", palette=FOUR_COLOURS)
    img = decode(data)

    assert img.pixels.shape == (4, 4)
    assert any("bytes short" in w for w in img.warnings)


def test_an_indexed_file_with_no_colour_table_at_all_gets_a_stated_substitute():
    """Malformed, but recoverable: a grey ramp renders as something
    recognisable, and the warning says the colours are invented rather than
    read so nothing downstream can claim fidelity for them."""
    data = fx.build_bmp(fx.info_header(2, 1, 4), fx.pack_indices([[1, 2]], 4))

    img = decode(data)

    assert np.array_equal(img.pixels, np.array([[1, 2]], dtype=np.uint8))
    assert len(img.palette) == 16 * 3
    assert any("colours are invented" in w for w in img.warnings)


# ----------------------------------------------------------------------
# Pillow as an independent oracle, where it is a valid one
# ----------------------------------------------------------------------


def test_pillow_written_files_decode_to_the_pixels_pillow_meant():
    """Pillow cannot *write* the modes this codec exists for (no 4-bit, and
    every P-mode palette padded to 256), but what it does write, it writes
    correctly, so it arbitrates the shapes it can. That covers the two most
    common real-world BMPs by a wide margin."""
    pillow = pytest.importorskip("PIL.Image")

    truecolour = pillow.new("RGB", (5, 3))
    for y in range(3):
        for x in range(5):
            truecolour.putpixel((x, y), (x * 40, y * 60, 255 - x * 30))
    buffer = __import__("io").BytesIO()
    truecolour.save(buffer, format="BMP")

    img = decode(buffer.getvalue())

    assert img.bit_depth == 24
    assert np.array_equal(img.pixels[:, :, :3], np.asarray(truecolour))


# ----------------------------------------------------------------------
# encode
# ----------------------------------------------------------------------


def make(pixels, bit_depth, palette=None):
    array = np.array(pixels, dtype=np.uint8)
    return bmp_codec.BmpImage(
        width=array.shape[1],
        height=array.shape[0],
        bit_depth=bit_depth,
        pixels=array,
        palette=palette,
    )


def packed_palette(entries):
    return np.array(entries, dtype=np.uint8).tobytes()


@pytest.mark.parametrize("bit_count", [1, 4, 8])
def test_an_indexed_image_survives_our_own_encoder_and_decoder(bit_count):
    limit = 1 << bit_count
    indices = [[(x * 3 + y) % limit for x in range(7)] for y in range(5)]
    palette = [(i * 5 % 256, 255 - i, i) for i in range(limit)]

    again = decode(bmp_codec.encode(make(indices, bit_count, packed_palette(palette))))

    assert again.bit_depth == bit_count
    assert np.array_equal(again.pixels, np.array(indices, dtype=np.uint8))
    assert palette_entries(again) == palette
    assert again.warnings == []


def test_a_four_bit_save_writes_four_bits_and_the_palettes_own_length():
    """**The discriminating test for having our own codec at all.** Pillow
    cannot write 4-bit BMP, and its P-mode save pads every palette to 256
    entries, so a five-colour sprite comes back as an 8-bit image with 251
    invented entries."""
    palette = [(10, 20, 30), (40, 50, 60), (70, 80, 90), (100, 110, 120), (0, 0, 0)]
    data = bmp_codec.encode(make([[4, 0], [2, 1]], 4, packed_palette(palette)))

    header = bmp_codec.INFO_HEADER.unpack_from(data, 14)
    assert header[4] == 4, "bit count"
    assert header[9] == 5, "biClrUsed: the palette's own length, never padded"
    assert palette_entries(decode(data)) == palette


def test_a_written_file_is_bottom_up_so_every_reader_handles_it():
    """Positive height. Top-down is legal and less universally supported, and
    there is nothing to gain by writing it."""
    data = bmp_codec.encode(make(ASYMMETRIC, 8, packed_palette(FOUR_COLOURS)))

    assert bmp_codec.INFO_HEADER.unpack_from(data, 14)[2] == 3
    assert np.array_equal(decode(data).pixels, np.array(ASYMMETRIC, dtype=np.uint8))


def test_an_opaque_truecolour_image_writes_twenty_four_bit_rows_with_padding():
    rgba = np.zeros((2, 3, 4), dtype=np.uint8)
    rgba[:, :, 3] = 255
    rgba[0, 0, :3] = (1, 2, 3)
    rgba[1, 2, :3] = (70, 80, 90)

    data = bmp_codec.encode(make(rgba, 24))

    assert bmp_codec.INFO_HEADER.unpack_from(data, 14)[4] == 24
    again = decode(data)
    assert rgb_at(again, 0, 0) == (1, 2, 3)
    assert rgb_at(again, 1, 2) == (70, 80, 90)
    assert (again.pixels[:, :, 3] == 255).all()


def test_alpha_is_written_under_a_v5_header_that_declares_it():
    """A 32bpp file under a plain 40-byte header has an *undeclared* fourth
    byte, so a careful reader (this one included) is entitled to throw the
    alpha away. Declaring the masks is what makes it survive."""
    rgba = np.array([[(10, 20, 30, 0), (40, 50, 60, 128)]], dtype=np.uint8)

    data = bmp_codec.encode(make(rgba, 32))

    assert bmp_codec.INFO_HEADER.unpack_from(data, 14)[0] == bmp_codec.V5_SIZE
    assert struct.unpack_from("<I", data, 14 + 40 + 12)[0] == 0xFF000000
    assert np.array_equal(decode(data).pixels, rgba)


def test_a_fully_transparent_written_image_comes_back_fully_transparent():
    """The case the undeclared-alpha rule would destroy if the writer used a
    40-byte header: every alpha byte is zero, and it is content."""
    rgba = np.zeros((2, 2, 4), dtype=np.uint8)
    rgba[:, :, :3] = 200

    again = decode(bmp_codec.encode(make(rgba, 32)))

    assert (again.pixels[:, :, 3] == 0).all()


@pytest.mark.parametrize(
    "image,message",
    [
        (make(np.zeros((1, 1, 4), np.uint8), 16), "not 16-bit"),
        (make([[0]], 8), "needs a colour table"),
        (
            make(np.zeros((1, 1, 4), np.uint8), 8, packed_palette([(0, 0, 0)])),
            r"needs \(h,w\) indices",
        ),
        (make([[0]], 24), r"needs \(h,w,4\) RGBA"),
        (make([[16]], 4, packed_palette([(0, 0, 0)])), "does not fit 4 bits"),
        (make([[0]], 1, packed_palette([(0, 0, 0)] * 4)), "do not fit 1 bits"),
    ],
)
def test_encode_refuses_what_it_cannot_write_and_says_which(image, message):
    with pytest.raises(BmpError, match=message):
        bmp_codec.encode(image)


def test_encode_refuses_pixels_that_disagree_with_the_declared_size():
    """The mismatch that would otherwise be written as a correct-looking file
    of the wrong dimensions."""
    image = make(ASYMMETRIC, 8, packed_palette(FOUR_COLOURS))
    image.width = 9
    with pytest.raises(BmpError, match="declares 9x3"):
        bmp_codec.encode(image)


@pytest.mark.parametrize("bit_depth", [1, 4, 8, 24, 32])
def test_pillow_reads_back_what_we_wrote(bit_depth):
    """The other direction of the oracle: Pillow cannot write these modes
    faithfully, but it reads them, so it can confirm we are writing real BMPs
    rather than files only we understand."""
    pillow = pytest.importorskip("PIL.Image")
    io_module = __import__("io")

    if bit_depth <= 8:
        limit = 1 << bit_depth
        indices = [[(x + y) % limit for x in range(5)] for y in range(3)]
        palette = [(i * 9 % 256, 255 - i, (i * 5) % 256) for i in range(limit)]
        image = make(indices, bit_depth, packed_palette(palette))
        expected = np.array(
            [[palette[v] for v in row] for row in indices], dtype=np.uint8
        )
    else:
        rgba = np.zeros((3, 5, 4), dtype=np.uint8)
        rgba[:, :, 0] = np.arange(5, dtype=np.uint8) * 40
        rgba[:, :, 1] = 77
        rgba[:, :, 3] = 255 if bit_depth == 24 else 128
        image = make(rgba, bit_depth)
        expected = rgba[:, :, :3]

    opened = pillow.open(io_module.BytesIO(bmp_codec.encode(image)))
    assert np.array_equal(np.asarray(opened.convert("RGB")), expected)
