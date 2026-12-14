"""The TGA read matrix: image types 1/2/3 and their RLE twins 9/10/11, colour
maps at 15/16/24/32 bits per entry, pixel depths 8/15/16/24/32, and every
origin the image descriptor can name.

Every fixture here is hand-built in `tests/tga_fixtures.py` from `struct`
rather than by our own encoder, so nothing in this file can pass by the
decoder and the encoder sharing a mistake.

The cases are chosen because each one *fails on a plausible wrong
implementation* rather than passing tautologically: a symmetric test image
hiding a row-order bug, a colour map read before the image ID field rather
than after it, a 5-bit channel shifted instead of scaled, an attribute bit
read as transparency on a file that declares none.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.io import tga_codec
from daubed.io.tga_codec import TgaError, TgaImage, decode, encode
from tests import tga_fixtures as fx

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

#: A 4x3 picture with a distinct value in every corner, for the truecolour
#: orientation cases.
CORNERS = [
    [(10, 20, 30, 255), (40, 50, 60, 255), (70, 80, 90, 255), (11, 12, 13, 255)],
    [(14, 15, 16, 255), (17, 18, 19, 255), (21, 22, 23, 255), (24, 25, 26, 255)],
    [(27, 28, 29, 255), (31, 32, 33, 255), (34, 35, 36, 255), (37, 38, 39, 255)],
]


def rgb_at(img, y, x):
    return tuple(int(v) for v in img.pixels[y, x, :3])


def palette_entries(img):
    raw = np.frombuffer(img.palette, dtype=np.uint8)
    return [tuple(int(v) for v in entry) for entry in raw.reshape(-1, 3)]


def rgba_array(rows):
    return np.array([[list(p) for p in row] for row in rows], dtype=np.uint8)


# ----------------------------------------------------------------------
# Colour-mapped images
# ----------------------------------------------------------------------


def test_a_colour_mapped_image_round_trips_its_indices_and_its_map():
    """Indices are what an indexed document is made of, so they are what is
    asserted, not the colours they happen to resolve to."""
    img = decode(fx.indexed_tga(ASYMMETRIC, FOUR_COLOURS))

    assert img.bit_depth == 8
    assert img.palette is not None
    assert np.array_equal(img.pixels, np.array(ASYMMETRIC, dtype=np.uint8))
    assert palette_entries(img) == FOUR_COLOURS


def test_a_top_down_file_and_its_bottom_up_twin_decode_identically():
    """The origin bit is one bit and getting it wrong flips the whole image,
    which looks like a plausible picture rather than like an error."""
    bottom_up = decode(fx.indexed_tga(ASYMMETRIC, FOUR_COLOURS))
    top_down = decode(fx.indexed_tga(ASYMMETRIC, FOUR_COLOURS, top_down=True))

    assert np.array_equal(bottom_up.pixels, top_down.pixels)
    assert np.array_equal(bottom_up.pixels, np.array(ASYMMETRIC, dtype=np.uint8))


def test_a_right_to_left_file_is_flipped_back_rather_than_read_as_written():
    mirrored = [list(reversed(row)) for row in ASYMMETRIC]
    data = fx.indexed_tga(mirrored, FOUR_COLOURS, descriptor=fx.RIGHT_TO_LEFT)

    assert np.array_equal(decode(data).pixels, np.array(ASYMMETRIC, dtype=np.uint8))


def test_the_image_id_field_is_skipped_so_the_colour_map_is_not_read_as_it():
    data = fx.indexed_tga(ASYMMETRIC, FOUR_COLOURS, image_id=b"made by a tool")
    img = decode(data)

    assert palette_entries(img) == FOUR_COLOURS
    assert any("image ID" in w for w in img.warnings)


def test_a_colour_map_starting_above_zero_is_padded_so_indices_still_mean_what_they_say():
    """Remapping the indices down to close the gap is the requantisation this
    program refuses everywhere else."""
    indices = [[2, 3], [4, 2]]
    img = decode(fx.indexed_tga(indices, [RED, GREEN, BLUE], map_first=2))

    assert np.array_equal(img.pixels, np.array(indices, dtype=np.uint8))
    assert palette_entries(img) == [BLACK, BLACK, RED, GREEN, BLUE]
    assert any("starts at entry 2" in w for w in img.warnings)


def test_an_index_past_the_end_of_a_short_map_pads_rather_than_remapping():
    img = decode(fx.indexed_tga([[0, 7]], [RED, GREEN]))

    assert np.array_equal(img.pixels, np.array([[0, 7]], dtype=np.uint8))
    assert len(palette_entries(img)) == 8
    assert any("index 7" in w for w in img.warnings)


def test_a_map_cut_off_by_the_end_of_the_file_is_read_and_reported():
    """The declared length is where the pixel data starts, so a map that is
    merely *described* as longer than it is cannot be detected at all. One
    running past the end of the file can, and is."""
    head = fx.header(
        fx.TYPE_COLOURMAP,
        2,
        1,
        8,
        colour_map_type=1,
        map_length=6,
        map_entry_size=24,
    )
    img = decode(head + fx.colour_map([RED, GREEN]))

    assert any("only 2 are present" in w for w in img.warnings)
    assert any("bytes short" in w for w in img.warnings)


def test_a_thirty_two_bit_colour_map_carries_per_index_alpha_pillow_cannot_read():
    """The one thing TGA holds that BMP cannot. Pillow 12.3.0 raises
    `ValueError: unrecognized raw mode` on this file rather than reading it,
    which is why the transparent index survives here and not there."""
    palette = [(*RED, 255), (*GREEN, 0), (*BLUE, 128)]
    img = decode(fx.indexed_tga([[0, 1, 2]], palette, entry_size=32))

    assert img.palette_alphas == bytes((255, 0, 128))
    assert palette_entries(img) == [RED, GREEN, BLUE]


def test_a_twenty_four_bit_colour_map_reports_no_alpha_at_all():
    """`None` rather than a run of 255s: "this file had no alpha" and "this
    file said every entry is opaque" reach the document differently."""
    assert decode(fx.indexed_tga(ASYMMETRIC, FOUR_COLOURS)).palette_alphas is None


def test_a_wholly_transparent_colour_map_is_read_as_opaque():
    """The map-level half of "undeclared alpha is not alpha": a map every one
    of whose entries is transparent makes the whole image invisible, which is
    never what the writer meant by it."""
    palette = [(*RED, 0), (*GREEN, 0)]
    img = decode(fx.indexed_tga([[0, 1]], palette, entry_size=32))

    assert img.palette_alphas is None
    assert any("fully transparent" in w for w in img.warnings)


@pytest.mark.parametrize("entry_size", [15, 16])
def test_a_fifteen_bit_colour_map_entry_is_scaled_to_a_full_byte_not_shifted(entry_size):
    """A 5-bit channel shifted left by 3 tops out at 248, so white comes out
    faintly grey and stays that way through every later save."""
    img = decode(fx.indexed_tga([[0, 1]], [WHITE, BLACK], entry_size=entry_size))

    assert palette_entries(img) == [WHITE, BLACK]


# ----------------------------------------------------------------------
# Truecolour
# ----------------------------------------------------------------------


def test_twenty_four_bit_pixels_are_read_blue_first_and_come_back_opaque():
    img = decode(fx.truecolour_tga(CORNERS, 24))

    assert img.bit_depth == 24
    assert rgb_at(img, 0, 0) == (10, 20, 30)
    assert rgb_at(img, 2, 3) == (37, 38, 39)
    assert (img.pixels[:, :, 3] == 255).all()


def test_thirty_two_bit_alpha_that_the_descriptor_declares_is_kept():
    pixels = [[(1, 2, 3, 0), (4, 5, 6, 128)], [(7, 8, 9, 255), (10, 11, 12, 64)]]
    img = decode(fx.truecolour_tga(pixels, 32))

    assert img.bit_depth == 32
    assert np.array_equal(img.pixels, rgba_array(pixels))


def test_thirty_two_bit_with_no_declared_attribute_bits_and_all_zero_alpha_is_opaque():
    """A great many writers leave the fourth byte zero and the descriptor's
    attribute nibble zero with it. Read literally, the whole image loads
    fully transparent."""
    img = decode(fx.truecolour_tga(CORNERS, 32, alpha=False, declare_alpha=False))

    assert (img.pixels[:, :, 3] == 255).all()
    assert any("read as fully opaque" in w for w in img.warnings)


def test_the_same_all_zero_alpha_stays_transparent_once_the_file_declares_it():
    """The other half of the rule: a declared alpha channel is honoured
    verbatim, including a genuinely all-transparent image."""
    img = decode(fx.truecolour_tga(CORNERS, 32, alpha=False, declare_alpha=True))

    assert (img.pixels[:, :, 3] == 0).all()


def test_undeclared_alpha_with_any_content_at_all_is_still_read():
    """Undeclared and *used* is the common case for a writer that fills the
    channel but never sets the nibble, so the channel is read either way."""
    pixels = [[(1, 2, 3, 255), (4, 5, 6, 0)]]
    img = decode(fx.truecolour_tga(pixels, 32, declare_alpha=False))

    assert np.array_equal(img.pixels[:, :, 3], np.array([[255, 0]], dtype=np.uint8))


@pytest.mark.parametrize(
    "colour,expected",
    [(WHITE, WHITE), (BLACK, BLACK), (RED, RED), ((136, 136, 136), (140, 140, 140))],
)
def test_sixteen_bit_channels_are_scaled_to_a_full_byte_not_shifted(colour, expected):
    words = [[fx.word_1555(*colour, attribute=1)]]
    data = fx.build_tga(
        fx.header(fx.TYPE_TRUECOLOUR, 1, 1, 16, descriptor=1), fx.pack_words(words)
    )
    img = decode(data)

    assert rgb_at(img, 0, 0) == expected
    assert img.normalized is True


def test_a_sixteen_bit_file_whose_attribute_bit_is_never_set_is_not_invisible():
    """The Pillow hazard measured for this codec: it reads the attribute bit as
    transparency directly, so a file that declares no attribute bits still
    loads fully transparent. Here an undeclared, unset bit means opaque."""
    words = [[fx.word_1555(*RED), fx.word_1555(*GREEN)]]
    data = fx.build_tga(
        fx.header(fx.TYPE_TRUECOLOUR, 2, 1, 16), fx.pack_words(words)
    )
    img = decode(data)

    assert (img.pixels[:, :, 3] == 255).all()
    assert img.bit_depth == 24


def test_a_fifteen_bit_file_has_no_attribute_bit_to_read_at_all():
    """At 15 bits the top bit is padding, so a file with it set everywhere is
    opaque rather than transparent."""
    words = [[fx.word_1555(*RED, attribute=1)]]
    data = fx.build_tga(
        fx.header(fx.TYPE_TRUECOLOUR, 1, 1, 15), fx.pack_words(words)
    )
    img = decode(data)

    assert img.pixels[0, 0, 3] == 255
    assert img.bit_depth == 24


def test_a_sixteen_bit_file_with_real_attribute_bits_widens_to_thirty_two():
    words = [[fx.word_1555(*RED, attribute=1), fx.word_1555(*GREEN, attribute=0)]]
    data = fx.build_tga(
        fx.header(fx.TYPE_TRUECOLOUR, 2, 1, 16, descriptor=1), fx.pack_words(words)
    )
    img = decode(data)

    assert img.bit_depth == 32
    assert list(img.pixels[0, :, 3]) == [255, 0]


# ----------------------------------------------------------------------
# Greyscale
# ----------------------------------------------------------------------


def test_an_eight_bit_greyscale_image_widens_to_full_colour():
    values = [[0, 128], [255, 7]]
    data = fx.build_tga(
        fx.header(fx.TYPE_GREYSCALE, 2, 2, 8), fx.pack_grey(values)
    )
    img = decode(data)

    assert img.bit_depth == 24
    assert img.palette is None
    assert rgb_at(img, 0, 0) == (0, 0, 0)
    assert rgb_at(img, 1, 0) == (255, 255, 255)
    assert img.normalized is True


def test_a_sixteen_bit_greyscale_image_keeps_its_alpha_channel():
    values = [[10, 20]]
    alphas = [[0, 200]]
    data = fx.build_tga(
        fx.header(fx.TYPE_GREYSCALE, 2, 1, 16, descriptor=8),
        fx.pack_grey(values, alphas),
    )
    img = decode(data)

    assert img.bit_depth == 32
    assert list(img.pixels[0, :, 3]) == [0, 200]
    assert rgb_at(img, 0, 1) == (20, 20, 20)


# ----------------------------------------------------------------------
# RLE
# ----------------------------------------------------------------------


def test_an_rle_colour_mapped_file_decodes_to_its_uncompressed_twin():
    plain = decode(fx.indexed_tga(ASYMMETRIC, FOUR_COLOURS))
    compressed = decode(fx.indexed_tga(ASYMMETRIC, FOUR_COLOURS, rle=True))

    assert np.array_equal(plain.pixels, compressed.pixels)
    assert tga_codec.RLE_WARNING in compressed.warnings
    assert tga_codec.RLE_WARNING not in plain.warnings


def test_an_rle_packet_may_run_past_the_end_of_a_scanline():
    """TGA 1.0 allows it and 2.0 forbids it, and real files do both, so a
    decoder working a row at a time drops content from the older ones."""
    body = fx.rle_stream([("run", (6, b"\x05"))])
    data = fx.build_tga(
        fx.header(
            fx.TYPE_RLE_COLOURMAP,
            3,
            2,
            8,
            colour_map_type=1,
            map_length=6,
            map_entry_size=24,
            descriptor=fx.TOP_DOWN,
        ),
        body,
        table=fx.colour_map([BLACK] * 6),
    )

    assert (decode(data).pixels == 5).all()


def test_an_rle_raw_packet_carries_its_pixels_literally():
    body = fx.rle_stream([("raw", [b"\x01", b"\x02", b"\x03"])])
    data = fx.build_tga(
        fx.header(
            fx.TYPE_RLE_COLOURMAP,
            3,
            1,
            8,
            colour_map_type=1,
            map_length=4,
            map_entry_size=24,
        ),
        body,
        table=fx.colour_map(FOUR_COLOURS),
    )

    assert list(decode(data).pixels[0]) == [1, 2, 3]


def test_an_rle_truecolour_file_decodes_to_its_uncompressed_twin():
    pixels = [[(9, 8, 7, 255)] * 4] * 2
    body = fx.rle_stream([("run", (8, bytes((7, 8, 9))))])
    data = fx.build_tga(
        fx.header(fx.TYPE_RLE_TRUECOLOUR, 4, 2, 24, descriptor=fx.TOP_DOWN), body
    )

    assert np.array_equal(decode(data).pixels, rgba_array(pixels))


def test_an_rle_greyscale_file_decodes_to_its_uncompressed_twin():
    values = [[40, 40, 40], [40, 40, 40]]
    body = fx.rle_stream([("run", (6, b"\x28"))])
    data = fx.build_tga(
        fx.header(fx.TYPE_RLE_GREYSCALE, 3, 2, 8, descriptor=fx.TOP_DOWN), body
    )
    img = decode(data)

    assert img.bit_depth == 24
    assert np.array_equal(img.pixels[:, :, 0], np.array(values, dtype=np.uint8))


def test_an_rle_stream_that_just_stops_is_read_as_far_as_it_went():
    body = fx.rle_stream([("run", (2, b"\x03"))])
    data = fx.build_tga(
        fx.header(
            fx.TYPE_RLE_COLOURMAP,
            4,
            1,
            8,
            colour_map_type=1,
            map_length=4,
            map_entry_size=24,
        ),
        body,
        table=fx.colour_map(FOUR_COLOURS),
        footer=False,
    )
    img = decode(data)

    assert list(img.pixels[0]) == [3, 3, 0, 0]
    assert any("ended" in w and "short" in w for w in img.warnings)


# ----------------------------------------------------------------------
# Refusals and malformed files
# ----------------------------------------------------------------------


def test_a_file_too_short_to_hold_a_header_says_so():
    with pytest.raises(TgaError, match="too short"):
        decode(b"\x00\x00\x02")


@pytest.mark.parametrize(
    "head,message",
    [
        (fx.header(0, 2, 2, 24), "no image data"),
        (fx.header(32, 2, 2, 24), "Huffman"),
        (fx.header(33, 2, 2, 24), "Huffman"),
        (fx.header(5, 2, 2, 24), "image type 5"),
        (fx.header(fx.TYPE_TRUECOLOUR, 2, 2, 12), "12-bit truecolour"),
        (fx.header(fx.TYPE_GREYSCALE, 2, 2, 24), "24-bit greyscale"),
        (fx.header(fx.TYPE_COLOURMAP, 2, 2, 16, colour_map_type=1), "16-bit indices"),
        (fx.header(fx.TYPE_COLOURMAP, 2, 2, 24, colour_map_type=1), "8-bit indices"),
        (fx.header(fx.TYPE_COLOURMAP, 2, 2, 8), "carries no colour map"),
        (
            fx.header(
                fx.TYPE_COLOURMAP, 2, 2, 8, colour_map_type=1, map_entry_size=13
            ),
            "13-bit TGA colour map",
        ),
        (fx.header(fx.TYPE_TRUECOLOUR, 0, 2, 24), "0x2 image"),
    ],
)
def test_a_refused_variant_names_what_it_refused(head, message):
    with pytest.raises(TgaError, match=message):
        decode(fx.build_tga(head, bytes(64)))


def test_absurd_dimensions_are_refused_before_anything_is_allocated():
    head = fx.header(fx.TYPE_TRUECOLOUR, 40000, 40000, 32)
    with pytest.raises(TgaError, match="past the"):
        decode(fx.build_tga(head, b""))


def test_truncated_pixel_data_is_read_as_far_as_it_goes_and_reported():
    data = fx.indexed_tga(ASYMMETRIC, FOUR_COLOURS)[:-30]
    img = decode(data)

    assert img.pixels.shape == (3, 4)
    assert any("bytes short" in w for w in img.warnings)


def test_a_colour_map_a_truecolour_file_carries_anyway_is_skipped_not_read_as_pixels():
    """Legal, and a reader that ignored the map's *length* would read its
    bytes as the first pixels and produce a plausible-looking wrong image."""
    head = fx.header(
        fx.TYPE_TRUECOLOUR,
        2,
        1,
        24,
        colour_map_type=1,
        map_length=4,
        map_entry_size=24,
        descriptor=fx.TOP_DOWN,
    )
    data = fx.build_tga(
        head,
        fx.pack_bgr([[(1, 2, 3), (4, 5, 6)]], top_down=True),
        table=fx.colour_map(FOUR_COLOURS),
    )
    img = decode(data)

    assert img.palette is None
    assert rgb_at(img, 0, 0) == (1, 2, 3)


# ----------------------------------------------------------------------
# Pillow as an outside reader, in both directions
# ----------------------------------------------------------------------


def test_pillow_written_files_decode_to_the_pixels_pillow_meant(tmp_path):
    """An outside writer rather than our own, so the read path is checked
    against something that never saw this codec."""
    from PIL import Image

    indices = np.array(ASYMMETRIC, dtype=np.uint8)
    source = Image.fromarray(indices, mode="P")
    source.putpalette(b"".join(bytes(c) for c in FOUR_COLOURS))

    for options in ({}, {"rle": True}, {"orientation": 1}):
        path = tmp_path / "pillow.tga"
        source.save(path, **options)
        img = decode(path.read_bytes())

        assert np.array_equal(img.pixels, indices)
        assert palette_entries(img) == FOUR_COLOURS


@pytest.mark.parametrize("bit_depth", [8, 24, 32])
def test_pillow_reads_back_what_we_wrote(bit_depth, tmp_path):
    """The write path's outside check. A file only this codec can read is not
    an interchange format, which is the whole reason to write TGA at all."""
    from PIL import Image

    if bit_depth == 8:
        pixels = np.array(ASYMMETRIC, dtype=np.uint8)
        palette = b"".join(bytes(c) for c in FOUR_COLOURS)
        img = TgaImage(4, 3, 8, pixels, palette)
    else:
        rgba = rgba_array(CORNERS)
        if bit_depth == 32:
            rgba[0, 0, 3] = 7
        img = TgaImage(4, 3, bit_depth, rgba, None)

    path = tmp_path / "ours.tga"
    path.write_bytes(encode(img))
    with Image.open(path) as reopened:
        reopened.load()
        if bit_depth == 8:
            assert np.array_equal(np.asarray(reopened), img.pixels)
            assert reopened.getpalette()[: 4 * 3] == list(img.palette)
        else:
            back = np.asarray(reopened.convert("RGBA"))
            assert np.array_equal(back, img.pixels)


# ----------------------------------------------------------------------
# encode
# ----------------------------------------------------------------------


def roundtrip(img: TgaImage) -> TgaImage:
    return decode(encode(img))


def test_an_indexed_image_survives_our_own_encoder_and_decoder():
    pixels = np.array(ASYMMETRIC, dtype=np.uint8)
    palette = b"".join(bytes(c) for c in FOUR_COLOURS)
    back = roundtrip(TgaImage(4, 3, 8, pixels, palette))

    assert np.array_equal(back.pixels, pixels)
    assert back.palette == palette
    assert back.bit_depth == 8


def test_a_written_colour_map_keeps_the_palettes_own_length():
    """Rewriting a 4-entry map to 256 because it *could* be bigger is the
    helpful rewrite this program exists to prevent, and is what Pillow's own
    BMP writer does."""
    palette = b"".join(bytes(c) for c in FOUR_COLOURS)
    data = encode(TgaImage(4, 3, 8, np.array(ASYMMETRIC, dtype=np.uint8), palette))

    assert data[5:7] == b"\x04\x00"  # colour map length, little-endian
    assert data[7] == 24  # entry size


def test_a_written_file_is_bottom_up_so_every_reader_handles_it():
    palette = b"".join(bytes(c) for c in FOUR_COLOURS)
    data = encode(TgaImage(4, 3, 8, np.array(ASYMMETRIC, dtype=np.uint8), palette))

    assert data[17] & fx.TOP_DOWN == 0
    body_at = 18 + 4 * 3
    assert list(data[body_at : body_at + 4]) == ASYMMETRIC[-1]


def test_a_written_file_ends_with_the_version_two_footer():
    data = encode(TgaImage(1, 1, 24, np.zeros((1, 1, 4), np.uint8), None))

    assert data.endswith(tga_codec.FOOTER_SIGNATURE)


def test_thirty_two_bit_output_declares_its_attribute_bits():
    """Undeclared alpha is not alpha to this codec's own reader, so writing it
    undeclared would mean a file we would not read back the same way."""
    rgba = np.zeros((1, 1, 4), np.uint8)
    data = encode(TgaImage(1, 1, 32, rgba, None))

    assert data[17] & 0x0F == 8
    assert (decode(data).pixels[:, :, 3] == 0).all()


def test_twenty_four_bit_output_declares_no_attribute_bits():
    rgba = np.zeros((1, 1, 4), np.uint8)
    rgba[:, :, 3] = 255
    assert encode(TgaImage(1, 1, 24, rgba, None))[17] & 0x0F == 0


@pytest.mark.parametrize(
    "image,message",
    [
        (TgaImage(1, 1, 16, np.zeros((1, 1, 4), np.uint8), None), "not 16-bit"),
        (TgaImage(1, 1, 8, np.zeros((1, 1), np.uint8), None), "needs a colour map"),
        (
            TgaImage(1, 1, 8, np.zeros((1, 1, 4), np.uint8), b"\x00\x00\x00"),
            "needs \\(h,w\\) indices",
        ),
        (TgaImage(1, 1, 24, np.zeros((1, 1), np.uint8), None), "needs \\(h,w,4\\)"),
        (
            TgaImage(1, 1, 8, np.zeros((1, 1), np.uint8), bytes(257 * 3)),
            "do not fit the 8-bit indices",
        ),
        (
            TgaImage(
                1,
                1,
                8,
                np.zeros((1, 1), np.uint8),
                b"\x00\x00\x00",
                palette_alphas=b"\x00",
            ),
            "24-bit colour maps",
        ),
    ],
)
def test_encode_refuses_what_it_cannot_write_and_says_which(image, message):
    with pytest.raises(TgaError, match=message):
        encode(image)


def test_encode_refuses_pixels_that_disagree_with_the_declared_size():
    img = TgaImage(3, 2, 24, np.zeros((4, 4, 4), np.uint8), None)
    with pytest.raises(TgaError, match="but the image declares"):
        encode(img)
