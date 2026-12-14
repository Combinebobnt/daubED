"""The PCX read matrix: 8-bit single-plane, the sub-8-bit planar modes, 24-bit
three-plane truecolour, both encodings, and every place `bytes_per_line` can
disagree with the width.

Every fixture here is hand-built in `tests/pcx_fixtures.py` from `struct`
rather than by our own encoder, so nothing in this file can pass by the
decoder and the encoder sharing a mistake.

The cases are chosen because each one *fails on a plausible wrong
implementation* rather than passing tautologically: scanline padding read as
image, a planar file read as interleaved, a run packet counted with seven bits
instead of six, a pixel byte from 0xC0 up written raw, an image whose width
happens to be even so no padding case is exercised at all.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.io import pcx_codec
from daubed.io.pcx_codec import PcxError, PcxImage, decode, encode
from tests import pcx_fixtures as fx

#: Deliberately not vertically symmetric, and not horizontally either. A
#: symmetric image decodes identically whichever way the rows were read, and
#: 5 wide is odd, so every scanline needs the padding byte the format
#: requires.
ASYMMETRIC = [
    [0, 1, 1, 2, 3],
    [0, 0, 1, 2, 2],
    [3, 0, 0, 1, 0],
]
FOUR_COLOURS = [(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255)]

#: A 5x2 picture with a distinct value in every channel of every pixel, for
#: the truecolour cases. Nothing repeats across channels, so a plane read in
#: the wrong order is visible rather than plausible, and the width is
#: deliberately not 3: at 3 an interleaved read has the same shape as a planar
#: one, so the case that catches it passes on a decoder that gets it wrong.
RGB_CORNERS = [
    [(10, 20, 30), (40, 50, 60), (70, 80, 90), (21, 22, 23), (24, 25, 26)],
    [(11, 12, 13), (14, 15, 16), (17, 18, 19), (27, 28, 29), (31, 32, 33)],
]

EGA_SIXTEEN = [(i * 17, (255 - i * 17) % 256, (i * 3) % 256) for i in range(16)]


def full_palette(n: int = 256):
    return [(i, (255 - i) % 256, (i * 7) % 256) for i in range(n)]


def palette_entries(img):
    raw = np.frombuffer(img.palette, dtype=np.uint8)
    return [tuple(int(v) for v in entry) for entry in raw.reshape(-1, 3)]


# ----------------------------------------------------------------------
# 8-bit single-plane, the mode this program also writes
# ----------------------------------------------------------------------


def test_an_eight_bit_image_round_trips_its_indices_and_its_palette():
    """Indices are what an indexed document is made of, so they are what is
    asserted, not the colours they happen to resolve to."""
    img = decode(fx.indexed_pcx(ASYMMETRIC, full_palette()))

    assert img.bit_depth == 8
    assert np.array_equal(img.pixels, np.array(ASYMMETRIC, dtype=np.uint8))
    assert palette_entries(img) == full_palette()


def test_scanline_padding_is_discarded_rather_than_read_as_image():
    """`bytes_per_line` may exceed the width, and the padding is filled here
    with a value no pixel uses. A decoder that reads a row as `bytes_per_line`
    pixels widens the image; one that reads `width` bytes per row instead of
    per scanline drifts a byte further into the file on every row."""
    data = fx.indexed_pcx(
        ASYMMETRIC, full_palette(), bytes_per_line=12, padding_fill=0xEE
    )
    img = decode(data)

    assert img.pixels.shape == (3, 5)
    assert np.array_equal(img.pixels, np.array(ASYMMETRIC, dtype=np.uint8))
    assert 0xEE not in img.pixels


def test_an_uncompressed_file_decodes_to_its_compressed_twin():
    """Encoding 0 is rare and legal. The two fixtures describe the same image,
    so a decoder that ignores the encoding byte fails one of them.

    The 0xC5 is what makes the pixel comparison discriminating rather than
    decorative: every byte below 0xC0 decodes the same either way, so without
    one a decoder that ran the RLE path over an uncompressed file would agree
    with itself and the assertion would prove only that it did not crash.
    """
    rows = [[0, 1, 0xC5, 2, 3], [0xC5, 0xC5, 1, 2, 2], [3, 0, 0, 1, 0]]
    plain = decode(fx.indexed_pcx(rows, full_palette(), compress=False))
    packed = decode(fx.indexed_pcx(rows, full_palette(), compress=True))

    assert plain.pixels.tolist() == rows
    assert np.array_equal(plain.pixels, packed.pixels)
    assert pcx_codec.RLE_WARNING not in plain.warnings
    assert pcx_codec.RLE_WARNING in packed.warnings


def test_a_non_zero_origin_still_gives_the_size_the_corners_describe():
    """The corners are inclusive and the minima need not be zero. A reader
    that takes `xmax` as the width is one pixel over on every ordinary file
    and badly wrong on this one."""
    head = fx.header(4, 2, xmin=100, ymin=50)
    lines = fx.pack_indices_8([[1, 2, 3, 4], [5, 6, 7, 8]], 4)
    img = decode(fx.build_pcx(head, lines, tail=fx.vga_block(full_palette())))

    assert (img.width, img.height) == (4, 2)
    assert img.pixels.tolist() == [[1, 2, 3, 4], [5, 6, 7, 8]]


def test_a_truecolour_file_is_not_searched_for_a_palette_block_it_cannot_have():
    """`0x0C` is an ordinary pixel byte, so a file whose 769th-from-last byte
    happens to be one would have its image cut short by 768 bytes: about one
    truecolour file in 256, silently, with only a "stream ended short" warning
    to show for it. The 256-colour block exists for version 5 at 8 bits on one
    plane and nowhere else, so that is the only mode searched.

    Sized so the trap is genuinely armed rather than assumed to be: the
    assertion below checks the marker really does land in the pixel data.
    """
    rgb = [[(x, y, 12) for x in range(16)] for y in range(17)]
    data = fx.truecolour_pcx(rgb, compress=False)

    assert data[-fx.VGA_BLOCK] == fx.VGA_MARKER
    img = decode(data)

    assert img.pixels[:, :, :3].tolist() == [[list(p) for p in row] for row in rgb]
    assert img.warnings == []


def test_a_planar_file_is_not_searched_for_a_palette_block_either():
    """The same trap on the other branch. A 1-bit file's pixel data is dense,
    so a stray marker byte in it is if anything likelier.

    The bit pattern is 0x0C in every byte of every scanline, which arms the
    trap wherever the 769th-from-last byte happens to land rather than relying
    on the arithmetic staying true if the fixture is ever resized.
    """
    indices = [[0, 0, 0, 0, 1, 1, 0, 0] * 8 for _ in range(100)]
    data = fx.planar_pcx(
        indices, [(0, 0, 0), (255, 255, 255)], bits_per_pixel=1, nplanes=1,
        compress=False,
    )

    assert data[-fx.VGA_BLOCK] == fx.VGA_MARKER
    img = decode(data)

    assert img.pixels.tolist() == indices
    assert img.warnings == []


def test_an_eight_bit_file_with_no_vga_block_falls_back_to_the_header_palette():
    """A refusal here would be wrong: version 3 files predate the 256-colour
    block entirely, and the image is still readable."""
    img = decode(fx.indexed_pcx(ASYMMETRIC, EGA_SIXTEEN, vga=False, version=3))

    assert pcx_codec.NO_VGA_PALETTE_WARNING in img.warnings
    assert palette_entries(img)[:16] == EGA_SIXTEEN
    assert len(img.palette) == 768


def test_every_palette_read_is_as_long_as_its_own_depth_allows():
    """Why there is no index-past-the-palette rescue here, unlike
    `tga_codec`'s: a TGA colour map declares its own length and is allowed to
    be shorter than the indices need, while a PCX palette is 256 entries at
    8 bits and `1 << depth` below that, so no index can be out of range."""
    assert len(decode(fx.indexed_pcx(ASYMMETRIC, full_palette())).palette) == 768
    assert (
        len(decode(fx.indexed_pcx(ASYMMETRIC, EGA_SIXTEEN, vga=False)).palette) == 768
    )
    assert len(decode(fx.planar_pcx([[0, 15]], EGA_SIXTEEN)).palette) == 48


# ----------------------------------------------------------------------
# The RLE stream itself
# ----------------------------------------------------------------------


def test_the_run_count_is_six_bits_not_seven():
    """0xFF is a run of 63, not of 127. A decoder masking with 0x7F reads
    every long run as roughly twice its length, which shows up as an image
    that is right at the top and progressively wrong down the page.

    The second run is what makes this discriminating: with one run and nothing
    after it, an over-long count is clamped by the image's own size and the
    wrong decoder produces the right picture.
    """
    head = fx.header(8, 9, bytes_per_line=8)
    body = fx.rle_packets([("run", (63, 7)), ("run", (9, 9))])
    img = decode(fx.build_pcx(head, [body], compress=False,
                              tail=fx.vga_block(full_palette())))

    assert img.pixels[0].tolist() == [7] * 8
    assert img.pixels[7].tolist() == [7] * 7 + [9]
    assert img.pixels[8].tolist() == [9] * 8


def test_a_run_packet_may_cross_a_scanline_boundary():
    """The format says a packet should stop at the end of a scanline and real
    writers cross it anyway, so a row-at-a-time decoder drops content from
    those files. Decoded as one flat stream, which is also what makes the
    padding trim a single operation."""
    head = fx.header(3, 2, bytes_per_line=4)
    body = fx.rle_packets([("run", (8, 5))])
    img = decode(fx.build_pcx(head, [body], compress=False,
                              tail=fx.vga_block(full_palette())))

    assert img.pixels.tolist() == [[5, 5, 5], [5, 5, 5]]


def test_a_zero_length_run_packet_consumes_its_byte_and_writes_nothing():
    """0xC0 exactly. Legal to write and meaningless, but a decoder that reads
    it as a run of 64 (or that loops forever on it) is wrong in a way no
    ordinary file would show."""
    head = fx.header(2, 1, bytes_per_line=2)
    body = fx.rle_packets([("run", (0, 9)), ("raw", [4, 6])])
    img = decode(fx.build_pcx(head, [body], compress=False,
                              tail=fx.vga_block(full_palette())))

    assert img.pixels.tolist() == [[4, 6]]


def test_a_stream_that_just_stops_is_read_as_far_as_it_went():
    head = fx.header(4, 2, bytes_per_line=4)
    body = fx.rle_packets([("raw", [1, 2, 3])])
    img = decode(fx.build_pcx(head, [body], compress=False))

    assert img.pixels[0].tolist() == [1, 2, 3, 0]
    assert any("ended" in text and "short" in text for text in img.warnings)


def test_a_short_stream_stops_at_the_palette_rather_than_decoding_it():
    """The reason the palette is located from the end of the file before the
    pixels are decoded rather than after. `0x0C` is an ordinary raw byte in a
    packet stream, so a decoder that runs to the end of the file swallows the
    marker and reads 768 palette bytes as image."""
    head = fx.header(4, 2, bytes_per_line=4)
    body = fx.rle_packets([("raw", [1, 2, 3])])
    img = decode(
        fx.build_pcx(head, [body], compress=False, tail=fx.vga_block(full_palette()))
    )

    assert img.pixels.tolist() == [[1, 2, 3, 0], [0, 0, 0, 0]]
    assert palette_entries(img) == full_palette()


def test_a_truncated_uncompressed_file_is_read_as_far_as_it_goes_and_reported():
    head = fx.header(4, 2, encoding=fx.ENCODING_NONE, bytes_per_line=4)
    img = decode(head + bytes([1, 2, 3, 4, 5]))

    assert img.pixels.tolist() == [[1, 2, 3, 4], [5, 0, 0, 0]]
    assert any("short" in text for text in img.warnings)


# ----------------------------------------------------------------------
# The sub-8-bit planar modes: read, never written
# ----------------------------------------------------------------------


def test_a_four_plane_ega_image_combines_its_planes_into_one_index():
    """Plane 0 is the low bit. A decoder that reads the planes in the other
    order produces a bit-reversed index, which for a 16-colour palette is a
    plausible-looking picture in the wrong colours."""
    indices = [[0, 1, 2, 3, 15], [15, 14, 13, 12, 0]]
    img = decode(fx.planar_pcx(indices, EGA_SIXTEEN))

    assert img.bit_depth == 4
    assert img.pixels.tolist() == indices
    assert palette_entries(img) == EGA_SIXTEEN


def test_a_four_bit_packed_image_reads_two_pixels_per_byte_high_nibble_first():
    indices = [[0, 1, 2, 3, 15], [15, 14, 13, 12, 0]]
    img = decode(fx.planar_pcx(indices, EGA_SIXTEEN, bits_per_pixel=4, nplanes=1))

    assert img.bit_depth == 4
    assert img.pixels.tolist() == indices


def test_a_one_bit_image_reads_the_most_significant_bit_as_the_first_pixel():
    """9 wide, so the last byte of every scanline holds one real pixel and
    seven bits of padding: a decoder that trims to whole bytes loses it."""
    indices = [[0, 1, 1, 0, 1, 0, 0, 0, 1], [1, 0, 0, 1, 0, 1, 1, 1, 0]]
    img = decode(
        fx.planar_pcx(
            indices, [(0, 0, 0), (255, 255, 255)], bits_per_pixel=1, nplanes=1
        )
    )

    assert img.bit_depth == 1
    assert img.pixels.tolist() == indices
    assert palette_entries(img) == [(0, 0, 0), (255, 255, 255)]


def test_a_two_bit_image_reads_four_pixels_per_byte():
    indices = [[0, 1, 2, 3, 3], [3, 2, 1, 0, 1]]
    palette = [(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255)]
    img = decode(fx.planar_pcx(indices, palette, bits_per_pixel=2, nplanes=1))

    assert img.bit_depth == 2
    assert img.pixels.tolist() == indices
    assert palette_entries(img) == palette


def test_an_entirely_black_header_palette_becomes_a_grey_ramp_and_says_so():
    """Black on black is an image the user cannot see at all, and the writer
    that left the block blank did not mean sixteen shades of nothing. The
    indices are untouched, so the real colours are one palette edit away."""
    indices = [[0, 1, 2, 3]]
    img = decode(fx.planar_pcx(indices, [(0, 0, 0)] * 4, bits_per_pixel=2, nplanes=1))

    assert img.pixels.tolist() == indices
    assert palette_entries(img) == [(0, 0, 0), (85, 85, 85), (170, 170, 170), (255,) * 3]
    assert any("grey ramp" in text for text in img.warnings)


# ----------------------------------------------------------------------
# 24-bit truecolour
# ----------------------------------------------------------------------


def test_a_truecolour_image_is_planar_rather_than_interleaved():
    """Three whole scanlines per row, red then green then blue. Read as
    interleaved RGB triples it produces a picture rather than an error, which
    is exactly why this is asserted channel by channel."""
    img = decode(fx.truecolour_pcx(RGB_CORNERS))

    assert img.bit_depth == 24
    assert img.palette is None
    assert img.pixels[:, :, :3].tolist() == [
        [list(p) for p in row] for row in RGB_CORNERS
    ]


def test_a_truecolour_image_comes_back_fully_opaque_because_pcx_has_no_alpha():
    img = decode(fx.truecolour_pcx(RGB_CORNERS))

    assert (img.pixels[:, :, 3] == 255).all()


def test_truecolour_scanline_padding_is_discarded_on_every_plane():
    """The padding case that a single-plane test cannot reach: three pad runs
    per row rather than one, so an off-by-one shifts the channels against each
    other. This is the exact shape Pillow 12.3.0 gets wrong at width 3."""
    img = decode(fx.truecolour_pcx(RGB_CORNERS, bytes_per_line=8, padding_fill=0xEE))

    assert img.pixels[:, :, :3].tolist() == [
        [list(p) for p in row] for row in RGB_CORNERS
    ]


# ----------------------------------------------------------------------
# Refusals
# ----------------------------------------------------------------------


def test_a_file_too_short_to_hold_a_header_says_so():
    with pytest.raises(PcxError, match="too short to be a PCX"):
        decode(b"\x0a\x05\x01\x08")


@pytest.mark.parametrize(
    "head,message",
    [
        (fx.header(2, 2, manufacturer=0x42), "every PCX begins with"),
        (fx.header(2, 2, version=9), "version 9"),
        (fx.header(2, 2, encoding=7), "encoding 7"),
        (fx.header(2, 2, bits_per_pixel=3), "3 bits per plane"),
        (fx.header(2, 2, nplanes=7), "7 colour planes"),
        (fx.header(2, 2, bits_per_pixel=8, nplanes=4), "not a mode this program reads"),
    ],
)
def test_a_refused_variant_names_what_it_refused(head, message):
    with pytest.raises(PcxError, match=message):
        decode(head + bytes(64))


def test_absurd_dimensions_are_refused_before_anything_is_allocated():
    with pytest.raises(PcxError, match="will allocate"):
        decode(fx.header(65535, 65535, bytes_per_line=2) + bytes(64))


def test_an_absurd_scanline_length_is_refused_separately_from_the_pixel_count():
    """Its own 16-bit field, so a corrupt one names a buffer far larger than
    the image it describes while the width and height stay reasonable."""
    with pytest.raises(PcxError, match="scanlines"):
        decode(fx.header(16, 60000, bytes_per_line=65534) + bytes(64))


def test_a_scanline_too_short_for_the_width_is_widened_and_reported():
    head = fx.header(8, 1, bytes_per_line=2)
    img = decode(head + fx.rle_line(bytes([1, 2, 3, 4, 5, 6, 7, 8])))

    assert img.pixels.tolist() == [[1, 2, 3, 4, 5, 6, 7, 8]]
    assert any("too few" in text for text in img.warnings)


def test_an_odd_scanline_length_is_read_as_written_rather_than_refused():
    """The format requires an even one and files with an odd one exist. Read
    as written, because rounding it up would shift every row after the first."""
    head = fx.header(3, 2, bytes_per_line=3)
    lines = fx.pack_indices_8([[1, 2, 3], [4, 5, 6]], 3)
    img = decode(fx.build_pcx(head, lines, tail=fx.vga_block(full_palette())))

    assert img.pixels.tolist() == [[1, 2, 3], [4, 5, 6]]
    assert any("odd scanline length" in text for text in img.warnings)


# ----------------------------------------------------------------------
# encode
# ----------------------------------------------------------------------


def indexed_image(pixels, entries: int = 256) -> PcxImage:
    rows = np.array(pixels, dtype=np.uint8)
    palette = b"".join(bytes(e) for e in full_palette(entries))
    return PcxImage(rows.shape[1], rows.shape[0], 8, rows, palette)


def test_a_written_file_survives_our_own_decoder():
    img = indexed_image(ASYMMETRIC)

    assert np.array_equal(decode(encode(img)).pixels, img.pixels)


def test_every_byte_from_the_run_marker_up_is_written_as_a_run_not_raw():
    """The encoder bug this format has that BMP's and TGA's do not. A pixel
    byte of 0xC0 or above written literally is read back as the head of a
    packet, so it swallows the byte after it and corrupts the whole rest of
    the scanline, not one pixel. Doom's palettes use that range heavily.
    """
    hazard = [[0xC0, 0x37, 0xFF, 0x01, 0xC1, 0xBF]]
    written = encode(indexed_image(hazard))

    assert decode(written).pixels.tolist() == hazard


def test_a_run_longer_than_the_maximum_packet_is_split_rather_than_wrapped():
    """A run of 200 needs four packets. An encoder that writes the count into
    six bits without splitting emits 200 & 0x3F, which is 8."""
    row = [[7] * 200]
    assert decode(encode(indexed_image(row))).pixels.tolist() == row


def test_a_written_scanline_is_padded_to_an_even_length():
    """The format requires it, and a reader trusting the header's own
    `bytes_per_line` over the width would read a 5-wide image as 5 bytes per
    row while every writer emits 6."""
    written = encode(indexed_image(ASYMMETRIC))
    (_, _, _, _, _, _, _, _, _, _, _, _, _, bytes_per_line, *_) = (
        pcx_codec.HEADER.unpack_from(written, 0)
    )

    assert bytes_per_line == 6
    assert bytes_per_line % 2 == 0


def test_a_written_palette_is_padded_to_the_full_two_hundred_and_fifty_six():
    """The block behind the marker is a fixed size, so a short palette is
    padded rather than the file being written without one. This is the one
    fidelity BMP and TGA have that PCX does not: both keep the palette's own
    length, and PCX has no field for it."""
    written = encode(indexed_image([[0, 1]], entries=4))

    assert written[-769] == pcx_codec.VGA_MARKER
    assert len(written) - written.rindex(bytes((pcx_codec.VGA_MARKER,))) == 769
    assert len(decode(written).palette) // 3 == 256


def test_a_written_file_declares_version_five():
    written = encode(indexed_image(ASYMMETRIC))

    assert written[0] == pcx_codec.MANUFACTURER
    assert written[1] == pcx_codec.WRITTEN_VERSION
    assert written[2] == pcx_codec.ENCODING_RLE


@pytest.mark.parametrize("width", [1, 2, 3, 5, 8])
def test_a_truecolour_image_survives_our_own_round_trip_at_every_width(width):
    """Parametrised over widths rather than run once because the padding only
    exists at odd ones, and because Pillow 12.3.0 fails this exact test at
    widths 1 and 3."""
    pixels = np.zeros((2, width, 4), dtype=np.uint8)
    pixels[:, :, 0] = np.arange(2 * width, dtype=np.uint8).reshape(2, width)
    pixels[:, :, 1] = 0xC0
    pixels[:, :, 2] = 90
    pixels[:, :, 3] = 255
    img = PcxImage(width, 2, 24, pixels, None)

    assert np.array_equal(decode(encode(img)).pixels, pixels)


def test_a_written_truecolour_file_drops_alpha_because_the_format_has_none():
    pixels = np.full((1, 2, 4), 40, dtype=np.uint8)
    pixels[:, :, 3] = 0
    written = encode(PcxImage(2, 1, 24, pixels, None))

    assert (decode(written).pixels[:, :, 3] == 255).all()


@pytest.mark.parametrize(
    "image,message",
    [
        (PcxImage(1, 1, 4, np.zeros((1, 1), np.uint8), b"\x00\x00\x00"), "not 4-bit"),
        (PcxImage(1, 1, 32, np.zeros((1, 1, 4), np.uint8), None), "not 32-bit"),
        (PcxImage(1, 1, 8, np.zeros((1, 1), np.uint8), None), "needs a palette"),
        (PcxImage(1, 1, 8, np.zeros((1, 1, 4), np.uint8), b"\x00" * 3), "needs \\(h,w\\)"),
        (PcxImage(1, 1, 24, np.zeros((1, 1), np.uint8), None), "needs \\(h,w,4\\)"),
        (PcxImage(1, 1, 8, np.zeros((1, 1), np.uint8), b"\x00" * 771), "limit 256"),
    ],
)
def test_encode_refuses_what_it_cannot_write_and_says_which(image, message):
    with pytest.raises(PcxError, match=message):
        encode(image)


def test_encode_refuses_pixels_that_disagree_with_the_declared_size():
    img = PcxImage(9, 9, 8, np.zeros((2, 2), np.uint8), b"\x00" * 3)

    with pytest.raises(PcxError, match="but the image declares"):
        encode(img)


# ----------------------------------------------------------------------
# Pillow as an independent oracle, in both directions
# ----------------------------------------------------------------------


def test_pillow_reads_back_the_indices_and_palette_we_wrote(tmp_path):
    """Pillow's 8-bit PCX path is the one this codec measured as faithful, so
    it is usable as a second opinion on our writer. Its truecolour path is
    not, which is why nothing here asks it about one."""
    from PIL import Image

    pixels = np.array([[0xC0, 0x37, 0xFF, 1], [5, 5, 5, 0xC1]], dtype=np.uint8)
    palette = b"".join(bytes(e) for e in full_palette())
    out = tmp_path / "ours.pcx"
    out.write_bytes(encode(PcxImage(4, 2, 8, pixels, palette)))

    with Image.open(out) as loaded:
        assert loaded.mode == "P"
        assert np.array_equal(np.array(loaded), pixels)
        assert bytes(loaded.getpalette()) == palette


def test_pillow_written_files_decode_to_the_pixels_pillow_meant(tmp_path):
    """The other direction: a file this codec never touched, written by an
    encoder with its own idea of run boundaries and scanline padding."""
    from PIL import Image

    palette = b"".join(bytes(e) for e in full_palette())
    data = bytes((i * 13) % 256 for i in range(35))
    source = Image.new("P", (7, 5))
    source.putpalette(list(palette))
    source.frombytes(data)
    out = tmp_path / "theirs.pcx"
    source.save(out)

    img = decode(out.read_bytes())

    assert np.array_equal(img.pixels, np.frombuffer(data, np.uint8).reshape(5, 7))
    assert img.palette == palette


def test_a_pillow_written_one_bit_file_reads_as_one_bit_indices(tmp_path):
    """Pillow writes 1-bit PCX and cannot write 4-bit at all, so this covers
    the half of the planar range an independent writer can reach."""
    from PIL import Image

    source = Image.new("1", (9, 3))
    source.frombytes(bytes([0b10110000, 0b10000000, 0b01001000, 0, 0xFF, 0x80]))
    out = tmp_path / "mono.pcx"
    source.save(out)

    img = decode(out.read_bytes())

    assert img.bit_depth == 1
    assert np.array_equal(img.pixels, np.array(source, dtype=np.uint8))
