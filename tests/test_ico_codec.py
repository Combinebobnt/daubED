"""Byte-level ICO/CUR tests: the directory, the entry choice, and the DIB payload's
XOR image and AND mask, against hand-built fixtures from `tests/ico_fixtures.py`,
then the byte layout the encoder writes.
"""

from __future__ import annotations

import struct

import ico_fixtures as fx
import numpy as np
import pytest

from daubed.io import bmp_codec, ico_codec
from daubed.io.ico_codec import (
    IcoEntry,
    IcoError,
    choose_entry,
    decode_dib,
    parse_directory,
    read_container,
)

RED, GREEN, BLUE, WHITE = (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255)


# ----------------------------------------------------------------------
# The directory and the entry choice
# ----------------------------------------------------------------------


def test_the_directory_reads_sizes_and_a_stored_zero_means_256():
    payload = fx.dib([[RED + (255,)]], 32)
    file = fx.container(
        [fx.entry_spec(payload, 256, 256, bits=32), fx.entry_spec(payload, 16, 16, bits=8)]
    )
    is_cursor, entries = parse_directory(file)
    assert not is_cursor
    assert [(e.width, e.height, e.bit_count) for e in entries] == [(256, 256, 32), (16, 16, 8)]


def test_a_type_two_file_is_a_cursor_whatever_it_is_named_and_its_words_are_a_hotspot():
    payload = fx.dib([[RED + (255,)]], 32)
    file = fx.container([fx.entry_spec(payload, 1, 1, hotspot=(7, 3))], cursor=True)
    is_cursor, entries = parse_directory(file)
    assert is_cursor
    assert entries[0].hotspot == (7, 3)
    # The bit-count word is not a bit count for a cursor, so it is not read as one.
    assert entries[0].bit_count == 0


@pytest.mark.parametrize(
    "data, message",
    [
        (b"", "too short"),
        (struct.pack("<HHH", 1, 1, 1), "reserved"),
        (struct.pack("<HHH", 0, 3, 1), "type 3"),
        (struct.pack("<HHH", 0, 1, 0), "no images"),
        (struct.pack("<HHH", 0, 1, 2) + bytes(16), "cut short"),
    ],
)
def test_malformed_directories_are_refused_by_name(data, message):
    with pytest.raises(IcoError, match=message):
        parse_directory(data)


def test_choose_entry_ranks_by_area_then_bit_count_without_decoding_anything():
    entries = [
        IcoEntry(32, 32, 8, 0, 0),
        IcoEntry(48, 48, 4, 0, 0),
        IcoEntry(48, 48, 32, 0, 0),
        IcoEntry(16, 64, 32, 0, 0),
    ]
    assert choose_entry(entries) is entries[2]


def test_the_largest_entry_is_chosen_even_when_it_is_not_first():
    small = fx.dib([[RED + (255,)] * 2] * 2, 32)
    big = fx.dib([[GREEN + (255,)] * 4] * 4, 32)
    file = fx.container([fx.entry_spec(small, 2, 2), fx.entry_spec(big, 4, 4)])
    chosen = read_container(file)
    assert (chosen.entry.width, chosen.entry.height) == (4, 4)
    # Content that only the largest entry has, so taking the wrong one fails.
    assert decode_dib(chosen.payload, chosen.entry).pixels[0, 0].tolist() == [0, 255, 0, 255]


def test_equal_sizes_break_the_tie_on_the_higher_bit_count():
    a = fx.dib([[RED + (255,)]], 32)
    b = fx.dib([[0]], 8, palette=[GREEN])
    file = fx.container(
        [fx.entry_spec(b, 1, 1, bits=8), fx.entry_spec(a, 1, 1, bits=32)]
    )
    assert read_container(file).entry.bit_count == 32


def test_extra_sizes_are_named_in_a_warning_and_a_lone_entry_has_none():
    a = fx.dib([[RED + (255,)]], 32)
    file = fx.container(
        [fx.entry_spec(a, 16, 16), fx.entry_spec(a, 32, 32), fx.entry_spec(a, 48, 48)]
    )
    (warning,) = read_container(file).warnings
    assert "2 other sizes" in warning and "16x16" in warning and "32x32" in warning
    assert "48x48 image" in warning
    assert read_container(fx.single([[RED + (255,)]], 32)).warnings == []


def test_a_png_payload_is_recognised_by_its_magic():
    file = fx.container([fx.entry_spec(ico_codec.PNG_MAGIC + b"rest", 1, 1)])
    assert read_container(file).is_png
    assert not read_container(fx.single([[RED + (255,)]], 32)).is_png


def test_an_entry_pointing_past_the_end_of_the_file_is_refused():
    payload = fx.dib([[RED + (255,)]], 32)
    data = bytearray(fx.container([fx.entry_spec(payload, 1, 1)]))
    struct.pack_into("<I", data, 6 + 12, 10**6)
    with pytest.raises(IcoError, match="past the end"):
        read_container(bytes(data))


def test_a_wrong_recorded_payload_size_falls_back_to_the_rest_of_the_file():
    payload = fx.dib([[RED + (255,)]], 32)
    data = bytearray(fx.container([fx.entry_spec(payload, 1, 1)]))
    struct.pack_into("<I", data, 6 + 8, len(payload) + 500)
    assert read_container(bytes(data)).payload == payload


# ----------------------------------------------------------------------
# The DIB: depths, the flip, the XOR/AND split
# ----------------------------------------------------------------------


def test_the_dib_is_flipped_bottom_up_and_the_mask_with_it():
    # Asymmetric top to bottom: a missing flip would swap rows 0 and 2.
    rows = [[(1, 2, 3, 255)], [(4, 5, 6, 255)], [(7, 8, 9, 255)]]
    mask = [[1], [0], [0]]
    img = decode_dib(fx.dib(rows, 32, mask=mask))
    assert img.pixels[:, 0, 0].tolist() == [1, 4, 7]
    assert img.and_mask[:, 0].tolist() == [True, False, False]


@pytest.mark.parametrize(
    "bit_count, width",
    [(1, 33), (4, 9), (8, 5), (24, 3), (32, 2)],
)
def test_the_xor_and_and_mask_are_split_where_their_own_strides_put_them(bit_count, width):
    """At width 4 the XOR and mask strides coincide for 4 and 8 bpp, so a small
    fixture cannot fail on a bad split. These widths make them differ."""
    height = 3
    limit = 1 << min(bit_count, 8)
    if bit_count <= 8:
        rows = [[(x * 3 + y * 5 + 1) % limit for x in range(width)] for y in range(height)]
        palette = [((i * 40) % 256, (i * 7) % 256, i % 256) for i in range(limit)]
    else:
        pixel = (lambda x, y: (x * 9 + y, y * 20, x + 3, 255)) if bit_count == 32 else (
            lambda x, y: (x * 9 + y, y * 20, x + 3)
        )
        rows = [[pixel(x, y) for x in range(width)] for y in range(height)]
        palette = None
    mask = [[(x + y) % 2 for x in range(width)] for y in range(height)]
    if bit_count in (4, 8, 24):
        assert fx.xor_stride(width, bit_count) != fx.mask_stride(width)
    img = decode_dib(fx.dib(rows, bit_count, palette=palette, mask=mask))
    assert img.and_mask.astype(int).tolist() == mask
    if bit_count <= 8:
        assert img.pixels.tolist() == rows
        assert img.palette == bytes(v for e in palette for v in e)
    else:
        assert img.pixels[..., :3].tolist() == [[list(p[:3]) for p in r] for r in rows]


def test_a_thirty_two_bit_entry_with_real_alpha_keeps_it_and_marks_it_authoritative():
    img = decode_dib(fx.dib([[(1, 2, 3, 77), (4, 5, 6, 0)]], 32, mask=[[1, 1]]))
    assert img.has_alpha
    assert img.pixels[0, :, 3].tolist() == [77, 0]


def test_a_thirty_two_bit_entry_with_all_zero_alpha_falls_back_to_its_mask_quietly():
    img = decode_dib(fx.dib([[(1, 2, 3, 0), (4, 5, 6, 0)]], 32, mask=[[1, 0]]))
    assert not img.has_alpha
    assert img.pixels[0, :, 3].tolist() == [255, 255]  # forced opaque by the BMP tier
    assert img.and_mask.tolist() == [[True, False]]
    # The inherited "this 32-bit BMP declares no alpha" sentence is about a file
    # the user never opened.
    assert img.warnings == []


def test_inherited_warnings_say_icon_not_bmp():
    # Index 5 in a two-entry table: bmp_codec pads and warns about "this BMP".
    img = decode_dib(fx.dib([[0, 5]], 8, palette=[RED, GREEN], clr_used=2))
    assert img.warnings and all("BMP" not in w for w in img.warnings)
    assert any("icon" in w for w in img.warnings)


def test_a_missing_mask_reads_as_opaque_and_says_so_except_under_real_alpha():
    img = decode_dib(fx.dib([[RED]], 24, omit_mask=True))
    assert img.and_mask is None and ico_codec.MASK_MISSING_WARNING in img.warnings
    quiet = decode_dib(fx.dib([[RED + (9,)]], 32, omit_mask=True))
    assert quiet.and_mask is None and quiet.warnings == []


def test_the_hotspot_travels_with_the_entry():
    file = fx.single([[RED + (255,)]] * 2, 32, cursor=True, hotspot=(1, 0))
    chosen = read_container(file)
    assert decode_dib(chosen.payload, chosen.entry).hotspot == (1, 0)


@pytest.mark.parametrize(
    "kw, message",
    [
        (dict(height_field=3), "even and positive"),
        (dict(height_field=0), "even and positive"),
        (dict(compression=5), "BI_PNG"),
        (dict(compression=4), "BI_JPEG"),
        (dict(compression=1), "compression 1"),
    ],
)
def test_unreadable_dib_shapes_are_refused_by_name(kw, message):
    with pytest.raises(IcoError, match=message):
        decode_dib(fx.dib([[RED + (255,)]], 32, **kw))


def test_a_core_header_and_an_odd_bit_count_are_refused_by_name():
    with pytest.raises(IcoError, match="12-byte DIB header"):
        decode_dib(struct.pack("<IHHHH", 12, 1, 2, 1, 8) + bytes(40))
    payload = bytearray(fx.dib([[0]], 8, palette=[RED]))
    struct.pack_into("<H", payload, 14, 2)
    with pytest.raises(IcoError, match="2-bit"):
        decode_dib(bytes(payload))


def test_v4_and_v5_headers_are_read():
    for size in (108, 124):
        img = decode_dib(fx.dib([[(1, 2, 3, 200)]] * 2, 32, header_size=size))
        assert img.pixels.shape[:2] == (2, 1)


def test_dimensions_no_real_icon_has_are_refused_before_allocating():
    payload = bytearray(fx.dib([[RED + (255,)]], 32))
    struct.pack_into("<i", payload, 4, 1 << 20)
    struct.pack_into("<i", payload, 8, 1 << 21)
    with pytest.raises(IcoError, match="too large"):
        decode_dib(bytes(payload))


def test_indexed_pixels_come_back_as_numpy_uint8_indices():
    img = decode_dib(fx.dib([[0, 1], [1, 0]], 4, palette=[RED, GREEN]))
    assert img.pixels.dtype == np.uint8 and img.bit_depth == 4


# ----------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------

PALETTE3 = bytes(RED + GREEN + BLUE)


def test_the_colour_table_is_padded_to_the_full_depth_and_clr_used_says_so():
    pixels = np.array([[0, 1, 2]], dtype=np.uint8)
    dib = ico_codec.encode_dib(3, 1, 4, pixels, PALETTE3, np.zeros((1, 3), bool))
    fields = bmp_codec.INFO_HEADER.unpack_from(dib, 0)
    assert fields[0] == 40 and fields[2] == 2 and fields[4] == 4
    assert fields[9] == 16  # biClrUsed: the padded length, not 3
    table = dib[40 : 40 + 16 * 4]
    assert table[:12] == bytes((0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0, 0))
    assert table[12:] == bytes(13 * 4)
    xor, mask = 4, 4
    assert fields[6] == xor + mask and len(dib) == 40 + 64 + xor + mask


@pytest.mark.parametrize("bit_count, width", [(1, 33), (4, 9), (8, 5), (32, 3)])
def test_the_and_mask_is_the_tail_of_the_payload_at_its_own_stride(bit_count, width):
    """At every depth the mask is 1bpp with 4-byte rows, bottom-up, and ends the
    payload, which is where Pillow looks for it."""
    height = 3
    if bit_count == 32:
        pixels = np.zeros((height, width, 4), np.uint8)
        palette = None
    else:
        pixels = np.zeros((height, width), np.uint8)
        palette = PALETTE3[:6]
    mask = np.zeros((height, width), bool)
    mask[0, width - 1] = True  # top row, last column
    dib = ico_codec.encode_dib(width, height, bit_count, pixels, palette, mask)
    stride = fx.mask_stride(width)
    tail = dib[-stride * height :]
    last_row = tail[:stride]  # bottom-up, so the top row is written last
    top_row = tail[-stride:]
    assert last_row == bytes(stride)
    bit = width - 1
    assert top_row[bit // 8] == 0x80 >> (bit % 8)


def test_a_side_of_256_is_stored_as_directory_byte_zero():
    data = ico_codec.encode_container(b"x", 256, 1, bit_count=32, colour_count=0)
    assert data[6] == 0 and data[7] == 1
    _cursor, entries = parse_directory(data)
    assert (entries[0].width, entries[0].height) == (256, 1)


def test_an_icon_directory_holds_planes_and_bit_count_and_a_cursor_its_hotspot():
    icon = ico_codec.encode_container(b"abc", 2, 2, bit_count=4, colour_count=16)
    assert struct.unpack_from("<HHH", icon, 0) == (0, 1, 1)
    assert struct.unpack_from("<BBBBHHII", icon, 6) == (2, 2, 16, 0, 1, 4, 3, 22)
    cursor = ico_codec.encode_container(b"abc", 2, 2, bit_count=4, colour_count=16, hotspot=(1, 0))
    assert struct.unpack_from("<HHH", cursor, 0) == (0, 2, 1)
    assert struct.unpack_from("<HH", cursor, 10) == (1, 0)
    assert cursor[22:] == b"abc"


@pytest.mark.parametrize(
    "kw, message",
    [
        (dict(width=257, height=1), "outside 1..256"),
        (dict(width=4, height=4, hotspot=(4, 0)), "outside a 4x4"),
        (dict(width=4, height=4, hotspot=(0, -1)), "outside a 4x4"),
    ],
)
def test_the_container_refuses_what_it_cannot_store(kw, message):
    with pytest.raises(IcoError, match=message):
        ico_codec.encode_container(b"x", bit_count=32, colour_count=0, **kw)


def test_the_encoder_refuses_a_depth_or_index_it_cannot_write():
    one = np.zeros((1, 1), np.uint8)
    with pytest.raises(IcoError, match="not 24-bit"):
        ico_codec.encode_dib(1, 1, 24, np.zeros((1, 1, 4), np.uint8), None, one.astype(bool))
    with pytest.raises(IcoError, match="does not fit 1 bits"):
        ico_codec.encode_dib(1, 1, 1, one + 2, PALETTE3[:6], one.astype(bool))
