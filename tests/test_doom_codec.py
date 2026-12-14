"""Doom picture/flat byte format: `doom_codec.decode_picture`/`encode_picture`
and `decode_flat`/`encode_flat`, no Document, no Qt.

Decode tests cross-check against `doom_fixtures.reference_decode_picture`, an
independently-written implementation of the same format, rather than only
against fixtures built by this project's own encoder: a decoder and an
encoder that share a bug agree with each other and still be wrong.

Encoder tests both round-trip through the real decoder and inspect the
produced bytes directly, since a round trip alone cannot tell a correct pad
byte from a correct-looking accident, or a real row-128 split from one that
happens not to matter for the pixels chosen.
"""

from __future__ import annotations

import struct

import numpy as np
import pytest

from daubed.io.doom_codec import (
    DoomLumpError,
    FlatImage,
    PictureImage,
    decode_flat,
    decode_picture,
    encode_flat,
    encode_picture,
    flat_size_for,
    looks_like_picture,
)
from tests import doom_fixtures as fx


def grid_to_indices_covered(width, height, grid):
    indices = np.zeros((height, width), dtype=np.uint8)
    covered = np.zeros((height, width), dtype=bool)
    for y in range(height):
        for x in range(width):
            value = grid[y][x]
            if value is not None:
                indices[y, x] = value
                covered[y, x] = True
    return indices, covered


# ----------------------------------------------------------------------
# Absolute topdeltas
# ----------------------------------------------------------------------


def test_absolute_topdeltas_place_posts_at_their_declared_row():
    columns = [[(0, [1, 2, 3])], [(5, [9, 9])]]
    data = fx.build_picture(2, 8, 0, 0, columns)

    img = decode_picture(data)

    assert (img.width, img.height) == (2, 8)
    assert list(img.indices[0:3, 0]) == [1, 2, 3]
    assert bool(img.covered[0, 0]) and bool(img.covered[2, 0])
    assert not bool(img.covered[3, 0])
    assert list(img.indices[5:7, 1]) == [9, 9]


def test_absolute_topdeltas_cross_checked_against_the_reference_decoder():
    columns = [[(0, [1, 2, 3]), (6, [4, 5])], [(2, [7])]]
    data = fx.build_picture(2, 10, 3, -4, columns)

    img = decode_picture(data)
    width, height, left, top, grid = fx.reference_decode_picture(data)
    ref_indices, ref_covered = grid_to_indices_covered(width, height, grid)

    assert (img.width, img.height, img.left, img.top) == (width, height, left, top)
    assert np.array_equal(img.indices, ref_indices)
    assert np.array_equal(img.covered, ref_covered)


# ----------------------------------------------------------------------
# Cumulative topdeltas (the DeePsea rule)
# ----------------------------------------------------------------------


def test_cumulative_topdelta_adds_onto_the_running_top():
    # First post is absolute at row 10 (10 > the initial top of -1). The
    # second post's topdelta 5 is <= the running top (10), so per the
    # DeePsea rule it is added rather than replacing it: row 15, not row 5.
    columns = [[(10, [1, 1, 1]), (5, [2, 2])]]
    data = fx.build_picture(1, 20, 0, 0, columns)

    img = decode_picture(data)

    assert list(img.indices[10:13, 0]) == [1, 1, 1]
    assert list(img.indices[15:17, 0]) == [2, 2]
    assert not bool(img.covered[13, 0])
    assert not bool(img.covered[5, 0])


# ----------------------------------------------------------------------
# Terminator, pad bytes, clipping, empty column
# ----------------------------------------------------------------------


def test_terminator_stops_the_column_walk():
    data = fx.build_picture(1, 4, 0, 0, [[(0, [7])]])
    # Bytes that would look like another valid post if the 0xFF terminator
    # were not honoured.
    data += bytes((0, 3, 1, 1, 1, 1, 1))

    img = decode_picture(data)

    assert list(img.indices[0:1, 0]) == [7]
    assert int(img.covered.sum()) == 1


def test_pad_bytes_are_ignored_on_read():
    post = fx.pack_post(0, [1, 2, 3], pad_pre=99, pad_post=99)
    data = fx.build_picture(1, 4, 0, 0, [[post]])

    img = decode_picture(data)

    assert list(img.indices[0:3, 0]) == [1, 2, 3]


def test_a_post_extending_past_the_bottom_is_clipped_not_an_error():
    columns = [[(6, [1, 2, 3, 4, 5])]]  # would run rows 6..10, height is 9
    data = fx.build_picture(1, 9, 0, 0, columns)

    img = decode_picture(data)

    assert list(img.indices[6:9, 0]) == [1, 2, 3]
    assert int(img.covered[:, 0].sum()) == 3


def test_an_empty_column_decodes_to_nothing_covered():
    columns = [[], [(0, [1])]]
    data = fx.build_picture(2, 5, 0, 0, columns)

    img = decode_picture(data)

    assert not img.covered[:, 0].any()
    assert bool(img.covered[0, 1])


# ----------------------------------------------------------------------
# Tall patches: the row_off == 254 dummy post and relative topdeltas
# ----------------------------------------------------------------------


def test_tall_patch_uses_relative_topdeltas_after_the_254_dummy_post():
    height = 300
    covered = np.ones((height, 1), dtype=bool)
    indices = (np.arange(height, dtype=np.uint8) % 250 + 1).reshape(height, 1)
    img = PictureImage(width=1, height=height, left=0, top=0, indices=indices, covered=covered)

    data = encode_picture(img)

    assert b"\xfe\x00\x00\x00" in data  # the dummy post: row_off 254, length 0

    width, dec_height, left, top, grid = fx.reference_decode_picture(data)
    ref_indices, ref_covered = grid_to_indices_covered(width, dec_height, grid)
    assert np.array_equal(ref_indices, indices)
    assert ref_covered.all()

    decoded = decode_picture(data)
    assert np.array_equal(decoded.indices, indices)
    assert decoded.covered.all()


def test_tall_patch_byte_layout_is_exactly_absolute_dummy_then_relative():
    height = 256
    covered = np.ones((height, 1), dtype=bool)
    indices = (np.arange(height, dtype=np.uint8) % 250 + 1).reshape(height, 1)
    img = PictureImage(width=1, height=height, left=0, top=0, indices=indices, covered=covered)

    data = encode_picture(img)
    pos = struct.unpack_from("<I", data, 8)[0]

    row_off, length = data[pos], data[pos + 1]
    assert (row_off, length) == (0, 254)
    pos += length + 4

    row_off, length = data[pos], data[pos + 1]
    assert (row_off, length) == (254, 0)
    pos += length + 4

    row_off, length = data[pos], data[pos + 1]
    assert (row_off, length) == (0, 2)
    pos += length + 4

    assert data[pos] == 0xFF


def test_a_genuine_256_tall_patch_is_not_misdetected_as_a_raw_dump():
    height = 256
    covered = np.ones((height, 1), dtype=bool)
    indices = (np.arange(height, dtype=np.uint8) % 250 + 1).reshape(height, 1)
    img = PictureImage(width=1, height=height, left=3, top=-2, indices=indices, covered=covered)

    data = encode_picture(img)
    decoded = decode_picture(data)

    assert (decoded.left, decoded.top) == (3, -2)
    assert np.array_equal(decoded.indices, indices)
    assert decoded.covered.all()


# ----------------------------------------------------------------------
# Short patches: the forced post break at row 128
# ----------------------------------------------------------------------


def test_short_patch_forces_a_post_break_at_row_128():
    height = 200
    covered = np.ones((height, 1), dtype=bool)
    indices = (np.arange(height, dtype=np.uint8) % 200 + 1).reshape(height, 1)
    img = PictureImage(width=1, height=height, left=0, top=0, indices=indices, covered=covered)

    data = encode_picture(img)
    pos = struct.unpack_from("<I", data, 8)[0]

    row_off_1, length_1 = data[pos], data[pos + 1]
    assert (row_off_1, length_1) == (0, 128)
    next_pos = pos + length_1 + 4
    row_off_2, length_2 = data[next_pos], data[next_pos + 1]
    assert (row_off_2, length_2) == (128, height - 128)

    width, dec_height, _left, _top, grid = fx.reference_decode_picture(data)
    ref_indices, ref_covered = grid_to_indices_covered(width, dec_height, grid)
    assert np.array_equal(ref_indices, indices)
    assert ref_covered.all()


# ----------------------------------------------------------------------
# Pad bytes duplicate the post's first/last pixel, on encode
# ----------------------------------------------------------------------


def test_encode_duplicates_the_first_and_last_pixel_into_the_pad_bytes():
    covered = np.array([[True], [True], [True], [False]], dtype=bool)
    indices = np.array([[5], [6], [7], [0]], dtype=np.uint8)
    img = PictureImage(width=1, height=4, left=0, top=0, indices=indices, covered=covered)

    data = encode_picture(img)
    pos = struct.unpack_from("<I", data, 8)[0]
    row_off, length, pad_pre = data[pos], data[pos + 1], data[pos + 2]
    pixels = data[pos + 3 : pos + 3 + length]
    pad_post = data[pos + 3 + length]

    assert (row_off, length) == (0, 3)
    assert list(pixels) == [5, 6, 7]
    assert pad_pre == 5
    assert pad_post == 7


def test_encode_picture_round_trips_through_decode_picture():
    height = 50
    covered = np.zeros((height, 3), dtype=bool)
    indices = np.zeros((height, 3), dtype=np.uint8)
    covered[5:20, 0] = True
    indices[5:20, 0] = np.arange(15, dtype=np.uint8) + 1
    covered[0:50, 1] = True
    indices[0:50, 1] = np.arange(50, dtype=np.uint8)
    # column 2 stays fully empty
    img = PictureImage(width=3, height=height, left=11, top=-7, indices=indices, covered=covered)

    data = encode_picture(img)
    decoded = decode_picture(data)

    assert (decoded.width, decoded.height, decoded.left, decoded.top) == (3, height, 11, -7)
    assert np.array_equal(decoded.indices, indices)
    assert np.array_equal(decoded.covered, covered)


# ----------------------------------------------------------------------
# The 256-tall degenerate case, under both fact-6 detections
# ----------------------------------------------------------------------


def test_256_tall_raw_dump_detected_by_uzdoom_content_shape():
    """Content matches UZDoom's `DetectBadPatches` (empty-post header, 256
    raw bytes, terminator) but the columns are deliberately *not* spaced 261
    bytes apart, so SLADE's spacing-only detector would miss this case."""
    width, height = 2, 256
    col0 = [(v % 256) for v in range(1, 257)]
    col1 = [(v % 256) for v in range(50, 306)]

    header = struct.pack("<HHhh", width, height, 0, 0)
    body0 = fx.raw_dump_column(col0)
    gap = b"\x00" * 10
    body1 = fx.raw_dump_column(col1)
    offset0 = len(header) + width * 4
    offset1 = offset0 + len(body0) + len(gap)
    data = header + struct.pack("<II", offset0, offset1) + body0 + gap + body1

    assert offset1 - offset0 != 261  # not the SLADE spacing shape

    img = decode_picture(data)

    assert (img.left, img.top) == (0, 0)
    assert img.covered.all()
    assert list(img.indices[:, 0]) == col0
    assert list(img.indices[:, 1]) == col1


def test_256_tall_raw_dump_detected_by_slade_spacing_shape():
    """Columns spaced exactly 261 bytes apart (and 261 from EOF), matching
    SLADE's Pleiades-hack detector, but built from ordinary posts rather than
    the UZDoom empty-post header, so only the spacing shape can be what
    triggers raw-dump handling here."""
    width, height = 2, 256
    header = struct.pack("<HHhh", width, height, 0, 0)
    offset0 = len(header) + width * 4

    post_a = fx.pack_post(1, [9] * 250)  # 4 + 250 = 254 bytes
    post_b = fx.pack_post(10, [8] * 2)  # 4 + 2 = 6 bytes
    body = post_a + post_b + b"\xff"  # 254 + 6 + 1 = 261 bytes
    assert len(body) == 261

    offsets = [offset0, offset0 + 261]
    data = header + struct.pack(f"<{width}I", *offsets) + body + body

    assert not (data[offset0] == 0 and data[offset0 + 1] == 0)  # not the UZDoom shape
    assert len(data) - offsets[-1] == 261

    img = decode_picture(data)

    assert (img.left, img.top) == (0, 0)
    assert img.covered.all()
    expected = list(data[offset0 + 3 : offset0 + 3 + 256])
    assert list(img.indices[:, 0]) == expected


# ----------------------------------------------------------------------
# Patch detection sniffing (fact 7)
# ----------------------------------------------------------------------


def test_looks_like_picture_accepts_a_well_formed_patch():
    data = fx.build_picture(4, 4, 0, 0, [[(0, [1])]] * 4)
    assert looks_like_picture(data)


def test_looks_like_picture_rejects_a_flat_sized_lump():
    assert not looks_like_picture(bytes(4096))


def test_looks_like_picture_requires_a_column_starting_exactly_after_the_directory():
    width, height = 2, 2
    header = struct.pack("<HHhh", width, height, 0, 0)
    data = header + struct.pack("<II", 20, 24) + bytes(20)  # neither at width*4+8
    assert not looks_like_picture(data)


def test_looks_like_picture_rejects_a_columnofs_at_or_past_eof():
    # Column 0 correctly starts right where the directory ends (the
    # acceptance path), but column 1 points at the very end of the file,
    # with no byte left for it: that alone must fail the sniff.
    width, height = 2, 1
    header = struct.pack("<HHhh", width, height, 0, 0)
    table_end = len(header) + width * 4
    data = header + struct.pack("<II", table_end, table_end + 1) + bytes(1)
    assert len(data) == table_end + 1  # column 1's offset equals the filelength
    assert not looks_like_picture(data)


def test_looks_like_picture_enforces_the_width_vs_filelength_bound():
    header = struct.pack("<HHhh", 2000, 1, 0, 0)
    data = header + bytes(50)  # nowhere near enough for a 2000-column directory
    assert not looks_like_picture(data)


# ----------------------------------------------------------------------
# Flat sizes
# ----------------------------------------------------------------------


@pytest.mark.parametrize("side", fx.FLAT_SIDES)
def test_flat_sizes_round_trip_across_every_side(side):
    rows = [[(y * side + x) % 256 for x in range(side)] for y in range(side)]
    data = fx.build_flat(side, side, rows)

    img = decode_flat(data)

    assert (img.width, img.height) == (side, side)
    assert img.indices.tolist() == rows
    assert encode_flat(img) == data


def test_4160_bytes_decodes_as_64x65_not_the_64x64_default():
    rows = [[(y * 64 + x) % 256 for x in range(64)] for y in range(65)]
    data = fx.build_flat(64, 65, rows)
    assert len(data) == 4160

    img = decode_flat(data)

    assert (img.width, img.height) == (64, 65)
    assert flat_size_for(4160) == (64, 65)


def test_encode_flat_writes_4160_bytes_for_64x65():
    indices = np.arange(4160, dtype=np.uint8).reshape(65, 64)
    img = FlatImage(width=64, height=65, indices=indices)

    data = encode_flat(img)

    assert len(data) == 4160
    assert data == indices.tobytes()


# ----------------------------------------------------------------------
# Refusals
# ----------------------------------------------------------------------


def test_wrong_size_flat_lump_is_refused_by_name():
    with pytest.raises(DoomLumpError):
        decode_flat(b"\x00" * 4)  # F_SKY1-sized; not a size this codec reads


def test_too_short_picture_header_is_refused_by_name():
    with pytest.raises(DoomLumpError):
        decode_picture(b"\x02\x00")


def test_wrong_dimensions_flat_is_refused_on_encode():
    indices = np.zeros((10, 10), dtype=np.uint8)
    img = FlatImage(width=10, height=10, indices=indices)
    with pytest.raises(DoomLumpError):
        encode_flat(img)
