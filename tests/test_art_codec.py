"""The Build Engine tile file byte codec, against fixtures built from the format
alone."""

from __future__ import annotations

import pytest

from daubed.io.art_codec import (
    ANIM_BACKWARD,
    ANIM_FORWARD,
    ANIM_OSCILLATING,
    MAX_PIXELS,
    ArtError,
    animation_text,
    decode_art,
    tile_pixels,
    unpack_picanm,
)
from tests.art_fixtures import build_art, picanm, solid

NON_SQUARE = [[1, 2, 3, 4], [5, 6, 7, 8]]  # 4 wide, 2 high, all distinct


def test_pixels_are_read_column_major_into_rows():
    data = build_art([(NON_SQUARE, 0)])
    art = decode_art(data)
    assert tile_pixels(data, art.tiles[0]).tolist() == NON_SQUARE


def test_tile_data_follows_the_metadata_unpadded_and_empty_tiles_take_no_bytes():
    third = [[40, 41, 42, 43]]
    data = build_art([(solid(2, 3, 9), 0), (0, 5, 0), (third, 0)])
    art = decode_art(data)
    assert [(t.width, t.height) for t in art.tiles] == [(2, 3), (0, 5), (4, 1)]
    assert art.tiles[2].data_offset == 16 + 24 + 6
    assert tile_pixels(data, art.tiles[2]).tolist() == third


@pytest.mark.parametrize("rows", [NON_SQUARE, [[1, 2, 3]], [[1], [2], [3]]])
def test_the_returned_tile_is_an_owned_writeable_c_contiguous_copy(rows):
    data = build_art([(rows, 0)])
    pixels = tile_pixels(data, decode_art(data).tiles[0])
    assert pixels.flags.writeable and pixels.flags.c_contiguous and pixels.flags.owndata
    pixels[0, 0] = 99


def test_picanm_offsets_are_signed_bytes():
    data = build_art([(solid(1, 1, 1), 0x0003FE00)])
    tile = decode_art(data).tiles[0]
    assert (tile.xoff, tile.yoff) == (-2, 3)


def test_every_picanm_field_comes_from_its_own_bits():
    assert unpack_picanm(0x5305_C2C4) == (4, ANIM_BACKWARD, -62, 5, 3, 5)
    data = build_art([(solid(1, 1, 1), 0x5305_C2C4)])
    tile = decode_art(data).tiles[0]
    assert (
        tile.anim_frames,
        tile.anim_type,
        tile.xoff,
        tile.yoff,
        tile.anim_speed,
        tile.extra,
    ) == (
        4,
        ANIM_BACKWARD,
        -62,
        5,
        3,
        5,
    )


def test_tiles_carry_global_numbers_from_the_header_start():
    data = build_art([(solid(1, 1, 1), 0), (solid(1, 1, 2), 0)], start=256)
    art = decode_art(data)
    assert [t.number for t in art.tiles] == [256, 257]
    assert (art.tilestart, art.tileend) == (256, 257)


def test_numtiles_is_ignored_in_favour_of_the_start_and_end():
    data = build_art([(solid(1, 1, i), 0) for i in range(3)], numtiles=999)
    assert len(decode_art(data).tiles) == 3


def test_the_buildart_signature_is_skipped_when_present():
    tiles = [(NON_SQUARE, picanm(xoff=-3, yoff=2)), (0, 4, 0), (solid(2, 2, 7), 0)]
    plain, signed = build_art(tiles), build_art(tiles, signature=True)
    a, b = decode_art(plain), decode_art(signed)
    assert [(t.width, t.height, t.xoff, t.yoff) for t in a.tiles] == [
        (t.width, t.height, t.xoff, t.yoff) for t in b.tiles
    ]
    for ta, tb in zip(a.nonempty(), b.nonempty()):
        assert tile_pixels(plain, ta).tolist() == tile_pixels(signed, tb).tolist()


def test_tile_refuses_out_of_range_and_empty_numbers_by_name():
    art = decode_art(build_art([(solid(1, 1, 1), 0), (solid(1, 1, 2), 0), (0, 5, 0)]))
    with pytest.raises(ArtError, match=r"tile 2 is empty \(0x5\).*tiles 0 to 2, 2 of them"):
        art.tile(2)
    with pytest.raises(ArtError, match=r"tile 7 is not in this file.*tiles 0 to 2, 2 of them"):
        art.tile(7)
    assert art.tile(1).number == 1


def test_animation_text_names_the_run_of_tiles():
    data = build_art(
        [
            (solid(1, 1, 1), picanm(frames=4, kind=ANIM_OSCILLATING, speed=3)),
            (solid(1, 1, 1), picanm(frames=2, kind=ANIM_FORWARD, speed=1)),
            (solid(1, 1, 1), picanm(frames=2, kind=ANIM_BACKWARD)),
            (solid(1, 1, 1), picanm(frames=3)),
        ],
        start=10,
    )
    texts = [animation_text(t) for t in decode_art(data).tiles]
    assert texts == [
        "oscillating over tiles 10 to 14, speed 3",
        "forward over tiles 11 to 13, speed 1",
        "backward over tiles 12 down to 10, speed 0",
        "none",
    ]


# Refusals, each matched on its own wording.


def test_a_version_other_than_1_is_refused_with_its_value():
    with pytest.raises(ArtError, match="version is 3"):
        decode_art(build_art([(solid(1, 1, 1), 0)], version=3))


def test_a_file_shorter_than_the_header_is_refused():
    with pytest.raises(ArtError, match="too short"):
        decode_art(b"\x01\x00\x00\x00")


def test_metadata_that_does_not_fit_is_refused_before_it_is_read():
    data = build_art([], start=0, end=30000)[:100].ljust(100, b"\0")
    with pytest.raises(ArtError, match="sizes and animation data need"):
        decode_art(data)


def test_a_truncated_file_is_refused_whole_by_the_sum_check():
    data = build_art([(10000, 10000, 0)], data=bytes(2048))
    with pytest.raises(ArtError, match="bytes of pixels"):
        decode_art(data)


def test_a_tile_over_max_pixels_is_refused_by_its_own_check():
    assert 20000 * 20000 > MAX_PIXELS
    with pytest.raises(ArtError, match="pixels this program will allocate"):
        decode_art(build_art([(20000, 20000, 0)]))


def test_the_sum_of_tile_areas_cannot_wrap():
    assert 16000 * 16000 <= MAX_PIXELS and 16 * 16000 * 16000 > 2**31
    with pytest.raises(ArtError, match="bytes of pixels"):
        decode_art(build_art([(16000, 16000, 0)] * 16))


def test_a_negative_tile_size_is_refused():
    data = build_art([(-1, 4, 0), (100, 1, 0)], data=bytes(96))
    with pytest.raises(ArtError, match="negative size, -1x4"):
        decode_art(data)


def test_a_negative_first_tile_number_is_refused():
    with pytest.raises(ArtError, match="first tile number is -1"):
        decode_art(build_art([(solid(1, 1, 1), 0)], start=-1))


def test_a_tile_number_past_every_engine_limit_is_refused_from_the_header():
    with pytest.raises(ArtError, match="last tile number, 999999, is past 32767"):
        decode_art(build_art([], start=0, end=999999))


def test_a_last_tile_before_the_first_is_refused():
    with pytest.raises(ArtError, match="last tile number, 4, is before its first, 5"):
        decode_art(build_art([], start=5, end=4))
