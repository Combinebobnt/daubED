"""The GIF container/LZW tier: bytes <-> GifImage, no composition.

Fixtures are built independently of `gif_codec`'s own encoder
(`tests/gif_fixtures.py`'s from-scratch `_lzw_encode`), so a decode test here
is not tautological: it cannot pass merely because encode() and decode()
share a bug.
"""

from __future__ import annotations

import io as _io
import random

import numpy as np
import pytest

from daubed.io import gif_codec
from daubed.io.gif_codec import GifError, GifFrame, GifImage
from tests import gif_fixtures as fx


def test_decode_rejects_a_non_gif_signature():
    with pytest.raises(GifError, match="not a GIF"):
        gif_codec.decode(b"not-a-gif-at-all-------")


def test_decode_rejects_a_truncated_header():
    with pytest.raises(GifError, match="too short"):
        gif_codec.decode(b"GIF89a\x01")


def test_a_single_frame_global_palette_round_trips_through_the_fixture_builder():
    palette = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 0, 0)]
    rows = [[0, 1, 2, 3], [3, 2, 1, 0]]
    data = fx.build_gif(
        4,
        2,
        global_palette=palette,
        blocks=[fx.image_block(rows, color_count_for_code_size=len(palette))],
    )

    img = gif_codec.decode(data)

    assert img.width == 4 and img.height == 2
    assert len(img.frames) == 1
    frame = img.frames[0]
    assert frame.x == 0 and frame.y == 0
    assert frame.width == 4 and frame.height == 2
    assert np.array_equal(frame.indices, np.array(rows, dtype=np.uint8))
    assert frame.palette == fx.pack_palette(palette, 4)
    assert frame.transparent_index is None
    assert frame.disposal == gif_codec.DISPOSAL_UNSPECIFIED


def test_local_palettes_and_gce_fields_are_captured_per_frame():
    """Two frames with genuinely different local palettes, delays, disposal
    and transparent index: gif_codec must hand each back exactly as stored,
    with no attempt to reconcile them (that is gif_doc's job)."""
    pal_a = [(10, 20, 30), (40, 50, 60)]
    pal_b = [(1, 2, 3), (4, 5, 6), (7, 8, 9), (9, 9, 9)]
    frame_a = fx.image_block([[0, 1], [1, 0]], local_palette=pal_a)
    frame_b = fx.image_block([[2, 3], [3, 2]], local_palette=pal_b)
    data = fx.build_gif(
        2,
        2,
        loop_count=0,
        blocks=[
            fx.graphic_control_extension(
                disposal=gif_codec.DISPOSAL_BACKGROUND, delay_cs=7, transparent_index=1
            ),
            frame_a,
            fx.graphic_control_extension(
                disposal=gif_codec.DISPOSAL_PREVIOUS, delay_cs=42
            ),
            frame_b,
        ],
    )

    img = gif_codec.decode(data)

    assert img.loop_count == 0
    assert len(img.frames) == 2
    f0, f1 = img.frames
    assert f0.palette == fx.pack_palette(pal_a, 2)
    assert f0.disposal == gif_codec.DISPOSAL_BACKGROUND
    assert f0.delay_ms == 70
    assert f0.transparent_index == 1
    assert f1.palette == fx.pack_palette(pal_b, 4)
    assert f1.disposal == gif_codec.DISPOSAL_PREVIOUS
    assert f1.delay_ms == 420
    assert f1.transparent_index is None


def test_no_netscape_extension_means_loop_count_one():
    data = fx.build_gif(
        1, 1, global_palette=[(0, 0, 0), (1, 1, 1)],
        blocks=[fx.image_block([[0]], color_count_for_code_size=2)],
    )
    assert gif_codec.decode(data).loop_count == 1


def test_an_unrecognised_application_extension_is_skipped_not_refused():
    data = fx.build_gif(
        1, 1, global_palette=[(0, 0, 0), (1, 1, 1)],
        blocks=[
            bytes((0x21, 0xFF, 11)) + b"XYZAPPLIC01" + fx.sub_blocks(b"\x01junk"),
            fx.image_block([[0]], color_count_for_code_size=2),
        ],
    )
    img = gif_codec.decode(data)
    assert img.loop_count == 1
    assert len(img.frames) == 1


def test_a_comment_extension_is_skipped_without_error():
    data = fx.build_gif(
        1, 1, global_palette=[(0, 0, 0), (1, 1, 1)],
        blocks=[
            fx.comment_extension(b"made by a test"),
            fx.image_block([[0]], color_count_for_code_size=2),
        ],
    )
    img = gif_codec.decode(data)
    assert len(img.frames) == 1


def test_a_plain_text_extension_is_refused_by_name():
    data = fx.build_gif(
        1, 1, global_palette=[(0, 0, 0), (1, 1, 1)],
        blocks=[bytes((0x21, 0x01)) + fx.sub_blocks(b"junk-plain-text")],
    )
    with pytest.raises(GifError, match="plain text extension"):
        gif_codec.decode(data)


def test_an_unknown_block_type_is_refused_by_name():
    data = fx.build_gif(1, 1, global_palette=[(0, 0, 0)])
    data = data[:-1] + bytes((0x99,)) + b"\x3b"  # swap the trailer for junk
    with pytest.raises(GifError, match="unknown GIF block type 0x99"):
        gif_codec.decode(data)


def test_an_unknown_extension_label_is_refused_by_name():
    data = fx.build_gif(
        1, 1, global_palette=[(0, 0, 0), (1, 1, 1)],
        blocks=[bytes((0x21, 0x77)) + fx.sub_blocks(b"whatever")],
    )
    with pytest.raises(GifError, match="unknown GIF extension block 0x77"):
        gif_codec.decode(data)


def test_no_colour_table_at_all_is_refused():
    """No global table and the image descriptor sets no local one: there is
    genuinely nothing to resolve indices against."""
    block = fx.image_block([[0, 0]], color_count_for_code_size=2)
    data = fx.build_gif(2, 1, blocks=[block])
    with pytest.raises(GifError, match="no local colour table"):
        gif_codec.decode(data)


def test_a_frame_rectangle_outside_the_canvas_is_refused():
    palette = [(0, 0, 0), (1, 1, 1)]
    block = fx.image_block([[0, 0]], x=5, y=5, color_count_for_code_size=2)
    data = fx.build_gif(4, 4, global_palette=palette, blocks=[block])
    with pytest.raises(GifError, match="does not fit the canvas"):
        gif_codec.decode(data)


# ----------------------------------------------------------------------
# Interlace
# ----------------------------------------------------------------------


def test_interlaced_rows_are_restored_to_top_to_bottom_order():
    """Height 10 (>= 8) with every row holding a distinct, recognisable
    value: at height <= 4 all four interlace passes degenerate to at most one
    row each and a missing de-interlace step would still happen to pass."""
    height, width = 10, 3
    logical_rows = [[r] * width for r in range(height)]
    stored_rows = fx.deinterlaced_to_stored(logical_rows)
    block = fx.image_block(stored_rows, interlace=True, color_count_for_code_size=height + 1)
    palette = [(v, v, v) for v in range(height + 1)]
    data = fx.build_gif(width, height, global_palette=palette, blocks=[block])

    img = gif_codec.decode(data)

    assert np.array_equal(img.frames[0].indices, np.array(logical_rows, dtype=np.uint8))


def test_interlace_flag_off_leaves_row_order_as_stored():
    """The control for the test above: with the interlace flag clear, the
    exact same physically-permuted row order must NOT be restored, proving
    the previous test's assertion depends on the flag rather than always
    reordering."""
    height, width = 10, 3
    logical_rows = [[r] * width for r in range(height)]
    stored_rows = fx.deinterlaced_to_stored(logical_rows)
    block = fx.image_block(
        stored_rows, interlace=False, color_count_for_code_size=height + 1
    )
    palette = [(v, v, v) for v in range(height + 1)]
    data = fx.build_gif(width, height, global_palette=palette, blocks=[block])

    img = gif_codec.decode(data)

    assert np.array_equal(img.frames[0].indices, np.array(stored_rows, dtype=np.uint8))
    assert not np.array_equal(img.frames[0].indices, np.array(logical_rows, dtype=np.uint8))


# ----------------------------------------------------------------------
# LZW: independent fixture encoder, multiple widths, dictionary reset
# ----------------------------------------------------------------------


def test_lzw_round_trips_a_pseudorandom_256_colour_image_forcing_a_dictionary_reset():
    """128x128 pseudorandom pixels over the full 256-colour alphabet: large
    and unpredictable enough to grow the code table past 4096 entries and
    force at least one internal Clear-code reset, at every code width from
    9 through 12 bits along the way."""
    rng = random.Random(12345)
    height, width = 128, 128
    rows = [[rng.randrange(256) for _ in range(width)] for _ in range(height)]
    palette = [(i, (i * 7) % 256, (i * 13) % 256) for i in range(256)]
    block = fx.image_block(rows, color_count_for_code_size=256)
    data = fx.build_gif(width, height, global_palette=palette, blocks=[block])

    img = gif_codec.decode(data)

    assert np.array_equal(img.frames[0].indices, np.array(rows, dtype=np.uint8))


@pytest.mark.parametrize("color_count", [2, 4, 5, 16, 64, 255, 256])
def test_lzw_round_trips_at_every_alphabet_size(color_count):
    rng = random.Random(color_count)
    height, width = 20, 20
    rows = [[rng.randrange(color_count) for _ in range(width)] for _ in range(height)]
    palette = [(i, i, i) for i in range(color_count)]
    block = fx.image_block(rows, color_count_for_code_size=color_count)
    data = fx.build_gif(width, height, global_palette=palette, blocks=[block])

    img = gif_codec.decode(data)

    assert np.array_equal(img.frames[0].indices, np.array(rows, dtype=np.uint8))


def test_lzw_decode_rejects_an_invalid_code():
    """A code that names neither an existing table entry nor the special
    'next code repeats the previous entry' case is corrupt input, not
    something to guess at."""
    with pytest.raises(GifError, match="invalid LZW code"):
        # min_code_size=2: clear=4, end=5, code_size starts at 3 bits.
        # Code 7 is not a valid table entry on a fresh table (only 0..5 are
        # defined: 0-3 raw, 4 clear, 5 end) and does not equal next_code (6).
        gif_codec.lzw_decode(bytes([0b0011_1111]), 2, 1)


def test_lzw_decode_raises_on_a_truncated_stream():
    with pytest.raises(GifError, match="LZW stream ended"):
        gif_codec.lzw_decode(b"", 2, 4)


# ----------------------------------------------------------------------
# Independent decoder cross-check: Pillow writes, we read
# ----------------------------------------------------------------------


def test_decodes_a_gif_pillow_itself_wrote():
    """Pillow's *write* path is not the one measured as broken (only its
    read path loses index identity), so a GIF Pillow wrote is a
    genuine external control on `lzw_decode` and the container parse, with
    no shared code with either half of this project's own codec."""
    PIL = pytest.importorskip("PIL.Image")
    height, width = 24, 31
    rng = random.Random(999)
    indices = np.array(
        [[rng.randrange(37) for _ in range(width)] for _ in range(height)],
        dtype=np.uint8,
    )
    palette_rgb = [((i * 3) % 256, (i * 5) % 256, (i * 11) % 256) for i in range(256)]

    image = PIL.frombytes("L", (width, height), indices.tobytes()).convert("P")
    flat_palette = [c for entry in palette_rgb for c in entry]
    image.putpalette(flat_palette)

    buf = _io.BytesIO()
    image.save(buf, format="GIF")
    data = buf.getvalue()

    img = gif_codec.decode(data)

    assert len(img.frames) == 1
    assert np.array_equal(img.frames[0].indices, indices)


# ----------------------------------------------------------------------
# encode()
# ----------------------------------------------------------------------


def _decode_round_trip(img: GifImage) -> GifImage:
    return gif_codec.decode(gif_codec.encode(img))


@pytest.mark.parametrize("loop_count, has_block", [(0, True), (3, True), (1, False)])
def test_one_frame_writes_a_loop_block_unless_it_plays_once(loop_count, has_block):
    """A missing block already reads as play-once, so only 1 goes without."""
    palette = fx.pack_palette([(1, 2, 3), (4, 5, 6)], 2)
    img = GifImage(
        width=2, height=1, background_index=0, loop_count=loop_count,
        frames=[
            GifFrame(
                x=0, y=0, width=2, height=1, palette=palette,
                indices=np.array([[0, 1]], dtype=np.uint8),
                disposal=gif_codec.DISPOSAL_BACKGROUND, delay_ms=0,
                transparent_index=None,
            )
        ],
    )
    data = gif_codec.encode(img)
    assert (b"NETSCAPE2.0" in data) is has_block
    assert gif_codec.decode(data).loop_count == loop_count


def test_encode_decode_round_trips_a_single_frame():
    palette = fx.pack_palette([(1, 2, 3), (4, 5, 6), (7, 8, 9)], 4)
    indices = np.array([[0, 1, 2, 0], [1, 1, 0, 2]], dtype=np.uint8)
    img = GifImage(
        width=4,
        height=2,
        background_index=0,
        loop_count=1,
        frames=[
            GifFrame(
                x=0, y=0, width=4, height=2, palette=palette, indices=indices,
                disposal=gif_codec.DISPOSAL_BACKGROUND, delay_ms=100,
                transparent_index=0,
            )
        ],
    )
    out = _decode_round_trip(img)
    assert out.width == 4 and out.height == 2
    assert len(out.frames) == 1
    got = out.frames[0]
    assert np.array_equal(got.indices, indices)
    assert got.palette == palette
    assert got.disposal == gif_codec.DISPOSAL_BACKGROUND
    assert got.delay_ms == 100
    assert got.transparent_index == 0


def test_encode_decode_round_trips_multiple_frames_and_loop_count():
    palette = fx.pack_palette([(0, 0, 0), (255, 255, 255)], 2)
    frames = [
        GifFrame(
            x=0, y=0, width=2, height=2,
            palette=palette,
            indices=np.array([[0, 1], [1, 0]], dtype=np.uint8),
            disposal=gif_codec.DISPOSAL_BACKGROUND, delay_ms=50, transparent_index=None,
        ),
        GifFrame(
            x=0, y=0, width=2, height=2,
            palette=palette,
            indices=np.array([[1, 0], [0, 1]], dtype=np.uint8),
            disposal=gif_codec.DISPOSAL_BACKGROUND, delay_ms=250, transparent_index=1,
        ),
    ]
    img = GifImage(width=2, height=2, background_index=0, loop_count=0, frames=frames)
    out = _decode_round_trip(img)
    assert out.loop_count == 0
    assert len(out.frames) == 2
    assert out.frames[1].transparent_index == 1
    assert out.frames[1].delay_ms == 250


def test_encode_refuses_frames_on_different_palettes():
    pal_a = fx.pack_palette([(0, 0, 0), (1, 1, 1)], 2)
    pal_b = fx.pack_palette([(2, 2, 2), (3, 3, 3)], 2)
    img = GifImage(
        width=1, height=1, background_index=0, loop_count=1,
        frames=[
            GifFrame(
                0, 0, 1, 1, pal_a, np.array([[0]], dtype=np.uint8),
                gif_codec.DISPOSAL_BACKGROUND, 100, None,
            ),
            GifFrame(
                0, 0, 1, 1, pal_b, np.array([[0]], dtype=np.uint8),
                gif_codec.DISPOSAL_BACKGROUND, 100, None,
            ),
        ],
    )
    with pytest.raises(GifError, match="same palette"):
        gif_codec.encode(img)


def test_encode_refuses_an_index_that_does_not_fit_the_shared_palette():
    palette = fx.pack_palette([(0, 0, 0), (1, 1, 1)], 2)
    img = GifImage(
        width=1, height=1, background_index=0, loop_count=1,
        frames=[
            GifFrame(
                0, 0, 1, 1, palette, np.array([[9]], dtype=np.uint8),
                gif_codec.DISPOSAL_BACKGROUND, 100, None,
            )
        ],
    )
    with pytest.raises(GifError, match="does not fit"):
        gif_codec.encode(img)


def test_encode_actually_compresses_a_uniform_image():
    """The check that catches a fixed-width 'uncompressed GIF' fallback: a
    single solid colour at 64x64 (4096 raw pixels) must compress to a small
    fraction of that, since a real LZW encoder collapses the repeated run
    into a handful of codes almost immediately."""
    palette = fx.pack_palette([(10, 20, 30)], 2)
    indices = np.zeros((64, 64), dtype=np.uint8)
    img = GifImage(
        width=64, height=64, background_index=0, loop_count=1,
        frames=[
            GifFrame(0, 0, 64, 64, palette, indices, gif_codec.DISPOSAL_BACKGROUND, 100, None)
        ],
    )
    data = gif_codec.encode(img)
    assert len(data) < 4096 // 10


def test_encoded_bytes_decode_back_to_the_same_pixels_as_the_independent_fixture_lzw():
    """Cross-checks the *production* encoder's bitstream against the
    *fixture's* independent LZW decoder-adjacent encoder by going the other
    way: encode with gif_codec, decode with gif_codec, and separately confirm
    a GIF built with the fixture's own LZW for the same pixels decodes to the
    same array. If the two encoders disagreed about the bitstream format,
    only one of these would produce the right pixels.
    """
    rng = random.Random(7)
    rows = [[rng.randrange(6) for _ in range(9)] for _ in range(9)]
    palette_rgb = [(i * 40, i * 40, i * 40) for i in range(6)]
    expected = np.array(rows, dtype=np.uint8)

    fixture_block = fx.image_block(rows, color_count_for_code_size=6)
    fixture_data = fx.build_gif(9, 9, global_palette=palette_rgb, blocks=[fixture_block])
    assert np.array_equal(gif_codec.decode(fixture_data).frames[0].indices, expected)

    packed_palette = fx.pack_palette(palette_rgb, 8)
    img = GifImage(
        width=9, height=9, background_index=0, loop_count=1,
        frames=[
            GifFrame(0, 0, 9, 9, packed_palette, expected, gif_codec.DISPOSAL_BACKGROUND, 100, None)
        ],
    )
    own_data = gif_codec.encode(img)
    assert np.array_equal(gif_codec.decode(own_data).frames[0].indices, expected)


def test_decode_keeps_the_global_colour_table():
    """Each frame's `palette` is its *effective* table, so it cannot answer
    whether a frame used the global one. `background_index` names an entry in
    the global table specifically, which is why the table itself is kept."""
    palette = [(200, 20, 20), (20, 20, 200), (0, 0, 0), (20, 200, 20)]
    blocks = [
        fx.graphic_control_extension(),
        fx.image_block([[0, 1], [2, 3]], color_count_for_code_size=4),
    ]
    img = gif_codec.decode(fx.build_gif(2, 2, global_palette=palette, blocks=blocks))
    assert img.global_palette == fx.pack_palette(palette, 4)

    local_only = [
        fx.graphic_control_extension(),
        fx.image_block([[0, 1], [2, 3]], local_palette=palette),
    ]
    img2 = gif_codec.decode(fx.build_gif(2, 2, global_palette=None, blocks=local_only))
    assert img2.global_palette is None
