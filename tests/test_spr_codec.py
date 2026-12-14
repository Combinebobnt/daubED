"""The Quake sprite byte codec, against fixtures built from the format alone."""

from __future__ import annotations

import math

import numpy as np
import pytest

from daubed.io.spr_codec import (
    ANGLED,
    GROUP,
    MAX_DELAY_MS,
    MAX_SIDE,
    SINGLE,
    SprError,
    cumulative_delays_ms,
    decode_spr,
)
from tests.spr_fixtures import ANGLED as F_ANGLED
from tests.spr_fixtures import build_spr, frame, frame_header, group, single, solid


def test_a_single_frame_reads_its_origin_size_and_pixels():
    rows = [[1, 2, 3], [4, 5, 6]]
    spr = decode_spr(build_spr([single(frame(-1, 7, rows))]))
    assert spr.entry_count == 1
    (f,) = spr.frames
    assert (f.origin_x, f.origin_y, f.width, f.height) == (-1, 7, 3, 2)
    assert f.pixels.tolist() == rows
    assert (f.entry, f.kind, f.position, f.interval) == (0, SINGLE, None, None)


def test_a_group_reads_count_then_intervals_then_frames_in_file_order():
    data = build_spr(
        [
            single(frame(0, 0, solid(1, 1, 9))),
            group([0.1, 0.3], [frame(0, 0, solid(1, 1, 10)), frame(0, 0, solid(1, 1, 11))]),
        ]
    )
    spr = decode_spr(data)
    assert [f.pixels[0, 0] for f in spr.frames] == [9, 10, 11]
    assert [(f.entry, f.kind, f.position) for f in spr.frames] == [
        (0, SINGLE, None),
        (1, GROUP, 0),
        (1, GROUP, 1),
    ]
    assert [round(f.interval, 6) for f in spr.frames[1:]] == [0.1, 0.3]
    assert spr.entry_kinds() == [SINGLE, GROUP]


def test_an_angled_group_of_other_than_eight_still_reads():
    frames = [frame(0, 0, solid(1, 1, i)) for i in range(3)]
    spr = decode_spr(build_spr([group([0.1, 0.2, 0.3], frames, kind=F_ANGLED)]))
    assert [f.kind for f in spr.frames] == [ANGLED] * 3


def test_the_layout_is_the_union_of_frame_rectangles_with_y_up():
    data = build_spr(
        [single(frame(1, 0, solid(3, 1, 1))), single(frame(-1, 2, solid(2, 3, 2)))]
    )
    layout = decode_spr(data).layout
    assert (layout.left, layout.top, layout.width, layout.height) == (-1, 2, 5, 3)


@pytest.mark.parametrize(
    "version, word", [(2, "Half-Life"), (32, "DarkPlaces"), (7, "version 7")]
)
def test_other_sprite_versions_are_refused_by_name(version, word):
    with pytest.raises(SprError, match=word):
        decode_spr(build_spr([single(frame(0, 0, solid(1, 1, 0)))], version=version))


def test_a_wrong_ident_or_short_file_is_refused():
    with pytest.raises(SprError, match="not a Quake sprite"):
        decode_spr(build_spr([single(frame(0, 0, solid(1, 1, 0)))], ident=b"IDPO"))
    with pytest.raises(SprError, match="too short"):
        decode_spr(b"IDSP")


def test_a_frame_larger_than_the_bytes_left_is_refused_before_reading():
    data = build_spr([single(frame_header(0, 0, 65535, 65535))])
    data += bytes(100 - len(data))
    assert len(data) == 100
    with pytest.raises(SprError, match="only .* are left in the file"):
        decode_spr(data)


@pytest.mark.parametrize("w, h", [(-1, 1), (0, 1), (1, 0), (1, -5)])
def test_a_frame_side_below_one_is_refused(w, h):
    data = build_spr([single(frame_header(0, 0, w, h) + bytes(64))])
    with pytest.raises(SprError, match="a side must be at least 1"):
        decode_spr(data)


def test_a_count_below_one_is_refused_in_the_header_and_in_a_group():
    with pytest.raises(SprError, match="needs at least 1"):
        decode_spr(build_spr([bytes(64)], numframes=0))
    with pytest.raises(SprError, match="needs at least 1"):
        decode_spr(build_spr([group([], [], count=0) + bytes(64)]))


def test_a_count_larger_than_the_file_can_hold_is_refused():
    with pytest.raises(SprError, match="more than the .* bytes left"):
        decode_spr(build_spr([single(frame(0, 0, solid(1, 1, 0)))], numframes=1 << 30))
    with pytest.raises(SprError, match="more than the .* bytes left"):
        decode_spr(build_spr([group([], [], count=1 << 30) + bytes(64)]))


def test_an_unknown_frame_type_is_refused():
    data = build_spr([b"\x05\0\0\0" + frame(0, 0, solid(1, 1, 0))])
    with pytest.raises(SprError, match="frame type 5"):
        decode_spr(data)


def test_a_union_wider_than_max_side_is_refused_under_the_total_budget():
    # Two 1x1 frames on one row: area 8192, far under the total budget.
    data = build_spr(
        [single(frame(0, 0, solid(1, 1, 0))), single(frame(4095, 0, solid(1, 1, 0)))]
    )
    with pytest.raises(SprError, match=f"larger than the {MAX_SIDE} pixels a side"):
        decode_spr(data)


def test_far_apart_origins_fail_with_a_sentence_not_a_memory_error():
    data = build_spr(
        [
            single(frame(-(2**30), 2**30, solid(1, 1, 0))),
            single(frame(2**30, -(2**30), solid(1, 1, 0))),
        ]
    )
    with pytest.raises(SprError, match="pixels a side"):
        decode_spr(data)


def test_the_total_layer_budget_is_its_own_refusal():
    # A 2048x2048 union (within MAX_SIDE) times 65 layers is over 2**28.
    entries = [single(frame(0, 0, solid(1, 1, 0))), single(frame(2047, -2047, solid(1, 1, 0)))]
    entries += [single(frame(0, 0, solid(1, 1, 0))) for _ in range(63)]
    data = build_spr(entries)
    assert len(data) < 2048
    with pytest.raises(SprError, match="MiB this program allows one sprite"):
        decode_spr(data)


def test_cumulative_intervals_become_per_frame_delays():
    assert cumulative_delays_ms([0.1, 0.3, 0.6]) == [100, 200, 300]
    assert cumulative_delays_ms([0.0001]) == [1]
    assert cumulative_delays_ms([MAX_DELAY_MS / 1000]) == [MAX_DELAY_MS]


def test_an_origin_offset_past_signed_32_bits_is_refused():
    data = build_spr([single(frame(-(2**31), 0, solid(1, 1, 0)))])
    with pytest.raises(SprError, match="outside the range sprite offsets"):
        decode_spr(data)


def test_a_zero_count_group_says_group_not_sprite():
    with pytest.raises(SprError, match="a group needs at least 1"):
        decode_spr(build_spr([group([], [], count=0) + bytes(64)]))


@pytest.mark.parametrize(
    "intervals",
    [
        [0.2, 0.1],
        [-0.5, 0.3],
        [0.0, 0.3],
        [math.inf, 1.0],
        [math.nan, 1.0],
        [0.1, math.nan],
        [0.1, math.inf],
        [0.1, 3e30],
    ],
)
def test_bad_intervals_give_no_delays_and_never_raise(intervals):
    assert cumulative_delays_ms(intervals) is None


def test_decoded_pixels_are_writable_copies():
    spr = decode_spr(build_spr([single(frame(0, 0, solid(2, 2, 3)))]))
    pixels = spr.frames[0].pixels
    assert pixels.flags.writeable and pixels.dtype == np.uint8
