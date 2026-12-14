"""`core/gradient_map.py`: stop validation, the ramp builder, the luma index
and palette-range stops.

`plugin_get_color` below is a numpy port of `Gradient.GetColor` and
`ColorBgraBlender.Blend` from pyrochild's Paint.NET Gradient Mapping plugin
(https://github.com/bsneeze/pdn-gradientmapping), used as the oracle for the
Linear light ramp. It carries these notices:

    Copyright (c) 2007, 2016 Zach Walker
    Copyright (c) 2007, 2008 Ed Harvey (ColorBgraBlender.cs, SrgbGamma.cs)
    Copyright (C) dotPDN LLC, Rick Brewster, and contributors. All Rights
    Reserved. (the paint.net header of the same two files)

    Permission is hereby granted, free of charge, to any person obtaining a
    copy of this software and associated documentation files (the
    "Software"), to deal in the Software without restriction, including
    without limitation the rights to use, copy, modify, merge, publish,
    distribute, sublicense, and/or sell copies of the Software, and to permit
    persons to whom the Software is furnished to do so, subject to the
    following conditions:

    The above copyright notice and this permission notice shall be included
    in all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
    OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
    MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN
    NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
    DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
    OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE
    USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

from __future__ import annotations

import json
import math
from fractions import Fraction

import numpy as np
import pytest

from daubed.core import gradient_map as gradient_map_module
from daubed.core.geometry import Rect
from daubed.core.gradient_map import (
    ALPHA_FROM_GRADIENT,
    ALPHA_KEEP,
    ALPHA_MULTIPLY,
    BLACK_TO_WHITE,
    CHANNEL_ALPHA,
    CHANNEL_LUMA,
    INTERP_HUE_LONG,
    INTERP_HUE_SHORT,
    INTERP_LINEAR,
    INTERP_OKLAB,
    INTERP_SRGB,
    INTERPOLATIONS,
    MAX_STOPS,
    STEPS_DITHER,
    STEPS_FLAT,
    GradientLookup,
    Placement,
    RampDrawing,
    StopsSource,
    build_ramp,
    build_ramp_rgba,
    canonical_stops,
    channel_position,
    dithered_rgba_transform,
    drawn_ramp,
    evaluate_ramp,
    gradient_lookup,
    landing_histogram,
    linear_to_oklab,
    lookup_rgb_transform,
    lookup_rgba_transform,
    luma_index,
    mix_table,
    oklab_to_linear,
    palette_ramp_stops,
    position_map,
    ramp_transform,
    srgb_to_linear,
    validate_stops,
)
from daubed.core.hsv import rgb_to_hsv
from daubed.core.levels import levels_lut
from daubed.core.palette_ops import luma_rgb
from daubed.core.stamp import stipple_mask
from tests.ops_fixtures import indexed_doc

RED = (255, 0, 0)
BLUE = (0, 0, 255)
GREEN = (0, 255, 0)


# ----------------------------------------------------------------------
# Frozen oracles: the ramp and transforms as they were before richer ramps,
# which every old macro and preset still replays against.
# ----------------------------------------------------------------------


def v1_canonical_stops(stops):
    pairs = []
    for position, colour in stops:
        rgba = tuple(int(c) for c in colour[:4])
        if len(rgba) == 3:
            rgba = (*rgba, 255)
        value = float(position)
        pairs.append((int(value) if value.is_integer() else value, rgba))
    pairs.sort(key=lambda stop: stop[0])
    if all(rgba[3] == 255 for _position, rgba in pairs):
        return tuple((position, rgba[:3]) for position, rgba in pairs)
    return tuple(pairs)


def v1_build_ramp_rgba(stops, reverse=False, interpolation=INTERP_SRGB):
    ordered = v1_canonical_stops(stops)
    positions = np.array([float(p) for p, _c in ordered])
    colours = np.array(
        [(*c, 255) if len(c) == 3 else c for _p, c in ordered], dtype=np.float64
    )
    samples = np.arange(256, dtype=np.float64)
    count = len(ordered)
    before = np.maximum(np.searchsorted(positions, samples, side="right") - 1, 0)
    after = np.minimum(np.searchsorted(positions, samples, side="left"), count - 1)
    ramp = colours[before].copy()
    between = positions[before] != positions[after]
    for left_index in np.unique(before[between]):
        right_index = left_index + 1
        rows = between & (before == left_index)
        left_pos, right_pos = positions[left_index], positions[right_index]
        t = ((samples[rows] - left_pos) / (right_pos - left_pos))[:, None]
        left, right = colours[left_index], colours[right_index]
        if interpolation == INTERP_SRGB and left[3] == 255 and right[3] == 255:
            ramp[rows] = left + (right - left) * t
            continue
        left_weight = (1.0 - t) * left[3]
        right_weight = t * right[3]
        total = left_weight + right_weight
        safe = np.where(total > 0, total, 1.0)
        left_weight = np.where(total > 0, left_weight / safe, 1.0 - t)
        right_weight = np.where(total > 0, right_weight / safe, t)
        if interpolation == INTERP_LINEAR:
            rgb = gradient_map_module.linear_to_srgb(
                srgb_to_linear(left[:3]) * left_weight + srgb_to_linear(right[:3]) * right_weight
            )
        else:
            rgb = left[:3] * left_weight + right[:3] * right_weight
        ramp[rows, :3] = rgb
        ramp[rows, 3] = (left[3] * (1.0 - t) + right[3] * t)[:, 0]
    out = np.rint(np.clip(ramp, 0.0, 255.0)).astype(np.uint8)
    return out[::-1].copy() if reverse else out


def v1_shift_position(position, offset, wrap):
    if offset == 0:
        return position
    moved = position.astype(np.int16) + int(offset)
    if wrap:
        return (moved % 256).astype(np.uint8)
    return np.clip(moved, 0, 255).astype(np.uint8)


def v1_gradient_rgb_transform(table, channel, offset=0, wrap=True):
    colours = np.ascontiguousarray(np.asarray(table, dtype=np.uint8)[:, :3])

    def transform(rgb):
        return colours[v1_shift_position(channel_position(rgb, channel), offset, wrap)]

    return transform


def v1_gradient_rgba_transform(table, channel, offset=0, wrap=True, keep_alpha=True):
    rgba = np.asarray(table, dtype=np.uint8)

    def transform(pixels):
        out = rgba[v1_shift_position(channel_position(pixels, channel), offset, wrap)]
        if keep_alpha:
            out[..., 3] = pixels[..., 3]
        return out

    return transform


def legacy_build_ramp(stops, reverse=False):
    """The sRGB ramp builder as it was before alpha stops and fractional
    positions, frozen as the oracle that old macros still replay against."""
    ordered = sorted(
        ((int(p), tuple(int(c) for c in rgb)) for p, rgb in stops), key=lambda s: s[0]
    )
    positions = np.arange(256, dtype=np.float64)
    ramp = np.empty((256, 3), dtype=np.float64)
    first_pos, first_rgb = ordered[0]
    last_pos, last_rgb = ordered[-1]
    ramp[positions <= first_pos] = first_rgb
    ramp[positions >= last_pos] = last_rgb
    for (left_pos, left_rgb), (right_pos, right_rgb) in zip(ordered, ordered[1:]):
        if right_pos == left_pos:
            ramp[right_pos] = right_rgb
            continue
        span = slice(left_pos, right_pos + 1)
        t = (positions[span] - left_pos) / (right_pos - left_pos)
        left = np.asarray(left_rgb, dtype=np.float64)
        right = np.asarray(right_rgb, dtype=np.float64)
        ramp[span] = left + (right - left) * t[:, None]
    out = np.rint(np.clip(ramp, 0.0, 255.0)).astype(np.uint8)
    return out[::-1].copy() if reverse else out


def _plugin_to_linear(level):
    v = level / 255.0
    return v * 0.077399380804953566 if v <= 0.04045 else ((v + 0.055) * 0.94786729857819907) ** 2.4


def _plugin_to_srgb_clamped(linear):
    if linear < 0.0:
        return 0.0
    if linear > 1.0:
        return 1.0
    if linear <= 0.0031308:
        return 12.92 * linear
    return 1.055 * linear ** 0.41666666666666669 - 0.055


def _plugin_blend(ca, cb, blend):
    alpha = ca[3] * (1.0 - blend) + cb[3] * blend
    wa = (1.0 - blend) * ca[3]
    wb = blend * cb[3]
    total = wa + wb
    if total > 0.0:
        wa, wb = wa / total, wb / total
    else:
        wa, wb = 1.0 - blend, blend
    rgb = [
        int(0.5 + 255.0 * _plugin_to_srgb_clamped(
            _plugin_to_linear(ca[k]) * wa + _plugin_to_linear(cb[k]) * wb
        ))
        for k in range(3)
    ]
    return (*rgb, int(0.5 + alpha))


def plugin_get_color(stops, position):
    """The plugin's `Gradient.GetColor(position)`, with `stops` as
    `(position 0..1, (r, g, b, a))` sorted by position."""
    index1, index2 = 0, -1
    for i, (stop_pos, _colour) in enumerate(stops):
        if stop_pos <= position:
            index1 = i
        if index2 == -1 and stop_pos >= position:
            index2 = i
    if index2 == -1:
        index2 = len(stops) - 1
    (pos1, colour1), (pos2, colour2) = stops[index1], stops[index2]
    if pos1 == pos2:
        return tuple(colour1)
    return _plugin_blend(colour1, colour2, (position - pos1) / (pos2 - pos1))


def plugin_ramp(stops):
    """The plugin's 256-entry lookup, built as `GradientMap`'s constructor
    does (`i / 255f`, a single-precision sample position)."""
    scaled = [
        (p / 255.0, tuple(c) if len(c) == 4 else (*c, 255))
        for p, c in sorted(stops, key=lambda s: s[0])
    ]
    return np.array(
        [plugin_get_color(scaled, float(np.float32(i) / np.float32(255))) for i in range(256)],
        dtype=np.int32,
    )


def _random_int_stops(rng):
    count = int(rng.integers(2, 17))
    positions = rng.integers(0, 256, size=count)
    if rng.random() < 0.3:
        positions[int(rng.integers(1, count))] = positions[0]
    return [
        (int(p), tuple(int(c) for c in rng.integers(0, 256, size=3))) for p in positions
    ]


def test_opaque_int_stops_build_the_legacy_ramp_exactly():
    """The positive control for replay: every stop list that existed before
    alpha stops builds the same sRGB ramp byte for byte, hard steps
    included. Reddens if an opaque sRGB segment goes through the
    alpha-weighted form, which moves a rounding boundary on about a quarter
    of these lists."""
    rng = np.random.default_rng(20261029)
    for trial in range(20000):
        stops = _random_int_stops(rng)
        assert np.array_equal(build_ramp(stops), legacy_build_ramp(stops)), (trial, stops)


def _random_v1_stops(rng):
    """A stop list v1 could hold: int or fractional positions, hard steps,
    and on some lists alpha stops, including fully transparent ones."""
    count = int(rng.integers(2, 17))
    if rng.random() < 0.5:
        positions = [int(p) for p in rng.integers(0, 256, size=count)]
    else:
        positions = [float(np.round(p, 2)) for p in rng.uniform(0, 255, size=count)]
    if rng.random() < 0.3:
        positions[int(rng.integers(1, count))] = positions[0]
    with_alpha = rng.random() < 0.4
    stops = []
    for position in positions:
        colour = tuple(int(c) for c in rng.integers(0, 256, size=3))
        if with_alpha:
            colour = (*colour, int(rng.choice([0, 255, int(rng.integers(0, 256))])))
        stops.append((position, colour))
    return stops


def test_every_v1_list_builds_the_v1_ramp_exactly():
    """The positive control for replay: over random lists of every shape v1
    could hold, at both of its blends and reversed, the ramp equals v1's
    byte for byte. Reddens if an opaque sRGB segment goes through the
    alpha-weighted form."""
    rng = np.random.default_rng(20261030)
    for trial in range(20000):
        stops = _random_v1_stops(rng)
        interpolation = (INTERP_SRGB, INTERP_LINEAR)[trial % 2]
        reverse = bool(rng.random() < 0.5)
        ours = build_ramp_rgba(stops, reverse=reverse, interpolation=interpolation)
        theirs = v1_build_ramp_rgba(stops, reverse=reverse, interpolation=interpolation)
        assert np.array_equal(ours, theirs), (trial, interpolation, reverse, stops)


def test_every_v1_list_canonicalises_as_v1_did():
    """So a stored value compares equal to what it was, and a macro or preset
    written before midpoints existed reads back unchanged."""
    rng = np.random.default_rng(11)
    for trial in range(2000):
        stops = _random_v1_stops(rng)
        canonical = canonical_stops(stops)
        assert canonical == v1_canonical_stops(stops), (trial, stops)
        assert canonical_stops(canonical) == canonical
        assert canonical_stops(json.loads(json.dumps(canonical))) == canonical


PARITY_CASES = {
    "rainbow": [
        (0, (255, 0, 0)),
        (42.5, (255, 255, 0)),
        (85, (0, 255, 0)),
        (127.5, (0, 255, 255)),
        (170, (0, 0, 255)),
        (212.5, (255, 0, 255)),
        (255, (255, 0, 0)),
    ],
    "fractional": [(0, (10, 0, 40)), (41.35, (200, 30, 0)), (199.9, (250, 240, 90)), (255, RED)],
    "alpha_stops": [(0, (0, 0, 0, 0)), (100, (255, 128, 0, 200)), (255, (40, 90, 255, 60))],
    # A tint check, not a linear-light one: it matches with or without the conversion.
    "transparent_between": [(0, RED), (128, (0, 255, 0, 0)), (255, BLUE)],
    "hard_edge": [(0, (20, 20, 20)), (100.5, (250, 0, 0)), (100.5, (0, 0, 250)), (255, GREEN)],
    "faint": [(0, (255, 0, 0, 1)), (255, (0, 0, 255, 3))],
}


@pytest.mark.parametrize("name", sorted(PARITY_CASES))
def test_linear_light_matches_the_paint_net_plugin(name):
    """Within 1 per channel of `plugin_ramp`: the plugin rounds half up where
    this rounds half to even. Reddens by tens of levels on the rainbow if the
    linear conversion is skipped.

    A fully transparent sample's RGB is not compared: the plugin samples at a
    single-precision `i / 255f`, which misses a stop sitting exactly on a
    sample by a rounding error, so at an alpha-0 stop it reports whichever
    neighbour's colour that error leans towards."""
    stops = PARITY_CASES[name]
    ours = build_ramp_rgba(stops, interpolation=INTERP_LINEAR).astype(np.int32)
    theirs = plugin_ramp(stops)
    clear = (ours[:, 3] == 0) & (theirs[:, 3] == 0)
    ours[clear, :3] = theirs[clear, :3]
    worst = int(np.abs(ours - theirs).max())
    assert worst <= 1, (name, worst, int(np.argmax(np.abs(ours - theirs).max(axis=1))))


def test_a_transparent_stop_does_not_tint_its_neighbours():
    """Fading to a transparent black must not darken the colour on the way."""
    ramp = build_ramp_rgba(((0, (255, 200, 0, 255)), (255, (0, 0, 0, 0))))
    assert np.all(ramp[:255, :3] == (255, 200, 0))
    assert list(ramp[:, 3]) == [int(np.rint(255 * (1 - i / 255))) for i in range(256)]


def test_an_opaque_ramp_has_full_alpha():
    assert np.all(build_ramp_rgba(BLACK_TO_WHITE)[:, 3] == 255)
    assert build_ramp_rgba(BLACK_TO_WHITE, interpolation=INTERP_LINEAR)[128, 0] > 128


def test_fractional_positions_validate_and_canonicalise():
    stops = [[255.0, [1, 2, 3]], [41.35, [4, 5, 6]], [0, [7, 8, 9]]]
    assert validate_stops(stops) is None
    canonical = canonical_stops(stops)
    assert canonical == ((0, (7, 8, 9)), (41.35, (4, 5, 6)), (255, (1, 2, 3)))
    assert isinstance(canonical[2][0], int)
    assert canonical_stops(json.loads(json.dumps(canonical))) == canonical


def test_colours_are_three_channels_unless_some_stop_is_translucent():
    assert canonical_stops(((0, (1, 2, 3, 255)), (255, (4, 5, 6)))) == (
        (0, (1, 2, 3)),
        (255, (4, 5, 6)),
    )
    assert canonical_stops(((0, (1, 2, 3, 10)), (255, (4, 5, 6)))) == (
        (0, (1, 2, 3, 10)),
        (255, (4, 5, 6, 255)),
    )


def test_four_channels_need_the_alpha_flag():
    stops = ((0, (1, 2, 3, 4)), (255, RED))
    assert validate_stops(stops) is not None
    assert validate_stops(stops, alpha=True) is None
    assert validate_stops(((0, (1, 2, 3, 4, 5)), (255, RED)), alpha=True) is not None
    assert validate_stops(((0, (1, 2, 3, 256)), (255, RED)), alpha=True) is not None


@pytest.mark.parametrize("position", [True, math.nan, math.inf, -0.5, 255.5, "1"])
def test_a_bad_position_is_refused(position):
    assert validate_stops(((0, RED), (position, RED))) is not None


def test_black_to_white_equals_black_and_white_over_every_colour():
    """The positive control: every one of the 2^24 colours lands where
    Greyscale puts it. Reddens if `luma_index` re-derives its rounding as
    `floor(x + 0.5)`, which disagrees with `np.round` on 6,601 colours."""
    transform = ramp_transform(build_ramp(BLACK_TO_WHITE))
    gb = np.stack(
        np.meshgrid(np.arange(256), np.arange(256), indexing="ij"), axis=-1
    ).reshape(-1, 2).astype(np.uint8)
    rgb = np.empty((gb.shape[0], 3), dtype=np.uint8)
    rgb[:, 1:] = gb
    for red in range(256):
        rgb[:, 0] = red
        assert np.array_equal(transform(rgb), luma_rgb(rgb)), f"red={red}"


def test_black_to_white_ramp_is_the_identity_ramp():
    ramp = build_ramp(BLACK_TO_WHITE)
    expected = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    assert np.array_equal(ramp, expected)


def test_a_shared_position_is_a_hard_step():
    ramp = build_ramp(((0, RED), (128, RED), (128, BLUE), (255, BLUE)))
    assert tuple(ramp[127]) == RED
    assert tuple(ramp[128]) == BLUE
    assert tuple(ramp[129]) == BLUE


def test_the_later_stop_at_a_shared_position_wins_whatever_the_input_order():
    """Sorting is stable, so input order among equal positions is kept."""
    stops = [(255, GREEN), (100, RED), (100, BLUE), (0, GREEN)]
    assert canonical_stops(stops)[1:3] == ((100, RED), (100, BLUE))
    assert tuple(build_ramp(stops)[100]) == BLUE


def test_reverse_flips_the_ramp():
    stops = ((0, RED), (60, GREEN), (255, BLUE))
    assert np.array_equal(build_ramp(stops, reverse=True), build_ramp(stops)[::-1])
    assert tuple(build_ramp(stops, reverse=True)[0]) == BLUE


def test_the_ramp_is_flat_outside_the_end_stops():
    ramp = build_ramp(((50, RED), (200, BLUE)))
    assert all(tuple(ramp[i]) == RED for i in range(0, 51))
    assert all(tuple(ramp[i]) == BLUE for i in range(200, 256))
    assert tuple(ramp[125]) == (128, 0, 128)


def test_luma_index_is_shape_agnostic():
    rgb = np.array([[[255, 255, 255], [0, 0, 0]]], dtype=np.uint8)
    assert luma_index(rgb).shape == (1, 2)
    assert list(luma_index(rgb)[0]) == [255, 0]


def test_validate_stops_accepts_json_lists_and_refuses_malformed():
    assert validate_stops([[0, [0, 0, 0]], [255, [1, 2, 3]]]) is None
    assert validate_stops(((0, RED),)) is not None
    assert validate_stops(((0, RED),) * 257) is not None
    assert validate_stops(((0, RED), (256, RED))) is not None
    assert validate_stops(((0, RED), (1.5, RED))) is None
    assert validate_stops(((0, RED), (math.nan, RED))) is not None
    assert validate_stops(((0, RED), (1, (0, 0)))) is not None
    assert validate_stops(((0, RED), (1, (0, 0, 300)))) is not None
    assert validate_stops(((True, RED), (1, RED))) is not None
    assert validate_stops("black") is not None


def test_palette_range_skips_the_transparent_entry():
    palette = indexed_doc().palette
    stops = palette_ramp_stops(palette, 3, 5)
    assert [rgb for _pos, rgb in stops] == [(100, 110, 120), (130, 140, 150)]
    assert [pos for pos, _rgb in stops] == [0, 255]


def test_palette_range_reversed():
    palette = indexed_doc().palette
    stops = palette_ramp_stops(palette, 7, 5)
    assert [rgb for _pos, rgb in stops] == [
        (190, 200, 210),
        (160, 170, 180),
        (130, 140, 150),
    ]
    assert [pos for pos, _rgb in stops] == [0, 128, 255]


def test_a_single_entry_range_is_a_flat_ramp():
    palette = indexed_doc().palette
    ramp = build_ramp(palette_ramp_stops(palette, 6, 6))
    assert np.all(ramp == np.array([160, 170, 180], dtype=np.uint8))


def test_a_range_left_with_one_visible_entry_is_flat():
    palette = indexed_doc().palette
    ramp = build_ramp(palette_ramp_stops(palette, 4, 5))
    assert np.all(ramp == np.array([130, 140, 150], dtype=np.uint8))


def test_an_all_transparent_range_uses_every_entry():
    palette = indexed_doc().palette
    stops = palette_ramp_stops(palette, 4, 4)
    assert [rgb for _pos, rgb in stops] == [(0, 0, 0), (0, 0, 0)]


def _cap_lists(count):
    """`count` stops three ways: whole positions, fractional ones with hard
    steps, and translucent with midpoints."""
    rng = np.random.default_rng(count)
    plain = tuple((i * 255 // (count - 1), (i % 256, 255 - i % 256, 7)) for i in range(count))
    positions = np.sort(np.round(rng.uniform(0, 255, size=count), 2))
    positions[1::9] = positions[0::9][: len(positions[1::9])]
    positions = np.sort(positions)
    fractional = canonical_stops(
        tuple((float(p), tuple(int(c) for c in rng.integers(0, 256, 3))) for p in positions)
    )
    rich = canonical_stops(
        tuple(
            (float(p), tuple(int(c) for c in rng.integers(0, 256, 4)), 0.3)
            for p in np.linspace(0, 255, count)
        )
    )
    return plain, fractional, rich


def test_the_stop_cap_is_a_whole_palette():
    """256 stops validate and canonicalise to themselves, in every stop
    form; 257 are refused."""
    assert MAX_STOPS == 256
    for stops in _cap_lists(256):
        assert len(stops) == 256
        assert validate_stops(stops, alpha=True, midpoints=True) is None
        assert canonical_stops(stops) == stops
        assert canonical_stops(json.loads(json.dumps(stops))) == stops
    for stops in _cap_lists(257):
        assert validate_stops(stops, alpha=True, midpoints=True) is not None


@pytest.mark.parametrize("transparent", [None, 5])
def test_a_whole_palette_range_is_a_valid_gradient(transparent):
    """A 256-entry range gives a stop per visible entry, inside the cap. With
    every entry visible each sits on its own whole position, so the ramp is
    the palette exactly; the transparent entry (index 5, not 0) is left out."""
    rng = np.random.default_rng(256)
    entries = rng.integers(0, 256, size=(256, 4), dtype=np.uint8)
    entries[:, 3] = 255
    if transparent is not None:
        entries[transparent, 3] = 0
    for first, last in ((0, 255), (255, 0)):
        stops = palette_ramp_stops(entries, first, last)
        assert validate_stops(stops) is None
        assert len(stops) == (256 if transparent is None else 255)
        if transparent is None:
            order = entries if first == 0 else entries[::-1]
            assert np.array_equal(build_ramp(stops), order[:, :3])


# ----------------------------------------------------------------------
# What picks the position: channels, offset and wrap
# ----------------------------------------------------------------------

FOUR_STOPS = ((0, (20, 0, 60)), (90, (200, 40, 0)), (170, (250, 220, 90)), (255, (255, 255, 255)))


@pytest.mark.parametrize("stops", [BLACK_TO_WHITE, FOUR_STOPS], ids=["black_white", "four"])
def test_luma_at_offset_zero_is_the_original_transform_over_every_colour(stops):
    """The positive control: over all 2^24 colours the channel path at luma,
    offset 0, is today's `ramp_transform`. Reddens if luma is computed with
    Paint.NET's `>> 16` rounding, which is one step darker on 8.39M colours."""
    new = lookup_rgb_transform(gradient_lookup(stops), CHANNEL_LUMA)
    old = ramp_transform(build_ramp(stops))
    gb = np.stack(
        np.meshgrid(np.arange(256), np.arange(256), indexing="ij"), axis=-1
    ).reshape(-1, 2).astype(np.uint8)
    rgb = np.empty((256, gb.shape[0], 3), dtype=np.uint8)
    rgb[:, :, 1:] = gb
    rgb[:, :, 0] = np.arange(256, dtype=np.uint8)[:, None]
    assert np.array_equal(new(rgb), old(rgb))


def test_hue_runs_a_full_circle_in_256_steps():
    """Worked from the three-sector formula: red sits at 0, yellow at
    255 * 255 / 255 // 6 = 42, green at 512 // 6 = 85, cyan at
    (512 + 255) // 6 = 127, blue at 1024 // 6 = 170 and magenta at
    (-255 + 1536) // 6 = 213."""
    colours = np.array(
        [RED, (255, 255, 0), GREEN, (0, 255, 255), BLUE, (255, 0, 255)], dtype=np.uint8
    )
    assert list(channel_position(colours, "hue")) == [0, 42, 85, 127, 170, 213]


def test_greys_have_no_hue_or_saturation_and_value_is_the_level():
    greys = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    assert not channel_position(greys, "hue").any()
    assert not channel_position(greys, "saturation").any()
    assert np.array_equal(channel_position(greys, "value"), np.arange(256))
    assert channel_position(np.array([[255, 0, 0]], dtype=np.uint8), "saturation")[0] == 255


def test_key_cyan_magenta_yellow():
    colours = np.array([(0, 0, 0), (255, 255, 255), (40, 200, 120)], dtype=np.uint8)
    assert list(channel_position(colours, "black")) == [255, 0, 55]
    assert list(channel_position(colours, "cyan")) == [0, 0, 160]
    assert list(channel_position(colours, "magenta")) == [0, 0, 0]
    assert list(channel_position(colours, "yellow")) == [0, 0, 80]


def test_direct_channels_and_alpha_needs_four_channels():
    rgba = np.array([[10, 20, 30, 40]], dtype=np.uint8)
    assert [int(channel_position(rgba, c)[0]) for c in ("red", "green", "blue", "alpha")] == [
        10, 20, 30, 40,
    ]
    with pytest.raises(ValueError):
        channel_position(rgba[:, :3], "alpha")


def test_banded_input_reads_the_same_as_one_pass(monkeypatch):
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, size=(600, 5, 4), dtype=np.uint8)
    flat = image.reshape(-1, 4)
    expected = {c: gradient_map_module._position(image, c) for c in ("hue", "luma", "saturation")}
    calls = []
    real = gradient_map_module._position
    monkeypatch.setattr(gradient_map_module, "_BAND_PIXELS", 37)
    monkeypatch.setattr(
        gradient_map_module, "_position", lambda p, c: calls.append(len(p)) or real(p, c)
    )
    for channel, whole in expected.items():
        calls.clear()
        assert np.array_equal(channel_position(image, channel), whole), channel
        assert max(calls) == 7, channel
        # A hard selection's flat pixels band too, not only an image's rows.
        calls.clear()
        assert np.array_equal(channel_position(flat, channel), whole.reshape(-1)), channel
        assert max(calls) == 37, channel


def test_wrap_continues_from_the_other_end_and_clamp_holds():
    def shifted(offset, wrap):
        return list(position_map(Placement(offset=offset, wrap=wrap))[[0, 10, 250, 255]])

    assert shifted(10, True) == [10, 20, 4, 9]
    assert shifted(10, False) == [10, 20, 255, 255]
    assert shifted(-20, True) == [236, 246, 230, 235]
    assert shifted(-20, False) == [0, 0, 230, 235]


def test_keep_alpha_leaves_alpha_byte_identical_and_otherwise_takes_the_ramps():
    rng = np.random.default_rng(3)
    pixels = rng.integers(0, 256, size=(40, 30, 4), dtype=np.uint8)
    stops = ((0, (0, 0, 0, 0)), (255, (255, 255, 255, 255)))
    shifted = gradient_lookup(stops, placement=Placement(offset=30))
    kept = lookup_rgba_transform(shifted, "hue", ALPHA_KEEP)(pixels)
    assert np.array_equal(kept[..., 3], pixels[..., 3])
    taken = lookup_rgba_transform(gradient_lookup(stops), CHANNEL_LUMA, ALPHA_FROM_GRADIENT)(pixels)
    assert np.array_equal(taken[..., 3], luma_index(pixels[..., :3]))


def test_an_rgb_transform_refuses_to_map_by_alpha():
    with pytest.raises(ValueError):
        lookup_rgb_transform(gradient_lookup(BLACK_TO_WHITE), CHANNEL_ALPHA)


# ----------------------------------------------------------------------
# The richer gradient: OKLab, hue paths, midpoints and Smooth
# ----------------------------------------------------------------------

MID_RED = (128, 0, 0)


@pytest.mark.parametrize("neighbour", [RED, MID_RED], ids=["full", "mid"])
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
def test_a_transparent_stop_does_not_tint_its_neighbours_in_any_blend(interpolation, neighbour):
    """Reddens if a blend mixes colour at plain `t` rather than by the
    alpha-normalised weights: the transparent blue would tint the red."""
    stops = ((0, (*neighbour, 255)), (255, (0, 0, 255, 0)))
    ramp = build_ramp_rgba(stops, interpolation=interpolation)
    assert np.all(ramp[:255, :3] == neighbour), interpolation


def test_oklab_spot_values():
    """sRGB red is CSS Color 4's worked example; white is the achromatic axis."""
    red = linear_to_oklab(srgb_to_linear(np.array(RED)))
    assert np.allclose(red, (0.6280, 0.2249, 0.1258), atol=1e-4)
    white = linear_to_oklab(srgb_to_linear(np.array((255, 255, 255))))
    assert np.allclose(white, (1.0, 0.0, 0.0), atol=1e-6)


def test_every_colour_round_trips_through_oklab():
    rng = np.random.default_rng(5)
    colours = rng.integers(0, 256, size=(5000, 3))
    lab = linear_to_oklab(srgb_to_linear(colours))
    back = gradient_map_module.linear_to_srgb(oklab_to_linear(lab))
    assert np.array_equal(np.rint(back), colours)


@pytest.mark.parametrize(
    "left, right, low, high",
    [(GREEN, BLUE, -0.08, 1.0), ((255, 255, 0), (255, 0, 255), 0.0, 1.03)],
    ids=["green_blue", "yellow_magenta"],
)
def test_an_oklab_blend_that_leaves_the_gamut_clips_without_nan(left, right, low, high):
    t = np.linspace(0.0, 1.0, 256)[:, None]
    lab = linear_to_oklab(srgb_to_linear(np.array(left))) * (1 - t)
    lab = lab + linear_to_oklab(srgb_to_linear(np.array(right))) * t
    linear = oklab_to_linear(lab)
    assert linear.min() < low or linear.max() > high
    levels = gradient_map_module._from_space(lab, INTERP_OKLAB)
    assert not np.isnan(levels).any() and levels.min() >= 0 and levels.max() <= 255
    ramp = build_ramp_rgba(((0, left), (255, right)), interpolation=INTERP_OKLAB)
    assert tuple(ramp[0, :3]) == left and tuple(ramp[255, :3]) == right


def _hue_degrees(rgb):
    hue, saturation, _value = rgb_to_hsv(np.asarray(rgb, dtype=np.float64) / 255.0)
    return hue * 360.0, saturation


def _arc_distance(a, b):
    return np.abs((np.asarray(a) - b + 180.0) % 360.0 - 180.0)


def test_red_to_blue_the_short_way_passes_magenta_and_the_long_way_green():
    short = build_ramp(((0, RED), (255, BLUE)), interpolation=INTERP_HUE_SHORT)
    long = build_ramp(((0, RED), (255, BLUE)), interpolation=INTERP_HUE_LONG)
    assert _arc_distance(_hue_degrees(short[128])[0], 300.0) < 3
    assert _arc_distance(_hue_degrees(long[128])[0], 120.0) < 3


def test_one_hue_the_long_way_is_a_full_turn():
    ramp = build_ramp(((0, RED), (255, RED)), interpolation=INTERP_HUE_LONG)
    hues, _saturation = _hue_degrees(ramp)
    assert np.all(_arc_distance(hues, np.arange(256) * 360.0 / 255.0) < 3)


def test_a_grey_stop_takes_its_partners_hue():
    """Black reads as hue 0 (red), so without the rule black to blue would
    sweep through magenta."""
    ramp = build_ramp(((0, (0, 0, 0)), (255, BLUE)), interpolation=INTERP_HUE_SHORT)
    hues, saturation = _hue_degrees(ramp)
    coloured = saturation > 0
    assert coloured.sum() > 200
    assert np.all(np.abs(hues[coloured] - 240.0) < 1e-9)


def test_opposite_hues_go_the_same_way_under_both_rules():
    stops = ((0, RED), (255, (0, 255, 255)))
    short = build_ramp(stops, interpolation=INTERP_HUE_SHORT)
    assert np.array_equal(short, build_ramp(stops, interpolation=INTERP_HUE_LONG))
    assert _arc_distance(_hue_degrees(short[128])[0], 90.0) < 3


def test_a_midpoint_moves_the_even_blend():
    """Reddens if the midpoint is measured from the right stop (`1 - m`)."""
    stops = ((0, (0, 0, 0), 0.25), (255, (200, 200, 200)))
    assert validate_stops(stops, midpoints=True) is None
    assert tuple(evaluate_ramp(stops, [63.75])[0, :3]) == (100, 100, 100)
    assert tuple(evaluate_ramp(stops, [0.0, 255.0])[:, 0]) == (0, 200)


SMOOTH_INTERPOLATIONS = (INTERP_SRGB, INTERP_LINEAR, INTERP_OKLAB)


@pytest.mark.parametrize(
    "interpolation, smooth",
    [(name, False) for name in INTERPOLATIONS] + [(name, True) for name in SMOOTH_INTERPOLATIONS],
)
def test_midpoint_one_half_is_no_midpoint(interpolation, smooth):
    plain = ((0, (10, 200, 40)), (90.5, (240, 20, 90)), (255, (30, 60, 250)))
    halves = tuple((*stop, 0.5) for stop in plain)
    samples = np.linspace(0.0, 255.0, 1021)
    assert np.array_equal(
        evaluate_ramp(halves, samples, interpolation, smooth),
        evaluate_ramp(plain, samples, interpolation, smooth),
    )


@pytest.mark.parametrize("midpoint", [0.04, 0.96, math.nan, math.inf, True, "0.5"])
def test_a_bad_midpoint_is_refused(midpoint):
    assert validate_stops(((0, RED, midpoint), (255, BLUE)), midpoints=True) is not None


def test_a_midpoint_needs_the_midpoints_flag():
    stops = ((0, RED, 0.3), (255, BLUE))
    assert validate_stops(stops) is not None
    assert validate_stops(stops, midpoints=True) is None
    assert validate_stops(((0, RED, 0.05), (255, BLUE, 0.95)), midpoints=True) is None
    assert validate_stops(((0, RED, 0.3, 1), (255, BLUE)), midpoints=True) is not None


def test_a_midpoint_with_no_gap_is_one_half():
    """The last stop and the first of a hard step have no gap to divide."""
    stops = ((0, RED, 0.3), (100, GREEN, 0.7), (100, BLUE, 0.2), (255, RED, 0.9))
    assert canonical_stops(stops) == (
        (0, RED, 0.3),
        (100, GREEN, 0.5),
        (100, BLUE, 0.2),
        (255, RED, 0.5),
    )
    assert canonical_stops(((0, RED, 0.5), (255, BLUE, 0.9))) == ((0, RED), (255, BLUE))
    shuffled = [(255, BLUE), (0, (1, 2, 3, 4), 0.25)]
    assert canonical_stops(shuffled) == ((0, (1, 2, 3, 4), 0.25), (255, (0, 0, 255, 255), 0.5))


STEPPY = (
    (0, (40, 200, 30)),
    (60, (40, 60, 90)),
    (120, (200, 60, 90)),
    (180, (200, 220, 90)),
    (255, (200, 220, 250)),
)


@pytest.mark.parametrize("interpolation", SMOOTH_INTERPOLATIONS)
def test_smooth_passes_through_every_stop(interpolation):
    stops = ((0, (40, 200, 30)), (61.5, (90, 10, 200)), (130, (250, 240, 0)), (255, (5, 90, 120)))
    at_stops = evaluate_ramp(stops, [p for p, _c in stops], interpolation, smooth=True)
    assert [tuple(c[:3]) for c in at_stops] == [c for _p, c in stops]


@pytest.mark.parametrize("interpolation", (INTERP_SRGB, INTERP_LINEAR))
def test_smooth_never_overshoots_a_pair_of_stops(interpolation):
    """Reddens with Catmull-Rom slopes, which undershoot beside a flat run.
    Per channel, so not OKLab: monotone in L, a and b is not in R, G and B."""
    ramp = build_ramp(STEPPY, interpolation=interpolation, smooth=True).astype(int)
    for (left_pos, left), (right_pos, right) in zip(STEPPY, STEPPY[1:]):
        span = ramp[left_pos : right_pos + 1]
        assert np.all(span >= np.minimum(left, right)), (left_pos, right_pos)
        assert np.all(span <= np.maximum(left, right)), (left_pos, right_pos)
    assert not np.array_equal(ramp, build_ramp(STEPPY, interpolation=interpolation))


@pytest.mark.parametrize("interpolation", SMOOTH_INTERPOLATIONS)
def test_smooth_on_two_stops_is_the_straight_ramp(interpolation):
    rng = np.random.default_rng(17)
    for _trial in range(200):
        stops = tuple(
            (float(np.round(p, 1)), tuple(int(c) for c in rng.integers(0, 256, size=3)))
            for p in sorted(rng.uniform(0, 255, size=2))
        )
        assert np.array_equal(
            build_ramp_rgba(stops, interpolation=interpolation, smooth=True),
            build_ramp_rgba(stops, interpolation=interpolation),
        ), stops


@pytest.mark.parametrize("interpolation", SMOOTH_INTERPOLATIONS)
def test_a_hard_step_splits_the_smooth_runs(interpolation):
    first = ((0, (10, 20, 30)), (80, (200, 40, 90)), (128, (60, 250, 10)))
    second = ((128, (250, 0, 200)), (200, (30, 30, 30)), (255, (90, 180, 240)))
    whole = build_ramp(first + second, interpolation=interpolation, smooth=True)
    below, above = np.arange(128.0), np.arange(128.0, 256.0)
    assert np.array_equal(whole[:128], evaluate_ramp(first, below, interpolation, True)[:, :3])
    assert np.array_equal(whole[128:], evaluate_ramp(second, above, interpolation, True)[:, :3])


@pytest.mark.parametrize("interpolation", SMOOTH_INTERPOLATIONS)
def test_a_moved_midpoint_is_a_knot_on_the_smooth_curve(interpolation):
    stops = ((0, (20, 200, 40), 0.3), (100, (220, 40, 60)), (255, (60, 90, 250)))
    knot = [30.0]
    assert np.array_equal(
        evaluate_ramp(stops, knot, interpolation, smooth=True),
        evaluate_ramp(stops, knot, interpolation),
    )
    plain = ((0, (20, 200, 40)), (100, (220, 40, 60)), (255, (60, 90, 250)))
    assert not np.array_equal(
        build_ramp(stops, interpolation=interpolation, smooth=True),
        build_ramp(plain, interpolation=interpolation, smooth=True),
    )


def test_smooth_refuses_hue_blends_and_translucent_stops():
    with pytest.raises(ValueError):
        evaluate_ramp(STEPPY, [10.0], INTERP_HUE_SHORT, smooth=True)
    with pytest.raises(ValueError):
        evaluate_ramp(((0, (1, 2, 3, 254)), (255, RED)), [10.0], smooth=True)
    assert evaluate_ramp(((0, (1, 2, 3, 254)), (255, RED)), [10.0]).shape == (1, 4)


# ----------------------------------------------------------------------
# Positions and lookups: the input range, Repeat, Steps, dither, alpha, Mix
# ----------------------------------------------------------------------

ALPHA_STOPS = (
    (0, (20, 0, 60, 0)),
    (70.25, (200, 40, 0, 255)),
    (180, (250, 220, 90, 128)),
    (255, (255, 0, 0, 255)),
)

DEFAULT_ROWS = {
    "luma": ("luma", FOUR_STOPS, INTERP_SRGB, 0, True, False),
    "hue": ("hue", PARITY_CASES["fractional"], INTERP_SRGB, 9, False, True),
    "value": ("value", ALPHA_STOPS, INTERP_LINEAR, -40, True, False),
}


@pytest.mark.parametrize("row", sorted(DEFAULT_ROWS))
def test_the_default_placement_is_v1(row):
    """The positive control: with no input range, Repeat, Steps or Mix, the
    folded table is v1's ramp read through v1's shift, and the transforms are
    v1's on a million colours. Reddens on the value row if Wrap is taken
    modulo 255, which the table compare catches whatever the channel."""
    channel, stops, interpolation, offset, wrap, reverse = DEFAULT_ROWS[row]
    lookup = gradient_lookup(
        stops,
        interpolation=interpolation,
        reverse=reverse,
        placement=Placement(offset=offset, wrap=wrap),
    )
    table = v1_build_ramp_rgba(stops, reverse, interpolation)
    expected = table[v1_shift_position(np.arange(256, dtype=np.uint8), offset, wrap)]
    assert np.array_equal(lookup.lower, expected)
    assert lookup.upper is None and lookup.level is None
    pixels = np.random.default_rng(29).integers(0, 256, size=(1 << 20, 4), dtype=np.uint8)
    assert np.array_equal(
        lookup_rgb_transform(lookup, channel)(pixels[:, :3]),
        v1_gradient_rgb_transform(table, channel, offset, wrap)(pixels[:, :3]),
    )
    for mode, keep in ((ALPHA_KEEP, True), (ALPHA_FROM_GRADIENT, False)):
        assert np.array_equal(
            lookup_rgba_transform(lookup, channel, mode)(pixels),
            v1_gradient_rgba_transform(table, channel, offset, wrap, keep)(pixels),
        ), mode


def test_the_input_range_is_levels():
    """Rounded half up, `levels_lut`'s rounding: `np.rint` would differ at a
    tie such as black 0, white 6, input 1 (42.5). Reddens if `white <= black`
    is not widened to `black + 1`."""
    for black in (0, 1, 6, 37, 128, 200, 254, 255):
        for white in (0, 1, 6, 37, 129, 200, 201, 255):
            positions = position_map(Placement(black=black, white=white))
            expected = levels_lut(black, white, 1.0, 0, 255)
            assert np.array_equal(np.floor(positions + 0.5), expected), (black, white)


def test_repeat_and_mirror():
    """Reddens if Mirror reverses the even copies instead of the odd ones."""
    twice = position_map(Placement(repeat=2))
    assert twice[255] == 255 and twice[127] > 250 and twice[128] < 5
    mirrored = position_map(Placement(repeat=2, mirror=True))
    assert mirrored[255] == 0 and mirrored[127] > 250 and mirrored[128] > 250
    assert np.array_equal(position_map(Placement(mirror=True)), np.arange(256))


def test_repeat_copies_line_up_with_offset():
    """Offset slides the image along the repeated axis, not each copy."""
    plain = position_map(Placement(repeat=3))
    shifted = position_map(Placement(repeat=3, offset=20))
    assert np.allclose(shifted[:200], plain[20:220])


def test_a_count_below_one_band_or_one_copy_is_refused():
    """Both would cast NaN or garbage into the table rather than fail."""
    with pytest.raises(ValueError):
        position_map(Placement(repeat=0))
    for steps in (STEPS_FLAT, STEPS_DITHER):
        with pytest.raises(ValueError):
            gradient_lookup(BLACK_TO_WHITE, steps=steps, step_count=1)


def test_flat_steps_band_like_posterize():
    """Half-width end bands. Reddens if a band is `floor(v)`, not `floor(v + 0.5)`."""
    lookup = gradient_lookup(BLACK_TO_WHITE, steps=STEPS_FLAT, step_count=4)
    levels = lookup.lower[:, 0].astype(int)
    assert list(np.flatnonzero(np.diff(levels)) + 1) == [43, 128, 213]
    assert sorted(set(levels)) == [0, 85, 170, 255]
    assert lookup.upper is None


def _grey(level, h=8, w=8):
    pixels = np.full((h, w, 4), 255, dtype=np.uint8)
    pixels[..., :3] = level
    return pixels


def test_dither_shares_one_cell_by_the_fraction():
    lookup = gradient_lookup(BLACK_TO_WHITE, steps=STEPS_DITHER, step_count=5)
    transform = dithered_rgba_transform(lookup, "red", ALPHA_KEEP)
    for level in (1, 20, 40, 63, 64, 100, 150, 200, 254):
        v = level / 255 * 4
        upper = int(lookup.upper[level, 0])
        out = transform(_grey(level), Rect(0, 0, 8, 8))
        share = float((out[..., 0] == upper).mean())
        assert abs(share - (v - math.floor(v))) <= 1 / 64, level
        assert set(np.unique(out[..., 0])) <= {upper, int(lookup.lower[level, 0])}


def test_a_dithered_window_matches_the_whole_image():
    """Reddens if the Bayer cell is anchored to the window rather than the
    document: the window starts at an odd row and column."""
    lookup = gradient_lookup(FOUR_STOPS, steps=STEPS_DITHER, step_count=6)
    transform = dithered_rgba_transform(lookup, CHANNEL_LUMA, ALPHA_KEEP)
    pixels = np.random.default_rng(31).integers(0, 256, size=(20, 24, 4), dtype=np.uint8)
    whole = transform(pixels, Rect(0, 0, 24, 20))
    window = transform(pixels[5:16, 3:20], Rect(3, 5, 17, 11))
    assert np.array_equal(window, whole[5:16, 3:20])


@pytest.mark.parametrize("step", [3, 8])
def test_a_stepped_dither_keeps_each_sample_in_its_document_cell(step):
    """Reddens if a sample reads the cell at its place in the proxy rather
    than in the document, along either axis."""
    lookup = gradient_lookup(FOUR_STOPS, steps=STEPS_DITHER, step_count=6)
    transform = dithered_rgba_transform(lookup, CHANNEL_LUMA, ALPHA_KEEP)
    pixels = np.random.default_rng(31).integers(0, 256, size=(40, 48, 4), dtype=np.uint8)
    rect = Rect(3, 5, 48, 40)
    assert np.array_equal(
        transform(pixels[::step, ::step], rect, step), transform(pixels, rect)[::step, ::step]
    )


def test_dither_lines_up_with_the_stipple():
    """The upper picks are `stipple_mask` at the same coverage. Reddens if a
    pixel compares `B <= level`, or reads the Bayer cell transposed."""
    lookup = gradient_lookup(BLACK_TO_WHITE, steps=STEPS_DITHER, step_count=2)
    transform = dithered_rgba_transform(lookup, "red", ALPHA_KEEP)
    for level in (3, 10, 77, 128, 200, 250):
        coverage = np.full((16, 16), level / 255)
        out = transform(_grey(level, 16, 16), Rect(3, 5, 16, 16))
        assert np.array_equal(out[..., 0] == 255, stipple_mask(coverage, 3, 5)), level


def test_dither_bands_through_the_rows(monkeypatch):
    lookup = gradient_lookup(FOUR_STOPS, steps=STEPS_DITHER, step_count=7)
    pixels = np.random.default_rng(37).integers(0, 256, size=(30, 9, 4), dtype=np.uint8)
    whole = dithered_rgba_transform(lookup, "hue", ALPHA_MULTIPLY, 60)(pixels, Rect(2, 1, 9, 30))
    monkeypatch.setattr(gradient_map_module, "_BAND_PIXELS", 20)
    banded = dithered_rgba_transform(lookup, "hue", ALPHA_MULTIPLY, 60)(pixels, Rect(2, 1, 9, 30))
    assert np.array_equal(banded, whole)


def _alpha_lookup():
    """Position (read from red) `p` holds alpha `p`, so a pixel's red picks
    the ramp's alpha."""
    lower = np.zeros((256, 4), dtype=np.uint8)
    lower[:, 3] = np.arange(256)
    return GradientLookup(lower)


def _multiplied(image_alpha, ramp_alpha):
    pixels = np.zeros((len(image_alpha), 4), dtype=np.uint8)
    pixels[:, 0] = ramp_alpha
    pixels[:, 3] = image_alpha
    return lookup_rgba_transform(_alpha_lookup(), "red", ALPHA_MULTIPLY)(pixels)[:, 3]


def test_multiply_alpha():
    """Reddens if Multiply returns the ramp's alpha outright."""
    levels = np.arange(256)
    full, none = np.full(256, 255), np.zeros(256)
    assert np.array_equal(_multiplied(full, levels), levels)
    assert np.array_equal(_multiplied(levels, full), levels)
    assert not _multiplied(none, levels).any()
    assert _multiplied([128], [128])[0] == 64


@pytest.mark.parametrize("mix", [37, 50])
def test_the_mix_table_is_metallizes_formula(mix):
    """Reddens if the table rounds `floor(x + 0.5)`: Mix 50 has exact ties."""
    original = np.repeat(np.arange(256.0), 256)
    result = np.tile(np.arange(256.0), 256)
    expected = np.rint(np.clip(original + (result - original) * (mix / 100.0), 0, 255))
    table = mix_table(mix)
    assert np.array_equal(table[original.astype(int), result.astype(int)], expected)


def test_mix_lerps_colour_and_written_alpha_but_keep_keeps_alpha():
    lookup = gradient_lookup(ALPHA_STOPS)
    pixels = np.random.default_rng(41).integers(0, 256, size=(50, 40, 4), dtype=np.uint8)
    table = mix_table(40)
    full = lookup_rgba_transform(lookup, CHANNEL_LUMA, ALPHA_FROM_GRADIENT)(pixels)
    mixed = lookup_rgba_transform(lookup, CHANNEL_LUMA, ALPHA_FROM_GRADIENT, 40)(pixels)
    assert np.array_equal(mixed, table[pixels, full])
    kept = lookup_rgba_transform(lookup, CHANNEL_LUMA, ALPHA_KEEP, 40)(pixels)
    assert np.array_equal(kept[..., 3], pixels[..., 3])
    assert np.array_equal(kept[..., :3], mixed[..., :3])
    rgb = lookup_rgb_transform(lookup, CHANNEL_LUMA, 40)(pixels[..., :3])
    assert np.array_equal(rgb, mixed[..., :3])


def test_a_dithered_lookup_needs_the_placed_transform():
    dithered = gradient_lookup(BLACK_TO_WHITE, steps=STEPS_DITHER)
    with pytest.raises(ValueError):
        lookup_rgb_transform(dithered, CHANNEL_LUMA)
    with pytest.raises(ValueError):
        lookup_rgba_transform(dithered, CHANNEL_LUMA, ALPHA_KEEP)
    with pytest.raises(ValueError):
        dithered_rgba_transform(gradient_lookup(BLACK_TO_WHITE), CHANNEL_LUMA, ALPHA_KEEP)


# ----------------------------------------------------------------------
# Where an image lands, and the gradient as a stops editor draws it
# ----------------------------------------------------------------------


def _landed_exactly(position, placement, reverse):
    """One input position's gradient position, rederived from
    `position_map`'s docstring in exact fractions, rounded half up (the
    input range's own rounding), then mirrored by Reverse."""
    black = Fraction(placement.black)
    white = max(Fraction(placement.white), black + 1)
    x = min(max((position - black) / (white - black), Fraction(0)), Fraction(1)) * 255
    if placement.wrap:
        x = min((x + placement.offset) % 256, Fraction(255))
    else:
        x = min(max(x + placement.offset, Fraction(0)), Fraction(255))
    scaled = x / 255 * placement.repeat
    copy = min(math.floor(scaled), placement.repeat - 1)
    local = scaled - copy
    if placement.mirror and copy % 2 == 1:
        local = 1 - local
    landed = math.floor(local * 255 + Fraction(1, 2))
    return 255 - landed if reverse else landed


LANDING_CASES = {
    "reverse": (Placement(), True),
    "repeat 2": (Placement(repeat=2), False),
    "repeat 2 mirrored": (Placement(repeat=2, mirror=True), False),
    "input range": (Placement(black=37, white=200), False),
    "input range at ties": (Placement(black=0, white=6), False),
    "input range reversed": (Placement(black=10, white=200), True),
    "offset wrapped": (Placement(offset=40), False),
    "offset held": (Placement(offset=-40, wrap=False), True),
}


def _sample_positions(seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([np.arange(256), rng.integers(0, 256, size=3000)]).astype(np.uint8)


def test_landing_at_the_default_placement_is_the_count_itself():
    counts = np.bincount(_sample_positions(1), minlength=256).astype(np.int64)
    landed = landing_histogram(counts, Placement())
    assert landed.dtype == np.int64 and landed.shape == (256,)
    assert np.array_equal(landed, counts)


@pytest.mark.parametrize("case", sorted(LANDING_CASES))
def test_landing_matches_each_sample_placed_by_hand(case):
    """Every sample placed one at a time in exact arithmetic, against the
    count re-placed in one go. Reddens if Reverse is dropped or a copy of
    Repeat lands on the wrong end."""
    placement, reverse = LANDING_CASES[case]
    positions = _sample_positions(2)
    counts = np.bincount(positions, minlength=256)
    expected = np.zeros(256, dtype=np.int64)
    for position in positions:
        expected[_landed_exactly(int(position), placement, reverse)] += 1
    assert np.array_equal(landing_histogram(counts, placement, reverse), expected)


def test_landing_keeps_every_sample_and_reverse_mirrors_it_exactly():
    """Any placement: no sample is lost, and Reverse is the plain mirror,
    ties included (the rounding happens before it)."""
    rng = np.random.default_rng(3)
    counts = np.bincount(_sample_positions(4), minlength=256)
    for _ in range(200):
        black = int(rng.integers(0, 256))
        placement = Placement(
            black=black,
            white=int(rng.integers(0, 256)),
            offset=int(rng.integers(-255, 256)),
            wrap=bool(rng.random() < 0.5),
            repeat=int(rng.integers(1, 17)),
            mirror=bool(rng.random() < 0.5),
        )
        landed = landing_histogram(counts, placement)
        assert landed.sum() == counts.sum(), placement
        assert np.array_equal(landing_histogram(counts, placement, True), landed[::-1]), placement


def test_landing_is_where_the_operation_reads_the_gradient():
    """On a black to white ramp the operation's own colour for each input
    is the position it read, so each input's landing bin is that level, to
    within the one-level difference between rounding half up and to even."""
    for placement, reverse in LANDING_CASES.values():
        lookup = gradient_lookup(BLACK_TO_WHITE, reverse=reverse, placement=placement)
        for position in range(256):
            one = np.zeros(256, dtype=np.int64)
            one[position] = 1
            landed = int(np.flatnonzero(landing_histogram(one, placement, reverse))[0])
            assert abs(landed - int(lookup.lower[position, 0])) <= 1, (placement, position)


def _bar_drawn_ramp(stops, drawing):
    """`GradientStopsBar.drawn_ramp` as it was before it moved here, kept as
    the reference the core function must keep drawing."""
    stops = canonical_stops(stops)
    smooth = (
        drawing.smooth
        and drawing.interpolation not in (INTERP_HUE_SHORT, INTERP_HUE_LONG)
        and all((tuple(c) if len(c) == 4 else (*c, 255))[3] == 255 for _p, c, *_m in stops)
    )
    if drawing.steps < 2:
        return build_ramp_rgba(stops, interpolation=drawing.interpolation, smooth=smooth)
    return gradient_lookup(
        stops,
        interpolation=drawing.interpolation,
        smooth=smooth,
        steps=STEPS_FLAT,
        step_count=drawing.steps,
    ).lower


def test_drawn_ramp_is_the_bars_ramp_for_steps_and_smooth():
    """Random stop lists (translucent, fractional, with midpoints) under
    every blend, Smooth on and off and flat Steps from none to 16."""
    rng = np.random.default_rng(208)
    for trial in range(600):
        count = int(rng.integers(2, 24))
        stops = []
        for _ in range(count):
            colour = tuple(int(c) for c in rng.integers(0, 256, size=4))
            if rng.random() < 0.7:
                colour = colour[:3]
            stop = (float(np.round(rng.uniform(0, 255), 2)), colour)
            if rng.random() < 0.4:
                stop = (*stop, float(np.round(rng.uniform(0.05, 0.95), 2)))
            stops.append(stop)
        stops = canonical_stops(stops)
        drawing = RampDrawing(
            interpolation=str(rng.choice(INTERPOLATIONS)),
            smooth=bool(rng.random() < 0.7),
            steps=int(rng.choice([0, 1, 2, 3, 7, 16])),
        )
        assert np.array_equal(drawn_ramp(stops, drawing), _bar_drawn_ramp(stops, drawing)), (
            trial,
            stops,
            drawing,
        )


def test_drawn_ramp_holds_smooth_off_where_the_ramp_would_refuse_it():
    """A translucent stop or a hue blend under Smooth draws the straight
    ramp instead of raising, as the operation coerces it."""
    translucent = ((0, (1, 2, 3, 254)), (90, (200, 40, 0)), (255, RED))
    for stops, interpolation in ((translucent, INTERP_SRGB), (STEPPY, INTERP_HUE_SHORT)):
        smooth = RampDrawing(interpolation=interpolation, smooth=True)
        assert np.array_equal(
            drawn_ramp(stops, smooth), drawn_ramp(stops, RampDrawing(interpolation=interpolation))
        )


def test_drawn_ramp_draws_flat_steps_as_bands():
    """Steps 2 and over draw that many flat bands; 0 and 1 draw continuous."""
    stops = ((0, (20, 0, 60)), (90, (200, 40, 0)), (255, (255, 255, 255)))
    continuous = drawn_ramp(stops, RampDrawing())
    assert np.array_equal(drawn_ramp(stops, RampDrawing(steps=1)), continuous)
    assert len(np.unique(continuous, axis=0)) > 100
    for steps in (2, 5, 16):
        assert len(np.unique(drawn_ramp(stops, RampDrawing(steps=steps)), axis=0)) == steps


def test_a_stops_source_offered_without_stops_says_why():
    source = StopsSource("Stops from Palette Entries 0 to 7", None, "Truecolour has no palette")
    assert source.stops is None and source.reason
    assert StopsSource("Ramp", BLACK_TO_WHITE).reason == ""
    with pytest.raises(ValueError):
        StopsSource("Ramp", None)
    with pytest.raises(AttributeError):
        source.label = "other"
