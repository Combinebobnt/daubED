"""Palette display orderings.

Qt-free by construction: this is a permutation over a colour table, and the
whole reason it lives in `core/` is that nothing about choosing an order needs
a widget.

The recurring shape here is *the sort key is not injective*. Real Doom
palettes hold byte-identical duplicate entries (doom.wad's has 249 unique
colours in 256), and the transparent index (usually 247, which repeats the black at
index 0) can duplicate an opaque colour, so "two entries sort equal"
is the ordinary case rather than an edge one, and what happens to them is the
thing worth pinning.
"""

import colorsys

import numpy as np
import pytest

from daubed.core.palette import Palette
from daubed.core.palette_sort import (
    DEFAULT_SORT_MODE,
    SORT_MODES,
    inverse_order,
    sort_order,
)


def palette_of(colours, alphas=None) -> Palette:
    """A palette from a list of RGB triples, opaque unless `alphas` says
    otherwise."""
    entries = np.zeros((len(colours), 4), dtype=np.uint8)
    entries[:, :3] = np.asarray(colours, dtype=np.uint8)
    entries[:, 3] = 255 if alphas is None else np.asarray(alphas, dtype=np.uint8)
    return Palette(entries=entries, trns_length=len(colours))


def ramp_palette(size=256) -> Palette:
    """A palette with a distinct colour per index, spread over the cube."""
    entries = np.zeros((size, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(size, dtype=np.uint8)
    entries[:, 1] = (np.arange(size, dtype=np.uint32) * 7 % 256).astype(np.uint8)
    entries[:, 2] = (np.arange(size, dtype=np.uint32) * 29 % 256).astype(np.uint8)
    entries[:, 3] = 255
    return Palette(entries=entries, trns_length=size)


def keys_for(palette, mode):
    """The sort key chain the module is specified to use, most significant
    first, computed here rather than imported so the assertion is a
    specification and not an echo."""
    chains = []
    for entry in palette.entries:
        red, green, blue = (int(channel) / 255.0 for channel in entry[:3])
        hue, saturation, value = colorsys.rgb_to_hsv(red, green, blue)
        hue = int(round(hue * 360)) % 360
        saturation = int(round(saturation * 255))
        value = int(round(value * 255))
        luma = 0.299 * int(entry[0]) + 0.587 * int(entry[1]) + 0.114 * int(entry[2])
        if mode == "hue":
            chains.append((hue, saturation, value))
        elif mode == "luminance":
            chains.append((luma,))
        elif mode == "saturation":
            chains.append((saturation, luma))
        elif mode == "hue+luminance":
            chains.append((hue, luma))
        elif mode == "luminance+hue":
            chains.append((luma, hue))
        elif mode == "saturation+hue":
            chains.append((saturation, hue))
        elif mode == "index":
            chains.append(())
        else:
            # An empty chain would pass an unspecified mode on the index alone.
            raise AssertionError(f"no key chain specified for mode {mode!r}")
    return chains


# ----------------------------------------------------------------------
# The permutation itself
# ----------------------------------------------------------------------


@pytest.mark.parametrize("size", [1, 5, 255, 256])
def test_index_mode_is_the_identity_permutation(size):
    order = sort_order(ramp_palette(size), "index")
    assert np.array_equal(order, np.arange(size))
    assert order.dtype == np.intp


@pytest.mark.parametrize("mode", SORT_MODES)
def test_every_mode_returns_a_permutation_of_every_index(mode):
    palette = ramp_palette(256)
    order = sort_order(palette, mode)
    assert len(order) == 256
    assert np.array_equal(np.sort(order), np.arange(256))


@pytest.mark.parametrize("mode", SORT_MODES)
def test_inverse_order_round_trips_both_ways(mode):
    order = sort_order(ramp_palette(64), mode)
    place = inverse_order(order)
    assert np.array_equal(order[place], np.arange(64))
    assert np.array_equal(place[order], np.arange(64))


@pytest.mark.parametrize("mode", SORT_MODES)
def test_a_short_palette_orders_only_its_own_entries(mode):
    order = sort_order(ramp_palette(5), mode)
    assert len(order) == 5
    assert set(int(i) for i in order) == {0, 1, 2, 3, 4}


def test_the_default_mode_is_a_real_mode():
    assert DEFAULT_SORT_MODE in SORT_MODES


def test_an_unknown_mode_raises():
    with pytest.raises(ValueError, match="unknown palette sort mode"):
        sort_order(ramp_palette(8), "frequency")


# ----------------------------------------------------------------------
# What the ordering actually means
# ----------------------------------------------------------------------


@pytest.mark.parametrize("mode", SORT_MODES)
def test_each_modes_key_chain_is_non_decreasing_over_the_order(mode):
    palette = ramp_palette(256)
    order = sort_order(palette, mode)
    chains = keys_for(palette, mode)
    walked = [(*chains[int(index)], int(index)) for index in order]
    assert walked == sorted(walked)


def test_greys_run_dark_to_light_ahead_of_the_saturated_colours_in_hue_mode():
    # Every grey has hue 0, so a bare hue sort would leave them among the pure
    # reds in file order instead of as a ramp.
    palette = palette_of(
        [
            (255, 0, 0),
            (200, 200, 200),
            (128, 0, 0),
            (0, 0, 0),
            (100, 100, 100),
            (255, 128, 128),
        ]
    )
    order = [int(i) for i in sort_order(palette, "hue")]
    assert order[:3] == [3, 4, 1]
    assert set(order[3:]) == {0, 2, 5}


def test_greys_interleave_with_the_reds_by_luma_in_hue_then_luminance_mode():
    # The same fixture as the hue-mode test above, with the opposite verdict:
    # dropping saturation from the chain leaves luma alone to order hue 0.
    palette = palette_of(
        [
            (255, 0, 0),
            (200, 200, 200),
            (128, 0, 0),
            (0, 0, 0),
            (100, 100, 100),
            (255, 128, 128),
        ]
    )
    order = [int(i) for i in sort_order(palette, "hue+luminance")]
    assert order == [3, 2, 0, 4, 5, 1]


def test_hue_then_luminance_orders_one_hue_by_luma_not_by_saturation():
    # All hue 0. Plain hue puts the pale, low-saturation entry first; luma
    # puts the dark red first and the pale one last.
    palette = palette_of([(255, 0, 0), (128, 0, 0), (255, 200, 200)])
    assert [int(i) for i in sort_order(palette, "hue")] == [2, 1, 0]
    assert [int(i) for i in sort_order(palette, "hue+luminance")] == [1, 0, 2]


def test_luminance_then_hue_breaks_an_exact_luma_tie_by_hue():
    # Both entries are luma 13.224 exactly in float64; the blue is hue 240 and
    # the green hue 111, so only a hue tiebreak moves the green first.
    palette = palette_of([(0, 0, 116), (3, 21, 0)])
    assert [int(i) for i in sort_order(palette, "luminance")] == [0, 1]
    assert [int(i) for i in sort_order(palette, "luminance+hue")] == [1, 0]


def test_saturation_then_hue_breaks_a_saturation_tie_by_hue_not_luma():
    # Both fully saturated: the blue is darker, the red has the lower hue.
    palette = palette_of([(0, 0, 255), (255, 0, 0)])
    assert [int(i) for i in sort_order(palette, "saturation")] == [0, 1]
    assert [int(i) for i in sort_order(palette, "saturation+hue")] == [1, 0]


def test_a_partial_alpha_ramp_keeps_its_colour_ramp_order():
    # Alpha is not a sort key at all, so a ramp that fades out still sorts by
    # the colour the grid paints.
    colours = [(level, level, level) for level in (10, 60, 110, 160, 210)]
    palette = palette_of(colours, alphas=[255, 200, 128, 64, 0])
    order = [int(i) for i in sort_order(palette, "luminance")]
    assert order == [0, 1, 2, 3, 4]


# ----------------------------------------------------------------------
# Ties, which are the ordinary case
# ----------------------------------------------------------------------


@pytest.mark.parametrize("mode", SORT_MODES)
def test_duplicate_colours_keep_file_order_between_them(mode):
    duplicate = (120, 40, 90)
    palette = palette_of(
        [
            (10, 200, 30),
            duplicate,
            (250, 250, 250),
            duplicate,
            (0, 0, 0),
            duplicate,
            (80, 80, 200),
        ]
    )
    place = inverse_order(sort_order(palette, mode))
    assert place[1] < place[3] < place[5]


#: Index 2 is transparent and duplicates index 1. Its colour is deliberately
#: mid-ranked on all three keys, with entries above and below it on each, so
#: "last" is never where it belongs and sorting it last would show.
TWINNED = (
    [
        (10, 20, 30),
        (128, 128, 128),
        (128, 128, 128),
        (0, 0, 0),
        (255, 255, 255),
        (60, 180, 90),
    ],
    [255, 255, 0, 255, 255, 255],
)


@pytest.mark.parametrize("mode", SORT_MODES)
def test_a_transparent_duplicate_stays_beside_its_opaque_twin(mode):
    # Sorting on the visible colour rather than on alpha: the grid fills the
    # swatch with the RGB and draws the transparency mark over it.
    palette = palette_of(*TWINNED)
    place = inverse_order(sort_order(palette, mode))
    assert int(place[2]) == int(place[1]) + 1


@pytest.mark.parametrize("mode", SORT_MODES)
def test_a_transparent_entry_is_not_herded_to_an_end(mode):
    palette = palette_of(*TWINNED)
    place = inverse_order(sort_order(palette, mode))
    assert 0 < int(place[2]) < len(palette) - 1


def test_the_transparent_duplicate_sorts_by_its_own_brightness():
    palette = palette_of(*TWINNED)
    order = [int(i) for i in sort_order(palette, "luminance")]
    # Black below it, the green and white above: its alpha buys it no position.
    assert order.index(3) < order.index(2) < order.index(5) < order.index(4)


# ----------------------------------------------------------------------
# The palette is never the thing that moves
# ----------------------------------------------------------------------


def test_sorting_never_touches_the_palette():
    palette = ramp_palette(256)
    before = palette.entries.tobytes()
    for mode in SORT_MODES:
        sort_order(palette, mode)
    assert palette.entries.tobytes() == before
    assert palette.entries.flags.writeable is False
    assert palette.trns_length == 256
