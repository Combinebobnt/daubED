"""Region masks for the macro selection commands (`core/region.py`).

Qt-free. The wand keeps its own tests in `test_colour_match.py` and
`test_selection_tools.py`; this file pins what a colour or an index range
selects, and how the result combines with an existing selection.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from daubed.core.colour_match import MODE_PER_CHANNEL, MatchSpec
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer
from daubed.core.match_options import (
    ALPHA_MODE_PREMULTIPLIED,
    ALPHA_MODE_STRAIGHT,
    PER_CHANNEL_OPTION,
    match_spec_from,
)
from daubed.core.palette import Palette
from daubed.core.region import (
    colour_mask,
    index_range_mask,
    inverted,
    matching_value,
    region_selection,
)
from daubed.core.selection import Selection, SelectionMode
from daubed.tools.select import WandSelectTool

ALPHA_MODES = (ALPHA_MODE_PREMULTIPLIED, ALPHA_MODE_STRAIGHT)

SPECS = (
    MatchSpec.exact(),
    MatchSpec(tolerance=20),
    MatchSpec(mode=MODE_PER_CHANNEL, hue=10, saturation=100, value=100, alpha=0),
    MatchSpec(mode=MODE_PER_CHANNEL, hue=100, saturation=30, value=40, alpha=50),
)


def _indexed(transparent: int = 5):
    """A palette with two literal duplicates (2 and 3), a transparent index
    at `transparent` (never 0, per the suite's index-0 trap) and a second
    transparent entry duplicating an opaque colour's RGB, plus pixels past
    the palette's end."""
    rng = np.random.default_rng(331)
    entries = rng.integers(0, 4, size=(12, 4), dtype=np.uint8) * 60
    entries[:, 3] = 255
    entries[3] = entries[2]
    entries[transparent] = (0, 0, 0, 0)
    entries[9, :3] = entries[1, :3]
    entries[9, 3] = 0
    pixels = rng.integers(0, 14, size=(9, 11), dtype=np.uint8)
    pixels[0, :4] = (2, 3, transparent, 9)
    return Layer(pixels=pixels), Palette(entries=entries, trns_length=12)


def _as_truecolour(layer, palette) -> Layer:
    return Layer(pixels=palette.lut_straight[layer.pixels].copy())


def test_indexed_colour_mask_agrees_with_the_truecolour_path_over_every_colour():
    """The indexed path (palette colours, looked up per pixel) against the
    truecolour one on the same image expanded through its palette: a
    different code path, so a mismatch shows up as a disagreement."""
    layer, palette = _indexed()
    truecolour = _as_truecolour(layer, palette)
    failures = []
    for index, spec, mode in itertools.product(range(14), SPECS, ALPHA_MODES):
        rgba = tuple(palette.lut_straight[index])
        got = colour_mask(layer, palette, rgba, spec, mode)
        want = matching_value(truecolour, np.asarray(rgba), None, alpha_mode=mode, spec=spec)
        if not np.array_equal(got, want):
            failures.append((index, spec, mode))
    assert not failures


def test_duplicate_palette_colours_are_both_selected_where_the_wand_takes_one():
    layer, palette = _indexed()
    rgba = tuple(palette.lut_straight[2])
    mask = colour_mask(layer, palette, rgba, MatchSpec.exact(), ALPHA_MODE_STRAIGHT)
    np.testing.assert_array_equal(mask, np.isin(layer.pixels, (2, 3)))
    by_index = matching_value(
        layer, 2, palette, alpha_mode=ALPHA_MODE_STRAIGHT, spec=MatchSpec.exact()
    )
    np.testing.assert_array_equal(by_index, layer.pixels == 2)
    assert mask[0, 1] and not by_index[0, 1]


@pytest.mark.parametrize("transparent", [5, 0])
def test_a_clear_colour_matches_every_clear_index_only_under_premultiplied(transparent):
    layer, palette = _indexed(transparent)
    clear = ~palette.opaque_lut[layer.pixels]
    premultiplied = colour_mask(layer, palette, (0, 0, 0, 0), None, ALPHA_MODE_PREMULTIPLIED)
    np.testing.assert_array_equal(premultiplied, clear)
    straight = colour_mask(layer, palette, (0, 0, 0, 0), None, ALPHA_MODE_STRAIGHT)
    want = (palette.lut_straight[layer.pixels] == 0).all(axis=2)
    np.testing.assert_array_equal(straight, want)
    # Index 9 is clear but keeps index 1's RGB, so Straight leaves it out.
    assert premultiplied[0, 3] and not straight[0, 3]


def test_an_opaque_colour_never_reaches_clear_pixels_under_premultiplied():
    layer, palette = _indexed()
    rgba = (*palette.lut_straight[1][:3], 255)
    wide = MatchSpec(tolerance=100)
    mask = colour_mask(layer, palette, rgba, wide, ALPHA_MODE_PREMULTIPLIED)
    np.testing.assert_array_equal(mask, palette.opaque_lut[layer.pixels])


def test_an_indexed_layer_with_no_palette_matches_nothing():
    layer, _palette = _indexed()
    assert not colour_mask(layer, None, (0, 0, 0, 255)).any()


def test_index_range_is_inclusive_in_either_order_and_stops_at_the_palette():
    layer, palette = _indexed()
    want = (layer.pixels >= 2) & (layer.pixels <= 6)
    np.testing.assert_array_equal(index_range_mask(layer, 2, 6), want)
    np.testing.assert_array_equal(index_range_mask(layer, 6, 2), want)
    # The palette holds 12 entries; 12 and 13 are past it.
    past = index_range_mask(layer, 10, 255, palette)
    np.testing.assert_array_equal(past, (layer.pixels == 10) | (layer.pixels == 11))
    assert not index_range_mask(layer, 12, 200, palette).any()
    assert (layer.pixels >= 12).any()


def test_index_range_refuses_a_truecolour_layer():
    with pytest.raises(ValueError):
        index_range_mask(Layer(pixels=np.zeros((2, 2, 4), np.uint8)), 0, 1)


SIZE = Size(8, 6)


def _mask(rect: Rect) -> np.ndarray:
    mask = np.zeros((SIZE.h, SIZE.w), dtype=bool)
    mask[rect.slices()] = True
    return mask


def _feathered() -> Selection:
    coverage = np.zeros((SIZE.h, SIZE.w), dtype=np.uint8)
    coverage[1:5, 1:6] = 255
    coverage[1:5, 5] = 100
    return Selection.from_coverage(Rect.from_size(SIZE), coverage)


EXISTING = {
    "none": None,
    "hard": Selection.from_rect(Rect(0, 0, 4, 6)),
    "feathered": _feathered(),
}


@pytest.mark.parametrize("existing", sorted(EXISTING))
@pytest.mark.parametrize("mode", list(SelectionMode))
def test_region_selection_combines_as_a_selection_tool_would(existing, mode):
    from daubed.core.selection import combined

    before = EXISTING[existing]
    region = Rect(2, 1, 4, 3)
    got = region_selection(_mask(region), before, mode)
    assert got == combined(before, Selection.from_rect(region), mode)


@pytest.mark.parametrize("existing", sorted(EXISTING))
@pytest.mark.parametrize("mode", list(SelectionMode))
def test_an_empty_match_selects_nothing_or_changes_nothing(existing, mode):
    before = EXISTING[existing]
    got = region_selection(np.zeros((SIZE.h, SIZE.w), dtype=bool), before, mode)
    if mode in (SelectionMode.REPLACE, SelectionMode.INTERSECT):
        assert got is None
    else:
        assert got is before


def test_a_small_region_carries_no_document_sized_raster():
    mask = np.zeros((500, 500), dtype=bool)
    mask[10:12, 20:23] = True
    mask[11, 21] = False
    got = region_selection(mask, None, SelectionMode.REPLACE)
    assert got.bounds == Rect(20, 10, 3, 2)
    assert got.nbytes < 100


def test_invert_of_nothing_is_everything_and_of_everything_is_nothing():
    assert inverted(None, SIZE) == Selection.all_of(SIZE)
    assert inverted(Selection.all_of(SIZE), SIZE) is None


def test_invert_of_a_hard_selection_is_its_complement():
    got = inverted(EXISTING["hard"], SIZE)
    np.testing.assert_array_equal(got.to_mask(SIZE), ~_mask(Rect(0, 0, 4, 6)))


def test_invert_of_a_feathered_selection_inverts_its_coverage():
    before = _feathered()
    got = inverted(before, SIZE)
    rect = Rect.from_size(SIZE)
    np.testing.assert_array_equal(
        got.filled_coverage_window(rect),
        255 - before.filled_coverage_window(rect),
    )


@pytest.mark.parametrize("per_channel", [False, True])
def test_match_spec_from_reads_values_as_the_wand_reads_its_options(per_channel):
    wand = WandSelectTool()
    wand.set_option(PER_CHANNEL_OPTION, per_channel)
    for name, value in (
        ("tolerance", 37),
        ("hue_tolerance", 4),
        ("saturation_tolerance", 61),
        ("value_tolerance", 12),
        ("alpha_tolerance", 88),
    ):
        wand.set_option(name, value)
    # Hand-built, since the wand's own match_spec is a call to match_spec_from.
    expected = (
        MatchSpec(mode=MODE_PER_CHANNEL, hue=4, saturation=61, value=12, alpha=88)
        if per_channel
        else MatchSpec(tolerance=37)
    )
    assert match_spec_from(wand.options) == expected
    assert wand.match_spec() == expected
