"""Colour tolerance: the shared matcher, and the matching path that reads it.

Qt-free. The wand-level behaviour (options, greying, the click itself) is in
`test_selection_tools.py`; this file pins the numbers.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import colour_match
from daubed.core.colour_match import (
    BAND_ROWS,
    MODE_PER_CHANNEL,
    MatchSpec,
    tolerance_to_limit,
    within_rgba,
)
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.ops import colour_key
from daubed.tools.fill import (
    ALPHA_MODE_PREMULTIPLIED,
    ALPHA_MODE_STRAIGHT,
    flood_region,
    matching_value,
)

ALPHA_MODES = (ALPHA_MODE_PREMULTIPLIED, ALPHA_MODE_STRAIGHT)


def _within(pixel, seed, spec) -> bool:
    return bool(within_rgba(np.array([pixel], dtype=np.uint8), seed, spec)[0])


def _per_channel(hue=0, saturation=0, value=0, alpha=0) -> MatchSpec:
    return MatchSpec(
        mode=MODE_PER_CHANNEL, hue=hue, saturation=saturation, value=value, alpha=alpha
    )


# ----------------------------------------------------------------------
# Tolerance 0 is the matcher as it was
# ----------------------------------------------------------------------


def _old_matching_value(layer, seed, palette, alpha_mode):
    """`matching_value` as it stood before tolerance, copied verbatim as the
    oracle: the property below is "nothing at tolerance 0 moved"."""
    pixels = layer.pixels
    if layer.kind is PixelKind.INDEX8:
        same = pixels == seed
        if alpha_mode == ALPHA_MODE_STRAIGHT or palette is None:
            return same
        clear = ~palette.opaque_lut[pixels]
        if not palette.opaque_lut[seed]:
            return same | clear
        return same & ~clear
    same = (pixels == seed).all(axis=2)
    if alpha_mode == ALPHA_MODE_STRAIGHT:
        return same
    clear = pixels[:, :, 3] == 0
    if seed[3] == 0:
        return same | clear
    return same & ~clear


def _random_indexed(rng):
    """A short palette with literal duplicates, two transparent entries (one
    duplicating an opaque colour), and pixels past its end."""
    entries = rng.integers(0, 4, size=(12, 4), dtype=np.uint8) * 60
    entries[:, 3] = 255
    entries[3] = entries[2]
    entries[5, 3] = 0
    entries[6] = entries[7]
    entries[6, 3] = 0
    pixels = rng.integers(0, 14, size=(9, 11), dtype=np.uint8)
    return Layer(pixels=pixels), Palette(entries=entries, trns_length=12)


def _random_rgba(rng):
    """Few distinct values per channel, so equal pixels actually occur."""
    pixels = (rng.integers(0, 3, size=(9, 11, 4), dtype=np.uint8) * 120).astype(np.uint8)
    return Layer(pixels=pixels), None


ZERO_SPECS = (None, MatchSpec.exact(), _per_channel(), MatchSpec(tolerance=0, hue=50))


@pytest.mark.parametrize("seed_value", range(8))
@pytest.mark.parametrize("make", [_random_indexed, _random_rgba])
def test_tolerance_zero_is_the_old_matcher_exactly(make, seed_value):
    """Both kinds, both alpha modes, Contiguous (the flood) and Global (the
    mask), every seed position, against the untouched old path. Revert: route
    an exact spec through `within_rgba`, and the indexed duplicates join."""
    rng = np.random.default_rng(seed_value)
    layer, palette = make(rng)
    height, width = layer.pixels.shape[:2]
    for spec in ZERO_SPECS:
        for mode in ALPHA_MODES:
            for y in range(height):
                for x in range(width):
                    seed = layer.pixels[y, x]
                    old = _old_matching_value(layer, seed, palette, mode)
                    new = matching_value(layer, seed, palette, alpha_mode=mode, spec=spec)
                    np.testing.assert_array_equal(new, old)
                    old_flood = flood_region(old, x, y)
                    new_flood = flood_region(new, x, y)
                    assert (old_flood is None) == (new_flood is None)
                    if old_flood is not None:
                        np.testing.assert_array_equal(new_flood, old_flood)


def test_the_random_indexed_fixture_has_the_cases_that_discriminate():
    """Hollow otherwise: without literal duplicates the exact-path routing
    could be reverted and the property above would still pass."""
    layer, palette = _random_indexed(np.random.default_rng(0))
    entries = palette.entries
    assert np.array_equal(entries[2], entries[3])
    assert entries[6, 3] == 0 and np.array_equal(entries[6, :3], entries[7, :3])
    assert {2, 3, 6, 7} <= set(np.unique(layer.pixels).tolist())
    assert (layer.pixels >= len(palette)).any()


def test_is_exact_answers_for_the_mode_in_force():
    assert MatchSpec.exact().is_exact
    assert MatchSpec(tolerance=0, hue=40).is_exact  # per-channel limits unread
    assert not MatchSpec(tolerance=1).is_exact
    assert _per_channel().is_exact
    assert not _per_channel(alpha=1).is_exact
    assert MatchSpec(mode=MODE_PER_CHANNEL, tolerance=50).is_exact  # tolerance unread


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError):
        MatchSpec(mode="nearest")


# ----------------------------------------------------------------------
# Combined: Chebyshev over RGBA, in the colour key's unit
# ----------------------------------------------------------------------


def test_the_percent_mapping_is_the_colour_keys_own():
    """One definition: the key imports it rather than keeping a twin."""
    assert colour_key.tolerance_to_limit is colour_match.tolerance_to_limit
    assert [tolerance_to_limit(p) for p in (0, 1, 2, 10, 50, 99, 100)] == [
        0, 3, 5, 26, 128, 252, 255
    ]
    assert tolerance_to_limit(-5) == 0 and tolerance_to_limit(400) == 255


@pytest.mark.parametrize("channel", range(4))
def test_combined_is_inclusive_at_the_limit_on_every_channel_alpha_included(channel):
    """10 % is 26 steps. Revert: drop alpha from the metric, and the alpha
    case matches at 27."""
    spec = MatchSpec(tolerance=10)
    seed = (100, 100, 100, 100)
    at_limit = list(seed)
    at_limit[channel] += 26
    past = list(seed)
    past[channel] += 27
    below = list(seed)
    below[channel] -= 26
    assert _within(at_limit, seed, spec)
    assert _within(below, seed, spec)
    assert not _within(past, seed, spec)


def test_combined_is_the_largest_difference_not_their_sum():
    spec = MatchSpec(tolerance=10)
    assert _within((126, 74, 126, 74), (100, 100, 100, 100), spec)


def test_combined_cannot_wrap_at_the_ends_of_the_range():
    spec = MatchSpec(tolerance=1)
    assert not _within((0, 0, 0, 255), (255, 0, 0, 255), spec)
    assert _within((252, 0, 0, 255), (255, 0, 0, 255), spec)


def test_banding_gives_the_same_answer_as_one_pass():
    """A layer taller than a band, both modes, against the same call on
    single rows (which never bands)."""
    rng = np.random.default_rng(3)
    pixels = rng.integers(0, 256, size=(BAND_ROWS * 2 + 7, 5, 4), dtype=np.uint8)
    seed = pixels[10, 2]
    for spec in (MatchSpec(tolerance=40), _per_channel(hue=20, saturation=60, value=70, alpha=90)):
        whole = within_rgba(pixels, seed, spec)
        by_row = np.stack([within_rgba(row, seed, spec) for row in pixels])
        np.testing.assert_array_equal(whole, by_row)
        assert whole[10, 2]


# ----------------------------------------------------------------------
# Per channel
# ----------------------------------------------------------------------

#: Hue 349.88 and 10.12 degrees, 20.24 apart across the wrap.
RED_MINUS_10 = (255, 0, 43, 255)
RED_PLUS_10 = (255, 43, 0, 255)


def test_hue_wraps_round_the_wheel():
    """12 % is 21.6 degrees, 10 % is 18. Revert: drop the `1 - apart` wrap,
    and the two are 339.76 degrees apart and never match."""
    loose = _per_channel(hue=12, saturation=100, value=100)
    tight = _per_channel(hue=10, saturation=100, value=100)
    assert _within(RED_PLUS_10, RED_MINUS_10, loose)
    assert _within(RED_MINUS_10, RED_PLUS_10, loose)
    assert not _within(RED_PLUS_10, RED_MINUS_10, tight)


def test_hue_at_100_percent_ignores_hue_greys_included():
    spec = _per_channel(hue=100, saturation=100, value=100)
    for pixel in ((0, 255, 255, 255), (128, 128, 128, 255), (0, 0, 0, 255)):
        assert _within(pixel, (255, 0, 0, 255), spec)
    assert _within((0, 255, 255, 255), (128, 128, 128, 255), spec)


def test_two_greys_match_on_hue_and_a_grey_does_not_match_a_colour():
    """`rgb_to_hsv` reports hue 0 for a grey, the same as pure red. Revert the
    grey rule and a red seed at a tight hue limit takes every grey with it."""
    spec = _per_channel(hue=5, saturation=100, value=100)
    red, grey, dark_grey = (200, 0, 0, 255), (128, 128, 128, 255), (20, 20, 20, 255)
    assert not _within(grey, red, spec)
    assert not _within(red, grey, spec)
    assert _within(dark_grey, grey, spec)
    # Black is a grey too.
    assert _within((0, 0, 0, 255), grey, spec)


def test_a_grey_seed_at_a_tight_hue_selects_greys_only_whatever_saturation_allows():
    spec = _per_channel(hue=0, saturation=100, value=100, alpha=0)
    assert _within((90, 90, 90, 255), (128, 128, 128, 255), spec)
    assert not _within((130, 128, 128, 255), (128, 128, 128, 255), spec)


def test_saturation_is_inclusive_at_its_limit():
    """Saturation 1.0 against 0.5, the same hue: 50 % in, 49 % out."""
    full, half = (255, 0, 0, 255), (255, 128, 128, 255)
    half_saturation = 1 - 128 / 255
    assert abs(half_saturation - 0.498) < 0.001
    assert _within(half, full, _per_channel(hue=100, saturation=51, value=100))
    assert not _within(half, full, _per_channel(hue=100, saturation=50, value=100))
    exactly = (255, 0, 0, 255), (200, 100, 100, 255)  # 1.0 against 0.5 exactly
    assert _within(exactly[1], exactly[0], _per_channel(hue=100, saturation=50, value=100))
    assert not _within(exactly[1], exactly[0], _per_channel(hue=100, saturation=49, value=100))


def test_value_is_inclusive_at_its_limit_in_channel_steps():
    """Value is the largest channel; 10 % is 26 steps."""
    spec = _per_channel(hue=100, saturation=100, value=10)
    assert _within((174, 0, 0, 255), (200, 0, 0, 255), spec)
    assert not _within((173, 0, 0, 255), (200, 0, 0, 255), spec)


def test_alpha_is_inclusive_at_its_limit_in_channel_steps():
    spec = _per_channel(hue=100, saturation=100, value=100, alpha=10)
    assert _within((10, 20, 30, 229), (10, 20, 30, 255), spec)
    assert not _within((10, 20, 30, 228), (10, 20, 30, 255), spec)


def test_per_channel_needs_every_channel_within_its_limit():
    spec = _per_channel(hue=10, saturation=100, value=100, alpha=0)
    seed = (200, 0, 0, 255)
    assert _within((100, 10, 10, 255), seed, spec)  # darker, paler, same hue
    assert not _within((100, 10, 10, 254), seed, spec)  # alpha off by one
    assert not _within((0, 200, 0, 255), seed, spec)  # wrong hue


def test_every_pixel_matches_itself_at_the_tightest_limits():
    """Hue, Saturation and Value at 0 (Alpha at 1 so the spec is not exact):
    the seed's own colour must still land within limit 0 of itself."""
    rng = np.random.default_rng(11)
    pixels = rng.integers(0, 256, size=(64, 64, 4), dtype=np.uint8)
    spec = _per_channel(alpha=1)
    for pixel in pixels.reshape(-1, 4)[::7]:
        assert _within(pixel, pixel, spec)


# ----------------------------------------------------------------------
# Indexed: the palette LUT
# ----------------------------------------------------------------------

DUP_A, DUP_B, OPAQUE_TWIN, CLEAR_TWIN, OTHER = 1, 2, 3, 4, 5


def _indexed_fixture():
    """Index 1 and 2 are literal duplicates; 4 is transparent with 3's RGB,
    a Doom sprite's transparent 247 in miniature."""
    entries = np.array(
        [
            (0, 0, 0, 255),
            (100, 50, 50, 255),
            (100, 50, 50, 255),
            (30, 60, 90, 255),
            (30, 60, 90, 0),
            (250, 250, 0, 255),
        ],
        dtype=np.uint8,
    )
    pixels = np.array([[0, 1, 2, 3, 4, 5, 9]], dtype=np.uint8)
    return Layer(pixels=pixels), Palette(entries=entries, trns_length=6)


@pytest.mark.parametrize("mode", ALPHA_MODES)
def test_duplicate_entries_are_apart_at_zero_and_together_at_one_percent(mode):
    layer, palette = _indexed_fixture()
    exact = matching_value(layer, DUP_A, palette, alpha_mode=mode, spec=MatchSpec.exact())
    loose = matching_value(layer, DUP_A, palette, alpha_mode=mode, spec=MatchSpec(tolerance=1))
    assert exact[0].tolist() == [False, True, False, False, False, False, False]
    assert loose[0].tolist() == [False, True, True, False, False, False, False]


def test_a_transparent_duplicate_stays_out_of_an_opaque_seed_until_alpha_is_100():
    """Straight, where nothing else keeps it out. Revert: compare RGB only,
    and index 4 joins index 3 at any alpha limit."""
    layer, palette = _indexed_fixture()
    for alpha in (0, 50, 99):
        spec = _per_channel(hue=100, saturation=100, value=100, alpha=alpha)
        got = matching_value(layer, OPAQUE_TWIN, palette, alpha_mode=ALPHA_MODE_STRAIGHT, spec=spec)
        assert not got[0, CLEAR_TWIN], alpha
    spec = _per_channel(hue=100, saturation=100, value=100, alpha=100)
    got = matching_value(layer, OPAQUE_TWIN, palette, alpha_mode=ALPHA_MODE_STRAIGHT, spec=spec)
    assert got[0, CLEAR_TWIN]


def test_premultiplied_still_keeps_every_clear_pixel_out_of_an_opaque_seed():
    layer, palette = _indexed_fixture()
    spec = MatchSpec(tolerance=100)
    got = matching_value(
        layer, OPAQUE_TWIN, palette, alpha_mode=ALPHA_MODE_PREMULTIPLIED, spec=spec
    )
    # Index 4 and the out-of-range 9 are clear; everything opaque joins at 100 %.
    assert got[0].tolist() == [True, True, True, True, False, True, False]


def test_premultiplied_widens_a_clear_seed_to_every_clear_pixel_under_tolerance():
    layer, palette = _indexed_fixture()
    spec = MatchSpec(tolerance=5)
    got = matching_value(
        layer, CLEAR_TWIN, palette, alpha_mode=ALPHA_MODE_PREMULTIPLIED, spec=spec
    )
    assert got[0].tolist() == [False, False, False, False, True, False, True]


@pytest.mark.parametrize(
    "spec",
    [
        MatchSpec(tolerance=1),
        MatchSpec(tolerance=30),
        MatchSpec(tolerance=100),
        _per_channel(hue=10, saturation=100, value=100),
        _per_channel(hue=40, saturation=30, value=50, alpha=100),
    ],
)
@pytest.mark.parametrize("mode", ALPHA_MODES)
def test_the_lut_path_equals_the_truecolour_path_on_the_flattened_colours(spec, mode):
    """Every index looked up to its palette RGBA (padding included) and run
    through the truecolour path gives the same mask, for every seed."""
    rng = np.random.default_rng(5)
    layer, palette = _random_indexed(rng)
    flat = Layer(pixels=palette.lut_straight[layer.pixels].copy())
    for seed in range(14):
        indexed = matching_value(layer, seed, palette, alpha_mode=mode, spec=spec)
        truecolour = matching_value(
            flat, palette.lut_straight[seed], None, alpha_mode=mode, spec=spec
        )
        np.testing.assert_array_equal(indexed, truecolour, err_msg=str(seed))


def test_an_indexed_layer_with_no_palette_stays_exact():
    layer, _ = _indexed_fixture()
    got = matching_value(layer, DUP_A, None, spec=MatchSpec(tolerance=50))
    np.testing.assert_array_equal(got, layer.pixels == DUP_A)
