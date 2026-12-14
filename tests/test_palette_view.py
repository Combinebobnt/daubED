"""Display-time palette views: the remap helpers in `core/palette_view.py`.

The fixture's transparent index is 5, not 0, so a remap that confused the
two is visible: a blank `np.zeros` layer would be opaque here.
"""

import numpy as np
import pytest

from daubed.core.palette import Palette
from daubed.core.palette_view import (
    IDENTITY,
    as_remap,
    compose,
    computed_light_table,
    cycle_remap,
    display_entries,
    display_lut,
    display_palette,
)

TRANSPARENT = 5


def make_palette(n: int = 256) -> Palette:
    rng = np.random.default_rng(31)
    entries = rng.integers(1, 256, size=(n, 4), dtype=np.uint8)
    entries[:, 3] = 255
    # A colour of its own, so "the colour of 5" is distinguishable from black.
    entries[TRANSPARENT] = (40, 80, 120, 0)
    entries[7, 3] = 128
    return Palette(entries=entries, trns_length=n)


def swapping(*pairs) -> np.ndarray:
    remap = np.arange(256, dtype=np.uint8)
    for a, b in pairs:
        remap[a], remap[b] = b, a
    return remap


def test_the_identity_remap_draws_exactly_the_palettes_own_lut():
    """Guard: the no-op view is byte-identical to the unremapped gather."""
    palette = make_palette()
    np.testing.assert_array_equal(display_lut(palette, IDENTITY), palette.lut_premul)


def test_the_identity_is_read_only():
    with pytest.raises(ValueError):
        IDENTITY[0] = 1


def test_a_remap_must_be_256_indices():
    with pytest.raises(ValueError, match="256"):
        as_remap(np.arange(255, dtype=np.uint8))


def test_compose_applies_left_to_right():
    rng = np.random.default_rng(3)
    first = rng.integers(0, 256, 256, dtype=np.uint8)
    second = rng.integers(0, 256, 256, dtype=np.uint8)
    composed = compose(first, second)
    for i in range(256):
        assert composed[i] == second[first[i]]


def test_compose_of_nothing_is_the_identity():
    np.testing.assert_array_equal(compose(), IDENTITY)


def test_alpha_comes_from_the_original_index_not_the_remapped_one():
    """An opaque index sent onto the transparent one keeps its coverage and
    shows that entry's colour; the transparent index sent onto an opaque one
    stays a hole. `lut_premul[remap]` gets both wrong."""
    palette = make_palette()
    remap = swapping((2, TRANSPARENT))
    lut = display_lut(palette, remap)

    alpha = lut >> 24
    np.testing.assert_array_equal(alpha, palette.lut_premul >> 24)
    assert alpha[2] == 255, "an opaque index stays opaque"
    assert alpha[TRANSPARENT] == 0, "the transparent index stays a hole"
    assert lut[TRANSPARENT] == 0, "premultiplied: a hole carries no colour"
    # Index 2 now shows the RGB of entry 5, at full alpha.
    assert lut[2] == (0xFF << 24) | (40 << 16) | (80 << 8) | 120


def test_a_partial_alpha_index_keeps_its_own_alpha_under_a_remap():
    palette = make_palette()
    lut = display_lut(palette, swapping((7, 9)))
    assert lut[7] >> 24 == 128
    assert lut[9] >> 24 == 255


def test_display_palette_and_display_lut_agree():
    palette = make_palette()
    remap = np.random.default_rng(8).integers(0, 256, 256, dtype=np.uint8)
    shown = display_palette(palette, remap)
    np.testing.assert_array_equal(shown.lut_premul, display_lut(palette, remap))
    np.testing.assert_array_equal(shown.opaque_lut, palette.opaque_lut)
    assert shown.trns_length == palette.trns_length


def test_a_short_palette_reads_a_target_past_its_end_as_black():
    palette = make_palette(16)
    remap = np.arange(256, dtype=np.uint8)
    remap[3] = 200
    entries = display_entries(palette, remap)
    assert entries.shape == (16, 4)
    assert tuple(entries[3]) == (0, 0, 0, 255)


# ----------------------------------------------------------------------
# Computed light: the software renderer's fog table
# ----------------------------------------------------------------------


def slow_light_table(palette: Palette, fade, rows: int = 32) -> np.ndarray:
    """A per-entry transcription of the engine: blend each colour towards the
    fade with `a = l * 8`, then search indices 1..254 in order keeping a
    candidate only when strictly nearer, so the first minimum wins. The
    search is vectorised over (row, entry) but loops over candidates the way
    the engine's does."""
    base = palette.entries[:, :3].astype(np.int64)
    fade = np.array(fade, dtype=np.int64)
    a = (np.arange(rows, dtype=np.int64) * 8)[:, None, None]
    blended = (fade * a + base * (256 - a)) >> 8
    best = np.zeros((rows, 256), dtype=np.int64)
    best_distance = np.full((rows, 256), np.iinfo(np.int64).max)
    for candidate in range(1, 255):
        diff = blended - base[candidate]
        distance = (diff * diff).sum(axis=-1)
        nearer = distance < best_distance
        best[nearer] = candidate
        best_distance[nearer] = distance[nearer]
    return best.astype(np.uint8)


def doomlike_palette() -> Palette:
    """256 entries with duplicated colours (Doom's own base palette has 249
    unique of 256), one of them duplicating the transparent entry's RGB."""
    rng = np.random.default_rng(77)
    entries = rng.integers(0, 256, size=(256, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[40] = entries[12]
    entries[200] = entries[12]
    entries[90] = entries[3]
    entries[247] = entries[100]
    entries[247, 3] = 0
    return Palette(entries=entries, trns_length=256)


def black_zero_palette() -> Palette:
    """Index 0 is the only dark colour, so a dark blend lands on it unless
    0 is excluded, as the engine excludes it."""
    rng = np.random.default_rng(78)
    entries = rng.integers(100, 256, size=(256, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[0, :3] = 0
    entries[255, :3] = 255
    return Palette(entries=entries, trns_length=256)


@pytest.mark.parametrize("fade", [(0, 0, 0), (255, 0, 0), (40, 180, 90)])
@pytest.mark.parametrize("make", [doomlike_palette, black_zero_palette])
def test_the_computed_table_matches_the_engine_transcription(fade, make):
    palette = make()
    table = computed_light_table(palette, fade)
    assert table.shape == (32, 256) and table.dtype == np.uint8
    np.testing.assert_array_equal(table, slow_light_table(palette, fade))


def test_the_computed_table_never_lands_on_0_or_255():
    """On this palette a black fade does reach index 0's colour, so the
    exclusion is observable rather than vacuous."""
    palette = black_zero_palette()
    table = computed_light_table(palette, (0, 0, 0))
    assert not np.isin(table, [0, 255]).any()
    unrestricted = palette.nearest_indices(
        palette.entries[None, :, :3] // 32, exclude_transparent=False
    )
    assert (unrestricted == 0).any(), "index 0 would be nearest somewhere"


def test_ties_go_to_the_lower_index_measured_not_assumed():
    """Entries 12, 40 and 200 are one colour: each maps to 12, the first."""
    palette = doomlike_palette()
    table = computed_light_table(palette, (0, 0, 0))
    assert table[0, 40] == table[0, 200] == table[0, 12] == 12
    assert table[0, 90] == 3


def test_row_0_shows_every_searchable_colour_unchanged():
    """On displayed RGB, never on "row 0 is the identity": a duplicated
    colour maps to its twin, which is a different index."""
    palette = doomlike_palette()
    table = computed_light_table(palette, (255, 0, 0))
    rgb = palette.entries[:, :3]
    np.testing.assert_array_equal(rgb[table[0, 1:255]], rgb[1:255])
    assert (table[0] != np.arange(256)).any(), "the duplicates are not identity"


def test_a_red_fade_raises_red_against_the_other_channels():
    palette = doomlike_palette()
    table = computed_light_table(palette, (255, 0, 0))
    shown = palette.entries[:, :3].astype(float)[table]
    excess = shown[..., 0] - (shown[..., 1] + shown[..., 2]) / 2
    assert excess[31].mean() > excess[0].mean() + 50


def test_a_palette_edit_computes_afresh():
    palette = doomlike_palette()
    first = computed_light_table(palette, (0, 0, 0))
    edited = palette.with_entry(12, (1, 2, 3, 255))
    second = computed_light_table(edited, (0, 0, 0))
    np.testing.assert_array_equal(second, slow_light_table(edited, (0, 0, 0)))
    assert first is computed_light_table(palette, (0, 0, 0)), "cached"


def test_a_short_palette_has_no_computed_table():
    with pytest.raises(ValueError, match="256-colour"):
        computed_light_table(make_palette(16), (0, 0, 0))


# ----------------------------------------------------------------------
# Palette cycle
# ----------------------------------------------------------------------


@pytest.mark.parametrize("first,last", [(10, 17), (0, 255), (200, 201)])
@pytest.mark.parametrize("direction", [1, -1])
def test_a_full_cycle_of_steps_is_the_identity(first, last, direction):
    n = last - first + 1
    np.testing.assert_array_equal(cycle_remap(first, last, n, direction), IDENTITY)
    np.testing.assert_array_equal(cycle_remap(first, last, 0, direction), IDENTITY)
    if n > 1:
        assert not np.array_equal(cycle_remap(first, last, n - 1, direction), IDENTITY)


def test_one_step_moves_each_index_one_along_the_run():
    remap = cycle_remap(10, 17, 1)
    assert remap[10] == 11 and remap[16] == 17 and remap[17] == 10
    back = cycle_remap(10, 17, 1, -1)
    assert back[10] == 17 and back[11] == 10 and back[17] == 16


def test_indices_outside_the_run_are_untouched():
    remap = cycle_remap(10, 17, 3)
    outside = np.r_[0:10, 18:256]
    np.testing.assert_array_equal(remap[outside], outside)
    assert sorted(remap[10:18]) == list(range(10, 18)), "a permutation of the run"


def test_a_cycle_through_a_transparent_index_keeps_its_hole():
    """Alpha from the original index: the hole stays a hole as the colours
    rotate through it, and its neighbour stays opaque."""
    palette = make_palette()
    lut = display_lut(palette, cycle_remap(3, 7, 1))
    assert lut[TRANSPARENT] >> 24 == 0
    assert lut[4] >> 24 == 255, "4 shows 5's colour at its own alpha"


def test_a_bad_cycle_refuses():
    with pytest.raises(ValueError):
        cycle_remap(9, 3, 0)
    with pytest.raises(ValueError):
        cycle_remap(0, 3, 0, 2)
