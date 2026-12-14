"""`core.colour_shift`: the per-channel delta and its indexed lookup table."""

from __future__ import annotations

import numpy as np

from daubed.core.colour_shift import (
    delta_to,
    indexed_mean_rgb,
    remap_lut,
    rgb_delta,
    shift_lut,
    shift_lut_by_delta,
    shift_truecolour,
    weighted_mean_rgb,
)
from daubed.core.palette import Palette


def palette_of(*entries) -> Palette:
    array = np.array(entries, dtype=np.uint8)
    return Palette(entries=array, trns_length=len(array))


def test_the_delta_is_signed_per_channel_and_ignores_alpha():
    delta = rgb_delta((10, 200, 50, 255), (30, 100, 50, 7))
    assert delta.dtype == np.int16
    np.testing.assert_array_equal(delta, [20, -100, 0])


def test_the_shift_clips_at_both_ends_and_copies_alpha():
    before = np.array([[[250, 5, 100, 128], [100, 100, 100, 255]]], dtype=np.uint8)
    out = shift_truecolour(before, np.array([10, -10, 0], dtype=np.int16))
    np.testing.assert_array_equal(out, [[[255, 0, 100, 128], [110, 90, 100, 255]]])


def test_a_fully_transparent_pixel_is_returned_unchanged():
    before = np.array([[[50, 60, 70, 0]]], dtype=np.uint8)
    out = shift_truecolour(before, np.array([10, 10, 10], dtype=np.int16))
    np.testing.assert_array_equal(out, before)


def test_the_reference_maps_to_paint_and_a_shade_moves_to_its_nearest_entry():
    # 0 reference, 1 paint, 2 a lighter shade of 0, 3 that shade's shifted colour.
    palette = palette_of(
        (100, 0, 0, 255), (0, 0, 100, 255), (140, 0, 0, 255), (40, 0, 101, 255)
    )
    lut = shift_lut(palette, 0, 1)
    assert lut[0] == 1
    assert lut[2] == 3  # (140 - 100, 0, 0 + 100) is one step from entry 3
    assert lut[1] == 1  # paint shifted clips to (0, 0, 200): nearest is itself


def test_an_index_clipping_back_to_its_own_colour_stays_itself_over_a_lower_duplicate():
    # Entry 2 duplicates entry 1; shifting by (+10, 0, 0) clips both back to 255.
    palette = palette_of(
        (0, 0, 0, 255), (255, 50, 50, 255), (255, 50, 50, 255), (10, 0, 0, 255)
    )
    lut = shift_lut(palette, 0, 3)
    assert lut[2] == 2
    assert lut[1] == 1


def test_a_shade_whose_target_is_the_paint_colour_takes_paint_over_a_lower_duplicate():
    """Rule 2: the nearest search alone would answer the lower duplicate."""
    palette = palette_of(
        (100, 0, 0, 255),  # 0 reference
        (110, 0, 0, 255),  # 1 lower duplicate of paint
        (100, 0, 0, 255),  # 2 a duplicate of the reference: target (110, 0, 0)
        (110, 0, 0, 255),  # 3 paint
    )
    lut = shift_lut(palette, 0, 3)
    assert lut[2] == 3


def test_with_paint_duplicating_the_reference_the_reference_still_maps_to_paint():
    palette = palette_of((100, 0, 0, 255), (100, 0, 0, 255), (50, 0, 0, 255))
    lut = shift_lut(palette, 0, 1)
    assert lut[0] == 1
    assert lut[2] == 2  # a zero shift moves nothing else


def test_a_target_nearer_a_third_entry_goes_there():
    palette = palette_of(
        (0, 0, 0, 255), (0, 100, 0, 255), (50, 0, 0, 255), (60, 100, 0, 255)
    )
    lut = shift_lut(palette, 0, 1)  # delta (0, +100, 0): entry 2 -> (50, 100, 0)
    assert lut[2] == 3


def test_transparent_entries_stay_and_are_never_a_target():
    palette = palette_of(
        (0, 0, 0, 255),  # 0 reference
        (0, 0, 50, 255),  # 1 paint
        (10, 0, 0, 255),  # 2 shifts to (10, 0, 50), exactly entry 3's colour
        (10, 0, 50, 0),  # 3 transparent
        (40, 0, 0, 255),  # 4 a further opaque option; the answer is 1
    )
    lut = shift_lut(palette, 0, 1)
    assert lut[3] == 3
    assert lut[2] == 1
    assert (lut[:5] == 3).sum() == 1


def test_the_reference_keeps_its_alpha_when_the_paint_entry_differs():
    palette = palette_of(
        (100, 0, 0, 255),  # 0 reference, opaque
        (0, 0, 100, 128),  # 1 paint, translucent
        (0, 0, 99, 255),  # 2 opaque, nearest the shifted reference
    )
    lut = shift_lut(palette, 0, 1)
    assert lut[0] == 2


def test_a_short_palette_maps_the_missing_indices_to_themselves():
    palette = palette_of((0, 0, 0, 255), (10, 0, 0, 255))
    lut = shift_lut(palette, 0, 1)
    np.testing.assert_array_equal(lut[2:], np.arange(2, 256))


def test_each_entry_stays_within_its_own_alpha():
    """Positive control: drop the alpha filter from `shift_lut` and this goes
    red, an opaque entry landing on a translucent one and the reverse."""
    palette = palette_of(
        (0, 0, 0, 255),  # 0 reference, opaque
        (0, 0, 40, 255),  # 1 paint, opaque
        (100, 0, 0, 255),  # 2 opaque shade: target (100, 0, 40)
        (100, 0, 40, 128),  # 3 translucent, exactly that target
        (100, 0, 70, 255),  # 4 opaque, further
        (200, 0, 0, 128),  # 5 translucent shade: target (200, 0, 40)
        (200, 0, 41, 255),  # 6 opaque, one step from that target
        (200, 0, 70, 128),  # 7 translucent, further
    )
    lut = shift_lut(palette, 0, 1)
    assert lut[2] == 4
    assert lut[5] == 7
    alpha = palette.entries[:, 3]
    assert (alpha[lut[:8]] == alpha).all()


# ----------------------------------------------------------------------
# remap_lut: the table under shift_lut, for arbitrary per-entry targets
# ----------------------------------------------------------------------


def test_a_target_equal_to_the_entrys_own_colour_never_moves_it():
    """However many duplicates sit below it, and whatever alpha they carry."""
    entries = np.random.default_rng(3).integers(0, 256, (40, 4), dtype=np.uint8)
    entries[:, 3] = np.repeat([255, 0, 128, 255], 10)
    entries[30:40, :3] = entries[0:10, :3]
    entries[15, :3] = entries[2, :3]
    palette = Palette(entries=entries, trns_length=40)

    lut = remap_lut(palette, entries[:, :3])

    assert lut.dtype == np.uint8 and lut.shape == (256,)
    np.testing.assert_array_equal(lut, np.arange(256))


def test_remap_goes_to_the_nearest_entry_of_the_same_alpha_or_stays():
    rng = np.random.default_rng(7)
    entries = rng.integers(0, 256, (48, 4), dtype=np.uint8)
    entries[:, 3] = rng.choice([255, 255, 128, 0], 48)
    palette = Palette(entries=entries, trns_length=48)
    targets = rng.integers(0, 256, (48, 3))
    wide = entries.astype(np.int64)

    lut = remap_lut(palette, targets)

    moved = 0
    for index in range(48):
        own = ((wide[index, :3] - targets[index]) ** 2).sum()
        if wide[index, 3] == 0:
            assert lut[index] == index
            continue
        same = np.flatnonzero(wide[:, 3] == wide[index, 3])
        best = ((wide[same, :3] - targets[index]) ** 2).sum(axis=1).min()
        landed = ((wide[lut[index], :3] - targets[index]) ** 2).sum()
        assert wide[lut[index], 3] == wide[index, 3]
        assert landed == best
        assert (lut[index] == index) == (own == best)
        moved += lut[index] != index
    assert moved
    np.testing.assert_array_equal(lut[48:], np.arange(48, 256))


def test_shift_lut_by_delta_with_the_reference_delta_equals_shift_lut():
    """Reference and paint sharing an alpha, the transparent index at 5: the
    forced reference mapping is then redundant."""
    entries = np.zeros((8, 4), dtype=np.uint8)
    for i in range(8):
        entries[i] = (i * 30 + 5, 200 - i * 20, i * 9 + 40, 255)
    entries[5, 3] = 0
    # A duplicate of the paint colour below it, which wins a nearest-entry tie.
    entries[1] = entries[3]
    palette = Palette(entries=entries, trns_length=8)
    for reference in (0, 2, 4, 6):
        delta = rgb_delta(entries[reference], entries[3])
        np.testing.assert_array_equal(
            shift_lut_by_delta(palette, delta, 3), shift_lut(palette, reference, 3)
        )


def test_the_weighted_mean_weighs_by_alpha_and_by_the_given_weights():
    rgba = np.array([[0, 0, 0, 255], [100, 50, 200, 255], [255, 255, 255, 0]], dtype=np.uint8)
    np.testing.assert_allclose(weighted_mean_rgb(rgba), [50, 25, 100])
    np.testing.assert_allclose(weighted_mean_rgb(rgba, [3, 1, 1]), [25, 12.5, 50])
    half = rgba.copy()
    half[1, 3] = 85  # a third of the first one's weight
    np.testing.assert_allclose(weighted_mean_rgb(half), [25, 12.5, 50])
    assert weighted_mean_rgb(rgba[2:]) is None
    assert weighted_mean_rgb(rgba, [0, 0, 5]) is None


def test_the_indexed_mean_counts_per_entry_and_ignores_indices_past_the_end():
    palette = palette_of((0, 0, 0, 255), (90, 90, 90, 255), (255, 0, 0, 0))
    np.testing.assert_allclose(indexed_mean_rgb([0, 1, 1, 2, 9], palette), [60, 60, 60])
    np.testing.assert_allclose(indexed_mean_rgb([0, 1, 9], palette, [2, 1, 50]), [30, 30, 30])
    assert indexed_mean_rgb([2, 9], palette) is None


def test_the_delta_to_a_mean_rounds_half_up():
    np.testing.assert_array_equal(delta_to([10.5, 10.4, 10.6], (20, 20, 20, 255)), [10, 10, 9])
    # Ties that half-to-even would send the other way: 8.5 and -9.5.
    np.testing.assert_array_equal(delta_to([11.5, 29.5, 0], (20, 20, 0, 255)), [9, -9, 0])
    assert delta_to([0, 0, 0], (1, 2, 3, 0)).dtype == np.int16
