"""Baking an index table into pixels: `core/index_remap.py`.

The transparent index is 5, not 0, so a remap that confused the two shows:
a blank `np.zeros` layer would be opaque here.
"""

import numpy as np
import pytest

from daubed.core.index_remap import apply_indices, guarded_table, landing_count
from daubed.core.palette import Palette

TRANSPARENT = 5
PARTIAL = 7


def make_palette(n: int = 200) -> Palette:
    rng = np.random.default_rng(388)
    entries = rng.integers(1, 256, size=(n, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[TRANSPARENT] = (40, 80, 120, 0)
    entries[PARTIAL] = (90, 90, 90, 128)
    return Palette(entries=entries, trns_length=n)


def row(**sends) -> np.ndarray:
    table = np.arange(256, dtype=np.uint8)
    for source, target in sends.items():
        table[int(source.lstrip("_"))] = target
    return table


def test_a_transparent_pixel_and_a_stray_past_the_end_keep_their_index():
    palette = make_palette(200)
    guarded = guarded_table(palette, row(_5=9, _220=9, _11=12))
    pixels = np.array([[5, 220, 11]], dtype=np.uint8)
    np.testing.assert_array_equal(apply_indices(pixels, guarded), [[5, 220, 12]])
    assert guarded.landed == ()


@pytest.mark.parametrize("policy", ["nearest", "leave"])
def test_an_opaque_entry_sent_onto_the_transparent_index_is_a_landing(policy):
    palette = make_palette()
    guarded = guarded_table(palette, row(_10=TRANSPARENT), policy)
    assert guarded.landed == (10,)
    final = int(guarded.table[10])
    assert palette.entries[final, 3] == 255
    if policy == "leave":
        assert final == 10
    else:
        colours = palette.entries[:, :3].astype(int)
        distance = ((colours - colours[TRANSPARENT]) ** 2).sum(axis=1)
        distance[palette.entries[:, 3] != 255] = 1 << 30
        assert final == int(np.argmin(distance))
    assert guarded.redirects == ((10, TRANSPARENT, final),)


def test_partial_alpha_is_a_landing_in_both_directions():
    palette = make_palette()
    guarded = guarded_table(palette, row(_12=PARTIAL, _7=12))
    assert guarded.landed == (PARTIAL, 12)
    # The only alpha-128 entry is 7 itself, so it stays; 12 goes to an opaque one.
    assert guarded.table[PARTIAL] == PARTIAL
    assert palette.entries[guarded.table[12], 3] == 255


def test_nearest_prefers_an_exact_opaque_duplicate_of_the_transparent_black():
    """Doom's case: transparent at 0, with 247 an opaque copy of its black."""
    entries = make_palette(256).entries.copy()
    entries[TRANSPARENT, 3] = 255
    entries[0] = (0, 0, 0, 0)
    entries[247] = (0, 0, 0, 255)
    palette = Palette(entries=entries, trns_length=256)
    guarded = guarded_table(palette, row(_100=0))
    assert guarded.table[100] == 247


def test_a_target_past_the_end_is_a_landing_too():
    palette = make_palette(200)
    guarded = guarded_table(palette, row(_10=230), "leave")
    assert guarded.landed == (10,)
    assert guarded.table[10] == 10


def test_landing_count_counts_pixels_inside_the_mask():
    palette = make_palette()
    guarded = guarded_table(palette, row(_10=TRANSPARENT))
    pixels = np.array([[10, 10, 11], [10, 5, 10]], dtype=np.uint8)
    assert landing_count(pixels, guarded) == 4
    mask = np.array([[True, False, True], [True, True, False]])
    assert landing_count(pixels, guarded, mask) == 2


def test_the_identity_is_unchanged_and_lands_nothing():
    palette = make_palette()
    guarded = guarded_table(palette, np.arange(256))
    np.testing.assert_array_equal(guarded.table, np.arange(256))
    assert guarded.landed == ()


@pytest.mark.parametrize("table", [np.arange(255), np.full(256, 256), np.full(256, -1)])
def test_a_malformed_table_is_refused(table):
    with pytest.raises(ValueError):
        guarded_table(make_palette(), table)


def test_an_unknown_policy_is_refused():
    with pytest.raises(ValueError, match="guard"):
        guarded_table(make_palette(), np.arange(256), "refuse")
