"""Region labelling, crack borders and the small-region merge, against naive references."""

from collections import deque

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from daubed.core.progress import Cancelled, CancelToken, cancel_scope
from daubed.core.region_merge import (
    crack_borders,
    fill_common,
    fill_mean,
    final_labels,
    label_components,
    merge_sequential,
    merge_small,
    region_rank,
)


def naive_labels(keys, valid, diagonals):
    h, w = keys.shape
    labels = np.full((h, w), -1, dtype=np.int64)
    steps = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if diagonals:
        steps += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    n = 0
    for y in range(h):
        for x in range(w):
            if not valid[y, x] or labels[y, x] >= 0:
                continue
            labels[y, x] = n
            queue = deque([(y, x)])
            while queue:
                cy, cx = queue.popleft()
                for dy, dx in steps:
                    ny, nx = cy + dy, cx + dx
                    if (0 <= ny < h and 0 <= nx < w and valid[ny, nx] and labels[ny, nx] < 0
                            and keys[ny, nx] == keys[y, x]):
                        labels[ny, nx] = n
                        queue.append((ny, nx))
            n += 1
    return labels, n


def naive_borders(labels):
    h, w = labels.shape
    border = {}
    for y in range(h):
        for x in range(w):
            for ny, nx in ((y, x + 1), (y + 1, x)):
                if ny < h and nx < w:
                    a, b = labels[y, x], labels[ny, nx]
                    if a >= 0 and b >= 0 and a != b:
                        pair = (min(a, b), max(a, b))
                        border[pair] = border.get(pair, 0) + 1
    return border


grids = st.integers(1, 24).flatmap(
    lambda h: st.integers(1, 24).flatmap(
        lambda w: st.tuples(
            arrays(np.uint8, (h, w), elements=st.integers(0, 3)),
            arrays(np.bool_, (h, w), elements=st.sampled_from([True, True, True, False])),
        )
    )
)


@settings(deadline=None, max_examples=150)
@given(grids, st.booleans())
def test_labels_match_a_breadth_first_labeller_in_raster_order(grid, diagonals):
    keys, valid = grid
    labels, count = label_components(keys, valid, diagonals=diagonals)
    expected, n = naive_labels(keys, valid, diagonals)
    assert count == n
    np.testing.assert_array_equal(labels, expected)


@settings(deadline=None, max_examples=100)
@given(grids)
def test_crack_borders_match_a_double_loop(grid):
    keys, valid = grid
    labels, _ = label_components(keys, valid)
    lo, hi, length = crack_borders(labels)
    got = {(int(a), int(b)): int(c) for a, b, c in zip(lo, hi, length)}
    assert got == naive_borders(labels)


# The hashed rank almost never ties over a few hundred regions: only a colliding rank
# reaches the id tie-break.
RANKS = {
    "hash": region_rank,
    "zeros": lambda n: np.zeros(n, np.int64),
    "mod3": lambda n: np.arange(n, dtype=np.int64) % 3,
}


def graph(keys, valid=None, diagonals=False, rank="hash"):
    valid = np.ones(keys.shape, bool) if valid is None else valid
    labels, count = label_components(keys, valid, diagonals=diagonals)
    area = np.bincount(labels[labels >= 0], minlength=count)
    lo, hi, length = crack_borders(labels)
    return labels, area, RANKS[rank](count), lo, hi, length


@settings(deadline=None, max_examples=120)
@given(grids, st.sampled_from([2, 5, 25]), st.sampled_from(sorted(RANKS)))
def test_rounds_equal_the_sequential_reference(grid, min_area, rank_kind):
    keys, valid = grid
    _, area, rank, lo, hi, length = graph(keys, valid, rank=rank_kind)
    root, stats = merge_small(area, rank, (lo, hi, length), min_area, tail=0, max_rounds=10**6)
    assert stats["handoff"] is None
    np.testing.assert_array_equal(root, merge_sequential(area, rank, lo, hi, length, min_area))


@settings(deadline=None, max_examples=80)
@given(
    grids,
    st.sampled_from([5, 25]),
    st.sampled_from([{"tail": 8}, {"max_rounds": 2}]),
    st.sampled_from(sorted(RANKS)),
)
def test_the_handoff_to_the_reference_keeps_the_result(grid, min_area, guard, rank_kind):
    keys, valid = grid
    _, area, rank, lo, hi, length = graph(keys, valid, rank=rank_kind)
    options = {"tail": 0, "max_rounds": 10**6, **guard}
    root, stats = merge_small(area, rank, (lo, hi, length), min_area, **options)
    np.testing.assert_array_equal(root, merge_sequential(area, rank, lo, hi, length, min_area))


def test_the_handoff_happens_after_rounds_on_a_known_grid():
    rng = np.random.default_rng(7)
    keys = rng.integers(0, 3, (40, 40))
    _, area, rank, lo, hi, length = graph(keys)
    expected = merge_sequential(area, rank, lo, hi, length, 25)
    for guard, reason in (
        ({"tail": 8, "max_rounds": 10**6}, "tail"),
        ({"tail": 0, "max_rounds": 2}, "max_rounds"),
    ):
        root, stats = merge_small(area, rank, (lo, hi, length), 25, **guard)
        assert stats["rounds"] >= 1 and stats["handoff"] == reason and stats["handoff_regions"] > 0
        np.testing.assert_array_equal(root, expected)


def test_a_checkerboard_merges_in_few_rounds_into_patches():
    yy, xx = np.indices((64, 64))
    _, area, rank, lo, hi, length = graph((yy + xx) % 2)
    root, stats = merge_small(area, rank, (lo, hi, length), 25, tail=0, max_rounds=10**6)
    assert stats["rounds"] < 40
    np.testing.assert_array_equal(root, merge_sequential(area, rank, lo, hi, length, 25))
    assert np.unique(root).size > 1


ROWS = [
    "aaaaaaaaaa",
    "aaaaaaaaaa",
    "aacaaaaaaa",
    "aaccbbbbbb",
    "aaaabbbbbb",
    "aaaabbbbbb",
    "aaaabbbbbb",
    "aaaabbbbbb",
]


def merged(rows, min_area):
    keys = np.array([[ord(c) for c in row] for row in rows])
    labels, area, rank, lo, hi, length = graph(keys)
    root, _ = merge_small(area, rank, (lo, hi, length), min_area)
    return final_labels(labels, root)


def test_small_regions_join_the_neighbour_with_most_border():
    regions, count = merged(ROWS, 25)
    assert count == 2
    assert regions[2, 2] == regions[0, 0]
    assert regions[3, 4] != regions[0, 0]
    assert merged(ROWS, 100)[1] == 1


def test_a_tie_on_border_goes_to_the_lower_id():
    # The middle x shares two cracks with the a (above, left) and two with the b (right, below).
    keys = np.array([[ord(c) for c in row] for row in ["aaa", "axb", "bbb"]])
    labels, area, rank, lo, hi, length = graph(keys)
    for options in ({}, {"tail": 0}):
        root, _ = merge_small(area, rank, (lo, hi, length), 2, **options)
        assert root[labels[1, 1]] == labels[0, 0] == min(labels[0, 0], labels[2, 0])


@pytest.mark.parametrize("bad", [-1, 2**32])
def test_a_rank_outside_32_bits_is_refused(bad):
    _, area, rank, lo, hi, length = graph(np.array([[0, 1, 0]]))
    rank[1] = bad
    with pytest.raises(ValueError, match="rank"):
        merge_small(area, rank, (lo, hi, length), 2)


def test_a_cancel_stops_the_rounds_and_the_sequential_merge():
    yy, xx = np.indices((80, 80))
    _, area, rank, lo, hi, length = graph((yy + xx) % 2)
    token = CancelToken()

    def cancel_after_first_round(merged, initial):
        if merged:
            token.cancel()

    # The token path the preview worker uses: the per-round check, not an exception from report.
    with cancel_scope(token), pytest.raises(Cancelled):
        merge_small(
            area, rank, (lo, hi, length), 25, tail=0, max_rounds=10**6,
            report=cancel_after_first_round,
        )
    # 6400 one-pixel regions are more than one 4096-pop stretch of the reference heap.
    with cancel_scope(CancelToken()) as cancelled, pytest.raises(Cancelled):
        cancelled.cancel()
        merge_sequential(area, rank, lo, hi, length, 25)


def test_borders_in_a_list_are_handed_over_and_a_tuple_is_left_alone():
    # The op relies on the emptied list to free the border arrays during the merge.
    keys = np.array([[ord(c) for c in row] for row in ["aaa", "axb", "bbb"]])
    _, area, rank, lo, hi, length = graph(keys)
    borders = [lo, hi, length]
    from_list, _ = merge_small(area, rank, borders, 2)
    assert borders == []
    as_tuple = (lo, hi, length)
    np.testing.assert_array_equal(merge_small(area, rank, as_tuple, 2)[0], from_list)
    assert len(as_tuple) == 3


def test_an_isolated_small_region_stays():
    keys = np.zeros((5, 5), int)
    keys[2, 2] = 1
    valid = np.ones((5, 5), bool)
    valid[1:4, 1:4] = False
    valid[2, 2] = True
    labels, area, rank, lo, hi, length = graph(keys, valid)
    root, _ = merge_small(area, rank, (lo, hi, length), 25)
    assert root[labels[2, 2]] == labels[2, 2]


def test_a_chain_of_growing_regions_hands_off_and_matches():
    widths = list(range(1, 14))
    keys = np.concatenate([np.full(w, i % 2) for i, w in enumerate(widths)])[None, :]
    keys = np.repeat(keys, 2, axis=0)
    _, area, rank, lo, hi, length = graph(keys)
    root, stats = merge_small(area, rank, (lo, hi, length), 30, tail=8, max_rounds=10**6)
    assert stats["rounds"] >= 1 and stats["handoff"] == "tail"
    np.testing.assert_array_equal(root, merge_sequential(area, rank, lo, hi, length, 30))


def test_mean_fill_weights_by_alpha_and_rounds_half_even():
    rgba = np.array(
        [[10, 0, 0, 255], [200, 0, 0, 0], [20, 0, 0, 255], [0, 3, 0, 1], [0, 4, 0, 1]], np.uint8
    )
    regions = np.array([0, 0, 0, 1, 1])
    colours = fill_mean(rgba, regions, 2)
    assert colours[0].tolist() == [15, 0, 0]
    assert colours[1].tolist() == [0, 4, 0]  # 3.5 rounds to even


def test_most_common_ties_to_the_lowest_value():
    values = np.array([9, 4, 9, 4, 7, 2])
    regions = np.array([0, 0, 0, 0, 1, 1])
    assert fill_common(values, regions, 2, bits=8).tolist() == [4, 2]


def test_rank_is_a_fixed_hash_not_the_id_order():
    rank = region_rank(1000)
    assert np.array_equal(rank, region_rank(1000))
    assert (rank >= 0).all() and (rank < 2**32).all()
    assert not (np.diff(rank) > 0).all()


def test_labels_refuse_mismatched_shapes():
    with pytest.raises(ValueError):
        label_components(np.zeros((2, 3)), np.zeros((3, 2), bool))
