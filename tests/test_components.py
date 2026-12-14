"""Run labelling against a slow scalar flood, plus the shapes that stress it."""

from collections import deque

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from daubed.core.components import label_runs
from daubed.core.progress import (
    CancelAfter,
    Cancelled,
    CancelToken,
    RecordingProgress,
    cancel_scope,
)

_STEPS4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
_STEPS8 = _STEPS4 + ((-1, -1), (-1, 1), (1, -1), (1, 1))


def _flood_labels(mask, diagonal=False):
    """One label per 4-connected (or 8-connected) component, by a breadth-first flood."""
    h, w = mask.shape
    labels = np.full((h, w), -1, dtype=np.int64)
    current = 0
    for y, x in zip(*np.nonzero(mask)):
        if labels[y, x] >= 0:
            continue
        labels[y, x] = current
        queue = deque([(y, x)])
        while queue:
            cy, cx = queue.popleft()
            for dy, dx in _STEPS8 if diagonal else _STEPS4:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and labels[ny, nx] < 0:
                    labels[ny, nx] = current
                    queue.append((ny, nx))
        current += 1
    return labels


def assert_matches_flood(mask, diagonal=False):
    ids, roots, areas = label_runs(mask, diagonal=diagonal)
    assert ids.dtype == np.int32
    # A run is one maximal horizontal stretch, numbered in row-major order.
    runs = np.full(mask.shape, -1)
    count = 0
    for y, x in np.ndindex(*mask.shape):
        if mask[y, x]:
            if x == 0 or not mask[y, x - 1]:
                count += 1
            runs[y, x] = count - 1
    assert np.array_equal(ids, runs)
    assert roots.size == count
    assert np.array_equal(roots[roots], roots)

    expected = _flood_labels(mask, diagonal)
    got = roots[ids[mask]]
    flood = expected[mask]
    # The two labellings name the same partition: a bijection between labels.
    pairs = np.unique(np.stack([got, flood], axis=1), axis=0) if got.size else np.zeros((0, 2))
    assert len(pairs) == np.unique(got).size == np.unique(flood).size
    assert areas.sum() == mask.sum()
    sizes = np.bincount(flood)
    for root, label in pairs:
        assert areas[root] == sizes[label]
    assert not areas[roots != np.arange(roots.size)].any()


@settings(deadline=None, max_examples=150)
@given(arrays(np.bool_, st.tuples(st.integers(1, 20), st.integers(1, 20))), st.booleans())
def test_components_match_a_scalar_flood(mask, diagonal):
    assert_matches_flood(mask, diagonal)


@pytest.mark.parametrize("diagonal", [False, True])
@pytest.mark.parametrize("density", [0.2, 0.5, 0.8])
@pytest.mark.parametrize("seed", range(3))
def test_larger_random_masks_match_a_scalar_flood(density, seed, diagonal):
    rng = np.random.default_rng(seed)
    assert_matches_flood(rng.random((61, 47)) < density, diagonal)


@pytest.mark.parametrize("diagonal", [False, True])
@pytest.mark.parametrize("cells", [1, 7, 100])
def test_small_row_bands_give_the_same_components(monkeypatch, cells, diagonal):
    """Every other mask fits one row band of the shipped size, so the run
    numbers, lengths and edges carried across bands are only exercised here."""
    from daubed.core import components

    monkeypatch.setattr(components, "BAND_CELLS", cells)
    rng = np.random.default_rng(cells)
    assert_matches_flood(rng.random((61, 47)) < 0.6, diagonal)
    assert_matches_flood(_spiral(41), diagonal)


def test_a_diagonal_chain_is_one_piece_only_with_diagonal_links():
    mask = np.eye(6, dtype=bool) | np.eye(6, k=3, dtype=bool)
    for diagonal, pieces in ((False, 9), (True, 2)):
        ids, roots, areas = label_runs(mask, diagonal=diagonal)
        assert np.unique(roots[ids[mask]]).size == pieces
        assert_matches_flood(mask, diagonal)


def _spiral(size):
    """Nested square outlines two apart, each cut once beside its corner and
    bridged to the next one in: a single path that winds to the centre."""
    mask = np.zeros((size, size), dtype=bool)
    for lo in range(0, size // 2 + 1, 2):
        hi = size - 1 - lo
        mask[lo, lo:hi + 1] = mask[hi, lo:hi + 1] = True
        mask[lo:hi + 1, lo] = mask[lo:hi + 1, hi] = True
        if lo + 2 <= hi - 2:
            mask[lo + 1, lo] = False
            mask[lo + 2, lo + 1] = True
    return mask


def test_a_spiral_is_one_component_of_many_runs():
    mask = _spiral(41)
    ids, roots, areas = label_runs(mask)
    assert np.unique(roots[ids[mask]]).size == 1
    assert roots.size > 41
    assert_matches_flood(mask)


def test_a_comb_joins_its_teeth_through_the_spine():
    mask = np.zeros((30, 41), dtype=bool)
    mask[:, ::2] = True  # 21 teeth
    mask[-1] = True  # the spine, along the bottom
    ids, roots, areas = label_runs(mask)
    assert np.unique(roots[ids[mask]]).size == 1
    assert areas.max() == mask.sum()
    assert_matches_flood(mask)
    # Without the spine every tooth stands alone.
    mask[-1, 1::2] = False
    ids, roots, areas = label_runs(mask)
    assert np.unique(roots[ids[mask]]).size == 21
    assert_matches_flood(mask)


@pytest.mark.parametrize("row", [
    [True, True, False, True, False, False, True, True, True],
    [False] * 7,
    [True] * 7,
])
def test_a_single_row_or_column(row):
    mask = np.array([row], dtype=bool)
    for diagonal in (False, True):
        assert_matches_flood(mask, diagonal)
        assert_matches_flood(mask.T.copy(), diagonal)


def test_an_empty_mask_has_no_runs():
    ids, roots, areas = label_runs(np.zeros((0, 5), dtype=bool))
    assert ids.shape == (0, 5) and roots.size == 0 and areas.size == 0


def test_every_phase_reports_and_each_report_can_cancel():
    rng = np.random.default_rng(4)
    mask = rng.random((40, 40)) < 0.6
    recorder = RecordingProgress()
    label_runs(mask, recorder)
    notes = [note for _, _, note in recorder.calls]
    assert {"Finding runs", "Linking rows", "Joining regions"} <= set(notes)
    assert all(done <= total for done, total, _ in recorder.calls)
    for n in range(1, len(recorder.calls) + 1):
        stopper = CancelAfter(n)
        with pytest.raises(Cancelled):
            label_runs(mask, stopper)
        assert len(stopper.calls) == n


def test_a_preview_token_stops_it_without_a_progress():
    token = CancelToken()
    token.cancel()
    with cancel_scope(token), pytest.raises(Cancelled):
        label_runs(np.ones((4, 4), dtype=bool))
