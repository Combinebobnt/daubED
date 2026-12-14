"""`core/seam.py`'s cheapest path: the cut Make Seamless's Cut blend follows.

The oracle for the unpinned path is Style Transfer's own plain-int copy
(`core/quilting.seam`), ties included. A pinned path has no second
implementation to agree with, so it is checked against every path there is
on strips small enough to enumerate.
"""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from daubed.core.quilting import seam as _seam
from daubed.core.seam import cheapest_path

#: `(rows, cols, highest cost)`. The low ceilings are the tie-heavy ones: at
#: 0 every path ties, and at 1 or 2 most neighbouring totals do.
SHAPES = [
    (1, 1, 9),
    (1, 6, 9),
    (7, 1, 9),
    (9, 5, 0),
    (9, 5, 1),
    (12, 7, 2),
    (30, 16, 2),
    (30, 16, 260100),
    (64, 3, 50),
]


def _costs(rows: int, cols: int, top: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, top + 1, (rows, cols), dtype=np.int64)


def test_the_unpinned_path_is_style_transfers_own_ties_included():
    """Revert: take the rightmost of equal neighbours, or of equal ends."""
    differing = []
    for rows, cols, top in SHAPES:
        for seed in range(12):
            cost = _costs(rows, cols, top, seed)
            if not np.array_equal(cheapest_path(cost), _seam(cost)):
                differing.append((rows, cols, top, seed))
    assert differing == []


def _every_path(rows: int, cols: int, pinned: int):
    """Each path from `pinned` back to `pinned` moving at most one column a
    row, as a tuple of columns."""
    for moves in product((-1, 0, 1), repeat=rows - 1):
        path = [pinned]
        for move in moves:
            path.append(path[-1] + move)
        if path[-1] == pinned and all(0 <= column < cols for column in path):
            yield tuple(path)


def test_a_pinned_path_is_the_cheapest_that_starts_and_ends_on_its_column():
    wrong = []
    for rows, cols, top in ((1, 4, 9), (2, 4, 9), (7, 5, 9), (8, 4, 1), (9, 3, 0)):
        for seed in range(6):
            cost = _costs(rows, cols, top, seed)
            for pinned in range(cols):
                path = cheapest_path(cost, pinned)
                total = int(cost[np.arange(rows), path].sum())
                cheapest = min(
                    sum(int(cost[r, c]) for r, c in enumerate(candidate))
                    for candidate in _every_path(rows, cols, pinned)
                )
                steps_ok = bool((np.abs(np.diff(path)) <= 1).all())
                if not (path[0] == pinned == path[-1] and steps_ok and total == cheapest):
                    wrong.append((rows, cols, top, seed, pinned))
    assert wrong == []


def test_a_pinned_path_gives_up_the_cheaper_end_an_unpinned_one_takes():
    """A free diagonal from column 0 to column 3: unpinned follows it, and a
    path pinned to column 0 has to come back."""
    cost = np.full((4, 4), 100, dtype=np.int64)
    cost[np.arange(4), np.arange(4)] = 0

    assert cheapest_path(cost).tolist() == [0, 1, 2, 3]
    pinned = cheapest_path(cost, 0)
    assert pinned[0] == 0 and pinned[-1] == 0


def test_float_costs_take_the_same_path_as_the_same_costs_in_integers():
    cost = _costs(20, 6, 40, seed=3)
    for pinned in (None, 2):
        assert np.array_equal(
            cheapest_path(cost.astype(np.float64), pinned), cheapest_path(cost, pinned)
        )


def test_a_cost_that_is_not_a_strip_or_a_pin_outside_it_is_refused():
    with pytest.raises(ValueError):
        cheapest_path(np.zeros((0, 4), dtype=np.int64))
    with pytest.raises(ValueError):
        cheapest_path(np.zeros(4, dtype=np.int64))
    with pytest.raises(ValueError):
        cheapest_path(np.zeros((3, 4), dtype=np.int64), pinned=4)
