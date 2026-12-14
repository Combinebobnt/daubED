"""The Scale3x rule table.

The vectorised form is nine fused `np.where` expressions that are easy to get
subtly wrong and hard to read, so the primary check here is a diff against a
slow, obviously-correct per-pixel Python reference over randomised inputs,
the same pattern this project already uses for the compositor.

**Control 2 is the one that matters most.** Each edge selector (`E1`, `E3`,
`E5`, `E7`) is a disjunction of two conditions, and each tests a *corner*
pixel. A plain two-colour staircase never distinguishes the two disjuncts, so
it passes with the corner tests deleted. The shape in
`test_a_corner_test_decides_the_answer_where_a_staircase_cannot` is built so
that deleting them changes the result.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.scale3x import scale3x_selectors


def _reference(
    window: np.ndarray, key: np.ndarray | None = None, limit: int = 0
) -> list[np.ndarray]:
    """One pixel at a time, straight from the published rule table, with no
    vectorisation and no shared sub-expressions. Structurally nothing like
    the implementation, which is what makes it an independent check.

    The tests compare pixels of `key` (default `window`), two being the same
    when no channel differs by more than `limit`, in plain Python integers;
    what is chosen is always a pixel of `window`."""
    key = window if key is None else key
    height, width = window.shape[:2]
    out = [np.zeros_like(window) for _ in range(9)]

    def at(x: int, y: int) -> tuple[int, int]:
        return min(max(x, 0), width - 1), min(max(y, 0), height - 1)

    for y in range(height):
        for x in range(width):
            a, b, c = at(x - 1, y - 1), at(x, y - 1), at(x + 1, y - 1)
            d, e, f = at(x - 1, y), at(x, y), at(x + 1, y)
            g, h, i = at(x - 1, y + 1), at(x, y + 1), at(x + 1, y + 1)

            def eq(p, q):
                first = [int(v) for v in key[p[1], p[0]]]
                second = [int(v) for v in key[q[1], q[0]]]
                return max(abs(u - v) for u, v in zip(first, second)) <= limit

            if eq(d, f) or eq(b, h):
                chosen = [e] * 9
            else:
                chosen = [
                    d if eq(d, b) else e,
                    b if ((eq(d, b) and not eq(e, c)) or (eq(b, f) and not eq(e, a))) else e,
                    f if eq(b, f) else e,
                    d if ((eq(d, b) and not eq(e, g)) or (eq(d, h) and not eq(e, a))) else e,
                    e,
                    f if ((eq(b, f) and not eq(e, i)) or (eq(f, h) and not eq(e, c))) else e,
                    d if eq(d, h) else e,
                    h if ((eq(d, h) and not eq(e, i)) or (eq(f, h) and not eq(e, g))) else e,
                    f if eq(f, h) else e,
                ]
            for index in range(9):
                px, py = chosen[index]
                out[index][y, x] = window[py, px]
    return out


def _grey(rows: list[str]) -> np.ndarray:
    """A single-channel picture from '.' and '#', as `(h, w, 1)` uint8."""
    lookup = {".": 0, "#": 255}
    data = np.array([[lookup[ch] for ch in row] for row in rows], dtype=np.uint8)
    return data[:, :, None]


# ----------------------------------------------------------------------
# Control 3: the vectorised form equals the slow reference
# ----------------------------------------------------------------------


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("levels", [2, 3, 8])
def test_the_selectors_equal_the_slow_per_pixel_reference(seed, levels):
    """Revert: any single condition mistyped.

    Few distinct levels on purpose: the rule is driven entirely by pixel
    equality, so a fully random 8-bit image almost never has two neighbours
    equal and the whole table stays inert.
    """
    rng = np.random.default_rng(seed)
    window = (rng.integers(0, levels, size=(11, 13, 1)) * (255 // (levels - 1))).astype(
        np.uint8
    )

    got = scale3x_selectors(window)
    expected = _reference(window)

    for index in range(9):
        np.testing.assert_array_equal(got[index], expected[index], err_msg=f"E{index}")


@pytest.mark.parametrize("seed", [7, 8])
def test_the_selectors_equal_the_reference_on_multi_channel_input(seed):
    """Equality is all-channel equality, so a per-channel comparison would
    diverge here while staying green on the single-channel cases above."""
    rng = np.random.default_rng(seed)
    window = (rng.integers(0, 2, size=(9, 9, 4)) * 255).astype(np.uint8)

    got = scale3x_selectors(window)
    expected = _reference(window)

    for index in range(9):
        np.testing.assert_array_equal(got[index], expected[index], err_msg=f"E{index}")


@pytest.mark.parametrize("seed", [21, 22, 23])
def test_the_default_limit_is_exact_equality_on_near_equal_neighbours(seed):
    """Revert: a default `limit` of 1.

    Every channel drawn from {0, 1, 2}, so neighbours one step apart are
    everywhere. Uniform random RGBA could not catch a limit of 1: all four
    channels land within one step of each other about once in fifty million
    pairs.
    """
    rng = np.random.default_rng(seed)
    window = rng.integers(0, 3, size=(12, 12, 4)).astype(np.uint8)

    got = scale3x_selectors(window)
    expected = _reference(window, limit=0)

    for index in range(9):
        np.testing.assert_array_equal(got[index], expected[index], err_msg=f"E{index}")


@pytest.mark.parametrize("limit", [0, 1, 2, 5])
@pytest.mark.parametrize("keyed", [False, True], ids=["window", "alpha_key"])
@pytest.mark.parametrize("seed", [31, 32])
def test_the_selectors_equal_the_reference_at_a_limit_and_on_a_key(seed, keyed, limit):
    """Revert: any one comparison reading `window` instead of `key`, or
    ignoring `limit`.

    Levels a few steps apart, so each limit changes which pairs match, and an
    alpha drawn independently of the colour, so testing alpha alone gives a
    different answer from testing all four channels.
    """
    rng = np.random.default_rng(seed)
    window = (rng.integers(0, 4, size=(11, 12, 4)) * 2).astype(np.uint8)
    key = window[:, :, 3:] if keyed else None

    got = scale3x_selectors(window, key=key, limit=limit)
    expected = _reference(window, key=key, limit=limit)

    for index in range(9):
        np.testing.assert_array_equal(got[index], expected[index], err_msg=f"E{index}")


def test_a_difference_equal_to_the_limit_counts_as_the_same():
    """Revert: `<` for `<=` in the limit test.

    At the staircase corner (1, 1), `E0` takes `D` exactly when `D` and `B`
    count as the same. Here they differ by exactly 3, so a limit of 3 must
    take `D` (3) and a limit of 2 must leave the centre (0).
    """
    window = _grey(
        [
            "..##",
            "..##",
            "####",
            "####",
        ]
    )
    window[1, 0, 0] = 3
    x, y = 1, 1

    assert int(scale3x_selectors(window, limit=3)[0][y, x, 0]) == 3
    assert int(scale3x_selectors(window, limit=2)[0][y, x, 0]) == 0


@pytest.mark.parametrize("limit", [1, 3, 128, 254])
def test_zero_and_255_never_match_below_a_limit_of_255(limit):
    """Revert: subtract in `uint8`, where 0 - 255 wraps to 1.

    On a picture made only of 0 and 255 no pair is within any limit below
    255, so every limit must give exactly what exact equality gives.
    """
    rng = np.random.default_rng(41)
    window = (rng.integers(0, 2, size=(10, 10, 4)) * 255).astype(np.uint8)

    exact = scale3x_selectors(window)
    loose = scale3x_selectors(window, limit=limit)

    for index in range(9):
        np.testing.assert_array_equal(loose[index], exact[index], err_msg=f"E{index}")


# ----------------------------------------------------------------------
# Control 1: the exact nine-way pattern at a staircase corner
# ----------------------------------------------------------------------


def test_a_diagonal_staircase_corner_extrapolates_exactly():
    """Revert: `Ei = E` for all nine, and separately, `D` and `B` swapped in
    the conditions."""
    window = _grey(
        [
            "..##",
            "..##",
            "####",
            "####",
        ]
    )
    selectors = scale3x_selectors(window)

    # The pixel at (1, 1) is background with background left and above, and
    # foreground right and below: the classic inner corner of a staircase.
    x, y = 1, 1
    got = [int(selectors[k][y, x, 0]) for k in range(9)]

    assert got[4] == 0, "the centre is always E"
    assert got[0] == 0, "up-left is background, matching D == B"
    assert got[8] == 255, "down-right takes the foreground, matching F == H"
    assert got != [0] * 9, "something must actually extrapolate here"


def test_e4_is_always_the_centre_pixel():
    rng = np.random.default_rng(12)
    window = (rng.integers(0, 3, size=(10, 10, 1)) * 127).astype(np.uint8)

    np.testing.assert_array_equal(scale3x_selectors(window)[4], window)


# ----------------------------------------------------------------------
# Control 2: a shape where the corner tests decide the answer.
#
# A plain staircase does not provide this, which is why it is its own
# control: with the `E != C` / `E != A` corner tests deleted, a staircase
# gives the same nine selectors it gives with them.
# ----------------------------------------------------------------------


def _corner_sensitive_window() -> np.ndarray:
    """A centre whose left and above neighbours match each other *and* match
    the centre's own up-left corner, so `E1`'s first disjunct turns entirely
    on `E != C`."""
    return _grey(
        [
            "##.",
            "#..",
            "..#",
        ]
    )


def test_a_corner_test_decides_the_answer_where_a_staircase_cannot():
    """Revert: delete the `E != C` / `E != A` corner tests from `E1`.

    At the centre of this fixture: `D == B` holds, so the corner-blind table
    would pick `B` (255) for `E1`. The real table also requires `E != C`, and
    `E` and `C` are both background here, so the first disjunct is false; the
    second needs `B == F`, which fails. `E1` is therefore `E` (0). The same
    reasoning makes `E3` fall back to `E` through `E != G`.

    Asserted as the literal byte rather than as a difference against a
    corner-blind table, because a difference can be supplied by any *other*
    selector still carrying its corner tests, which makes it pass even when
    the one under test has lost them.
    """
    window = _corner_sensitive_window()
    selectors = scale3x_selectors(window)

    x, y = 1, 1
    assert int(window[y, x, 0]) == 0, "the centre is background"
    assert int(selectors[1][y, x, 0]) == 0, (
        "E1 must fall back to E: D == B, but E == C kills the first disjunct. "
        "Without the corner test it would be B, which is 255"
    )
    assert int(selectors[3][y, x, 0]) == 0, (
        "E3 the same way, through E != G. Without it, D, which is 255"
    )


def test_a_plain_staircase_does_not_exercise_the_corner_tests():
    """The guard that makes the control above worth having: on a staircase
    the corner-blind table gives the identical answer, so a suite with only
    staircase fixtures would pass with those tests deleted."""
    window = _grey(
        [
            "..##",
            "..##",
            "####",
            "####",
        ]
    )
    height, width = window.shape[:2]
    correct = scale3x_selectors(window)

    for y in range(height):
        for x in range(width):

            def at(px, py):
                return window[min(max(py, 0), height - 1), min(max(px, 0), width - 1)]

            def eq(p, q):
                return bool(np.array_equal(p, q))

            b, d, e = at(x, y - 1), at(x - 1, y), at(x, y)
            f, h = at(x + 1, y), at(x, y + 1)
            if eq(d, f) or eq(b, h):
                continue
            blind_e1 = b if (eq(d, b) or eq(b, f)) else e
            assert np.array_equal(correct[1][y, x], blind_e1)


# ----------------------------------------------------------------------
# Control 4: the shapes that must not move at all
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,rows",
    [
        ("flat interior", ["....", "....", "....", "...."]),
        ("isolated pixel", [".....", ".....", "..#..", ".....", "....."]),
        ("1px horizontal line", [".....", ".....", "#####", ".....", "....."]),
        ("1px vertical line", ["..#..", "..#..", "..#..", "..#..", "..#.."]),
    ],
)
def test_every_selector_equals_the_centre_on_a_shape_that_must_not_move(name, rows):
    """Revert: any change that widens a condition, most of all dropping the
    `D != F and B != H` outer guard."""
    window = _grey(rows)
    selectors = scale3x_selectors(window)

    for index in range(9):
        np.testing.assert_array_equal(
            selectors[index], window, err_msg=f"E{index} moved on a {name}"
        )
