"""`core.membrane`: the harmonic interpolation behind the Clone Stamp's Match
tone, checked against a direct solve of the same equations
(`tests/membrane_reference.py`) and against fields that are harmonic on the
pixel grid exactly.

Values are in 8-bit levels, since what is solved is a tone difference.
"""

from __future__ import annotations

import numpy as np
import pytest
from membrane_reference import anchored_flood, reference_membrane

from daubed.core import membrane
from daubed.core.membrane import solve_membrane, unanchored

#: How far a solve may sit from the exact answer, in levels.
WITHIN = 0.5

NO_WRAP = (False, False)


def disc(h, w, cy, cx, r):
    yy, xx = np.indices((h, w))
    return np.hypot(yy - cy, xx - cx) < r


def capsule(h, w, p0, p1, r):
    yy, xx = np.indices((h, w)).astype(np.float64)
    (y0, x0), (y1, x1) = p0, p1
    dy, dx = y1 - y0, x1 - x0
    t = np.clip(((yy - y0) * dy + (xx - x0) * dx) / (dy * dy + dx * dx), 0, 1)
    return np.hypot(yy - (y0 + t * dy), xx - (x0 + t * dx)) < r


def mismatch(h, w, seed):
    """A tone mismatch as a real copy gives one: a ramp, a wave and
    per-pixel noise of sigma 6, three channels that differ."""
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((h, w)).astype(np.float32)
    base = 40 * xx / w - 25 * yy / h + 18 * np.sin(xx * 0.05) * np.cos(yy * 0.03)
    out = np.stack([base, -base * 0.7 + 10, base * 0.3 - 20], axis=2)
    return (out + rng.normal(0, 6, out.shape)).astype(np.float32)


def solved(values, unknown, absent=None, wrap=NO_WRAP):
    """`solve_membrane` on a copy whose unknown cells start as garbage, so a
    solve that leaves a cell alone cannot pass by inheriting the answer."""
    out = values.copy()
    out[unknown] = -999.0
    solve_membrane(out, unknown, absent, wrap)
    return out


def worst(got, want, where):
    return float(np.abs(got.astype(np.float64) - want)[where].max())


def seam_stroke(n):
    """Two strokes over the seams of an `n`-square torus: one across the
    left and right edges, one across the top and bottom."""
    r = n // 9
    across = capsule(n, n, (n / 2, -n / 4), (n / 2 + n / 6, n / 4), r) | capsule(
        n, n, (n / 2, n - n / 4), (n / 2 + n / 6, n + n / 4), r
    )
    down = capsule(n, n, (-n / 5, n / 2), (n / 5, n / 2 - 4), r) | capsule(
        n, n, (n - n / 5, n / 2), (n + n / 5, n / 2 - 4), r
    )
    return across | down


def absent_ring_case():
    h, w = 80, 80
    unknown = disc(h, w, 40, 40, 24)
    absent = ~unknown & (np.indices((h, w))[1] < 34)
    return mismatch(h, w, 4), unknown, absent, NO_WRAP


def two_discs_case():
    """Two separate discs. The right one's whole surroundings are absent."""
    h, w = 48, 96
    left, right = disc(h, w, 24, 24, 14), disc(h, w, 24, 72, 14)
    absent = ~right & (np.indices((h, w))[1] >= 48)
    return mismatch(h, w, 7), left, right, absent


def test_a_linear_field_over_a_disc_comes_back():
    h, w = 60, 80
    unknown = disc(h, w, 30, 40, 20)
    yy, xx = np.indices((h, w)).astype(np.float32)
    truth = np.repeat((50 + 1.2 * xx + 0.7 * yy)[:, :, None], 3, axis=2)
    assert worst(solved(truth, unknown), truth, unknown) <= WITHIN


def test_noisy_boundary_data_over_a_disc_matches_the_direct_solve():
    h, w = 96, 72
    values, unknown = mismatch(h, w, 2), disc(h, w, 36, 45, 28)
    want = reference_membrane(values, unknown)
    assert worst(solved(values, unknown), want, unknown) <= WITHIN


def test_a_saddle_over_a_long_stroke_comes_back():
    """x squared minus y squared is harmonic on the pixel grid exactly, so a
    stroke too large for the direct solve still has a known answer."""
    h, w = 64, 440
    unknown = capsule(h, w, (32, 22), (32, 418), 20)
    yy, xx = np.indices((h, w)).astype(np.float32)
    saddle = ((xx - w / 2) ** 2 - (yy - h / 2) ** 2) / 400.0
    truth = np.stack([saddle, -saddle, saddle * 0.5 + 30], axis=2)
    assert float(np.ptp(truth)) > 100
    assert worst(solved(truth, unknown), truth, unknown) <= WITHIN


# Control: ending the cascade on a side under 8 cells too sweeps the strip
# from a flat start, and the early stop leaves it levels off, red.
@pytest.mark.parametrize("across,along", [(1, 300), (3, 400), (5, 400)])
@pytest.mark.parametrize("upright", [False, True])
def test_a_thin_strip_fed_only_from_its_ends_matches_the_direct_solve(across, along, upright):
    """A stroke a few cells wide and hundreds long with nothing beside it, as
    along a thin bar over a clear area: its ends are known, 120 levels apart."""
    unknown = np.zeros((across + 2, along), dtype=bool)
    unknown[1:-1, 1:-1] = True
    absent = ~unknown
    absent[1:-1, [0, -1]] = False
    values = np.zeros((across + 2, along, 3), dtype=np.float32)
    values[1:-1, 0] = (60.0, -20.0, 5.0)
    values[1:-1, -1] = (-60.0, 35.0, 5.0)
    if upright:
        unknown, absent = unknown.T.copy(), absent.T.copy()
        values = values.transpose(1, 0, 2).copy()
    want = reference_membrane(values, unknown, absent)
    assert worst(solved(values, unknown, absent), want, unknown) <= WITHIN


def test_absent_cells_are_a_free_edge_not_boundary_data():
    values, unknown, absent, wrap = absent_ring_case()
    want = reference_membrane(values, unknown, absent, wrap)
    assert worst(solved(values, unknown, absent, wrap), want, unknown) <= WITHIN
    # The fixture can tell: reading the absent cells as zeros lands far off.
    as_zeros = values.copy()
    as_zeros[absent] = 0.0
    assert worst(reference_membrane(as_zeros, unknown), want, unknown) > 4 * WITHIN


@pytest.mark.parametrize("n", [96, 95])
def test_a_stroke_over_the_seam_is_solved_on_the_torus(n):
    values, unknown = mismatch(n, n, 5), seam_stroke(n)
    for edge in (unknown[0], unknown[-1], unknown[:, 0], unknown[:, -1]):
        assert edge.any()
    want = reference_membrane(values, unknown, wrap=(True, True))
    got = solved(values, unknown, wrap=(True, True))
    assert worst(got, want, unknown) <= WITHIN
    # And the seam matters here: the unwrapped answer is somewhere else.
    assert worst(reference_membrane(values, unknown), want, unknown) > 4 * WITHIN


@pytest.mark.parametrize("n", [31, 63])
def test_a_frame_lying_along_both_seams_of_an_odd_torus_converges(n):
    """On an odd wrapped axis the seam joins two cells of one chessboard
    colour. Updated together and over-relaxed, a run of such pairs does not
    settle: with two colour classes this frame lands hundreds of levels off,
    where a stroke merely crossing the seam hides it."""
    unknown = np.zeros((n, n), dtype=bool)
    unknown[:, :5] = unknown[:, -5:] = unknown[:5] = unknown[-5:] = True
    values = mismatch(n, n, 6)
    want = reference_membrane(values, unknown, wrap=(True, True))
    assert worst(solved(values, unknown, wrap=(True, True)), want, unknown) <= WITHIN


@pytest.mark.parametrize("wrap", [(True, False), (False, True)])
def test_one_wrapped_axis_wraps_only_that_axis(wrap):
    n = 63
    values, unknown = mismatch(n, n, 6), seam_stroke(n)
    want = reference_membrane(values, unknown, wrap=wrap)
    assert worst(solved(values, unknown, wrap=wrap), want, unknown) <= WITHIN


def test_a_part_nothing_known_touches_comes_back_zero():
    values, left, right, absent = two_discs_case()
    got = solved(values, left | right, absent)
    assert not got[right].any()
    alone = reference_membrane(values, left, absent | right)
    assert worst(got, alone, left) <= WITHIN


def test_known_and_absent_cells_are_never_written():
    values, unknown, absent, wrap = absent_ring_case()
    got = solved(values, unknown, absent, wrap)
    assert got[~unknown].tobytes() == values[~unknown].tobytes()


def test_no_known_cell_changes_nothing():
    h, w = 24, 24
    unknown = disc(h, w, 12, 12, 8)
    values = mismatch(h, w, 8)
    values[unknown] = 7.0
    before = values.copy()
    solve_membrane(values, unknown, ~unknown)
    assert values.tobytes() == before.tobytes()
    everything = np.ones((h, w), dtype=bool)
    solve_membrane(values, everything, None, (True, True))
    assert values.tobytes() == before.tobytes()


def test_channels_solved_together_equal_each_solved_alone():
    """Within a hundredth of a level, not to the bit: the early stop looks at
    every channel at once, so one channel alone can stop a sweep sooner."""
    h, w = 64, 64
    values, unknown = mismatch(h, w, 1), disc(h, w, 32, 32, 20)
    together = solved(values, unknown)
    for channel in range(3):
        alone = solved(values[:, :, channel : channel + 1], unknown)
        assert worst(together[:, :, channel], alone[:, :, 0], unknown) <= 0.01


def test_the_coarsest_level_alone_solves_a_small_window():
    h, w = 7, 30
    unknown = np.zeros((h, w), dtype=bool)
    unknown[2:5, 3:27] = True
    values = mismatch(h, w, 9)
    want = reference_membrane(values, unknown)
    assert worst(solved(values, unknown), want, unknown) <= 0.05


def test_the_wrong_shape_or_type_is_refused():
    values = np.zeros((4, 4, 3), dtype=np.float32)
    mask = np.zeros((4, 4), dtype=bool)
    with pytest.raises(TypeError):
        solve_membrane(values.astype(np.float64), mask)
    with pytest.raises(TypeError):
        solve_membrane(values[:, :, 0], mask)
    with pytest.raises(TypeError):
        solve_membrane(values, mask.astype(np.uint8))
    with pytest.raises(TypeError):
        solve_membrane(values, mask, np.zeros((4, 5), dtype=bool))


@pytest.mark.parametrize("wrap", [NO_WRAP, (True, False), (False, True), (True, True)])
def test_unanchored_parts_are_the_ones_a_flood_from_the_known_cells_misses(wrap):
    """Every wrap, odd and even sizes, on masks busy enough to hold parts
    that only join across a seam and parts walled in by absent cells."""
    rng = np.random.default_rng(11)
    failures = []
    for trial in range(60):
        h, w = (int(n) for n in rng.integers(1, 24, size=2))
        state = rng.choice(3, size=(h, w), p=[0.5, 0.42, 0.08])
        unknown, known = state == 0, state == 2
        got = unanchored(unknown, known, wrap)
        want = unknown & ~anchored_flood(unknown, known, wrap)
        if not (got == want).all():
            failures.append((trial, h, w))
    assert not failures


def test_the_search_for_unanchored_parts_runs_only_where_one_can_exist(monkeypatch):
    calls = []
    real = membrane.unanchored
    monkeypatch.setattr(
        membrane, "unanchored", lambda *args: calls.append(1) or real(*args)
    )
    h, w = 40, 40
    values, inner = mismatch(h, w, 3), disc(h, w, 20, 20, 10)
    solved(values, inner)
    assert not calls  # ringed by known cells on every side
    solved(values, inner, wrap=(True, True))
    assert not calls
    on_edge = inner.copy()
    on_edge[0, 5:9] = True
    solved(values, on_edge)
    assert len(calls) == 1  # a cell on a free edge
    solved(values, on_edge, wrap=(False, True))
    assert len(calls) == 1  # that edge is joined to the far one
    absent = np.zeros((h, w), dtype=bool)
    absent[0, 0] = True
    solved(values, inner, absent)
    assert len(calls) == 2
