"""Error diffusion's wavefront kernel against a slow serial reference.

The reference below is deliberately the obvious implementation, one pixel at
a time in raster order, and it stays here permanently: the wavefront is only
trustworthy while something this plain agrees with it byte for byte.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import error_diffusion
from daubed.core.error_diffusion import ATKINSON, FLOYD_STEINBERG, diffuse
from daubed.core.palette import Palette
from daubed.core.progress import CancelAfter, Cancelled, RecordingProgress

KERNELS = [FLOYD_STEINBERG, ATKINSON]


def serial_reference(rgb, fixed, candidates_rgb, kernel, amount):
    """Raster order, one pixel at a time, the same integer arithmetic."""
    height, width = rgb.shape[:2]
    candidates = np.asarray(candidates_rgb, dtype=np.int64)
    scale = kernel.denominator * 100
    acc = np.zeros((height, width, 3), dtype=np.int64)
    out = np.full((height, width), -1, dtype=np.intp)
    for y in range(height):
        for x in range(width):
            if fixed[y, x]:
                continue
            delta = (acc[y, x] + scale // 2) // scale
            wanted = np.clip(rgb[y, x].astype(np.int64) + delta, 0, 255)
            distance = ((candidates - wanted) ** 2).sum(axis=1)
            chosen = int(np.argmin(distance))
            out[y, x] = chosen
            error = wanted - candidates[chosen]
            for dy, dx, numerator in kernel.taps:
                ry, rx = y + dy, x + dx
                if 0 <= ry < height and 0 <= rx < width and not fixed[ry, rx]:
                    acc[ry, rx] += error * numerator * amount
    return out


def _random_case(seed, height=48, width=52, colours=24, holes=0.05):
    rng = np.random.default_rng(seed)
    rgb = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    fixed = rng.random((height, width)) < holes
    candidates = rng.integers(0, 256, size=(colours, 3), dtype=np.uint8)
    return rgb, fixed, candidates


@pytest.mark.parametrize("kernel", KERNELS, ids=lambda k: k.name)
@pytest.mark.parametrize("amount", [100, 37])
def test_the_wavefront_matches_the_serial_reference_exactly(kernel, amount):
    """Revert: step on `x + y` instead of the derived skew. A lower-left tap
    then lands on the line being processed, after its receiver has already
    been decided, and the two disagree."""
    rgb, fixed, candidates = _random_case(seed=5)

    got = diffuse(rgb, fixed, candidates, kernel, amount)

    np.testing.assert_array_equal(
        got, serial_reference(rgb, fixed, candidates, kernel, amount)
    )


def test_positions_are_int16_and_reach_a_full_palettes_last_entry():
    """int16 to keep the position array small; a full 256-entry palette must
    still number every entry, the last one included."""
    rgb, fixed, _ = _random_case(seed=11, colours=1)
    candidates = np.stack([np.arange(256)] * 3, axis=1).astype(np.uint8)
    rgb[0, 0] = 255
    fixed[0, 0] = False

    got = diffuse(rgb, fixed, candidates, FLOYD_STEINBERG, 100)

    assert got.dtype == np.int16
    assert got[0, 0] == 255
    np.testing.assert_array_equal(
        got, serial_reference(rgb, fixed, candidates, FLOYD_STEINBERG, 100)
    )


def test_more_colours_than_int16_can_number_are_refused():
    rgb, fixed, _ = _random_case(seed=1, height=2, width=2)
    candidates = np.zeros((np.iinfo(np.int16).max + 2, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="int16"):
        diffuse(rgb, fixed, candidates, FLOYD_STEINBERG, 100)


def test_the_skew_is_derived_from_the_leftmost_lower_tap():
    assert error_diffusion.skew_for(FLOYD_STEINBERG) == 2
    assert error_diffusion.skew_for(ATKINSON) == 2
    wide = error_diffusion.Kernel("wide", 4, ((0, 1, 1), (1, -2, 1)))
    assert error_diffusion.skew_for(wide) == 3
    backwards = error_diffusion.Kernel("backwards", 1, ((0, -1, 1),))
    with pytest.raises(ValueError, match="backwards"):
        error_diffusion.skew_for(backwards)


@pytest.mark.parametrize("kernel", KERNELS, ids=lambda k: k.name)
def test_no_error_crosses_a_barrier_column(kernel):
    """A two-pixel-wide barrier through a flat field splits it into two
    images that diffuse exactly as if they were separate files. Two wide,
    because Atkinson's farthest tap reaches two pixels right.

    Revert: let barrier pixels take part like any other (receive error and
    pass it on). Error then leaks through the hole into the right half."""
    height, width, gap = 12, 20, 8
    rgb = np.full((height, width, 3), 90, dtype=np.uint8)
    fixed = np.zeros((height, width), dtype=bool)
    fixed[:, gap : gap + 2] = True
    candidates = np.array([[0, 0, 0], [255, 255, 255]])

    whole = diffuse(rgb, fixed, candidates, kernel, 100)
    left = diffuse(
        rgb[:, :gap], np.zeros((height, gap), dtype=bool), candidates, kernel, 100
    )
    right = diffuse(
        rgb[:, gap + 2 :],
        np.zeros((height, width - gap - 2), dtype=bool),
        candidates,
        kernel,
        100,
    )

    assert (whole[:, gap : gap + 2] == -1).all()
    np.testing.assert_array_equal(whole[:, :gap], left)
    np.testing.assert_array_equal(whole[:, gap + 2 :], right)


def test_an_accumulated_error_of_exactly_half_rounds_up():
    """Hand-computed, one row, Floyd-Steinberg (only the 7/16 tap stays on
    the row). Pixel 0 wants 24 and gets 0, so pixel 1 is owed 7 * 24 / 16 =
    10.5. Half up makes 40 into 51, nearer 100 than 0; any other rounding
    makes it 50, a tie that goes to the first candidate, 0. Pixel 2 then
    wants 60 - 21 = 39 (a -21.4375 share of pixel 1's -49), so 0."""
    rgb = np.array([[[24] * 3, [40] * 3, [60] * 3]], dtype=np.uint8)
    candidates = np.array([[0, 0, 0], [100, 100, 100]])

    got = diffuse(rgb, np.zeros((1, 3), bool), candidates, FLOYD_STEINBERG, 100)

    np.testing.assert_array_equal(got, [[0, 1, 0]])


def test_a_saturated_pixel_passes_no_error_on():
    """Pixel 0 wants 127, gets black, and owes pixel 1 56. Pixel 1 is already
    white, so it wants 311, clamped to 255: white, with nothing left over.
    Pixel 2 then wants its own 120 and stays black.

    Revert: take the error from the unclamped 311. Pixel 1 passes on 56, and
    pixel 2 is pushed to 145, which lands on white."""
    rgb = np.array([[[127] * 3, [255] * 3, [120] * 3]], dtype=np.uint8)
    candidates = np.array([[0, 0, 0], [255, 255, 255]])

    got = diffuse(rgb, np.zeros((1, 3), bool), candidates, FLOYD_STEINBERG, 100)

    np.testing.assert_array_equal(got, [[0, 1, 0]])


def test_a_tie_between_duplicate_colours_takes_the_first_like_nearest_indices():
    """Revert: pick by `argmax` of the negated distance over the candidates
    reversed. The later duplicate wins, disagreeing with `nearest_indices`."""
    candidates = np.array([[10, 10, 10], [50, 50, 50], [50, 50, 50], [90, 90, 90]])
    rgb = np.full((4, 5, 3), 50, dtype=np.uint8)
    entries = np.full((4, 4), 255, dtype=np.uint8)
    entries[:, :3] = candidates
    expected = Palette(entries=entries).nearest_indices(rgb)

    got = diffuse(rgb, np.zeros((4, 5), bool), candidates, FLOYD_STEINBERG, 100)

    assert (got == 1).all()
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("kernel", KERNELS, ids=lambda k: k.name)
def test_amount_zero_is_the_plain_nearest_colour(kernel):
    """Revert: use a constant 100 in place of the amount. Error then flows
    and pixels move off their nearest colour."""
    rgb, _fixed, candidates = _random_case(seed=9, height=16, width=16)
    entries = np.full((len(candidates), 4), 255, dtype=np.uint8)
    entries[:, :3] = candidates
    expected = Palette(entries=entries).nearest_indices(rgb)

    got = diffuse(rgb, np.zeros((16, 16), bool), candidates, kernel, 0)

    np.testing.assert_array_equal(got, expected)


def test_every_barrier_comes_back_as_minus_one():
    rgb, fixed, candidates = _random_case(seed=2, height=10, width=10, holes=0.3)
    got = diffuse(rgb, fixed, candidates, ATKINSON, 100)
    np.testing.assert_array_equal(got == -1, fixed)


def test_a_cancel_propagates_out_of_diffuse():
    rgb, fixed, candidates = _random_case(seed=1, height=8, width=8)
    progress = CancelAfter(3)
    with pytest.raises(Cancelled):
        diffuse(rgb, fixed, candidates, FLOYD_STEINBERG, 100, progress=progress)
    assert len(progress.calls) == 3


def test_progress_is_monotonic_and_ends_at_the_total():
    rgb, fixed, candidates = _random_case(seed=1, height=8, width=11)
    progress = RecordingProgress()

    diffuse(
        rgb, fixed, candidates, FLOYD_STEINBERG, 100,
        progress=progress, progress_offset=5, progress_total=5 + 11 + 2 * 7,
    )

    done = [call[0] for call in progress.calls]
    assert done == sorted(done)
    assert done[0] == 6
    assert done[-1] == progress.calls[-1][1] == 5 + 11 + 2 * 7
    assert error_diffusion.step_count(8, 11, FLOYD_STEINBERG) == 11 + 2 * 7


def test_eligible_indices_refuses_when_nothing_is_left():
    entries = np.array([[1, 2, 3, 255], [4, 5, 6, 0]], dtype=np.uint8)
    palette = Palette(entries=entries, trns_length=2)
    assert palette.eligible_indices().tolist() == [0]
    assert palette.eligible_indices(exclude_transparent=False).tolist() == [0, 1]
    with pytest.raises(ValueError, match="no palette entry is eligible"):
        palette.eligible_indices(exclude=[0])
