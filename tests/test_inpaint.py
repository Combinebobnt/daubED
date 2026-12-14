"""`daubed.core.inpaint`: greedy exemplar fill over plain arrays.

The indexed tests drive `indexed_scoring` and `inpaint` with an explicit
`source` mask, which is what lets each one offer the fill exactly two kinds of
candidate patch: the one a correct metric must pick, and the one a broken
metric would. Every fixture puts the transparent index at 5, never 0, so a
blank `np.zeros` hole can never pass for transparency by accident.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.lib.stride_tricks import sliding_window_view

from daubed.core.geometry import Rect
from daubed.core.inpaint import (
    DEFAULT_PATCH_SIZE,
    SEARCH_RADIUS_RANGE,
    SEED_STRIDE,
    NoSourcePatch,
    _best_candidate,
    _Target,
    indexed_scoring,
    inpaint,
)
from daubed.core.palette import Palette
from daubed.core.progress import (
    CancelAfter,
    Cancelled,
    CancelToken,
    RecordingProgress,
    cancel_scope,
)
from daubed.core.rasterise import erode_mask_square, polygon_mask
from daubed.ops.morphology import nearest_opaque_fill

TRANSPARENT = 5


def _palette(overrides: dict[int, tuple[int, int, int, int]]) -> Palette:
    """Eight distinct opaque greys, index 5 transparent, plus `overrides`."""
    entries = np.array([(30 * i, 30 * i, 30 * i, 255) for i in range(8)], dtype=np.uint8)
    entries[TRANSPARENT] = (90, 60, 30, 0)
    for index, rgba in overrides.items():
        entries[index] = rgba
    return Palette(entries=entries)


def _periodic_texture(height: int, width: int) -> np.ndarray:
    """Twelve distinct colours tiling with period 3 down and 4 across, so any
    one known pixel pins which phase a patch is in."""
    yy, xx = np.mgrid[0:height, 0:width]
    phase = (yy % 3) * 4 + (xx % 4)
    pixels = np.empty((height, width, 4), dtype=np.uint8)
    pixels[:, :, 0] = phase * 20
    pixels[:, :, 1] = 255 - phase * 15
    pixels[:, :, 2] = (phase * 97) % 256
    pixels[:, :, 3] = 255
    return pixels


def _ring_fixture(ring_index: int, first_index: int, second_index: int):
    """A hole ringed by `ring_index`, and two source-only blocks elsewhere.

    The ring is 4 pixels wide, so every target window the fill scores sees only
    ring pixels and pixels it has filled itself. Neither ring nor hole is in
    `source`, and the two blocks are 2 pixels apart, so every candidate patch
    is solid `first_index` or solid `second_index`, with `first_index` first
    in raster order.
    """
    indices = np.full((24, 48), 0, dtype=np.uint8)
    indices[2:18, 2:18] = ring_index
    hole = np.zeros(indices.shape, dtype=bool)
    hole[6:14, 6:14] = True
    indices[hole] = 0
    indices[2:22, 22:33] = first_index
    indices[2:22, 35:46] = second_index
    source = np.zeros(indices.shape, dtype=bool)
    source[2:22, 22:33] = True
    source[2:22, 35:46] = True
    return indices[:, :, None].copy(), hole, source


# ---------------------------------------------------------------------------
# Reconstruction


def test_a_periodic_texture_is_reconstructed_pixel_exact():
    original = _periodic_texture(40, 40)
    hole = np.zeros((40, 40), dtype=bool)
    hole[14:23, 12:20] = True
    work = original.copy()
    work[hole] = 0

    # The fixture has to defeat a nearest-pixel copy, or it proves nothing.
    nearest = nearest_opaque_fill(work, ~hole, width=19, height=19)
    assert not np.array_equal(nearest, original)

    filled = inpaint(work, hole, ~hole, patch_size=7, search_radius=64)
    assert filled == int(hole.sum())
    assert np.array_equal(work, original)


# ---------------------------------------------------------------------------
# The indexed scoring mapping


def test_an_indexed_fill_writes_only_indices_the_source_already_uses():
    palette = _palette({})
    indices = (np.add.outer(np.arange(32), np.arange(32)) % 3 + 1).astype(np.uint8)
    indices[:, :4] = TRANSPARENT
    indices = indices[:, :, None].copy()
    hole = np.zeros((32, 32), dtype=bool)
    hole[10:18, 2:16] = True
    source_values = set(np.unique(indices[~hole]).tolist())
    assert 0 not in source_values, "index 0 must be foreign to the source"
    indices[hole] = 0
    before = Palette(entries=palette.entries.copy())

    scoring = indexed_scoring(indices, palette)
    inpaint(indices, hole, ~hole, scoring=scoring, patch_size=5, search_radius=32)

    assert set(np.unique(indices[hole]).tolist()) <= source_values
    assert palette == before


def test_every_alpha_zero_index_scores_as_absent_not_just_the_lowest():
    palette = _palette({6: (200, 200, 200, 0)})
    assert palette.transparent_index == TRANSPARENT
    scoring = indexed_scoring(np.array([[TRANSPARENT, 6, 1]], dtype=np.uint8), palette)
    assert np.array_equal(scoring[0, 0], scoring[0, 1])
    assert scoring[0, 1, 3] == 0
    assert scoring[0, 2, 3] == 255


def test_a_second_transparent_index_is_filled_as_transparency():
    """Ringed by index 6, the second alpha-0 entry. Read as opaque, 6 would
    match the near-identical opaque block and copy it into the hole."""
    palette = _palette({6: (200, 200, 200, 0), 1: (201, 200, 200, 255)})
    indices, hole, source = _ring_fixture(6, TRANSPARENT, 1)

    inpaint(indices, hole, source, scoring=indexed_scoring(indices, palette), patch_size=7)

    assert not palette.opaque_lut[indices[hole, 0]].any()


def test_an_opaque_index_duplicating_the_transparent_rgb_is_not_matched_by_it():
    """Ringed by opaque index 2 whose RGB equals the transparent index's, with
    the transparent block first in raster order: without alpha in the metric
    the two blocks tie and the tie-break copies transparency into the hole."""
    palette = _palette({TRANSPARENT: (0, 0, 0, 0), 2: (0, 0, 0, 255)})
    indices, hole, source = _ring_fixture(2, TRANSPARENT, 2)

    inpaint(indices, hole, source, scoring=indexed_scoring(indices, palette), patch_size=7)

    assert palette.opaque_lut[indices[hole, 0]].all()


# ---------------------------------------------------------------------------
# Containment


def test_nothing_outside_a_ragged_hole_changes():
    rng = np.random.default_rng(20260921)
    original = rng.integers(0, 256, size=(48, 48, 4), dtype=np.uint8)
    star = [
        (24, 4),
        (29, 18),
        (44, 20),
        (32, 29),
        (37, 44),
        (24, 35),
        (11, 44),
        (16, 29),
        (4, 20),
        (19, 18),
    ]
    hole = polygon_mask(star, Rect(0, 0, 48, 48))
    hole[40:, 0:6] = True  # a second piece, touching the canvas edge
    work = original.copy()

    inpaint(work, hole, ~hole, patch_size=5, search_radius=48)

    assert np.array_equal(work[~hole], original[~hole])
    assert not np.array_equal(work[hole], original[hole]), "noise should not refill exactly"


def test_the_callers_hole_mask_is_not_modified():
    pixels = _periodic_texture(24, 24)
    hole = np.zeros((24, 24), dtype=bool)
    hole[8:12, 8:12] = True
    kept = hole.copy()
    inpaint(pixels, hole, ~hole)
    assert np.array_equal(hole, kept)


# ---------------------------------------------------------------------------
# Determinism and the chunked scan


def test_chunking_does_not_change_the_result():
    rng = np.random.default_rng(7)
    original = (rng.integers(0, 4, size=(40, 40, 4)) * 60).astype(np.uint8)
    hole = np.zeros((40, 40), dtype=bool)
    hole[12:22, 15:27] = True
    results = []
    for chunk_rows in (1, 37, None, 10**9):
        work = original.copy()
        inpaint(work, hole, ~hole, patch_size=5, search_radius=40, chunk_rows=chunk_rows)
        results.append(work)
    for other in results[1:]:
        assert np.array_equal(results[0], other)


def test_a_tie_is_broken_toward_the_first_candidate_in_raster_order():
    """Two sources that match the ring equally; the one first in raster order
    is copied however the scan is chunked."""
    palette = _palette({3: (60, 60, 60, 255), 4: (60, 60, 60, 255)})
    for chunk_rows in (1, None):
        indices, hole, source = _ring_fixture(2, 3, 4)
        scoring = indexed_scoring(indices, palette)
        inpaint(indices, hole, source, scoring=scoring, patch_size=7, chunk_rows=chunk_rows)
        assert (indices[hole, 0] == 3).all()


# ---------------------------------------------------------------------------
# Variation and seed


def _tied_fill(variation: int, seed: int, chunk_rows: int | None = None) -> np.ndarray:
    """The ring fixture with its two source blocks scoring identically."""
    palette = _palette({3: (60, 60, 60, 255), 4: (60, 60, 60, 255)})
    indices, hole, source = _ring_fixture(2, 3, 4)
    scoring = indexed_scoring(indices, palette)
    inpaint(
        indices,
        hole,
        source,
        scoring=scoring,
        patch_size=7,
        chunk_rows=chunk_rows,
        variation=variation,
        seed=seed,
    )
    return indices[hole, 0]


def test_variation_zero_ignores_the_seed():
    for seed in (1, 2, 3):
        assert (_tied_fill(0, seed) == 3).all()


def test_a_varied_fill_depends_on_the_seed_and_only_on_it():
    fills = [_tied_fill(50, seed) for seed in range(1, 6)]
    assert all(set(np.unique(fill)) <= {3, 4} for fill in fills)
    assert any(not np.array_equal(fills[0], other) for other in fills[1:])
    assert np.array_equal(fills[0], _tied_fill(50, 1))


def test_chunking_does_not_change_a_varied_fill():
    base = _tied_fill(50, 7)
    for chunk_rows in (1, 37, 10**9):
        assert np.array_equal(base, _tied_fill(50, 7, chunk_rows))


def test_variation_admits_a_worse_patch_only_within_its_percentage():
    """Ring is grey 60. Block 3 is 64 and block 4 is 65, so per known pixel 4
    scores 75 against 3's 48: 56% worse, admitted at 60% and not at 40%."""

    def fill(variation: int, seed: int) -> np.ndarray:
        palette = _palette({3: (64, 64, 64, 255), 4: (65, 65, 65, 255)})
        indices, hole, source = _ring_fixture(2, 3, 4)
        scoring = indexed_scoring(indices, palette)
        inpaint(
            indices, hole, source, scoring=scoring, patch_size=7, variation=variation, seed=seed
        )
        return indices[hole, 0]

    for seed in range(1, 6):
        assert (fill(40, seed) == 3).all()
    assert any((fill(60, seed) == 4).any() for seed in range(1, 6))


def test_an_exact_match_keeps_a_varied_fill_exact():
    """With an exact match available only exact matches qualify, so the
    periodic texture still comes back pixel-exact at full variation."""
    original = _periodic_texture(40, 40)
    hole = np.zeros((40, 40), dtype=bool)
    hole[14:23, 12:20] = True
    for seed in (1, 2, 3):
        work = original.copy()
        work[hole] = 0
        inpaint(work, hole, ~hole, patch_size=7, variation=100, seed=seed)
        assert np.array_equal(work, original)


def test_variation_out_of_range_is_refused():
    pixels = np.zeros((16, 16, 4), dtype=np.uint8)
    hole = np.zeros((16, 16), dtype=bool)
    hole[6:9, 6:9] = True
    with pytest.raises(ValueError):
        inpaint(pixels, hole, ~hole, variation=101)


# ---------------------------------------------------------------------------
# Progress and cancellation


def test_progress_reports_every_step_up_to_the_total():
    pixels = _periodic_texture(32, 32)
    hole = np.zeros((32, 32), dtype=bool)
    hole[10:20, 10:20] = True
    progress = RecordingProgress()
    inpaint(pixels, hole, ~hole, progress=progress)
    done = [call[0] for call in progress.calls]
    assert len(done) > 1
    assert done == sorted(done)
    assert done[-1] == 100
    assert all(call[1] == 100 for call in progress.calls)


def test_cancelled_propagates_out_of_the_fill():
    pixels = _periodic_texture(32, 32)
    hole = np.zeros((32, 32), dtype=bool)
    hole[10:20, 10:20] = True
    progress = CancelAfter(3)
    with pytest.raises(Cancelled):
        inpaint(pixels, hole, ~hole, progress=progress)
    assert len(progress.calls) == 3
    assert progress.calls[-1][0] < 100


# Control: reverted by dropping both `poll()` calls from `_best_candidate`
# (the seeding pass's and the scan's); nothing is checked until a whole step
# lands, and every test below but the one-chunk one goes red. Dropping either
# alone turns `test_both_candidate_passes_poll_between_their_chunks` red.


def _one_row_chunks():
    """A fill whose every candidate search spans many chunks: one candidate per
    pass is one row of the search window per chunk."""
    pixels = _periodic_texture(32, 32)
    hole = np.zeros((32, 32), dtype=bool)
    hole[10:20, 10:20] = True
    return pixels, hole


def test_a_cancel_is_seen_inside_the_first_candidate_search():
    pixels, hole = _one_row_chunks()
    before = pixels.copy()
    progress = CancelAfter(1)
    with pytest.raises(Cancelled):
        inpaint(pixels, hole, ~hole, progress=progress, chunk_rows=1)
    # Reported with nothing filled yet: the first step never finished.
    assert progress.calls == [(0, 100, "")]
    assert np.array_equal(pixels, before)


class _CancelOnCheck(CancelToken):
    """Set from its `n`th check on (1-based), as if a preview went stale then."""

    def __init__(self, n: int) -> None:
        super().__init__()
        self.n = n
        self.checks = 0

    def check(self) -> None:
        self.checks += 1
        if self.checks >= self.n:
            self.cancel()
        super().check()


def test_a_stale_preview_is_seen_inside_the_first_candidate_search():
    pixels, hole = _one_row_chunks()
    before = pixels.copy()
    progress = RecordingProgress()
    # The first check is the one before the step; the second is mid-search.
    with cancel_scope(_CancelOnCheck(2)), pytest.raises(Cancelled):
        inpaint(pixels, hole, ~hole, progress=progress, chunk_rows=1)
    assert progress.calls == []
    assert np.array_equal(pixels, before)


def test_a_search_in_one_chunk_reports_once_per_step():
    pixels, hole = _one_row_chunks()
    progress = RecordingProgress()
    inpaint(pixels, hole, ~hole, progress=progress)
    done = [call[0] for call in progress.calls]
    assert done == sorted(set(done))


def test_a_search_over_many_chunks_repeats_a_step_but_never_goes_back():
    pixels, hole = _one_row_chunks()
    progress = RecordingProgress()
    inpaint(pixels, hole, ~hole, progress=progress, chunk_rows=1)
    done = [call[0] for call in progress.calls]
    assert len(done) > len(set(done))
    assert done == sorted(done)
    assert done[-1] == 100


@pytest.mark.parametrize("chunk_rows", [5, 10**9])
def test_both_candidate_passes_poll_between_their_chunks(chunk_rows):
    """The seeding pass chunks by candidate and the scan by window row, and each
    polls before every chunk but its own first."""
    pixels, hole = _one_row_chunks()
    half = DEFAULT_PATCH_SIZE // 2
    h, w = hole.shape
    valid = erode_mask_square(~hole, half)[half : h - half, half : w - half]
    view = sliding_window_view(pixels, (DEFAULT_PATCH_SIZE, DEFAULT_PATCH_SIZE), axis=(0, 1))
    target = _Target(pixels, hole, 9, 15, half)
    polls = []
    bounds = (0, valid.shape[0], 0, valid.shape[1])
    _best_candidate(
        view, valid, target, None, chunk_rows, valid_bounds=bounds, poll=lambda: polls.append(1)
    )
    seeds = np.flatnonzero(valid)[::SEED_STRIDE].size
    seed_chunks = -(-seeds // chunk_rows)
    scan_chunks = -(-valid.shape[0] // max(1, chunk_rows // valid.shape[1]))
    assert len(polls) == (seed_chunks - 1) + (scan_chunks - 1)
    if chunk_rows == 5:
        assert seed_chunks > 1 and scan_chunks > 1


# ---------------------------------------------------------------------------
# Refusals


def test_no_hole_is_a_no_op():
    pixels = _periodic_texture(16, 16)
    kept = pixels.copy()
    hole = np.zeros((16, 16), dtype=bool)
    assert inpaint(pixels, hole, ~hole) == 0
    assert np.array_equal(pixels, kept)


def test_no_usable_source_patch_is_refused():
    pixels = _periodic_texture(16, 16)
    hole = np.zeros((16, 16), dtype=bool)
    hole[6:9, 6:9] = True
    source = np.zeros((16, 16), dtype=bool)
    source[0:3, :] = True  # three rows cannot hold a 7x7 patch
    with pytest.raises(NoSourcePatch):
        inpaint(pixels, hole, source, patch_size=7)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"patch_size": 4},
        {"patch_size": 1},
        {"patch_size": 17},
        {"search_radius": 0},
        {"search_radius": SEARCH_RADIUS_RANGE[1] + 1},
        {"chunk_rows": 0},
        {"sample": np.zeros((16, 15), dtype=bool)},
        {"sample": np.zeros((16, 16), dtype=np.uint8)},
        {"order": "sideways"},
        {"axis": "z"},
    ],
)
def test_out_of_range_arguments_are_refused(kwargs):
    pixels = _periodic_texture(16, 16)
    hole = np.zeros((16, 16), dtype=bool)
    hole[6:9, 6:9] = True
    with pytest.raises(ValueError):
        inpaint(pixels, hole, ~hole, **kwargs)


# ---------------------------------------------------------------------------
# Sample region, unwindowed search and fill order


def test_a_sample_mask_restricts_where_patches_come_from():
    """The tied ring: by default the first block wins, so a sample over the
    second block alone is what makes the fill copy from it."""
    palette = _palette({3: (60, 60, 60, 255), 4: (60, 60, 60, 255)})
    for sample_cols in (slice(35, 46), slice(40, 41)):
        indices, hole, source = _ring_fixture(2, 3, 4)
        sample = np.zeros(hole.shape, dtype=bool)
        sample[2:22, sample_cols] = True
        scoring = indexed_scoring(indices, palette)
        inpaint(indices, hole, source, scoring=scoring, patch_size=7, sample=sample)
        # A one-column sample is thinner than a patch and still offers candidates.
        assert (indices[hole, 0] == 4).all(), sample_cols


def test_a_sample_reaches_exactly_half_a_patch_past_itself():
    """The ring's blocks hold patch centres at columns 25..29 and 38..42. A
    sample column at 34 is four from both, one too far at patch size 7; at 35
    it is three from the second block's first centre."""
    palette = _palette({3: (60, 60, 60, 255), 4: (60, 60, 60, 255)})
    for column, expected in ((34, None), (35, 4)):
        indices, hole, source = _ring_fixture(2, 3, 4)
        sample = np.zeros(hole.shape, dtype=bool)
        sample[2:22, column] = True
        scoring = indexed_scoring(indices, palette)
        if expected is None:
            with pytest.raises(NoSourcePatch):
                inpaint(indices, hole, source, scoring=scoring, patch_size=7, sample=sample)
        else:
            inpaint(indices, hole, source, scoring=scoring, patch_size=7, sample=sample)
            assert (indices[hole, 0] == expected).all()


@pytest.mark.parametrize("variation", [0, 30])
def test_an_unwindowed_search_equals_a_radius_covering_the_canvas(variation):
    rng = np.random.default_rng(11)
    original = (rng.integers(0, 4, size=(40, 40, 4)) * 60).astype(np.uint8)
    hole = np.zeros((40, 40), dtype=bool)
    hole[12:22, 15:27] = True
    results = []
    for radius in (None, 40):
        work = original.copy()
        inpaint(work, hole, ~hole, patch_size=5, search_radius=radius, variation=variation, seed=3)
        results.append(work)
    assert np.array_equal(results[0], results[1])


class _FillSteps:
    """A progress that records, per hole pixel, the step that filled it, by
    watching the caller's working array leave a sentinel value."""

    def __init__(self, work: np.ndarray, hole: np.ndarray, sentinel: int):
        self.work, self.sentinel = work, sentinel
        self.step = np.where(hole, -1, 0)
        self.count = 0

    def report(self, done, total, note=""):
        self.count += 1
        newly = (self.step < 0) & (self.work[:, :, 0] != self.sentinel)
        self.step[newly] = self.count


SENTINEL = 250


def _ordered_fill(order: str, axis: str | None, hole_rect: Rect, seed: int = 0):
    rng = np.random.default_rng(5)
    work = (rng.integers(0, 4, size=(48, 48, 4)) * 60).astype(np.uint8)
    work[:, :, 3] = 255
    hole = np.zeros((48, 48), dtype=bool)
    hole[hole_rect.slices()] = True
    work[hole] = SENTINEL
    steps = _FillSteps(work, hole, SENTINEL)
    inpaint(work, hole, ~hole, patch_size=5, progress=steps, order=order, axis=axis, seed=seed)
    assert (steps.step[hole] > 0).all()
    return work, steps.step


def test_inwards_along_an_axis_fills_the_outer_columns_before_the_centre():
    hole_rect = Rect(10, 20, 28, 6)
    _, step = _ordered_fill("inwards", "x", hole_rect)
    band = step[hole_rect.slices()]
    centre = band[:, 13:15].min()
    assert band[:, 0].max() < centre
    assert band[:, -1].max() < centre


def test_inwards_down_an_axis_fills_the_outer_rows_before_the_centre():
    hole_rect = Rect(20, 10, 6, 28)
    _, step = _ordered_fill("inwards", "y", hole_rect)
    band = step[hole_rect.slices()]
    centre = band[13:15, :].min()
    assert band[0, :].max() < centre
    assert band[-1, :].max() < centre


def test_outwards_reaches_the_hole_centre_before_its_corners():
    hole_rect = Rect(14, 14, 20, 20)
    _, step = _ordered_fill("outwards", None, hole_rect)
    band = step[hole_rect.slices()]
    corners = [band[0, 0], band[0, -1], band[-1, 0], band[-1, -1]]
    assert band[9:11, 9:11].max() < min(corners)


def test_a_random_order_is_reproducible_per_seed_and_differs_between_seeds():
    hole_rect = Rect(14, 14, 16, 16)
    first, first_steps = _ordered_fill("random", None, hole_rect, seed=1)
    again, again_steps = _ordered_fill("random", None, hole_rect, seed=1)
    other, other_steps = _ordered_fill("random", None, hole_rect, seed=2)
    assert np.array_equal(first, again) and np.array_equal(first_steps, again_steps)
    assert not np.array_equal(first_steps, other_steps)


def test_a_random_order_keeps_its_own_generator_under_variation():
    """Were the order to share `variation`'s generator, each varied pick would
    shift by the order's draws: pinned against the generator kept apart."""
    rng = np.random.default_rng(5)
    original = (rng.integers(0, 4, size=(40, 40, 4)) * 60).astype(np.uint8)
    hole = np.zeros((40, 40), dtype=bool)
    hole[12:24, 14:26] = True
    results = []
    for _ in range(2):
        work = original.copy()
        inpaint(work, hole, ~hole, patch_size=5, order="random", variation=30, seed=9)
        results.append(work)
    assert np.array_equal(results[0], results[1])
    pinned = np.load(Path(__file__).parent / "fixtures" / "inpaint_random_order_v30.npy")
    np.testing.assert_array_equal(results[0], pinned)


# ---------------------------------------------------------------------------
# The memory ceiling

#: Peak RSS of the whole child process, interpreter and fixture included.
#: Measured at 89 MB chunked; the same fill scored in one pass peaked at 882 MB.
PEAK_RSS_CEILING_MB = 300

_MEMORY_CHILD = r"""
import json, resource, sys
cap = 3 * 1024 ** 3
resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
sys.path.insert(0, sys.argv[1])
import numpy as np
from daubed.core.inpaint import SEARCH_RADIUS_RANGE, inpaint

n = 2048
ramp = np.arange(n, dtype=np.uint16)
pixels = np.empty((n, n, 4), dtype=np.uint8)
pixels[:, :, 0] = (ramp * 255 // (n - 1)).astype(np.uint8)[None, :]
pixels[:, :, 1] = (ramp * 255 // (n - 1)).astype(np.uint8)[:, None]
pixels[:, :, 2] = 128
pixels[:, :, 3] = 255
hole = np.zeros((n, n), dtype=bool)
hole[1023:1026, 1023:1026] = True
inpaint(pixels, hole, ~hole, patch_size=int(sys.argv[2]), search_radius=SEARCH_RADIUS_RANGE[1])
# VmHWM, not ru_maxrss: Linux carries a forked child's ru_maxrss over from the
# parent, so a big pytest process would inflate the reading. VmHWM resets on exec.
with open("/proc/self/status") as status:
    kb = next(int(line.split()[1]) for line in status if line.startswith("VmHWM:"))
print(json.dumps({"peak_mb": kb / 1024}))
"""


@pytest.mark.skipif(sys.platform != "linux", reason="reads the peak RSS from /proc")
def test_a_2048_fill_at_the_maximum_search_radius_stays_under_the_rss_ceiling():
    """Run capped in a child, so a regression that scores the whole window in
    one pass fails here instead of taking the machine down."""
    root = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    result = subprocess.run(
        [sys.executable, "-c", _MEMORY_CHILD, root, str(DEFAULT_PATCH_SIZE)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    peak = json.loads(result.stdout.strip().splitlines()[-1])["peak_mb"]
    assert peak < PEAK_RSS_CEILING_MB, f"peak RSS {peak:.0f} MB"
