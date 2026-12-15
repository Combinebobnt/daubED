"""The matrix scan in `daubed.core.inpaint` picks exactly what scoring everything does.

A band fill (`search_radius` None) whose candidate matrices fit the budget
scores every candidate by float32 matrix-vector products. Each case fills once
that way, with the pruned scan replaced by one that fails if reached, and once
through `tests/inpaint_reference.py`'s exhaustive scan with the budget at 0,
and the two outputs must be identical. Few grey levels make ties common, a
nonzero variation needs the whole near-best set in raster order, and patch
sizes 3 to 15 take one to four column groups per product.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

import daubed.core.inpaint as inpaint_module
from daubed.core.geometry import Rect
from daubed.core.inpaint import MATRIX_GROUP, NoSourcePatch, inpaint, source_candidates
from daubed.core.progress import Cancelled, CancelToken, RecordingProgress, cancel_scope
from daubed.ops.smart_fill import (
    SAMPLE_AROUND,
    SAMPLE_SIDES,
    SAMPLE_TOP_BOTTOM,
    sample_band,
)
from tests.inpaint_fixtures import CENTRE, EDGE, SIZE
from tests.inpaint_fixtures import fill_fixture as _fixture
from tests.inpaint_fixtures import hole_mask as _hole
from tests.inpaint_reference import exhaustive_best_candidate

SHIPPED = inpaint_module._best_candidate
MIN_PATCHES = inpaint_module.MATRIX_MIN_PATCHES
AXIS = {SAMPLE_AROUND: None, SAMPLE_SIDES: "x", SAMPLE_TOP_BOTTOM: "y"}


def _unreachable(*args, **kwargs):
    raise AssertionError("a band fill within the budget reached the pruned scan")


def _fill(monkeypatch, scan, pixels, hole, **kwargs):
    """The working array and the refusal message, if any."""
    monkeypatch.setattr(inpaint_module, "_best_candidate", scan)
    work = pixels.copy()
    scoring = kwargs.pop("scoring", None)
    if scoring is not None:
        scoring = scoring.copy()
    try:
        inpaint(work, hole, ~hole, scoring=scoring, search_radius=None, **kwargs)
    except NoSourcePatch as refusal:
        return work, str(refusal)
    return work, None


def _matches_the_oracle(monkeypatch, pixels, hole, **kwargs) -> bool:
    fast = _fill(monkeypatch, _unreachable, pixels, hole, **dict(kwargs))
    slow = _fill(monkeypatch, exhaustive_best_candidate, pixels, hole, matrix_bytes=0, **kwargs)
    assert slow[1] is None, slow[1]
    return fast[1] == slow[1] and np.array_equal(fast[0], slow[0])


@pytest.fixture(autouse=True)
def _any_hole_builds(monkeypatch):
    """The fixtures' holes are smaller than the build's floor at the larger
    patch sizes; the floor has its own test below."""
    monkeypatch.setattr(inpaint_module, "MATRIX_MIN_PATCHES", 0)


def _band_kwargs(hole: np.ndarray, rect: Rect, sample_from: str) -> dict:
    return {"sample": sample_band(hole, rect, 9, sample_from), "axis": AXIS[sample_from]}


def test_the_matrix_scan_equals_the_exhaustive_one_over_the_fixture_grid(monkeypatch):
    failures = []
    for kind, sample_from, order, variation, patch in itertools.product(
        ("rgba", "indexed", "one channel"),
        (SAMPLE_AROUND, SAMPLE_SIDES, SAMPLE_TOP_BOTTOM),
        ("inwards", "outwards", "random"),
        (0, 30),
        (3, 7, 9, 15),
    ):
        pixels, hole, extra = _fixture(kind, variation + patch, CENTRE)
        kwargs = dict(extra, **_band_kwargs(hole, CENTRE, sample_from))
        if not _matches_the_oracle(
            monkeypatch, pixels, hole, patch_size=patch, variation=variation, order=order,
            seed=4, **kwargs,
        ):
            failures.append((kind, sample_from, order, variation, patch))
    assert not failures, failures


@pytest.mark.parametrize("patch", [7, 15])
def test_a_hole_on_the_canvas_edge_equals_the_exhaustive_scan(monkeypatch, patch):
    """Targets along the left edge are clipped: their off-canvas positions are
    neither scored nor written."""
    failures = []
    for kind, sample_from, variation in itertools.product(
        ("rgba", "indexed"), (SAMPLE_AROUND, SAMPLE_SIDES, SAMPLE_TOP_BOTTOM), (0, 30)
    ):
        pixels, hole, extra = _fixture(kind, variation + 1, EDGE)
        kwargs = dict(extra, **_band_kwargs(hole, EDGE, sample_from))
        if not _matches_the_oracle(
            monkeypatch, pixels, hole, patch_size=patch, variation=variation, seed=2, **kwargs
        ):
            failures.append((kind, sample_from, variation))
    assert not failures, failures


@pytest.mark.parametrize("variation", [0, 30])
def test_a_tie_among_every_candidate_is_decided_as_by_the_exhaustive_scan(monkeypatch, variation):
    """Scoring is all zeros, so every candidate ties at every step and only the
    raster order (or, varied, the seed's pick from it) decides what is copied."""
    rng = np.random.default_rng(9)
    pixels = rng.integers(0, 256, size=(SIZE, SIZE, 4), dtype=np.uint8)
    hole = _hole(CENTRE)
    scoring = np.zeros_like(pixels)
    for seed in (1, 2, 3):
        assert _matches_the_oracle(
            monkeypatch, pixels, hole, scoring=scoring, patch_size=5, variation=variation,
            seed=seed, **_band_kwargs(hole, CENTRE, SAMPLE_AROUND),
        ), seed


@pytest.mark.parametrize("sample_from", [SAMPLE_AROUND, SAMPLE_SIDES])
@pytest.mark.parametrize("variation", [0, 30])
def test_a_budget_of_zero_gives_the_same_fill_through_the_pruned_scan(
    monkeypatch, sample_from, variation
):
    pixels, hole, extra = _fixture("rgba", 5, CENTRE)
    kwargs = dict(extra, **_band_kwargs(hole, CENTRE, sample_from))
    matrix = _fill(monkeypatch, _unreachable, pixels, hole, variation=variation, seed=3, **kwargs)
    pruned = _fill(
        monkeypatch, SHIPPED, pixels, hole, variation=variation, seed=3, matrix_bytes=0, **kwargs
    )
    assert matrix[1] is None and pruned[1] is None
    assert np.array_equal(matrix[0], pruned[0])


def test_a_fill_over_the_budget_never_builds_the_matrix(monkeypatch):
    built = []

    class Recording(inpaint_module._CandidateMatrix):
        def __init__(self, *args):
            built.append(1)
            super().__init__(*args)

    monkeypatch.setattr(inpaint_module, "_CandidateMatrix", Recording)
    pixels, hole, _extra = _fixture("rgba", 1, CENTRE)
    sample = sample_band(hole, CENTRE, 9, SAMPLE_AROUND)
    count = int(source_candidates(hole, ~hole, sample, 7).sum())
    needed = Recording.nbytes(count, 7, 4)
    inpaint(pixels.copy(), hole, ~hole, search_radius=None, sample=sample, matrix_bytes=needed - 1)
    assert built == []
    # The boundary: exactly the budget builds it.
    inpaint(pixels.copy(), hole, ~hole, search_radius=None, sample=sample, matrix_bytes=needed)
    assert built == [1]


def test_a_hole_under_the_floor_never_builds_the_matrix(monkeypatch):
    """A scratch of a few steps under a wide band scans faster than it builds."""
    built = []

    class Recording(inpaint_module._CandidateMatrix):
        def __init__(self, *args):
            built.append(1)
            super().__init__(*args)

    monkeypatch.setattr(inpaint_module, "_CandidateMatrix", Recording)
    monkeypatch.setattr(inpaint_module, "MATRIX_MIN_PATCHES", MIN_PATCHES)
    floor = MIN_PATCHES * 3 * 3
    pixels, _hole_unused, _extra = _fixture("rgba", 1, CENTRE)
    for width, expected in ((floor - 1, []), (floor, [1])):
        built.clear()
        rect = Rect(5, 20, width, 1)
        hole = _hole(rect)
        sample = sample_band(hole, rect, 9, SAMPLE_AROUND)
        inpaint(pixels.copy(), hole, ~hole, search_radius=None, sample=sample, patch_size=3)
        assert built == expected, width


def test_a_windowed_fill_never_builds_the_matrix(monkeypatch):
    def refuse(*args):
        raise AssertionError("a windowed fill built the matrix")

    monkeypatch.setattr(inpaint_module, "_CandidateMatrix", refuse)
    pixels, hole, _extra = _fixture("rgba", 1, CENTRE)
    inpaint(pixels, hole, ~hole, search_radius=20)


def test_the_column_group_keeps_every_float32_partial_sum_exact():
    assert MATRIX_GROUP * 255 * 255 < 2**24


def test_two_candidates_a_unit_apart_near_the_patch_15_maximum_are_told_apart():
    """At patch 15 on RGBA a score reaches 58 million, where float32 steps by 4:
    one product over all 900 columns would score these two candidates alike
    and keep the first, the worse one."""
    patch = 15
    scoring = np.full((patch, 2 * patch + 1, 4), 255, dtype=np.uint8)
    valid = np.zeros((1, patch + 2), dtype=bool)
    valid[0, 0] = valid[0, patch + 1] = True
    # Known everywhere but the centre; the target is all zeros there.
    known = np.ones((patch, patch), dtype=bool)
    known[patch // 2, patch // 2] = False
    ky, kx = np.nonzero(known)
    target = SimpleNamespace(known_offsets=(ky, kx), known_values=np.zeros((4, ky.size), np.int32))
    # The first candidate is one worse on one known channel than the second.
    scoring[0, 0, 0] = 1
    scoring[0, patch + 1, 0] = 0
    matrix = inpaint_module._CandidateMatrix(scoring, valid, patch)
    assert matrix.best(target, 0, None) == (0, patch + 1)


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


def test_a_stale_preview_is_seen_while_the_matrix_is_built():
    pixels, hole, _extra = _fixture("rgba", 1, CENTRE)
    before = pixels.copy()
    progress = RecordingProgress()
    sample = sample_band(hole, CENTRE, 9, SAMPLE_AROUND)
    # The second check is inside the build; without it, it is the second step's.
    with cancel_scope(_CancelOnCheck(2)), pytest.raises(Cancelled):
        inpaint(pixels, hole, ~hole, search_radius=None, sample=sample, progress=progress)
    assert progress.calls == []
    assert np.array_equal(pixels, before)
