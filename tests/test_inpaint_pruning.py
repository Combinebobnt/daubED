"""The pruned candidate scan in `daubed.core.inpaint` picks exactly what scoring everything does.

Every case fills once through the shipped `_best_candidate` and once through
`tests/inpaint_reference.py`'s exhaustive one, and the two outputs must be
identical. The fixtures are built so pruning has something to get wrong: few
grey levels make ties common, a nonzero variation needs the near-best set kept
whole, a small radius puts the window edge inside the canvas, and a sample
band leaves valid-looking candidates outside it.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

import daubed.core.inpaint as inpaint_module
from daubed.core.inpaint import NoSourcePatch, indexed_scoring, inpaint
from daubed.core.palette import Palette
from tests.inpaint_fixtures import CENTRE
from tests.inpaint_fixtures import fill_fixture as _fixture
from tests.inpaint_reference import exhaustive_best_candidate

SHIPPED = inpaint_module._best_candidate


def _fill(monkeypatch, scan, pixels, hole, source, **kwargs):
    """The working array and the refusal message, if any: a fill refused part
    way through still compares on everything it wrote before the refusal."""
    monkeypatch.setattr(inpaint_module, "_best_candidate", scan)
    work = pixels.copy()
    scoring = kwargs.pop("scoring", None)
    if scoring is not None:
        scoring = scoring.copy()
    try:
        # A band fill would otherwise take the matrix scan and never reach `scan`.
        inpaint(work, hole, source, scoring=scoring, matrix_bytes=0, **kwargs)
    except NoSourcePatch as refusal:
        return work, str(refusal)
    return work, None


def _same(monkeypatch, pixels, hole, source, *, may_refuse=True, **kwargs):
    fast = _fill(monkeypatch, SHIPPED, pixels, hole, source, **dict(kwargs))
    slow = _fill(monkeypatch, exhaustive_best_candidate, pixels, hole, source, **dict(kwargs))
    assert may_refuse or slow[1] is None, slow[1]
    return fast[1] == slow[1] and np.array_equal(fast[0], slow[0])


def _rgba(seed: int, size: int = 40) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pixels = (rng.integers(0, 3, size=(size, size, 4)) * 80).astype(np.uint8)
    pixels[:, :, 3] = 255
    hole = np.zeros((size, size), dtype=bool)
    hole[12:22, 15:27] = True
    # Stale hole content left in `scoring`: a seed over the hole must never
    # score it. What catches a missing validity check is the target's own
    # position, which scores 0 on its known pixels, and the band leg's
    # candidates outside the sample.
    pixels[hole] = (250, 5, 130, 255)
    return pixels, hole


def _indexed(seed: int, size: int = 40):
    rng = np.random.default_rng(seed)
    entries = np.array([(40 * i, 40 * i, 40 * i, 255) for i in range(6)], dtype=np.uint8)
    # Index 5 transparent, index 4 duplicating index 3's colour: ties by palette alone.
    entries[5] = (90, 60, 30, 0)
    entries[4] = entries[3]
    palette = Palette(entries=entries)
    indices = rng.integers(0, 6, size=(size, size, 1)).astype(np.uint8)
    hole = np.zeros((size, size), dtype=bool)
    hole[14:24, 10:22] = True
    indices[hole] = 2
    return indices, hole, indexed_scoring(indices, palette)


def _sample_band(hole: np.ndarray) -> np.ndarray:
    sample = np.zeros(hole.shape, dtype=bool)
    sample[:, :12] = True
    return sample


FILLS = [
    {"order": "inwards", "axis": None},
    {"order": "outwards", "axis": "x"},
    {"order": "random", "axis": None, "seed": 4},
]
#: Radius 3 refuses part way, comparing what was written before it; radius 10
#: clips the window inside the canvas and still fills the whole hole.
SEARCHES = [
    {"search_radius": 3},
    {"search_radius": 10},
    {"search_radius": 40},
    {"search_radius": None, "sample": "band"},
]


def test_the_pruned_scan_equals_the_exhaustive_one_over_the_fixture_grid(monkeypatch):
    failures = []
    kinds = ("rgba", "indexed")
    for kind, fill, search, variation, chunk_rows, patch in itertools.product(
        kinds, FILLS, SEARCHES, (0, 30), (1, 37, None), (3, 5)
    ):
        if chunk_rows == 1 and patch == 3:
            continue  # one candidate per chunk is the slowest leg; once per patch size is enough
        if kind == "rgba":
            pixels, hole = _rgba(variation + patch)
            extra = {}
        else:
            pixels, hole, scoring = _indexed(variation + patch)
            extra = {"scoring": scoring}
        kwargs = dict(fill, **search, **extra)
        if kwargs.get("sample") == "band":
            kwargs["sample"] = _sample_band(hole)
        kwargs.setdefault("seed", 1)
        case = (kind, fill, search, variation, chunk_rows, patch)
        if not _same(
            monkeypatch,
            pixels,
            hole,
            ~hole,
            patch_size=patch,
            variation=variation,
            chunk_rows=chunk_rows,
            may_refuse=search.get("search_radius") == 3,
            **kwargs,
        ):
            failures.append(case)
    assert not failures, failures


@pytest.mark.parametrize("radius", [12, 30])
def test_a_windowed_scan_equals_the_exhaustive_one_at_every_patch_size(monkeypatch, radius):
    """Whole layer's search: patch sizes up to 15 and a one-channel image on top
    of the grid above. Radius 12 clips every window inside the canvas and may
    run out part way, which compares what was written before the refusal."""
    failures = []
    for kind, order, variation, patch in itertools.product(
        ("rgba", "indexed", "one channel"), ("inwards", "outwards", "random"), (0, 30),
        (3, 7, 9, 15),
    ):
        pixels, hole, extra = _fixture(kind, variation + patch, CENTRE)
        if not _same(
            monkeypatch, pixels, hole, ~hole, may_refuse=radius == 12, patch_size=patch,
            variation=variation, order=order, seed=4, search_radius=radius, chunk_rows=37,
            **extra,
        ):
            failures.append((kind, order, variation, patch))
    assert not failures, failures


def _tie_ring():
    """A hole ringed by one grey, and two source blocks that score identically
    against it, so every step is a tie decided by raster order or by the seed."""
    entries = np.array([(30 * i, 30 * i, 30 * i, 255) for i in range(8)], dtype=np.uint8)
    entries[5] = (90, 60, 30, 0)
    entries[3] = entries[4] = (60, 60, 60, 255)
    palette = Palette(entries=entries)
    indices = np.zeros((24, 48, 1), dtype=np.uint8)
    indices[2:18, 2:18] = 2
    hole = np.zeros((24, 48), dtype=bool)
    hole[6:14, 6:14] = True
    indices[2:22, 22:33] = 3
    indices[2:22, 35:46] = 4
    source = np.zeros(hole.shape, dtype=bool)
    source[2:22, 22:33] = True
    source[2:22, 35:46] = True
    return indices, hole, source, indexed_scoring(indices, palette)


@pytest.mark.parametrize("variation", [0, 40])
@pytest.mark.parametrize("chunk_rows", [1, 7, 30, None])
def test_a_tie_split_across_chunks_is_decided_as_by_the_exhaustive_scan(
    monkeypatch, variation, chunk_rows
):
    indices, hole, source, scoring = _tie_ring()
    for seed in (1, 2, 3):
        assert _same(
            monkeypatch,
            indices,
            hole,
            source,
            scoring=scoring,
            patch_size=7,
            variation=variation,
            seed=seed,
            chunk_rows=chunk_rows,
        ), seed


def test_a_larger_fill_at_the_default_settings_is_unchanged(monkeypatch):
    """The effect bench's shape at a small size: a gradient disc with a square
    hole, default patch and radius, where pruning actually discards most candidates."""
    n = 96
    yy, xx = np.mgrid[0:n, 0:n]
    pixels = np.zeros((n, n, 4), dtype=np.uint8)
    pixels[:, :, 0] = xx * 255 // (n - 1)
    pixels[:, :, 1] = yy * 255 // (n - 1)
    pixels[:, :, 2] = (xx + yy) * 255 // (2 * (n - 1))
    pixels[:, :, 3] = np.where((yy - 47.5) ** 2 + (xx - 47.5) ** 2 < (n * 0.35) ** 2, 255, 0)
    hole = np.zeros((n, n), dtype=bool)
    hole[40:56, 40:56] = True
    assert _same(monkeypatch, pixels, hole, ~hole)
