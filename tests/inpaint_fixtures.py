"""Small fill fixtures shared by the scan-equivalence tests of `daubed.core.inpaint`."""

from __future__ import annotations

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.inpaint import indexed_scoring
from daubed.core.palette import Palette

SIZE = 48
CENTRE = Rect(17, 18, 12, 10)
EDGE = Rect(0, 20, 10, 8)


def hole_mask(rect: Rect) -> np.ndarray:
    hole = np.zeros((SIZE, SIZE), dtype=bool)
    hole[rect.slices()] = True
    return hole


def fill_fixture(kind: str, seed: int, rect: Rect) -> tuple[np.ndarray, np.ndarray, dict]:
    """Pixels, hole and any `scoring` keyword, with stale content in the hole
    that a candidate overlapping it would score. Few levels make ties common."""
    rng = np.random.default_rng(seed)
    hole = hole_mask(rect)
    if kind == "rgba":
        pixels = (rng.integers(0, 3, size=(SIZE, SIZE, 4)) * 80).astype(np.uint8)
        pixels[:, :, 3] = 255
        pixels[hole] = (250, 5, 130, 255)
        return pixels, hole, {}
    if kind == "one channel":
        pixels = (rng.integers(0, 4, size=(SIZE, SIZE, 1)) * 70).astype(np.uint8)
        pixels[hole] = 255
        return pixels, hole, {}
    entries = np.array([(40 * i, 40 * i, 40 * i, 255) for i in range(6)], dtype=np.uint8)
    # Index 5 transparent, index 4 duplicating index 3's colour: ties by palette alone.
    entries[5] = (90, 60, 30, 0)
    entries[4] = entries[3]
    indices = rng.integers(0, 6, size=(SIZE, SIZE, 1)).astype(np.uint8)
    indices[hole] = 2
    return indices, hole, {"scoring": indexed_scoring(indices, Palette(entries=entries))}
