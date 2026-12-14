"""Edge smoothing along the tangent, `core/edge_smooth.py`.

The vectorised form computes four directional averages and picks one per
pixel, which is easy to get subtly wrong (one direction's offset, the sign of
a tangent) while still looking plausible on screen. The primary check is a
diff against a slow per-pixel reference written from the method's own
description, the pattern `tests/test_scale3x.py` follows for Scale3x. The
shape and Tolerance controls run end to end in `tests/test_antialias.py`.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from daubed.core.edge_smooth import edge_directions, edge_smooth_average

#: Tangent angle in degrees (y pointing down) to the step it walks.
_STEPS = {0: (1, 0), 45: (1, 1), 90: (0, 1), 135: (1, -1)}


def _reference(
    window: np.ndarray, key: np.ndarray | None = None, limit: int = 0, reach: int = 2
) -> np.ndarray:
    """One pixel at a time in plain Python integers: Sobel per channel of
    `key`, the strongest channel's gradient, the tangent's angle rounded to
    the nearest 45 degrees with `atan2`, the guard, then the tent average of
    `window` along the tangent. Clamped reads throughout."""
    key = window if key is None else key
    height, width = window.shape[:2]
    out = window.astype(np.float64)

    def at(array, x, y):
        return [int(v) for v in array[min(max(y, 0), height - 1), min(max(x, 0), width - 1)]]

    def same(p, q):
        return max(abs(u - v) for u, v in zip(p, q)) <= limit

    for y in range(height):
        for x in range(width):
            best = None
            for channel in range(key.shape[2]):

                def v(dx, dy, channel=channel):
                    return at(key, x + dx, y + dy)[channel]

                gx = v(1, -1) + 2 * v(1, 0) + v(1, 1) - v(-1, -1) - 2 * v(-1, 0) - v(-1, 1)
                gy = v(-1, 1) + 2 * v(0, 1) + v(1, 1) - v(-1, -1) - 2 * v(0, -1) - v(1, -1)
                magnitude = abs(gx) + abs(gy)
                if best is None or magnitude > best[0]:
                    best = (magnitude, gx, gy)
            magnitude, gx, gy = best
            if magnitude / 4 <= limit:
                continue

            angle = math.degrees(math.atan2(gx, -gy)) % 180.0
            quantised = int(45 * round(angle / 45.0)) % 180
            dx, dy = _STEPS[quantised]

            centre = at(key, x, y)
            ahead, behind = at(key, x + dx, y + dy), at(key, x - dx, y - dy)
            if same(ahead, behind) and not same(ahead, centre) and not same(behind, centre):
                continue

            total = [0] * window.shape[2]
            for k in range(-reach, reach + 1):
                weight = reach + 1 - abs(k)
                pixel = at(window, x + k * dx, y + k * dy)
                total = [t + weight * p for t, p in zip(total, pixel)]
            out[y, x] = [t / (reach + 1) ** 2 for t in total]
    return out


@pytest.mark.parametrize("reach", [1, 4])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_average_equals_the_slow_per_pixel_reference(seed, reach):
    """Revert: any one direction's offset mistyped.

    Four levels, so most pixels sit on an edge, every tangent direction
    occurs, and lines a pixel wide trip the guard.
    """
    rng = np.random.default_rng(seed)
    levels = np.array([0, 60, 130, 255], dtype=np.uint8)
    window = levels[rng.integers(0, 4, size=(13, 14, 4))]

    np.testing.assert_array_equal(
        edge_smooth_average(window, reach=reach), _reference(window, reach=reach)
    )


@pytest.mark.parametrize("limit", [0, 5, 40])
@pytest.mark.parametrize("keyed", [False, True], ids=["window", "alpha_key"])
def test_the_average_equals_the_reference_at_a_limit_and_on_a_key(keyed, limit):
    """The edge test, the guard and the direction all read `key`, the average
    reads `window`; a limit gates the edge test and loosens the guard."""
    rng = np.random.default_rng(9)
    window = rng.integers(0, 256, size=(12, 12, 4)).astype(np.uint8)
    window[:, :, 3] = np.array([0, 90, 255], dtype=np.uint8)[rng.integers(0, 3, size=(12, 12))]
    key = window[:, :, 3:] if keyed else None

    np.testing.assert_array_equal(
        edge_smooth_average(window, key=key, limit=limit, reach=3),
        _reference(window, key=key, limit=limit, reach=3),
    )


@pytest.mark.parametrize(
    "rows, expected",
    [
        # A horizontal edge: the tangent runs along it.
        ([".....", ".....", "#####", "#####", "#####"], 0),
        # A vertical edge.
        (["..###", "..###", "..###", "..###", "..###"], 2),
        # A falling diagonal edge (down and to the right in image rows).
        (["#....", "##...", "###..", "####.", "#####"], 1),
        # A rising one.
        (["....#", "...##", "..###", ".####", "#####"], 3),
    ],
    ids=["horizontal", "vertical", "falling", "rising"],
)
def test_the_tangent_runs_along_the_edge(rows, expected):
    """Revert: the tangent along the gradient instead of across it, which
    swaps horizontal for vertical and the two diagonals for each other."""
    key = np.array([[255 if ch == "#" else 0 for ch in row] for row in rows], dtype=np.uint8)
    edge, direction = edge_directions(key[:, :, None])

    assert edge[2, 2]
    assert int(direction[2, 2]) == expected
