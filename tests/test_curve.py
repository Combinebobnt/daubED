"""Curve flattening and dash-filtering tests.

`curve_points` has a special case worth stating up front: a straight control
polygon is routed to `line_points` directly rather than sampled and re-joined,
because concatenated Bresenham runs are not one Bresenham run (the error term
restarts at each sub-segment). That is not a theoretical worry: measured by
hand while writing this file, the shallow slope `(0, 0)` to `(69, 15)` comes
out a different length, and disagrees at most of the pixels the two share,
once the short-circuit is bypassed and the same points are pushed through
plain sampling instead.
"""

from __future__ import annotations

import importlib
import sys

import pytest

from daubed.core.curve import curve_points, dashed
from daubed.tools.stroke import line_points


def _default_handles(p0: tuple[int, int], p3: tuple[int, int]):
    """The one-third/two-thirds control points a fresh drag would place,
    which is exactly the straight line the user just drew.

    Exact integer division, and every case below is chosen with both deltas
    a multiple of 3, so the result is genuinely collinear with `p0`/`p3`
    rather than only close to it: independently rounding each axis's own
    fraction (the more obvious way to write this helper) lands off the true
    line on most slopes, which would make this control exercise rounding
    error instead of the short-circuit it is here to check. How the real
    tool places these handles, and whether it needs a different rule to stay
    exact on an arbitrary drag, is the tool's problem, not this helper's.
    """
    dx, dy = p3[0] - p0[0], p3[1] - p0[1]
    c1 = (p0[0] + dx // 3, p0[1] + dy // 3)
    c2 = (p0[0] + 2 * dx // 3, p0[1] + 2 * dy // 3)
    return c1, c2


# ---------------------------------------------------------------------------
# Control A: default handles are exactly line_points(p0, p3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "p0,p3",
    [
        ((0, 0), (9, 9)),  # 1:1
        ((0, 0), (0, 9)),  # vertical
        ((0, 0), (9, 63)),  # 1:7
        ((0, 0), (69, 15)),  # shallow, measured by hand to drift without the fix
        ((0, 0), (18, 27)),  # 2:3, also measured to drift
    ],
)
def test_default_handles_match_a_direct_line(p0, p3):
    c1, c2 = _default_handles(p0, p3)
    assert curve_points(p0, c1, c2, p3) == line_points(p0[0], p0[1], p3[0], p3[1])


# ---------------------------------------------------------------------------
# Control B: a flattened curve has no gaps
# ---------------------------------------------------------------------------


def test_flattened_curve_has_no_gaps():
    # A wide bend, chosen so a coarse fixed sampling would visibly skip pixels.
    points = curve_points((0, 0), (0, 80), (80, 80), (80, 0))
    for a, b in zip(points, points[1:]):
        dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
        assert max(dx, dy) == 1, f"gap or duplicate between {a} and {b}"


# ---------------------------------------------------------------------------
# Control C: determinism, not accumulated state
# ---------------------------------------------------------------------------


def test_curve_points_is_deterministic_across_calls_and_reimport():
    p0, c1, c2, p3 = (0, 0), (5, 40), (45, 10), (50, 50)
    first = list(curve_points(p0, c1, c2, p3))

    # An unrelated call in between, so a shared mutable buffer would leak
    # into the next result instead of the outputs merely comparing equal to
    # themselves.
    curve_points((0, 0), (100, 5), (5, 100), (100, 100))

    second = list(curve_points(p0, c1, c2, p3))
    assert second == first

    reloaded = importlib.reload(sys.modules["daubed.core.curve"])
    third = list(reloaded.curve_points(p0, c1, c2, p3))
    assert third == first


# ---------------------------------------------------------------------------
# Control D: dashed keeps/drops the right runs, and solid is the same object
# ---------------------------------------------------------------------------


def test_dashed_solid_returns_the_same_list_object():
    points = [(x, 0) for x in range(10)]
    assert dashed(points, "solid") is points


def test_dashed_dash_style_is_four_on_four_off():
    points = [(x, 0) for x in range(20)]
    result = dashed(points, "dash")
    assert result == points[0:4] + points[8:12] + points[16:20]


def test_dashed_dot_style_is_one_on_three_off():
    points = [(x, 0) for x in range(16)]
    result = dashed(points, "dot")
    assert result == [points[i] for i in range(0, 16, 4)]


def test_dashed_widens_only_the_gap_by_the_stamp_width():
    """A width-5 stamp reaches 2 steps into the gap from each side, so 4 on,
    4 + 4 off leaves the base 4-step gap empty once stamped."""
    points = [(x, 0) for x in range(28)]
    result = dashed(points, "dash", gap=4)
    assert result == points[0:4] + points[12:16] + points[24:28]


# ---------------------------------------------------------------------------
# Control E: a degenerate curve gives one point, not empty and not a raise
# ---------------------------------------------------------------------------


def test_degenerate_curve_gives_a_single_point():
    p0 = p3 = (7, 7)
    c1, c2 = _default_handles(p0, p3)
    assert curve_points(p0, c1, c2, p3) == [(7, 7)]


def test_core_curve_imports_standalone_in_a_fresh_interpreter():
    """`core/curve.py` once imported `daubed.tools.stroke`, which ran
    `daubed/tools/__init__.py`, which imported `tools/line.py`, which imported
    back from `core.curve` while it was still mid-import. Every in-process test
    imports `daubed.tools` first, so only a fresh interpreter sees the cycle;
    the frozen build's self-check walks packages alphabetically and hits it."""
    import subprocess
    from pathlib import Path

    result = subprocess.run(
        [sys.executable, "-c", "import daubed.core.curve"],
        cwd=Path(__file__).resolve().parent.parent,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
