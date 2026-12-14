"""Cubic Bezier flattening and dash-run filtering for the Line/Curve tool.

`curve_points` turns four control points into the pixel polyline a caller can
stamp dabs along. `curve_points` never rebuilds Bresenham stepping itself: it
delegates every straight run, whether the whole curve or one flattened
sub-segment, to `daubed.core.geometry.line_points`.

Qt-free by the same rule as the rest of `core/`: this module has no business
knowing a widget exists.
"""

from __future__ import annotations

import math

from daubed.core.geometry import line_points

#: Flattening step count is clamped to this range regardless of how long the
#: control polygon is, so a degenerate curve never asks for zero steps and a
#: huge one never asks for an unbounded flattening pass.
_MIN_STEPS = 2
_MAX_STEPS = 4096

#: Dash run lengths in polyline steps, at width 1. `dashed` widens only the gap,
#: by the stamp's width less one, so the gap left on screen is this length at every
#: width: unscaled runs close up from width 5 once the discs overlap them.
_DASH_RUNS = {
    "dash": (4, 4),
    "dot": (1, 3),
}


def _cross(o: tuple[int, int], a: tuple[int, int], b: tuple[int, int]) -> int:
    """Twice the signed area of triangle o-a-b. Zero exactly when the three
    points are collinear. Integer arithmetic throughout, so this is an exact
    test rather than a float comparison against some chosen tolerance."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def is_straight(
    p0: tuple[int, int],
    c1: tuple[int, int],
    c2: tuple[int, int],
    p3: tuple[int, int],
) -> bool:
    """Whether all four control points lie on one line.

    A cubic Bezier's point at any `t` is an affine combination of its four
    control points (the Bernstein weights sum to 1), so collinear controls
    guarantee every point of the curve lands on that same line: this is an
    exact algebraic test, not a shape heuristic.

    `p0 == p3` needs its own branch: the cross product against a zero-length
    `p0`-`p3` vector is zero no matter where `c1`/`c2` are, so the general
    formula alone would misclassify a real loop (coincident endpoints, control
    points elsewhere) as straight. Only a fully coincident quartet, the one
    degenerate curve that really is a single point, counts as straight here.
    """
    if p0 == p3:
        return c1 == p0 and c2 == p0
    return _cross(p0, p3, c1) == 0 and _cross(p0, p3, c2) == 0


def _eval_cubic_float(
    p0: tuple[int, int],
    c1: tuple[int, int],
    c2: tuple[int, int],
    p3: tuple[int, int],
    t: float,
) -> tuple[float, float]:
    mt = 1.0 - t
    w0, w1, w2, w3 = mt**3, 3 * mt**2 * t, 3 * mt * t**2, t**3
    x = w0 * p0[0] + w1 * c1[0] + w2 * c2[0] + w3 * p3[0]
    y = w0 * p0[1] + w1 * c1[1] + w2 * c2[1] + w3 * p3[1]
    return (x, y)


def _eval_cubic(
    p0: tuple[int, int],
    c1: tuple[int, int],
    c2: tuple[int, int],
    p3: tuple[int, int],
    t: float,
) -> tuple[int, int]:
    x, y = _eval_cubic_float(p0, c1, c2, p3, t)
    return (round(x), round(y))


def _step_count(p0, c1, c2, p3) -> int:
    control_length = (
        math.hypot(c1[0] - p0[0], c1[1] - p0[1])
        + math.hypot(c2[0] - c1[0], c2[1] - c1[1])
        + math.hypot(p3[0] - c2[0], p3[1] - c2[1])
    )
    return max(_MIN_STEPS, min(_MAX_STEPS, int(control_length)))


def curve_samples(
    p0: tuple[int, int],
    c1: tuple[int, int],
    c2: tuple[int, int],
    p3: tuple[int, int],
) -> list[tuple[float, float]]:
    """The Bezier as a float polyline, both ends exact: `curve_points`'
    samples before they are rounded to pixels and joined, for a pen that
    places its dabs between pixels. About one sample per pixel of control
    polygon, where a chord's sagitta is a hundredth of a pixel or less on any
    bend a pen this wide can draw."""
    steps = _step_count(p0, c1, c2, p3)
    samples = [_eval_cubic_float(p0, c1, c2, p3, i / steps) for i in range(steps + 1)]
    samples[0], samples[-1] = (float(p0[0]), float(p0[1])), (float(p3[0]), float(p3[1]))
    return samples


def curve_points(
    p0: tuple[int, int],
    c1: tuple[int, int],
    c2: tuple[int, int],
    p3: tuple[int, int],
) -> list[tuple[int, int]]:
    """Flatten a cubic Bezier to a pixel polyline. Both ends inclusive, no
    duplicate consecutive points, and no gaps: every consecutive pair in the
    result is 8-connected.

    A straight control polygon short-circuits straight to `line_points`
    rather than sampling and re-joining. Concatenated Bresenham runs are not
    one Bresenham run: the error term restarts at each sub-segment, so a
    curve that is really a straight line can come out of the general path
    with its stair-steps placed differently from the line drawn directly
    between the same two endpoints. Measured on a shallow, exactly collinear
    slope (`(0, 0)` to `(69, 15)`, one-third/two-thirds control points): the
    general path comes out a different length from `line_points` and
    disagrees at most of the pixels the two share.

    Otherwise: the step count grows with the control polygon's own length, so
    a short curve is not over-sampled and a long one is not under-sampled;
    consecutive duplicate samples are dropped before joining, since a
    duplicate would otherwise turn into a zero-length `line_points` call; and
    every remaining consecutive pair of samples is joined with `line_points`
    so no gap can survive however coarse the sampling got.
    """
    if is_straight(p0, c1, c2, p3):
        return line_points(p0[0], p0[1], p3[0], p3[1])

    steps = _step_count(p0, c1, c2, p3)
    samples = [_eval_cubic(p0, c1, c2, p3, i / steps) for i in range(steps + 1)]
    deduped = [samples[0]]
    for sample in samples[1:]:
        if sample != deduped[-1]:
            deduped.append(sample)

    points = [deduped[0]]
    for a, b in zip(deduped, deduped[1:]):
        segment = line_points(a[0], a[1], b[0], b[1])
        points.extend(segment[1:])
    return points


def dash_runs(style: str, gap: int = 0) -> tuple[int, int] | None:
    """`(on, off)` in steps for `style`, the gap widened by `gap`; None for
    `"solid"`. Shared with the between-pixels pen, so both dash alike."""
    if style == "solid":
        return None
    try:
        on_len, off_len = _DASH_RUNS[style]
    except KeyError:
        raise ValueError(f"unknown dash style: {style!r}") from None
    return on_len, off_len + max(0, gap)


def dashed(
    points: list[tuple[int, int]], style: str, *, gap: int = 0
) -> list[tuple[int, int]]:
    """Filter a polyline down to its kept runs for `style`, walking the
    points in the order given (arc length in Bresenham steps, not Euclidean
    distance).

    `gap` is how much wider than one pixel the dab each kept point will be
    stamped with is, `side - 1`. The two ends of a run's stamp reach that far
    into the gap between them, so the gap is lengthened by it to leave its
    base length empty; the run itself is not lengthened, since the stamp
    already widens it by the same amount.

    `"solid"` returns `points` itself, the same object, not a copy: a caller
    that wants to know whether dashing did anything can compare identity
    rather than diff two equal-looking lists.
    """
    runs = dash_runs(style, gap)
    if runs is None:
        return points
    on_len, off_len = runs

    kept: list[tuple[int, int]] = []
    on = True
    remaining = on_len
    for point in points:
        if on:
            kept.append(point)
        remaining -= 1
        if remaining == 0:
            on = not on
            remaining = on_len if on else off_len
    return kept
