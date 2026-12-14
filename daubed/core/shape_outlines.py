"""Continuous outlines shared by Shapes and its picker artwork.

Figures fill the bounding box the hand dragged, even at a non-natural aspect
ratio. Symmetric figures are normalised before mirroring, so their left half
is formed by subtraction from 1, not by a second set of trig evaluations.
Rounded rectangles use a pixel-space radius to keep their corners circular.
"""

from __future__ import annotations

import math

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.rasterise import EDGE_SLACK


def _mirror_half(right) -> np.ndarray:
    """Fit a clockwise right half to the box and reflect its off-axis vertices."""
    right = np.array(right, dtype=np.float64)
    x, y = right.T
    x *= 0.5 / x.max()
    x += 0.5
    y -= y.min()
    y /= y.max()
    left = right[x > 0.5][::-1]
    left[:, 0] = 1 - left[:, 0]
    return np.concatenate((right, left))


def _regular(sides: int, *, flat: bool = False, inner: float | None = None):
    # Angles run from the top through the right half. A flat top skips the axis.
    step = math.pi / sides if inner is not None else math.tau / sides
    start = step / 2 if flat else 0.0
    half = []
    for i in range(sides + 1):
        angle = start + i * step
        if angle > math.pi + 1e-12:
            break
        radius = inner if inner is not None and i % 2 else 1.0
        on_axis = angle == 0 or abs(angle - math.pi) < 1e-12
        x = 0.0 if on_axis else math.sin(angle)
        y = 0.0 if abs(angle - math.pi / 2) < 1e-12 else -math.cos(angle)
        half.append((radius * x, radius * y))
    return _mirror_half(half)


def _heart() -> np.ndarray:
    t = np.linspace(0, math.pi, 128)
    x = 16 * np.sin(t) ** 3
    x[[0, -1]] = 0
    y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    return _mirror_half(np.column_stack((x, y)))


_RIGHT_ARROW = np.array(
    [(0, 0.25), (0.55, 0.25), (0.55, 0), (1, 0.5), (0.55, 1), (0.55, 0.75), (0, 0.75)]
)
_TWO_THIRDS = 2 / 3
_THIRD = 1 - _TWO_THIRDS

SHAPE_UNIT_POLYGONS = {
    "triangle": np.array([(0.5, 0), (1, 1), (0, 1)]),
    "right_triangle": np.array([(0, 0), (1, 1), (0, 1)]),
    "diamond": np.array([(0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5)]),
    "pentagon": _regular(5),
    "hexagon": _regular(6, flat=True),
    "octagon": _regular(8, flat=True),
    "star_4": _regular(4, inner=0.4),
    "star_5": _regular(5, inner=(3 - math.sqrt(5)) / 2),
    "star_6": _regular(6, inner=1 / math.sqrt(3)),
    "arrow_right": _RIGHT_ARROW,
    "arrow_left": np.array([1, 0]) + _RIGHT_ARROW * [-1, 1],
    "arrow_up": np.array([0, 1]) + _RIGHT_ARROW[:, ::-1] * [1, -1],
    "arrow_down": _RIGHT_ARROW[:, ::-1],
    "heart": _heart(),
    "cross": np.array([
        (_THIRD, 0), (_TWO_THIRDS, 0), (_TWO_THIRDS, _THIRD), (1, _THIRD),
        (1, _TWO_THIRDS), (_TWO_THIRDS, _TWO_THIRDS), (_TWO_THIRDS, 1), (_THIRD, 1),
        (_THIRD, _TWO_THIRDS), (0, _TWO_THIRDS), (0, _THIRD), (_THIRD, _THIRD),
    ]),
}


#: An edge this much shorter across than along counts as axis-aligned: trig noise, nothing real.
_AXIS_TOLERANCE = 1e-9


def snapped_to_pixels(points) -> np.ndarray:
    """`points` with every horizontal or vertical edge moved to the pixel
    boundary where closed centre sampling (`closed_polygon_mask`) puts it.

    Area coverage draws a straight side at 1/3 of a pixel as a soft column
    where the hard shape has a crisp one, so an anti-aliased Cross or arrow
    shaft would blur exactly where its hard form is sharp. A near side rounds
    `ceil(e - 0.5 - slack)` and a far side `floor(e + 0.5 + slack)`, with the
    hard mask's own slack and the side read from the winding, so a mirrored
    shape stays mirrored and float noise like `0.55 * 50` cannot land the soft
    edge a column off the hard one. Edges under a pixel long keep their true
    position, and nothing moves more than half a pixel per axis.
    """
    points = np.array(points, dtype=np.float64)
    if len(points) < 3:
        return points
    following = np.roll(points, -1, axis=0)
    dx, dy = (following - points).T
    x, y = points.T
    clockwise = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0
    snapped = points.copy()
    count = len(points)
    for i in range(count):
        for axis, along, across in ((1, dx[i], dy[i]), (0, dy[i], dx[i])):
            if abs(along) < 1 or abs(across) > _AXIS_TOLERANCE * abs(along):
                continue
            # Clockwise on screen keeps the interior right of travel: below a
            # rightward edge, left of a downward one.
            interior_after = (along > 0) == clockwise if axis == 1 else (along > 0) != clockwise
            middle = (points[i, axis] + following[i, axis]) / 2
            if interior_after:
                value = math.ceil(middle - 0.5 - EDGE_SLACK)
            else:
                value = math.floor(middle + 0.5 + EDGE_SLACK)
            snapped[i, axis] = snapped[(i + 1) % count, axis] = value
    return snapped


def shape_points(shape: str, rect: Rect) -> np.ndarray:
    """The polygon's vertices in continuous image coordinates, implicitly closed."""
    if shape != "rounded_rectangle":
        return SHAPE_UNIT_POLYGONS[shape] * (rect.w, rect.h) + (rect.x, rect.y)

    w, h = rect.w, rect.h
    radius = 0.2 * min(w, h)
    t = np.linspace(0, math.pi / 2, min(64, max(4, math.ceil(radius))))
    # Top-right corner, starting at the straight top edge, then its reflections.
    x = w - radius * (1 - np.sin(t))
    y = radius * (1 - np.cos(t))
    y[-1] = radius
    return np.column_stack((
        np.concatenate((x, x[::-1], w - x, w - x[::-1])) + rect.x,
        np.concatenate((y, h - y[::-1], h - y, y[::-1])) + rect.y,
    ))
