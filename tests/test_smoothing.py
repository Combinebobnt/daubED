"""`core.smoothing.PathSmoother`: the centred window the Brush's Smoothing
puts between the pointer events and the dab walk."""

from __future__ import annotations

import math

import numpy as np
import pytest

from daubed.core.smoothing import PathSmoother


def run(half_width, events, sample=1 / 8):
    """Start at `events[0]`, feed the rest, finish: every emitted point."""
    smoother = PathSmoother(half_width, sample)
    parts = [smoother.start(*events[0])]
    parts += [smoother.feed(*point) for point in events[1:]]
    parts.append(smoother.finish())
    return np.vstack(parts)


def staircase_line(every=1):
    """Slope-0.3 line from x 10 to 110 as whole-pixel events every `every` px."""
    return [
        (float(x), float(math.floor(12.3 + 0.3 * (x - 10) + 0.5))) for x in range(10, 111, every)
    ]


def split(start, end, cuts):
    """A straight gesture `start` to `end` with events at fractions `cuts`."""
    return [start] + [
        (start[0] + (end[0] - start[0]) * c, start[1] + (end[1] - start[1]) * c) for c in cuts
    ] + [end]


SPLITS = ([], [0.25, 0.5], [k / 17 for k in range(1, 17)])


# 0.25 and 0.375 are Smoothing 4 at 1600% and about 1000%: a window of 2 or 3
# samples either side, narrower than one point per pixel would be.
@pytest.mark.parametrize("half_width", [4, 0.375, 0.25, 0])
def test_a_horizontal_gesture_is_byte_identical_however_it_is_split(half_width):
    results = [run(half_width, split((3.0, 5.0), (40.0, 5.0), cuts)) for cuts in SPLITS]
    for other in results[1:]:
        np.testing.assert_array_equal(results[0], other)


@pytest.mark.parametrize("half_width", [0.375, 0.25])
def test_a_narrow_window_trails_by_about_its_width_on_many_small_events(half_width):
    """An event every sixteenth of a pixel, as a 1600% view sends them: the
    last emitted point stays within the window plus one stride of the pointer."""
    smoother = PathSmoother(half_width)
    smoother.start(0.0, 0.0)
    emitted = [smoother.feed(k / 16, 0.0) for k in range(1, 97)]
    last = [e for e in emitted if len(e)][-1]
    assert 6.0 - last[-1, 0] <= 1.5 * half_width + 1 / 8


def test_a_diagonal_gesture_agrees_within_a_millionth_however_it_is_split():
    results = [run(4, split((3.0, 5.0), (40.0, 19.0), cuts)) for cuts in SPLITS]
    for other in results[1:]:
        assert results[0].shape == other.shape
        assert np.abs(results[0] - other).max() < 1e-6


def test_the_stroke_starts_at_the_press_and_ends_at_the_last_pointer():
    events = [(2.0, 3.0), (9.5, 3.0), (9.5, 14.25), (20.0, 15.0)]
    points = run(4, events)
    assert tuple(points[0]) == events[0]
    assert tuple(points[-1]) == events[-1]


# Control: half-width 0 passes the staircase through (residual about 0.5): red.
@pytest.mark.parametrize("every", [1, 2])
def test_a_whole_pixel_staircase_comes_out_straight(every):
    points = run(4, staircase_line(every))
    interior = points[(points[:, 0] >= 25) & (points[:, 0] <= 95)]
    fit = np.polyval(np.polyfit(interior[:, 0], interior[:, 1], 1), interior[:, 0])
    assert np.abs(interior[:, 1] - fit).max() < 0.1


def test_the_control_without_a_window_keeps_the_staircase():
    points = run(0, staircase_line())
    interior = points[(points[:, 0] >= 25) & (points[:, 0] <= 95)]
    fit = np.polyval(np.polyfit(interior[:, 0], interior[:, 1], 1), interior[:, 0])
    assert np.abs(interior[:, 1] - fit).max() > 0.3


@pytest.mark.parametrize("cuts", SPLITS)
def test_emitted_points_are_every_eighth_sample_by_global_index(cuts):
    """On a horizontal line from x 0 every point but the last sits at a whole
    pixel of arc: the samples a split cannot move."""
    points = run(4, split((0.0, 0.0), (30.5, 0.0), cuts))
    xs = points[:-1, 0]
    np.testing.assert_array_equal(xs, np.arange(len(xs), dtype=np.float64))
    assert points[-1, 0] == 30.5


def test_a_circle_keeps_its_radius():
    """Radius 30 as whole-pixel events about every pixel of arc."""
    count = int(2 * math.pi * 30)
    events = [
        (float(round(60 + 30 * math.cos(a))), float(round(60 + 30 * math.sin(a))))
        for a in np.linspace(0, 2 * math.pi, count + 1)
    ]
    points = run(4, events)
    # Away from the press and release, where the window shrinks to nothing.
    middle = points[8:-8]
    radius = np.hypot(middle[:, 0] - 60, middle[:, 1] - 60)
    assert abs(radius.mean() - 30) < 0.05


def test_a_right_angle_is_cut_by_under_one_and_a_half_pixels():
    points = run(4, [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0)])
    cut = np.hypot(points[:, 0] - 20, points[:, 1]).min()
    assert 1.0 < cut < 1.6


def test_the_stroke_trails_the_pointer_by_the_half_width():
    smoother = PathSmoother(4)
    smoother.start(0.0, 0.0)
    emitted = smoother.feed(20.0, 0.0)
    assert abs(emitted[-1, 0] - 16.0) <= 1 / 8


def test_the_buffer_stays_bounded_over_a_long_gesture():
    smoother = PathSmoother(4)
    smoother.start(0.0, 0.0)
    for x in range(1, 10001):
        smoother.feed(float(x), float(x % 2))
        assert smoother.buffered <= 2 * 4 * 8 + 16


def test_a_spent_smoother_refuses_until_reset():
    smoother = PathSmoother(4)
    smoother.start(0.0, 0.0)
    smoother.feed(5.0, 0.0)
    smoother.finish()
    assert smoother.spent
    with pytest.raises(RuntimeError):
        smoother.finish()
    with pytest.raises(RuntimeError):
        smoother.feed(6.0, 0.0)
    assert tuple(smoother.reset(6.0, 0.0)[0]) == (6.0, 0.0)
    assert not smoother.spent


def test_a_press_and_release_in_place_adds_nothing():
    smoother = PathSmoother(4)
    smoother.start(3.0, 4.0)
    assert len(smoother.finish()) == 0
