"""The canvas rulers' tick maths, Qt-free."""

from __future__ import annotations

import pytest

from daubed.render.ruler_ticks import (
    BINARY,
    DECIMAL,
    MIN_MINOR_SPACING,
    MIN_TICK_SPACING,
    RULER_STEP_MODES,
    major_interval,
    minor_interval,
    ruler_ticks,
)
from daubed.render.viewport import FRACTIONAL_STEPS, ZOOM_STEPS

#: A plausible label spacing: a five-character label plus padding.
LABEL = 40.0


def _nice(value: int) -> bool:
    while value % 10 == 0 and value >= 10:
        value //= 10
    return value in (1, 2, 5)


@pytest.mark.parametrize("scale", sorted({ZOOM_STEPS[0], ZOOM_STEPS[-1], *FRACTIONAL_STEPS}))
def test_the_major_interval_is_the_smallest_nice_one_that_fits_a_label(scale):
    major = major_interval(scale, LABEL)
    assert _nice(major)
    assert major * scale >= LABEL
    smaller = [m for m in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000) if m < major]
    assert all(m * scale < LABEL for m in smaller)


def test_the_ladder_ends_label_every_pixel_and_thousands():
    assert major_interval(64.0, LABEL) == 1
    assert major_interval(1 / 32, LABEL) == 2000


def test_every_major_is_a_whole_multiple_of_its_minor_at_every_step():
    """One loop over the whole ladder, reporting every step that breaks."""
    broken = []
    for scale in ZOOM_STEPS:
        major = major_interval(scale, LABEL)
        minor = minor_interval(major, scale)
        if minor is not None and (major % minor or minor * scale < MIN_MINOR_SPACING):
            broken.append((scale, major, minor))
    assert broken == []


def test_no_minor_when_even_halves_would_crowd():
    # At 64x one pixel is 64 px: the major is 1 and has no whole division.
    assert minor_interval(1, 64.0) is None
    # Halves of 2 at 2.5x are 2.5 px apart, under the minimum.
    assert minor_interval(2, 2.5) is None
    assert minor_interval(10, 4.0) == 1


def test_ticks_cover_the_view_and_only_the_view():
    ticks = ruler_ticks(4.0, 10.0, 200.0, LABEL)
    assert ticks.boundaries[0] >= 10
    assert ticks.boundaries[-1] <= 10 + 200 / 4.0
    step = ticks.minor or ticks.major
    assert ticks.boundaries[0] - step < 10
    assert ticks.boundaries[-1] + step > 60
    assert all(b % step == 0 for b in ticks.boundaries)


def test_a_negative_start_counts_through_zero():
    """The overscroll margin shows scene space left of the image."""
    ticks = ruler_ticks(8.0, -20.0, 400.0, LABEL)
    majors = [b for b in ticks.boundaries if ticks.is_major(b)]
    assert majors[0] < 0 < majors[-1]
    assert 0 in majors
    assert ticks.is_major(-ticks.major)


def test_a_start_mid_pixel_keeps_the_first_boundary_inside():
    ticks = ruler_ticks(16.0, 3.5, 160.0, LABEL)
    assert ticks.boundaries[0] == 4
    ticks = ruler_ticks(16.0, -3.5, 160.0, LABEL)
    assert ticks.boundaries[0] == -3


def test_a_boundary_exactly_at_either_end_is_included():
    ticks = ruler_ticks(10.0, 0.0, 100.0, 5.0)
    assert ticks.boundaries[0] == 0
    assert ticks.boundaries[-1] == 10


@pytest.mark.parametrize("series", [DECIMAL, BINARY], ids=["decimal", "binary"])
@pytest.mark.parametrize("label_spacing", [0.0, -5.0, 0.001])
@pytest.mark.parametrize("scale", [ZOOM_STEPS[0], 1.0, ZOOM_STEPS[-1]])
def test_the_tick_count_is_bounded_by_the_ruler_whatever_is_asked(
    scale, label_spacing, series
):
    length = 1000.0
    ticks = ruler_ticks(scale, -123456.7, length, label_spacing, series=series)
    assert 0 < len(ticks.boundaries) <= length / MIN_TICK_SPACING + 1


def test_a_degenerate_ruler_draws_nothing():
    assert ruler_ticks(0.0, 0.0, 100.0, LABEL).boundaries == ()
    assert ruler_ticks(4.0, 0.0, 0.0, LABEL).boundaries == ()
    assert ruler_ticks(4.0, float("nan"), 100.0, LABEL).boundaries == ()


def _power_of_two(value: int) -> bool:
    return value > 0 and value & (value - 1) == 0


ALL_SCALES = sorted({*ZOOM_STEPS, *FRACTIONAL_STEPS})


def test_binary_majors_are_the_smallest_power_of_two_that_fits_a_label():
    broken = []
    for scale in ALL_SCALES:
        major = major_interval(scale, LABEL, series=BINARY)
        fits = major * scale >= LABEL
        smaller_fits = major > 1 and (major // 2) * scale >= LABEL
        if not _power_of_two(major) or not fits or smaller_fits:
            broken.append((scale, major))
    assert broken == []


def test_binary_minors_are_powers_of_two_dividing_the_major():
    broken = []
    seen_minor = False
    for scale in ALL_SCALES:
        major = major_interval(scale, LABEL, series=BINARY)
        minor = minor_interval(major, scale, series=BINARY)
        if minor is None:
            continue
        seen_minor = True
        if major % minor or not _power_of_two(minor) or minor * scale < MIN_MINOR_SPACING:
            broken.append((scale, major, minor))
    assert seen_minor
    assert broken == []


def test_binary_differs_from_decimal_at_one_to_one():
    assert major_interval(1.0, LABEL, series=BINARY) == 64
    assert major_interval(1.0, LABEL) == 50


def test_the_decimal_series_is_the_default_and_listed_first():
    assert RULER_STEP_MODES == ("decimal", "binary")
    assert major_interval(1 / 32, LABEL) == major_interval(1 / 32, LABEL, series=DECIMAL)
