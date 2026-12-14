"""Which ticks a canvas ruler draws, and how far apart. Pure math: **no Qt
import in this module**, like `viewport.py`, so it is testable as plain Python.

The ruler widget measures its own font and hands the result in as a label
spacing in logical pixels; everything here works in scene coordinates (image
pixels) and logical pixels, and never touches a widget.

**Major intervals come from a `TickSeries`**: `DECIMAL` runs 1, 2, 5, 10,
20, 50, ... and `BINARY` runs 1, 2, 4, 8, 16, ... (so labels land on texture
and flat sizes). Within the series the smallest interval whose on-screen
length clears the label spacing is used, so labels never overlap and are as
dense as they can be: every pixel is labelled at 64x, and the interval
reaches the thousands at 1/32.

**A minor interval is optional.** The finest whole-pixel subdivision of the
major the series offers (Decimal: tenths, fifths, then halves; Binary:
eighths, quarters, then halves) whose ticks stay `MIN_MINOR_SPACING` apart
on screen, or none when even halves would crowd.

**The tick count is bounded by the ruler's length, never by the image's.**
No interval lands closer than `MIN_TICK_SPACING` logical pixels whatever the
caller passes, so a paint loop can never grow with a huge image or a tiny
zoom.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

#: Closest two minor ticks may sit, in logical pixels.
MIN_MINOR_SPACING = 4.0

#: Closest any two ticks may sit, in logical pixels, whatever the caller
#: asks for. What bounds a ruler's tick count by its length.
MIN_TICK_SPACING = 2.0

#: Past this an interval is not a number anyone reads; it stops the search.
_LARGEST_INTERVAL = 10**15


@dataclass(frozen=True)
class TickSeries:
    """Which numbers a ruler counts in: majors are `bases` times a power of
    `radix`, minors divide a major by one of `minor_divisions`, finest first."""

    bases: tuple[int, ...]
    radix: int
    minor_divisions: tuple[int, ...]


DECIMAL = TickSeries((1, 2, 5), 10, (10, 5, 2))
BINARY = TickSeries((1,), 2, (8, 4, 2))

#: Every series by its settings name, in menu order.
RULER_STEP_SERIES: dict[str, TickSeries] = {"decimal": DECIMAL, "binary": BINARY}
RULER_STEP_MODES: tuple[str, ...] = tuple(RULER_STEP_SERIES)

#: Decimal's fields under the names they had before series existed.
MAJOR_BASES: tuple[int, ...] = DECIMAL.bases
MINOR_DIVISIONS: tuple[int, ...] = DECIMAL.minor_divisions


@dataclass(frozen=True)
class RulerTicks:
    """What one ruler draws.

    `boundaries` are every tick's scene coordinate in view, ascending: the
    multiples of `minor` (or of `major` when there is no minor). A boundary
    is a major tick, and carries a label, when `is_major` says so.
    """

    major: int
    minor: int | None
    boundaries: tuple[int, ...]

    def is_major(self, boundary: int) -> bool:
        return boundary % self.major == 0


def major_interval(
    scale: float, label_spacing: float, *, series: TickSeries = DECIMAL
) -> int:
    """The smallest interval in `series` (Decimal: 1, 2, 5 x 10^n) at least
    `label_spacing` logical pixels long at `scale`, and never shorter than
    `MIN_TICK_SPACING`. If none fits, the last interval tried, so it stays in
    the series."""
    needed = max(float(label_spacing), MIN_TICK_SPACING)
    power = 1
    interval = 1
    while power <= _LARGEST_INTERVAL:
        for base in series.bases:
            interval = base * power
            if interval * scale >= needed:
                return interval
        power *= series.radix
    return interval


def minor_interval(
    major: int, scale: float, *, series: TickSeries = DECIMAL
) -> int | None:
    """The finest whole-pixel division of `major` among `series`' divisions
    whose ticks are at least `MIN_MINOR_SPACING` apart at `scale`, or None if
    none is."""
    for division in series.minor_divisions:
        if major % division:
            continue
        step = major // division
        if step * scale >= MIN_MINOR_SPACING:
            return step
    return None


def ruler_ticks(
    scale: float,
    start: float,
    length: float,
    label_spacing: float,
    *,
    series: TickSeries = DECIMAL,
) -> RulerTicks:
    """The ticks for a ruler `length` logical pixels long whose first pixel
    shows scene coordinate `start`, at `scale` logical pixels per image pixel.

    A boundary exactly at either end of the ruler is included.
    """
    if scale <= 0 or not math.isfinite(scale):
        return RulerTicks(1, None, ())
    major = major_interval(scale, label_spacing, series=series)
    minor = minor_interval(major, scale, series=series)
    step = minor or major
    if length <= 0 or not math.isfinite(start):
        return RulerTicks(major, minor, ())
    end = start + length / scale
    first = math.ceil(start / step)
    last = math.floor(end / step)
    # Belt to `MIN_TICK_SPACING`'s braces: float edge cases cannot add more.
    cap = int(length // MIN_TICK_SPACING) + 1
    last = min(last, first + cap - 1)
    return RulerTicks(major, minor, tuple(k * step for k in range(first, last + 1)))


__all__ = [
    "BINARY",
    "DECIMAL",
    "MAJOR_BASES",
    "MINOR_DIVISIONS",
    "MIN_MINOR_SPACING",
    "MIN_TICK_SPACING",
    "RULER_STEP_MODES",
    "RULER_STEP_SERIES",
    "RulerTicks",
    "TickSeries",
    "major_interval",
    "minor_interval",
    "ruler_ticks",
]
