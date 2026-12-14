"""GIMP gradients: reading a `.ggr` file into Gradient Map option values.
One-way: nothing here writes the format.

The file is GIMP's (Krita reads and ships it too): a `GIMP Gradient` line, an
optional `Name:` line, a segment count, then one line per segment holding its
left, middle and right positions, two RGBA end colours as floats 0..1, a
blending type, a colouring type and, from GIMP 2.4 on, two end-colour types.

**The colours are sRGB-encoded and blend as they stand**, which is Gradient
Map's sRGB blend: GIMP's own gradient code starts its conversion to linear
light from `R'G'B'`, and only when a tool asks for that blend, and its default
is the encoded values. Checked against GIMP 2.10's own 256 samples of every
stock gradient it and Krita ship: within one level on every channel.

**A linear RGB segment maps exactly.** Its middle is a stop's midpoint, whose
blend is GIMP's formula, so a segment needs only its two ends. Everything else
is fitted within a level (`fit_segment`): curved, sine and sphere blending, the
two hue walks, a middle outside the 5% to 95% a midpoint holds, and a segment
blending two alphas, since a stop's alpha weights its neighbours here and GIMP
blends colour and alpha separately.

**A step segment is a hard step at its middle**, and neighbouring segments
whose colours differ meet in one too.

**An end taking GIMP's foreground or background colour is refused**, since
this program has no such colours to put there, and a gradient that changes
with a colour picker cannot be a stop list. Every number is range-checked,
and `nan`, which GIMP's reader lets through, is refused.

Numpy and stdlib only and Qt-free, like the rest of `io/`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from daubed.core.gradient_map import (
    DEFAULT_MIDPOINT,
    INTERP_SRGB,
    MAX_STOPS,
    fit_segment,
    joined_stops,
    stops_preset,
)
from daubed.core.hsv import hsv_to_rgb, rgb_to_hsv

#: The most a gradient file may hold. GIMP's and Krita's largest are under 5 KB.
MAX_BYTES = 65536

MAX_SEGMENTS = 256

#: `GimpGradientSegmentType`.
BLEND_LINEAR, BLEND_CURVED, BLEND_SINE, BLEND_SPHERE_UP, BLEND_SPHERE_DOWN, BLEND_STEP = range(6)

#: `GimpGradientSegmentColor`.
COLOUR_RGB, COLOUR_HUE_CCW, COLOUR_HUE_CW = range(3)

#: `GIMP_GRADIENT_COLOR_FIXED`: the only end colour a stop list can hold.
END_FIXED = 0

#: GIMP's own guard against a segment or middle of no width.
_EPSILON = 1e-10

#: How far apart two neighbouring ends may be and still be one position.
_SEAM = 1e-5

_NUMBER = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
_COUNT = re.compile(r"\s*[0-9]{1,9}\s*\Z")
_TYPE = re.compile(r"[0-9]{1,3}\Z")


class GgrGradientError(ValueError):
    """A file is not a GIMP gradient this build can read. The message is
    user-worded."""


def _linear_factor(middle: float, pos: np.ndarray) -> np.ndarray:
    below = 0.5 * pos / max(middle, _EPSILON)
    above = 0.5 + 0.5 * (pos - middle) / max(1.0 - middle, _EPSILON)
    return np.where(pos <= middle, below, above)


def blend_factor(blending: int, middle: float, pos: np.ndarray) -> np.ndarray:
    """GIMP's factor from a segment's left colour to its right at `pos`, both
    `pos` and `middle` as fractions of the segment. A step is not handled
    here: it needs no fit."""
    if blending == BLEND_CURVED:
        if middle < _EPSILON:
            return np.ones_like(pos)
        if 1.0 - middle < _EPSILON:
            return np.zeros_like(pos)
        with np.errstate(divide="ignore"):
            return np.exp(-np.log(2.0) * np.log(pos) / np.log(middle))
    linear = _linear_factor(middle, pos)
    if blending == BLEND_SINE:
        return (np.sin(-np.pi / 2.0 + np.pi * linear) + 1.0) / 2.0
    if blending == BLEND_SPHERE_UP:
        return np.sqrt(np.maximum(1.0 - (linear - 1.0) ** 2, 0.0))
    if blending == BLEND_SPHERE_DOWN:
        return 1.0 - np.sqrt(np.maximum(1.0 - linear**2, 0.0))
    return linear


def _hue_walk(left: np.ndarray, right: np.ndarray, factor: np.ndarray, colouring: int):
    """GIMP's HSV blend, `(n, 3)` in 0..1: saturation and value straight, and
    hue the named way round, a full turn between two of the same hue."""
    left_hue, left_saturation, left_value = (float(c) for c in rgb_to_hsv(left))
    right_hue, right_saturation, right_value = (float(c) for c in rgb_to_hsv(right))
    if colouring == COLOUR_HUE_CCW:
        turn = right_hue - left_hue if left_hue < right_hue else 1.0 - (left_hue - right_hue)
    else:
        turn = left_hue - right_hue if right_hue < left_hue else 1.0 - (right_hue - left_hue)
        turn = -turn
    return hsv_to_rgb(
        (left_hue + turn * factor) % 1.0,
        left_saturation + (right_saturation - left_saturation) * factor,
        left_value + (right_value - left_value) * factor,
    )


@dataclass(frozen=True)
class Segment:
    """One line of a `.ggr`: positions and colours in the file's 0..1."""

    left: float
    middle: float
    right: float
    left_rgba: tuple
    right_rgba: tuple
    blending: int = BLEND_LINEAR
    colouring: int = COLOUR_RGB

    @property
    def relative_middle(self) -> float:
        return (self.middle - self.left) / (self.right - self.left)

    def colours(self, samples: np.ndarray) -> np.ndarray:
        """The `(n, 4)` levels 0..255 GIMP's formula gives at `samples` on
        the 0..255 axis. Never a step: `stops` handles those."""
        pos = np.asarray(samples, dtype=np.float64) / 255.0
        pos = np.clip((pos - self.left) / (self.right - self.left), 0.0, 1.0)
        factor = blend_factor(self.blending, self.relative_middle, pos)
        left, right = np.array(self.left_rgba), np.array(self.right_rgba)
        rgba = left + (right - left) * factor[:, None]
        if self.colouring != COLOUR_RGB:
            rgba[:, :3] = _hue_walk(left[:3], right[:3], factor, self.colouring)
        return rgba * 255.0

    def _step_stops(self) -> tuple:
        start, split, end = self.left * 255.0, self.middle * 255.0, self.right * 255.0
        left, right = (
            tuple(int(c) for c in np.rint(np.array(rgba) * 255.0))
            for rgba in (self.left_rgba, self.right_rgba)
        )
        run = [(split, right)]
        if split > start:
            run[:0] = [(start, left), (split, left)]
        if end > split:
            run.append((end, right))
        return tuple(run)

    def stops(self):
        """This segment as stops, on the 0..255 axis."""
        if self.blending == BLEND_STEP:
            return self._step_stops()
        straight = self.blending == BLEND_LINEAR and self.colouring == COLOUR_RGB
        return fit_segment(
            self.colours,
            self.left * 255.0,
            self.right * 255.0,
            midpoint=self.relative_middle if straight else DEFAULT_MIDPOINT,
            interpolation=INTERP_SRGB,
        )


def _number(text: str, where: str) -> float:
    if not _NUMBER.match(text):
        raise GgrGradientError(f"{where} holds {text!r}, not a number")
    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise GgrGradientError(f"{where} holds {text}, outside 0..1")
    return value


def _parse_segment(line: str, where: str) -> Segment:
    fields = line.split()
    if len(fields) not in (13, 15):
        raise GgrGradientError(f"{where} has {len(fields)} values, not 13 or 15")
    left, middle, right, *colours = (_number(text, where) for text in fields[:11])
    if not all(_TYPE.match(field) for field in fields[11:]):
        raise GgrGradientError(f"{where} ends in something that is not a type")
    blending, colouring, *ends = (int(field) for field in fields[11:])
    if not left <= middle <= right:
        raise GgrGradientError(f"{where} has its positions out of order")
    if blending > BLEND_STEP or colouring > COLOUR_HUE_CW:
        raise GgrGradientError(f"{where} names a blending or colouring this build does not know")
    if any(end != END_FIXED for end in ends):
        raise GgrGradientError(
            "it takes an end colour from GIMP's foreground or background, "
            "and there are no such colours here"
        )
    return Segment(
        left, middle, right, tuple(colours[:4]), tuple(colours[4:]), blending, colouring
    )


def parse_segments(text: str) -> tuple[str, list[Segment]]:
    """The file's `Name:` (empty when it has none) and its segments, which
    run from 0 to 1 without a gap. Raises `GgrGradientError` otherwise."""
    lines = [line.strip() for line in text.splitlines()]
    while lines and not lines[-1]:
        lines.pop()
    if not lines or not lines[0].startswith("GIMP Gradient"):
        raise GgrGradientError("the file does not start with 'GIMP Gradient'")
    at = 1
    name = ""
    if at < len(lines) and lines[at].startswith("Name:"):
        name = lines[at][len("Name:") :].strip()
        at += 1
    if at >= len(lines) or not _COUNT.match(lines[at]):
        raise GgrGradientError("the file has no segment count")
    count = int(lines[at])
    at += 1
    if not 1 <= count <= MAX_SEGMENTS:
        raise GgrGradientError(
            f"the file holds {count} segments, and this reads 1 to {MAX_SEGMENTS}"
        )
    if len(lines) - at != count:
        raise GgrGradientError(f"the file says {count} segments and holds {len(lines) - at}")
    segments = [_parse_segment(line, f"segment {k + 1}") for k, line in enumerate(lines[at:])]
    if abs(segments[0].left) > _SEAM or abs(segments[-1].right - 1.0) > _SEAM:
        raise GgrGradientError("the segments do not run from 0 to 1")
    for before, after in zip(segments, segments[1:]):
        if abs(before.right - after.left) > _SEAM:
            raise GgrGradientError("the segments leave a gap or overlap")
    return name, segments


def _seamed(segments: list[Segment]) -> list[Segment]:
    """`segments` with the ends snapped to 0, 1 and each other, so a seam the
    file wrote a rounding apart is one position, and any of no width gone."""
    edges = [0.0, *(segment.left for segment in segments[1:]), 1.0]
    kept = []
    for segment, left, right in zip(segments, edges, edges[1:]):
        if right - left < _EPSILON:
            continue
        middle = min(max(segment.middle, left), right)
        kept.append(
            Segment(
                left,
                middle,
                right,
                segment.left_rgba,
                segment.right_rgba,
                segment.blending,
                segment.colouring,
            )
        )
    return kept


def read_ggr_gradient_bytes(data: bytes, stem: str) -> tuple[str, dict]:
    """`(name, values)` for the gradient `data` holds, named by its `Name:`
    line, else `stem`, or `GgrGradientError` saying why it is not one."""
    if len(data) > MAX_BYTES:
        raise GgrGradientError(f"the file is over {MAX_BYTES // 1024} KB, too large for a gradient")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise GgrGradientError("the file is not UTF-8 text") from exc
    name, segments = parse_segments(text)
    kept = _seamed(segments)
    if not kept:
        raise GgrGradientError("every segment has no width")
    stops = joined_stops(segment.stops() for segment in kept)
    if len(stops) > MAX_STOPS:
        raise GgrGradientError(
            f"held within a level it needs {len(stops)} stops, "
            f"and a gradient here holds at most {MAX_STOPS}"
        )
    return name or stem, stops_preset(stops, INTERP_SRGB)


def read_ggr_gradient(path) -> tuple[str, dict]:
    """`(name, values)` for the gradient at `path`. Raises `GgrGradientError`
    for a file that is not one, and `OSError` for one that cannot be read."""
    path = Path(path)
    with path.open("rb") as handle:
        data = handle.read(MAX_BYTES + 1)
    return read_ggr_gradient_bytes(data, path.stem)


__all__ = [
    "BLEND_CURVED",
    "BLEND_LINEAR",
    "BLEND_SINE",
    "BLEND_SPHERE_DOWN",
    "BLEND_SPHERE_UP",
    "BLEND_STEP",
    "COLOUR_HUE_CCW",
    "COLOUR_HUE_CW",
    "COLOUR_RGB",
    "GgrGradientError",
    "MAX_BYTES",
    "MAX_SEGMENTS",
    "Segment",
    "blend_factor",
    "parse_segments",
    "read_ggr_gradient",
    "read_ggr_gradient_bytes",
]
