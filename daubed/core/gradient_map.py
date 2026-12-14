"""Gradient Map math: a stop list, the ramp it describes, and the lookups
that map a colour onto that ramp.

Qt-free, like the rest of `core/`. `ops/gradient_map.py` is the operation
shell and `core/metallize.py` builds its material looks on the same ramp.

**A stop is `(position, colour)` or `(position, colour, midpoint)`**, the
position a real number 0..255 on the ramp's axis and the colour `(r, g, b)`
or `(r, g, b, a)`. Four channels are allowed only where the caller says so
(`validate_stops(alpha=True)`), and a midpoint likewise
(`midpoints=True`). Stops are kept sorted by position, and **two stops may
share a position**: that is a hard step, which a banded metal needs. At a
shared position the later stop wins from that position on, so the earlier
one only ends the segment arriving there. A list holds 2 to 256 stops
(`MIN_STOPS`, `MAX_STOPS`), so a whole palette range fits, one stop per entry.

**A midpoint is where, as a fraction of the gap to the next stop, the two
colours blend 50/50** (0.05..0.95, default 0.5). A segment's `t` is remapped
piecewise linearly to put 0.5 there, then blended as usual: GIMP's "linear"
segment with a middle point, so a `.ggr` segment maps over without loss.
CSS colour hints use a power curve instead, which has no knot for Smooth to
pass through. The last stop's midpoint and a hard step's have no gap to
divide, so they canonicalise to 0.5, and a list whose midpoints are all 0.5
canonicalises to plain pairs, which keeps every older list equal to itself.

**Five ways to blend between stops.** sRGB is the original ramp, kept
formula for formula: between two opaque stops it is `left + (right - left)
* t`, because the alpha-weighted form below equals it only in exact
arithmetic and moves a rounding boundary on about one random stop list in
six, which would change what an old macro replays to. Linear light is how
Paint.NET's Gradient Mapping plugin blends. OKLab (Björn Ottosson's,
https://bottosson.github.io/posts/oklab/) blends perceptually evenly, and
leaves the sRGB gamut on about 1 random stop pair in 60, so it is clipped
per channel in linear light. The two hue blends walk HSV hue the short or
long way round the wheel (CSS Color 4's rules), with saturation and value
blended as levels; a grey stop has no hue and takes its partner's. Every
segment that involves alpha, in any space, hue included, weights each side
by its alpha so that a transparent stop does not tint its neighbours.

**Smooth** runs a monotone cubic (Fritsch-Carlson, with the weighted
harmonic mean slopes and three-point ends scipy's `PchipInterpolator` uses)
through the stops in the blend's own coordinates, so it never overshoots a
pair of neighbouring stops. It needs every stop opaque and a blend without
a hue angle: through a transparent stop a premultiplied cubic runs colour
past its stops, and a grey stop's borrowed hue differs per side. A run of
stops splits at every hard step, and a two-stop run is the straight segment
byte for byte. Curves' spline in `core/tone_curve.py` is not reused: it takes
averaged tangents with a circle limiter on a fixed grid of one channel, where
this one is vector-valued at any sample positions.

**Positions are float64 until the very end.** The image's position goes
through the input range, Offset, Repeat, Steps and Reverse (`position_map`,
`gradient_lookup`) without rounding, and only the final colour is rounded,
so the whole chain folds into a 256-entry table and costs one gather per
pixel. Dithered steps are the one stage that depends on where a pixel is,
so they fold into two tables and a per-position dither level instead.

**A foreign gradient is fitted, not stored.** GIMP's curved segments and hue
walks, or a transparent stop that does not tint its neighbours, have no stop
list that equals them, so `fit_stops` keeps the fewest stops whose straight
blend stays within a level at every sample. It compares at every sample, not
only at the stops it keeps: a chord is exact at its own ends whatever it does
between them. `fit_segment` tries a segment's two ends first, so what a stop
list can hold exactly is held exactly, and `joined_stops` keeps a jump between
segments a hard step, since a fit across one would be a steep ramp.

**The luma index is Greyscale's own**, `luma_rgb`, rather than a second
rounding of the same Rec.601 sum. Over all 2^24 colours `np.round` and
`floor(x + 0.5)` disagree on 6,601 of them, so a re-derived index would map
those colours one step away from where the Greyscale adjustment puts
them, and a black-to-white Gradient Map would stop being the same edit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from daubed.core.histogram import mapped_histogram
from daubed.core.hsv import hsv_to_rgb, rgb_to_hsv
from daubed.core.options import MAX_STOPS, MIN_STOPS
from daubed.core.palette_ops import luma_rgb
from daubed.core.stamp import BAYER_8

#: `((position, (r, g, b)), ...)` or with `(r, g, b, a)` colours, sorted by
#: position, each stop optionally carrying a third element, its midpoint. A
#: position is an int when whole, else a float.
GradientStops = tuple[tuple, ...]

#: Photoshop's 5% to 95%.
MIDPOINT_RANGE = (0.05, 0.95)
DEFAULT_MIDPOINT = 0.5

BLACK_TO_WHITE: GradientStops = ((0, (0, 0, 0)), (255, (255, 255, 255)))

INTERP_SRGB = "srgb"
INTERP_LINEAR = "linear"
INTERP_OKLAB = "oklab"
INTERP_HUE_SHORT = "hsv_short"
INTERP_HUE_LONG = "hsv_long"
INTERPOLATIONS = (INTERP_SRGB, INTERP_LINEAR, INTERP_OKLAB, INTERP_HUE_SHORT, INTERP_HUE_LONG)
HUE_INTERPOLATIONS = (INTERP_HUE_SHORT, INTERP_HUE_LONG)

ALPHA_KEEP = "keep"
#: The alpha-mode value meaning "the image takes the ramp's alpha", shared so
#: a stops editor can tell when to draw that alpha without naming any one
#: operation's choices.
ALPHA_FROM_GRADIENT = "gradient"
ALPHA_MULTIPLY = "multiply"
ALPHA_MODES = (ALPHA_KEEP, ALPHA_FROM_GRADIENT, ALPHA_MULTIPLY)


def _rgba(stop) -> tuple:
    colour = stop[1]
    return (*colour, 255) if len(colour) == 3 else tuple(colour)


def _is_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_real(value, low, high) -> bool:
    if _is_int(value):
        return low <= value <= high
    if not isinstance(value, (float, np.floating)):
        return False
    return bool(np.isfinite(value)) and low <= value <= high


def _is_position(value) -> bool:
    return _is_real(value, 0, 255)


def validate_stops(stops, *, alpha: bool = False, midpoints: bool = False) -> str | None:
    """Why `stops` is not a usable stop list, or None if it is.

    The one definition of valid, shared by `GradientOption.clamp` and macro
    replay. Accepts lists as well as tuples, since every JSON round trip
    hands back lists. Order is not checked: a caller canonicalises by sorting.
    A colour may carry a fourth (alpha) channel only when `alpha` is true,
    and a stop a third element (its midpoint) only when `midpoints` is.
    """
    if not isinstance(stops, (list, tuple)):
        return "a gradient is a list of stops"
    if not MIN_STOPS <= len(stops) <= MAX_STOPS:
        return f"a gradient has {MIN_STOPS} to {MAX_STOPS} stops, not {len(stops)}"
    lengths = (3, 4) if alpha else (3,)
    sizes = (2, 3) if midpoints else (2,)
    for stop in stops:
        if not isinstance(stop, (list, tuple)) or len(stop) not in sizes:
            if midpoints:
                return "each stop is a position, a colour and an optional midpoint"
            return "each stop is a position and a colour"
        position, colour = stop[0], stop[1]
        if not _is_position(position):
            return f"a stop position is a number 0..255, not {position!r}"
        if not isinstance(colour, (list, tuple)) or len(colour) not in lengths:
            if alpha:
                return "each stop colour is three or four channels"
            return "each stop colour is three channels"
        for channel in colour:
            if not _is_int(channel) or not 0 <= channel <= 255:
                return f"a stop channel is a whole number 0..255, not {channel!r}"
        if len(stop) == 3 and not _is_real(stop[2], *MIDPOINT_RANGE):
            low, high = MIDPOINT_RANGE
            return f"a stop midpoint is a number {low}..{high}, not {stop[2]!r}"
    return None


def _canonical_position(position):
    value = float(position)
    return int(value) if value.is_integer() else value


def canonical_stops(stops) -> GradientStops:
    """`stops` as sorted tuples. Stable, so stops sharing a position keep
    their order, which decides which side of a hard step each is on.
    Validate first: this coerces without checking.

    A whole position is an int, any other a float. Colours are all three
    channels when every stop is opaque, else all four, and stops are all
    pairs when every midpoint is 0.5, else all carry a float midpoint, so
    every list that was valid before alpha stops or midpoints existed
    canonicalises to itself. The last stop's midpoint, and that of a stop
    followed by one at the same position, become 0.5: neither has a gap.
    """
    parsed = []
    for stop in stops:
        rgba = tuple(int(c) for c in stop[1][:4])
        if len(rgba) == 3:
            rgba = (*rgba, 255)
        midpoint = float(stop[2]) if len(stop) > 2 else DEFAULT_MIDPOINT
        parsed.append([_canonical_position(stop[0]), rgba, midpoint])
    parsed.sort(key=lambda stop: stop[0])
    for index, stop in enumerate(parsed):
        if index == len(parsed) - 1 or parsed[index + 1][0] == stop[0]:
            stop[2] = DEFAULT_MIDPOINT
    opaque = all(rgba[3] == 255 for _position, rgba, _midpoint in parsed)
    if all(midpoint == DEFAULT_MIDPOINT for _position, _rgba, midpoint in parsed):
        return tuple(
            (position, rgba[:3] if opaque else rgba) for position, rgba, _midpoint in parsed
        )
    return tuple(
        (position, rgba[:3] if opaque else rgba, midpoint) for position, rgba, midpoint in parsed
    )


def srgb_to_linear(levels: np.ndarray) -> np.ndarray:
    """sRGB levels 0..255 as linear light 0..1 (the sRGB transfer function)."""
    v = np.asarray(levels, dtype=np.float64) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Linear light as unrounded sRGB levels 0..255, clamped to range."""
    v = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return 255.0 * np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)


_LINEAR_TO_LMS = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
_LMS_TO_OKLAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)
_OKLAB_TO_LMS = np.array(
    [
        [1.0, 0.3963377774, 0.2158037573],
        [1.0, -0.1055613458, -0.0638541728],
        [1.0, -0.0894841775, -1.2914855480],
    ]
)
_LMS_TO_LINEAR = np.array(
    [
        [4.0767416621, -3.3077115913, 0.2309699292],
        [-1.2684380046, 2.6097574011, -0.3413193965],
        [-0.0041960863, -0.7034186147, 1.7076147010],
    ]
)


def linear_to_oklab(linear: np.ndarray) -> np.ndarray:
    """Linear-light sRGB `(..., 3)` as OKLab `(L, a, b)`, Ottosson's matrices."""
    lms = np.asarray(linear, dtype=np.float64) @ _LINEAR_TO_LMS.T
    return np.cbrt(lms) @ _LMS_TO_OKLAB.T


def oklab_to_linear(lab: np.ndarray) -> np.ndarray:
    """OKLab `(..., 3)` as linear-light sRGB, unclipped: it can leave 0..1."""
    lms = np.asarray(lab, dtype=np.float64) @ _OKLAB_TO_LMS.T
    return (lms**3) @ _LMS_TO_LINEAR.T


def _to_space(levels: np.ndarray, interpolation: str) -> np.ndarray:
    """sRGB levels in the straight coordinates a non-hue blend works in."""
    if interpolation == INTERP_SRGB:
        return np.asarray(levels, dtype=np.float64)
    linear = srgb_to_linear(levels)
    return linear if interpolation == INTERP_LINEAR else linear_to_oklab(linear)


def _from_space(coords: np.ndarray, interpolation: str) -> np.ndarray:
    """`_to_space` undone, as unrounded levels; OKLab clips in linear light."""
    if interpolation == INTERP_SRGB:
        return coords
    if interpolation == INTERP_LINEAR:
        return linear_to_srgb(coords)
    return linear_to_srgb(oklab_to_linear(coords))


def _parsed(stops):
    """Canonical `stops` as float arrays: positions, RGBA colours, midpoints."""
    ordered = canonical_stops(stops)
    positions = np.array([float(stop[0]) for stop in ordered])
    colours = np.array(
        [(*stop[1], 255) if len(stop[1]) == 3 else stop[1] for stop in ordered], dtype=np.float64
    )
    midpoints = np.array(
        [stop[2] if len(stop) > 2 else DEFAULT_MIDPOINT for stop in ordered], dtype=np.float64
    )
    return positions, colours, midpoints


def _remap(t: np.ndarray, midpoint: float) -> np.ndarray:
    """A segment's `t` moved piecewise linearly so 0.5 lands at `midpoint`."""
    if midpoint == DEFAULT_MIDPOINT:
        return t
    return np.where(
        t < midpoint, 0.5 * t / midpoint, 0.5 + 0.5 * (t - midpoint) / (1.0 - midpoint)
    )


def _hue_arc(left_hsv, right_hsv, interpolation: str) -> tuple[float, float]:
    """The segment's starting hue and signed travel, in degrees.

    A grey stop (saturation 0) has no hue and takes its partner's, CSS's
    "powerless" rule. The direction rules are CSS Color 4's, so the long way
    between two stops of one hue is a full turn and 180 degrees apart goes
    the same way under both.
    """
    left_hue, right_hue = left_hsv[0] * 360.0, right_hsv[0] * 360.0
    if left_hsv[1] == 0:
        left_hue = right_hue
    if right_hsv[1] == 0:
        right_hue = left_hue
    travel = right_hue - left_hue
    if interpolation == INTERP_HUE_SHORT:
        if travel > 180:
            travel -= 360
        elif travel < -180:
            travel += 360
    elif 0 < travel < 180:
        travel -= 360
    elif -180 < travel <= 0:
        travel += 360
    return left_hue, travel


def _straight(out, rows, t, index, colours, hsv, interpolation) -> None:
    """Fill `out[rows]` with the segment from stop `index` to the next at `t`."""
    left, right = colours[index], colours[index + 1]
    if interpolation == INTERP_SRGB and left[3] == 255 and right[3] == 255:
        out[rows] = left + (right - left) * t
        return
    left_weight = (1.0 - t) * left[3]
    right_weight = t * right[3]
    total = left_weight + right_weight
    safe = np.where(total > 0, total, 1.0)
    left_weight = np.where(total > 0, left_weight / safe, 1.0 - t)
    right_weight = np.where(total > 0, right_weight / safe, t)
    if interpolation == INTERP_LINEAR:
        rgb = linear_to_srgb(
            srgb_to_linear(left[:3]) * left_weight + srgb_to_linear(right[:3]) * right_weight
        )
    elif interpolation == INTERP_OKLAB:
        lab = (
            linear_to_oklab(srgb_to_linear(left[:3])) * left_weight
            + linear_to_oklab(srgb_to_linear(right[:3])) * right_weight
        )
        rgb = _from_space(lab, INTERP_OKLAB)
    elif interpolation in HUE_INTERPOLATIONS:
        start, travel = _hue_arc(hsv[index], hsv[index + 1], interpolation)
        hue = ((start + travel * right_weight[:, 0]) % 360.0) / 360.0
        saturation = hsv[index, 1] * left_weight[:, 0] + hsv[index + 1, 1] * right_weight[:, 0]
        value = hsv[index, 2] * left_weight[:, 0] + hsv[index + 1, 2] * right_weight[:, 0]
        rgb = 255.0 * hsv_to_rgb(hue, saturation, value)
    else:
        rgb = left[:3] * left_weight + right[:3] * right_weight
    out[rows, :3] = rgb
    out[rows, 3] = (left[3] * (1.0 - t) + right[3] * t)[:, 0]


def _monotone_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fritsch-Carlson slopes at each knot, per column of `y`, as scipy's
    `PchipInterpolator` takes them: zero at a local extremum, else the
    weighted harmonic mean of the neighbouring secants, three-point ends."""
    h = np.diff(x)[:, None]
    m = np.diff(y, axis=0) / h
    slopes = np.zeros_like(y)
    with np.errstate(divide="ignore", invalid="ignore"):
        w1 = 2 * h[1:] + h[:-1]
        w2 = h[1:] + 2 * h[:-1]
        mean = (w1 / m[:-1] + w2 / m[1:]) / (w1 + w2)
        flat = (np.sign(m[1:]) != np.sign(m[:-1])) | (m[1:] == 0) | (m[:-1] == 0)
        slopes[1:-1] = np.where(flat, 0.0, 1.0 / mean)
    slopes[0] = _end_slope(h[0], h[1], m[0], m[1])
    slopes[-1] = _end_slope(h[-1], h[-2], m[-1], m[-2])
    return slopes


def _end_slope(h0, h1, m0, m1) -> np.ndarray:
    slope = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
    wrong_way = np.sign(slope) != np.sign(m0)
    too_steep = (np.sign(m0) != np.sign(m1)) & (np.abs(slope) > 3 * np.abs(m0))
    return np.where(wrong_way, 0.0, np.where(too_steep, 3 * m0, slope))


def _hermite(x, y, slopes, samples) -> np.ndarray:
    """The cubic Hermite through `(x, y)` with `slopes`, at `samples`."""
    j = np.clip(np.searchsorted(x, samples, side="right") - 1, 0, len(x) - 2)
    h = (x[j + 1] - x[j])[:, None]
    s = ((samples - x[j]) / (x[j + 1] - x[j]))[:, None]
    s2, s3 = s * s, s * s * s
    return (
        (2 * s3 - 3 * s2 + 1) * y[j]
        + (s3 - 2 * s2 + s) * h * slopes[j]
        + (3 * s2 - 2 * s3) * y[j + 1]
        + (s3 - s2) * h * slopes[j + 1]
    )


def _smooth_runs(positions, colours, midpoints, interpolation) -> dict:
    """`{left stop index: (knots, values, slopes)}` for every segment that
    Smooth curves. A run of stops ends at each hard step, and a run of two
    knots is left out, so it takes the straight segment's own code."""
    coords = _to_space(colours[:, :3], interpolation)
    runs = {}
    start = 0
    count = len(positions)
    for end in range(1, count + 1):
        if end < count and positions[end] != positions[end - 1]:
            continue
        knots, values = [], []
        for index in range(start, end):
            knots.append(positions[index])
            values.append(coords[index])
            if index == end - 1 or midpoints[index] == DEFAULT_MIDPOINT:
                continue
            gap = positions[index + 1] - positions[index]
            middle = positions[index] + midpoints[index] * gap
            if positions[index] < middle < positions[index + 1]:
                knots.append(middle)
                values.append(coords[index] + (coords[index + 1] - coords[index]) * 0.5)
        if len(knots) > 2:
            x, y = np.array(knots), np.array(values)
            curve = (x, y, _monotone_slopes(x, y))
            runs.update(dict.fromkeys(range(start, end - 1), curve))
        start = end
    return runs


def evaluate_ramp(
    stops, samples, interpolation: str = INTERP_SRGB, smooth: bool = False
) -> np.ndarray:
    """The `(n, 4)` uint8 colours `stops` describe at float `samples` 0..255.

    A sample lies between the last stop at or before it and the first at or
    after it; where those share a position the later stop's colour is taken
    outright, which gives hard steps and holds the end colours flat outside
    the end stops. Rounded with `np.rint` (the Gradient tool's `lerp_rgba`
    convention), clipped first. `smooth` needs every stop opaque and a
    blend without a hue angle, and raises otherwise: an operation coerces
    it off before it gets here.
    """
    if interpolation not in INTERPOLATIONS:
        raise ValueError(f"unknown interpolation {interpolation!r}")
    positions, colours, midpoints = _parsed(stops)
    if smooth and interpolation in HUE_INTERPOLATIONS:
        raise ValueError("Smooth needs a blend without a hue angle")
    if smooth and np.any(colours[:, 3] != 255):
        raise ValueError("Smooth needs every stop opaque")
    samples = np.asarray(samples, dtype=np.float64).reshape(-1)
    hsv = None
    if interpolation in HUE_INTERPOLATIONS:
        hsv = np.stack(rgb_to_hsv(colours[:, :3] / 255.0), axis=-1)
    runs = _smooth_runs(positions, colours, midpoints, interpolation) if smooth else {}
    count = len(positions)
    before = np.maximum(np.searchsorted(positions, samples, side="right") - 1, 0)
    after = np.minimum(np.searchsorted(positions, samples, side="left"), count - 1)
    ramp = colours[before].copy()
    between = positions[before] != positions[after]
    for left_index in np.unique(before[between]):
        rows = between & (before == left_index)
        if left_index in runs:
            curve = _hermite(*runs[left_index], samples[rows])
            ramp[rows, :3] = _from_space(curve, interpolation)
            continue
        left_pos, right_pos = positions[left_index], positions[left_index + 1]
        t = ((samples[rows] - left_pos) / (right_pos - left_pos))[:, None]
        t = _remap(t, midpoints[left_index])
        _straight(ramp, rows, t, left_index, colours, hsv, interpolation)
    return np.rint(np.clip(ramp, 0.0, 255.0)).astype(np.uint8)


_RAMP_SAMPLES = np.arange(256, dtype=np.float64)


def build_ramp_rgba(
    stops, reverse: bool = False, interpolation: str = INTERP_SRGB, smooth: bool = False
) -> np.ndarray:
    """The `(256, 4)` uint8 ramp `stops` describes, `evaluate_ramp` sampled at
    0..255. `reverse` flips the built ramp end to end."""
    out = evaluate_ramp(stops, _RAMP_SAMPLES, interpolation, smooth)
    return out[::-1].copy() if reverse else out


def build_ramp(
    stops, reverse: bool = False, interpolation: str = INTERP_SRGB, smooth: bool = False
) -> np.ndarray:
    """The `(256, 3)` uint8 colour part of `build_ramp_rgba`."""
    return build_ramp_rgba(stops, reverse, interpolation, smooth)[:, :3].copy()


def luma_index(rgb: np.ndarray) -> np.ndarray:
    """Each colour's Rec.601 luma as a uint8 ramp position, exactly as
    Greyscale rounds it. Any leading shape, last axis RGB."""
    return luma_rgb(rgb)[..., 0]


def ramp_transform(ramp: np.ndarray):
    """An `RgbTransform` looking each colour's luma up in `ramp`.

    Shape-agnostic, like `tone_curve.rgb_transform`: it serves the `(N, 3)`
    of a palette or selection and the `(H, W, 3)` of a whole layer alike.
    """
    table = np.asarray(ramp, dtype=np.uint8)
    if table.shape != (256, 3):
        raise ValueError(f"expected a (256, 3) ramp, got {table.shape}")

    def transform(rgb: np.ndarray) -> np.ndarray:
        return table[luma_index(rgb)]

    return transform


CHANNEL_LUMA = "luma"
CHANNEL_ALPHA = "alpha"
CHANNELS = (
    CHANNEL_LUMA,
    "red",
    "green",
    "blue",
    CHANNEL_ALPHA,
    "cyan",
    "magenta",
    "yellow",
    "black",
    "hue",
    "saturation",
    "value",
)

#: Paint.NET Gradient Mapping's `InputChannel` letters, onto `CHANNELS`.
PDN_CHANNELS = dict(zip("LRGBACMYKHSV", CHANNELS))

_DIRECT = {"red": 0, "green": 1, "blue": 2, CHANNEL_ALPHA: 3}
_BAND_PIXELS = 1 << 18


# The integer channel positions below (every channel but luma) follow
# pyrochild's Paint.NET Gradient Mapping plugin
# (https://github.com/bsneeze/pdn-gradientmapping), MIT-licensed, which
# carries these notices:
#
# Copyright (c) 2007, 2016 Zach Walker
# Copyright (c) 2007, 2008 Ed Harvey (ColorBgraBlender.cs, SrgbGamma.cs)
# Copyright (C) dotPDN LLC, Rick Brewster, and contributors. All Rights
# Reserved. (the paint.net header of the same two files)
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the
# "Software"), to deal in the Software without restriction, including
# without limitation the rights to use, copy, modify, merge, publish,
# distribute, sublicense, and/or sell copies of the Software, and to permit
# persons to whom the Software is furnished to do so, subject to the
# following conditions:
#
# The above copyright notice and this permission notice shall be included
# in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
# OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN
# NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
# DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
# OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE
# USE OR OTHER DEALINGS IN THE SOFTWARE.
def _position(pixels: np.ndarray, channel: str) -> np.ndarray:
    if channel == CHANNEL_LUMA:
        return luma_index(pixels[..., :3])
    if channel in _DIRECT:
        return pixels[..., _DIRECT[channel]].astype(np.uint8)
    rgb = pixels[..., :3].astype(np.int32)
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    top = rgb.max(axis=-1)
    if channel == "value":
        out = top
    elif channel == "black":
        out = 255 - top
    elif channel in ("cyan", "magenta", "yellow"):
        out = top - rgb[..., ("cyan", "magenta", "yellow").index(channel)]
    else:
        delta = top - rgb.min(axis=-1)
        divisor = np.where(delta == 0, 1, delta)
        if channel == "saturation":
            out = 255 * delta // np.where(top == 0, 1, top)
        else:
            hue = np.where(
                red == top,
                255 * (green - blue) // divisor,
                np.where(
                    green == top,
                    512 + 255 * (blue - red) // divisor,
                    1024 + 255 * (red - green) // divisor,
                ),
            )
            out = np.where(hue < 0, hue + 1536, hue) // 6
        out = np.where(delta == 0, 0, out)
    return out.astype(np.uint8)


def channel_position(pixels: np.ndarray, channel: str) -> np.ndarray:
    """Each pixel's uint8 position on the ramp, read from `channel`. Any
    leading shape, last axis RGB or RGBA (`alpha` needs RGBA).

    `luma` is Greyscale's own luma. The rest follow Paint.NET's
    Gradient Mapping plugin in exact integer arithmetic: cyan, magenta and
    yellow are the channel's distance below the largest one, black is
    `255 - max`, and hue runs a full circle in 256 steps, so an offset with
    wrap rotates it exactly. Input is read in bands along its first axis, an
    `(H, W, C)` image and a hard selection's flat `(N, C)` pixels alike, so a
    large hue lookup never holds several whole-image temporaries.
    """
    if channel not in CHANNELS:
        raise ValueError(f"unknown channel {channel!r}")
    pixels = np.asarray(pixels)
    if channel == CHANNEL_ALPHA and pixels.shape[-1] != 4:
        raise ValueError("mapping by alpha needs RGBA pixels")
    if pixels.ndim < 2:
        return _position(pixels, channel)
    per_row = int(np.prod(pixels.shape[1:-1], dtype=np.int64))
    band = max(1, _BAND_PIXELS // max(1, per_row))
    if pixels.shape[0] <= band:
        return _position(pixels, channel)
    out = np.empty(pixels.shape[:-1], dtype=np.uint8)
    for row in range(0, pixels.shape[0], band):
        out[row : row + band] = _position(pixels[row : row + band], channel)
    return out


REPEAT_RANGE = (1, 16)


@dataclass(frozen=True)
class Placement:
    """Where an image's positions land on the gradient: the input range
    (`black`, `white`), `offset` with `wrap`, and `repeat` copies of the
    gradient, every other one reversed when `mirror`. The defaults change
    nothing. A Full cycle frame's `offset` may be fractional: `position_map`
    never rounds, so even steps stay even."""

    black: int = 0
    white: int = 255
    offset: float = 0
    wrap: bool = True
    repeat: int = 1
    mirror: bool = False


def position_map(placement: Placement) -> np.ndarray:
    """The `(256,)` float64 gradient position each input position 0..255 goes
    to, before Steps and Reverse. Never rounded, so no stage accumulates
    rounding into the next.

    The input range comes first, so Offset slides the ramp rather than
    duplicating the black and white points (`white <= black` widens to
    `black + 1`, `levels_lut`'s rule). Offset comes before Repeat, so it
    slides the image along the repeated axis. Repeat sends the last input to
    the ramp's end.
    """
    if placement.repeat < 1:
        raise ValueError(f"repeat must be at least 1, not {placement.repeat}")
    black = float(placement.black)
    white = max(float(placement.white), black + 1.0)
    x = np.clip((_RAMP_SAMPLES - black) / (white - black), 0.0, 1.0) * 255.0
    if placement.wrap:
        x = np.minimum((x + placement.offset) % 256.0, 255.0)
    else:
        x = np.clip(x + placement.offset, 0.0, 255.0)
    count = int(placement.repeat)
    scaled = x / 255.0 * count
    copy = np.minimum(np.floor(scaled), count - 1)
    local = scaled - copy
    if placement.mirror:
        local = np.where(copy % 2 == 1, 1.0 - local, local)
    return local * 255.0


STEPS_OFF = "off"
STEPS_FLAT = "flat"
STEPS_DITHER = "dither"
STEPS_MODES = (STEPS_OFF, STEPS_FLAT, STEPS_DITHER)


@dataclass(frozen=True)
class RampDrawing:
    """How a stops editor draws its gradient: the blend, Smooth, `steps` flat
    bands (0 for continuous), and whether the ramp's alpha shows because the
    image takes it. The defaults are an opaque, straight sRGB ramp.

    Only the gradient itself, never where an image lands on it: Reverse, the
    input range, Offset and Repeat are left out, and dithered steps draw
    flat, since a dither stretched across a bar of any width does not read.
    """

    interpolation: str = INTERP_SRGB
    smooth: bool = False
    steps: int = 0
    show_alpha: bool = False


@dataclass(frozen=True)
class StopsSource:
    """A stop list a stops editor can offer in place of its own, such as a
    palette range's: `label` names it in a menu. `stops` is None where it
    cannot be offered for this image, and `reason` then says why, so the
    editor can show it greyed with the reason rather than leave it out."""

    label: str
    stops: GradientStops | None
    reason: str = ""

    def __post_init__(self) -> None:
        if self.stops is None and not self.reason:
            raise ValueError(f"{self.label!r} has no stops and no reason why")


@dataclass(frozen=True, eq=False)
class GradientLookup:
    """The whole position chain folded into tables, indexed by a pixel's
    uint8 position. `lower` is the `(256, 4)` colour; with dithered steps
    `upper` is the band above and `level` the `(256,)` uint8 dither level, a
    pixel taking `upper` where its Bayer value is below `level`."""

    lower: np.ndarray
    upper: np.ndarray | None = None
    level: np.ndarray | None = None


def gradient_lookup(
    stops,
    *,
    interpolation: str = INTERP_SRGB,
    smooth: bool = False,
    reverse: bool = False,
    placement: Placement = Placement(),
    steps: str = STEPS_OFF,
    step_count: int = 4,
) -> GradientLookup:
    """`position_map`, then Steps, then Reverse, then the gradient.

    Flat steps take band `floor(v + 0.5)` of `v = x / 255 * (count - 1)`, so
    the end bands are half width, like Posterize. Dithered steps pick band
    `floor(v)` or the one above it, the upper where the fraction `f` reaches
    the pixel's Bayer threshold `(B + 0.5) / 64`: in integers, where
    `B < floor(64 * f + 0.5)`, the same rule. A pixel at fraction `f` then
    picks the upper band exactly where `stamp.stipple_mask` stipples coverage
    `f`, barring exact ties, so it lines up with a stippled brush.
    """
    if steps not in STEPS_MODES:
        raise ValueError(f"unknown steps {steps!r}")
    if steps != STEPS_OFF and step_count < 2:
        raise ValueError(f"steps need a count of at least 2, not {step_count}")
    x = position_map(placement)

    def colours(positions):
        if reverse:
            positions = 255.0 - positions
        return evaluate_ramp(stops, positions, interpolation, smooth)

    if steps == STEPS_OFF:
        return GradientLookup(colours(x))
    last = float(step_count - 1)
    v = x / 255.0 * last
    if steps == STEPS_FLAT:
        return GradientLookup(colours(np.floor(v + 0.5) * 255.0 / last))
    band = np.floor(v)
    level = np.floor(64.0 * (v - band) + 0.5).astype(np.uint8)
    both = colours(np.concatenate([band, np.minimum(band + 1.0, last)]) * 255.0 / last)
    return GradientLookup(both[:256], both[256:], level)


def drawn_ramp(stops, drawing: RampDrawing = RampDrawing()) -> np.ndarray:
    """The `(256, 4)` uint8 gradient as a stops editor draws it: `drawing`'s
    blend and Smooth, then its flat Steps when `steps` is 2 or more.

    One function so that everything drawing a gradient (the editor's bar, a
    preset's swatch) draws the same one. Smooth is held off where
    `evaluate_ramp` would refuse it, a hue blend or a translucent stop,
    rather than raising: stops can turn translucent between an edit and the
    next drawing, and the operation coerces Smooth off in that case too.
    """
    smooth = (
        drawing.smooth
        and drawing.interpolation not in HUE_INTERPOLATIONS
        and all(len(stop[1]) == 3 or stop[1][3] == 255 for stop in stops)
    )
    if drawing.steps < 2:
        return build_ramp_rgba(stops, interpolation=drawing.interpolation, smooth=smooth)
    return gradient_lookup(
        stops,
        interpolation=drawing.interpolation,
        smooth=smooth,
        steps=STEPS_FLAT,
        step_count=drawing.steps,
    ).lower


def landing_histogram(counts, placement: Placement, reverse: bool = False) -> np.ndarray:
    """Where an image lands on the gradient: `counts`, the `(256,)` count of
    its samples at each input position (`histogram.position_histogram`),
    moved to the gradient position `placement` sends each one to, rounded
    half up (the input range's own rounding), then mirrored when `reverse`.
    A `(256,)` int64 count.

    Rounded before the mirror so that Reverse flips the plot exactly, ties
    included. Before Steps, since a stops editor already draws the bands,
    and in 256 operations whatever the image's size, so it can follow every
    edit to the placement while the count itself is taken once.
    """
    landed = np.floor(position_map(placement) + 0.5).astype(np.intp)
    if reverse:
        landed = 255 - landed
    return mapped_histogram(counts, landed)


def mix_table(mix: int) -> np.ndarray:
    """`table[original, result]`: the `(256, 256)` uint8 lerp `mix` percent of
    the way from the original level, Metallize's `rint(o + (r - o) * mix)`.
    A table so a large image's mix gathers uint8 indices rather than holding
    float64 copies of the whole layer."""
    levels = np.arange(256, dtype=np.float64)
    mixed = levels[:, None] + (levels[None, :] - levels[:, None]) * (mix / 100.0)
    return np.rint(np.clip(mixed, 0.0, 255.0)).astype(np.uint8)


def _mixed(out: np.ndarray, original: np.ndarray, table: np.ndarray | None) -> None:
    if table is not None:
        out[...] = table[original, out]


def _alpha_out(out: np.ndarray, pixels: np.ndarray, alpha_mode: str) -> None:
    """Alpha per mode: the image's, the ramp's (already in `out`) or their
    product, `(a * b + 127) // 255` in integers."""
    if alpha_mode == ALPHA_KEEP:
        out[..., 3] = pixels[..., 3]
    elif alpha_mode == ALPHA_MULTIPLY:
        product = pixels[..., 3].astype(np.uint16) * out[..., 3] + 127
        out[..., 3] = product // 255


def _finish(out, pixels, alpha_mode, table) -> np.ndarray:
    _alpha_out(out, pixels, alpha_mode)
    if alpha_mode == ALPHA_KEEP:
        _mixed(out[..., :3], pixels[..., :3], table)
    else:
        _mixed(out, pixels, table)
    return out


def _mix_or_none(mix: int):
    return None if mix >= 100 else mix_table(mix)


def _check_mode(alpha_mode: str) -> None:
    if alpha_mode not in ALPHA_MODES:
        raise ValueError(f"unknown alpha mode {alpha_mode!r}")


def lookup_rgb_transform(lookup: GradientLookup, channel: str, mix: int = 100):
    """An `RgbTransform`: each colour's `channel` position through the folded
    `lookup`, then `mix` percent of the way from the original. Colour only,
    for Steps off or flat. Shape-agnostic, like `ramp_transform`."""
    if channel == CHANNEL_ALPHA:
        raise ValueError("an RGB transform cannot map by alpha")
    if lookup.upper is not None:
        raise ValueError("dithered steps need a placed transform")
    colours = np.ascontiguousarray(lookup.lower[:, :3])
    table = _mix_or_none(mix)

    def transform(rgb: np.ndarray) -> np.ndarray:
        out = colours[channel_position(rgb, channel)]
        _mixed(out, rgb, table)
        return out

    return transform


def lookup_rgba_transform(lookup: GradientLookup, channel: str, alpha_mode: str, mix: int = 100):
    """`(..., 4)` in and out: colours from the folded `lookup` by `channel`,
    alpha per `alpha_mode` (Keep, the gradient's, or Multiply), then `mix`
    percent of the way from the original pixel, alpha included unless kept."""
    if lookup.upper is not None:
        raise ValueError("dithered steps need a placed transform")
    _check_mode(alpha_mode)
    rgba = lookup.lower
    table = _mix_or_none(mix)

    def transform(pixels: np.ndarray) -> np.ndarray:
        return _finish(rgba[channel_position(pixels, channel)], pixels, alpha_mode, table)

    return transform


_BAYER_LEVELS = BAYER_8.astype(np.uint8)


def dithered_rgba_transform(lookup: GradientLookup, channel: str, alpha_mode: str, mix: int = 100):
    """A placed transform, `(pixels, rect, step) -> pixels` over `(h, w, 4)`,
    for dithered steps: `lookup_rgba_transform` with each pixel choosing
    between the lower and upper band by its Bayer cell.

    The cell is taken at the pixel's document row and column (`rect` is the
    window's place in the document, `stamp.stipple_mask`'s orientation), so
    any window over the same pixels gives the same answer, a window sampled
    every `step` included. Runs in row bands
    of uint8 work, so a large layer never holds a whole-image temporary
    beyond the output itself.
    """
    if lookup.upper is None or lookup.level is None:
        raise ValueError("a dithered transform needs dithered steps")
    _check_mode(alpha_mode)
    table = _mix_or_none(mix)

    def transform(pixels: np.ndarray, rect, step: int = 1) -> np.ndarray:
        height, width = pixels.shape[:2]
        out = np.empty_like(pixels)
        columns = (np.arange(width) * step + rect.x) % 8
        band = max(1, _BAND_PIXELS // max(1, width))
        for top in range(0, height, band):
            window = pixels[top : top + band]
            rows = (np.arange(top, top + len(window)) * step + rect.y) % 8
            position = channel_position(window, channel)
            upper = _BAYER_LEVELS[np.ix_(rows, columns)] < lookup.level[position]
            chosen = np.where(upper[..., None], lookup.upper[position], lookup.lower[position])
            out[top : top + band] = _finish(chosen, window, alpha_mode, table)
        return out

    return transform


def _within(stops, samples, truth, interpolation: str, tolerance: int) -> bool:
    drawn = evaluate_ramp(stops, samples, interpolation).astype(np.int32)
    return bool(np.abs(drawn - truth).max() <= tolerance)


def _true_levels(colour_at, samples) -> np.ndarray:
    levels = np.clip(np.asarray(colour_at(samples), dtype=np.float64), 0.0, 255.0)
    return np.rint(levels).astype(np.int32)


def _stop(position: float, rgba) -> tuple:
    return (float(position), tuple(int(channel) for channel in rgba))


def fit_stops(
    colour_at, positions, *, interpolation: str = INTERP_SRGB, tolerance: int = 1
) -> GradientStops:
    """Stops chosen among `positions` whose straight blend in `interpolation`
    stays within `tolerance` levels per channel at every one of them.

    `colour_at(samples)` gives the true `(n, 4)` RGBA levels at float
    positions. Greedy: from each stop, the next is the farthest position the
    blend holds up to, walking out until it first fails, so a smooth run takes
    few stops and noise one per position, which is exact there. Keeping one
    per position is why a fit always succeeds, though across several segments
    the total can pass `MAX_STOPS`; the caller decides what to do then.
    """
    samples = np.unique(np.asarray(positions, dtype=np.float64))
    if samples.size < 2:
        raise ValueError("a fit needs at least two positions")
    truth = _true_levels(colour_at, samples)
    last = samples.size - 1
    kept = [0]
    while kept[-1] < last:
        left = kept[-1]
        right = left + 1
        while right < last:
            ends = (_stop(samples[left], truth[left]), _stop(samples[right + 1], truth[right + 1]))
            if not _within(
                ends, samples[left : right + 2], truth[left : right + 2], interpolation, tolerance
            ):
                break
            right += 1
        kept.append(right)
    return canonical_stops(tuple(_stop(samples[k], truth[k]) for k in kept))


def fit_segment(
    colour_at,
    start: float,
    end: float,
    *,
    midpoint: float = DEFAULT_MIDPOINT,
    interpolation: str = INTERP_SRGB,
    tolerance: int = 1,
) -> GradientStops:
    """Stops for one segment from `start` to `end`: its two ends with
    `midpoint` when their blend already holds, else `fit_stops` over its ends
    and the whole positions between them.

    `colour_at` as for `fit_stops`. Compared rather than decided from the
    segment's kind, since a blend here that matches one in another program can
    still part from it: a stop's alpha weights its neighbours here, and GIMP
    and SVG blend colour and alpha separately.
    """
    whole = np.arange(np.ceil(start), np.floor(end) + 1.0)
    samples = np.unique(np.concatenate(([start, end], whole[(whole > start) & (whole < end)])))
    truth = _true_levels(colour_at, samples)
    left, right = _stop(start, truth[0]), _stop(end, truth[-1])
    low, high = MIDPOINT_RANGE
    if low <= midpoint <= high:
        direct = canonical_stops(((left[0], left[1], midpoint), right))
        if _within(direct, samples, truth, interpolation, tolerance):
            return direct
    return fit_stops(colour_at, samples, interpolation=interpolation, tolerance=tolerance)


def joined_stops(runs) -> GradientStops:
    """Stop lists, each starting where the last ended, as one list. A run
    that starts on the colour the last one ended on continues it, and takes
    over that stop; one that starts on another colour keeps both stops, which
    is a hard step. Validate the length: this may pass `MAX_STOPS`."""
    joined: list = []
    for run in runs:
        first = run[0]
        if joined and joined[-1][0] == first[0] and _rgba(joined[-1]) == _rgba(first):
            joined[-1] = first
            joined.extend(run[1:])
        else:
            joined.extend(run)
    return canonical_stops(joined)


def stops_preset(stops, interpolation: str = INTERP_SRGB) -> dict:
    """The Gradient Map values an imported gradient becomes, every importer
    alike: the gradient and how it blends, with Reverse and Smooth off so a
    dialog left on either does not change what was imported, and nothing
    else, so applying it leaves the image's Map by, Alpha and the rest alone."""
    return {
        "source": "stops",
        "gradient": stops,
        "reverse": False,
        "interpolation": interpolation,
        "smooth": False,
    }


def palette_ramp_stops(palette, first: int, last: int) -> GradientStops:
    """Palette entries `first..last` inclusive, in either direction, as evenly
    spaced stops from position 0 to 255.

    Entries with alpha 0 are skipped, since a transparent entry's RGB is a key
    colour rather than a shade of the ramp. If every entry in the range is
    transparent they are all used, so a range always yields a ramp. A single
    remaining entry gives a flat ramp of that colour.
    """
    entries = np.asarray(palette.entries if hasattr(palette, "entries") else palette)
    step = 1 if last >= first else -1
    indices = list(range(first, last + step, step))
    visible = [index for index in indices if entries[index][3] != 0]
    chosen = visible or indices
    count = len(chosen)
    if count == 1:
        rgb = tuple(int(c) for c in entries[chosen[0]][:3])
        return ((0, rgb), (255, rgb))
    stops = []
    for rank, index in enumerate(chosen):
        position = int(np.rint(rank * 255 / (count - 1)))
        stops.append((position, tuple(int(c) for c in entries[index][:3])))
    return tuple(stops)


__all__ = [
    "ALPHA_FROM_GRADIENT",
    "ALPHA_KEEP",
    "ALPHA_MODES",
    "ALPHA_MULTIPLY",
    "BLACK_TO_WHITE",
    "CHANNELS",
    "CHANNEL_ALPHA",
    "CHANNEL_LUMA",
    "DEFAULT_MIDPOINT",
    "GradientLookup",
    "GradientStops",
    "HUE_INTERPOLATIONS",
    "MIDPOINT_RANGE",
    "PDN_CHANNELS",
    "Placement",
    "REPEAT_RANGE",
    "RampDrawing",
    "STEPS_DITHER",
    "STEPS_FLAT",
    "STEPS_MODES",
    "STEPS_OFF",
    "StopsSource",
    "channel_position",
    "dithered_rgba_transform",
    "drawn_ramp",
    "evaluate_ramp",
    "fit_segment",
    "fit_stops",
    "gradient_lookup",
    "joined_stops",
    "landing_histogram",
    "linear_to_oklab",
    "lookup_rgb_transform",
    "lookup_rgba_transform",
    "mix_table",
    "oklab_to_linear",
    "position_map",
    "INTERPOLATIONS",
    "INTERP_HUE_LONG",
    "INTERP_HUE_SHORT",
    "INTERP_LINEAR",
    "INTERP_OKLAB",
    "INTERP_SRGB",
    "MAX_STOPS",
    "MIN_STOPS",
    "build_ramp",
    "build_ramp_rgba",
    "canonical_stops",
    "linear_to_srgb",
    "luma_index",
    "palette_ramp_stops",
    "ramp_transform",
    "srgb_to_linear",
    "stops_preset",
    "validate_stops",
]
