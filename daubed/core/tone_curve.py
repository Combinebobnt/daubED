"""Tone curves: control points to a 256-entry table, in two interpolation
styles, and the five channel sets a table can be applied through.

**Not `core/curve.py`.** That module flattens one cubic Bezier over four
*integer pixel* control points into an 8-connected polyline for the
Line/Curve tool, and it imports from `daubed.tools`. A tone curve is a
different object entirely: an arbitrary sorted point set with exactly one y
per x, and no pixels anywhere in it. The name collision is the whole reason
this module is named for the tone curve rather than for the curve.

Depends on numpy and on `core/palette_ops.py`'s luma weighting, and on
nothing else. In particular it never imports from `daubed.tools`, which is
what draws `core/curve.py` into the import cycle it sits in.

**The three round-trip modes evaluate their curve on the float channel, not
through a uint8 gather.** Quantising hue, saturation, value or a CMYK
component to a byte in order to index the table costs a round trip of its
own, and the damage shows exactly where it is least acceptable: an identity
curve in HSV would no longer leave an image alone. So the table is read with
`np.interp` at the channel's fractional position and the result is rounded
once, at the end, back to RGB. `"rgb"` is the exception and gathers directly,
because there the channel already *is* the byte the table is indexed by.

**Two rounding conventions live here, and the split is deliberate rather
than an oversight.** Building a *table* rounds with `np.round` (half to
even), because `ops/json_op.py`'s `_build_lut` has always rounded that way,
the `.json` addon tier's shipped tables are its output, and `np.interp`
between integer control points lands on an exact `.5` often enough that the
two conventions genuinely differ. The spline branch matches the linear one
so that switching style is not also switching rounding. Pixel arithmetic in
the mode functions below rounds `floor(x + 0.5)` instead, which is what
`brightness_contrast.adjust`, `palette_ops` and `levels.levels_lut` all use,
so a curve and the adjustments beside it round a colour the same way.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from daubed.core.hsv import hsv_to_rgb, rgb_to_hsv
from daubed.core.palette_ops import luma_values

#: One curve's control points: `((x, y), ...)`, sorted by x, no duplicate x,
#: both coordinates 0..255.
CurvePoints = tuple[tuple[int, int], ...]

#: The curve that changes nothing.
IDENTITY: CurvePoints = ((0, 0), (255, 255))

#: The interpolation styles `build_lut` offers. `"line"` is straight segments
#: between the points (`np.interp`, held flat outside them); `"spline"` is
#: Fritsch-Carlson monotone cubic.
STYLES = ("line", "spline")

_GRID = np.arange(256, dtype=np.float64)

# Bound the float64 scratch for luma, its remap and the RGB rescale together.
_LUMA_CHUNK = 1 << 20


def validate_points(points) -> str | None:
    """Why `points` is not a usable curve, or None if it is.

    One definition of valid, shared by `ops/json_op.py`'s parser (which
    reports it in its own wording) and `CurveOption.clamp` (which falls back
    to the default on it). Two copies would be two chances for a curve the
    parser accepts and the option rejects, or the reverse.

    A single point is valid and means a constant curve, because that is what
    `np.interp` has always done with one and the JSON tier's schema allows
    it.
    """
    try:
        listed = list(points)
    except TypeError:
        return "control points must be a sequence of (x, y) pairs"
    if not listed:
        return "a curve needs at least one control point"
    xs: list[int] = []
    for point in listed:
        try:
            x, y = point
        except (TypeError, ValueError):
            return f"a control point must be (x, y): {point!r}"
        if isinstance(x, bool) or isinstance(y, bool) or not _is_whole(x) or not _is_whole(y):
            return f"control point values must be integers in 0..255: {point!r}"
        if not (0 <= x <= 255) or not (0 <= y <= 255):
            return f"control point values must be integers in 0..255: {point!r}"
        xs.append(int(x))
    if xs != sorted(xs) or len(set(xs)) != len(xs):
        return "control points must be sorted by x with no duplicate x"
    return None


def _is_whole(value) -> bool:
    return isinstance(value, (int, np.integer))


def build_lut(points, style: str = "line") -> np.ndarray:
    """One curve's 256-entry uint8 table. `lut[x]` is what input level `x`
    becomes.

    Both styles hold flat before the first control point and after the last,
    which is `np.interp`'s own extrapolation and so is what the linear style
    has always done. The spline matches it rather than continuing its end
    tangent off the edge, where it would run out of the 0..255 range and be
    clamped into a flat stretch anyway, but at the wrong level.
    """
    if style not in STYLES:
        raise ValueError(f"unknown curve style {style!r}")
    reason = validate_points(points)
    if reason is not None:
        raise ValueError(reason)

    pairs = [(int(x), int(y)) for x, y in points]
    xs = np.array([x for x, _ in pairs], dtype=np.float64)
    ys = np.array([y for _, y in pairs], dtype=np.float64)

    if style == "line":
        table = np.interp(_GRID, xs, ys)
    else:
        table = _monotone_spline(xs, ys)
    return np.clip(np.round(table), 0, 255).astype(np.uint8)


def _monotone_spline(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Fritsch-Carlson monotone cubic over `_GRID`.

    **Monotone, not Catmull-Rom or a natural cubic**, and that is the whole
    point of naming the method. An unconstrained spline overshoots past a
    neighbouring control point; the overshoot is then clipped flat at 0 or
    255 by the caller, so a curve the user has drawn as a gentle rise
    develops a plateau at one end that nothing in the drawing explains. It
    reads as the curve editor being broken rather than as a property of the
    interpolant.

    The tangent limiter is the published one: where a tangent opposes its
    segment it is flattened to zero, and where the pair `(alpha, beta)` falls
    outside the circle of radius 3 it is scaled back onto it.
    """
    count = xs.size
    if count == 1:
        return np.full(_GRID.shape, ys[0])

    widths = np.diff(xs)
    slopes = np.diff(ys) / widths

    tangents = np.empty(count, dtype=np.float64)
    tangents[0] = slopes[0]
    tangents[-1] = slopes[-1]
    if count > 2:
        tangents[1:-1] = (slopes[:-1] + slopes[1:]) / 2.0

    for i in range(count - 1):
        if slopes[i] == 0.0:
            # A flat segment pins both of its tangents flat, or the curve
            # leaves the level its two points share and comes back.
            tangents[i] = 0.0
            tangents[i + 1] = 0.0
            continue
        alpha = tangents[i] / slopes[i]
        beta = tangents[i + 1] / slopes[i]
        if alpha < 0.0:
            tangents[i] = 0.0
            alpha = 0.0
        if beta < 0.0:
            tangents[i + 1] = 0.0
            beta = 0.0
        radius = alpha * alpha + beta * beta
        if radius > 9.0:
            scale = 3.0 / math.sqrt(radius)
            tangents[i] = scale * alpha * slopes[i]
            tangents[i + 1] = scale * beta * slopes[i]

    segment = np.clip(np.searchsorted(xs, _GRID, side="right") - 1, 0, count - 2)
    width = widths[segment]
    t = (_GRID - xs[segment]) / width
    t2 = t * t
    t3 = t2 * t
    table = (
        (2.0 * t3 - 3.0 * t2 + 1.0) * ys[segment]
        + (t3 - 2.0 * t2 + t) * width * tangents[segment]
        + (-2.0 * t3 + 3.0 * t2) * ys[segment + 1]
        + (t3 - t2) * width * tangents[segment + 1]
    )
    table = np.where(_GRID < xs[0], ys[0], table)
    return np.where(_GRID > xs[-1], ys[-1], table)


# ----------------------------------------------------------------------
# Modes: a named channel set plus a round trip to and from RGB
# ----------------------------------------------------------------------

#: The modes, in the order a widget lists them.
MODES = ("rgb", "luminosity", "hsv", "cmyk", "alpha")

#: `{mode: ((channel, label), ...)}`. A channel is keyed by *name*, never by
#: slot: stored curves survive a mode switch only if Red and Cyan are two
#: different keys rather than two readings of the same one.
#:
#: **There is no fourth "linked RGB" curve.** Linking three curves so they
#: edit together is a widget affordance; storing a fourth would leave the
#: composition order undefined (`lut_r[lut_rgb[x]]` or the reverse) with no
#: principled answer.
MODE_CHANNELS: dict[str, tuple[tuple[str, str], ...]] = {
    "rgb": (("red", "Red"), ("green", "Green"), ("blue", "Blue")),
    "luminosity": (("luminosity", "Luminosity"),),
    "hsv": (("hue", "Hue"), ("saturation", "Saturation"), ("value", "Value")),
    "cmyk": (
        ("cyan", "Cyan"),
        ("magenta", "Magenta"),
        ("yellow", "Yellow"),
        ("key", "Key"),
    ),
    "alpha": (("alpha", "Alpha"),),
}

#: Every channel any mode declares, deduplicated, in declaration order.
CHANNELS: tuple[str, ...] = tuple(
    dict.fromkeys(channel for pairs in MODE_CHANNELS.values() for channel, _ in pairs)
)

#: `"alpha"` is the one mode that is not a colour transform. It rewrites the
#: alpha channel and leaves RGB alone, so it goes through `ops/alpha_space.py`
#: rather than `apply_rgb_transform`, and `rgb_transform` refuses it.
ALPHA_MODE = "alpha"


def default_curves() -> dict[str, CurvePoints]:
    """Every channel at the identity, as a fresh dict.

    A function rather than a module constant, because it is a schema default
    and a caller is free to mutate what it is handed.
    """
    return {channel: IDENTITY for channel in CHANNELS}


def curve_luts(curves, mode: str, style: str) -> dict[str, np.ndarray]:
    """The tables `mode` needs, keyed by channel name.

    Only the named mode's own channels are built: an RGB edit must not pay
    for the CMYK curves sitting beside it in the same stored value.
    """
    if mode not in MODE_CHANNELS:
        raise ValueError(f"unknown curve mode {mode!r}")
    return {
        channel: build_lut(curves.get(channel, IDENTITY), style)
        for channel, _label in MODE_CHANNELS[mode]
    }


def rgb_transform(curves, mode: str, style: str):
    """An `(..., 3)` uint8 in, `(..., 3)` uint8 out colour transform.

    Shape-agnostic on purpose, since the three callers hand it three
    different shapes: `(256, 3)` for a palette preview, `(H, W, 3)` for a
    whole layer and `(N, 3)` for a selection.

    Refuses `"alpha"`, which is not a colour transform at all.
    """
    if mode == ALPHA_MODE:
        raise ValueError("the alpha mode rewrites alpha, not colour")
    luts = curve_luts(curves, mode, style)

    def transform(rgb: np.ndarray) -> np.ndarray:
        return apply_mode(rgb, mode, luts)

    return transform


def alpha_lut(curves, style: str) -> np.ndarray:
    """The single 256-entry table the alpha mode applies to the alpha
    channel. A plain gather, with no colour space in the way."""
    return build_lut(curves.get("alpha", IDENTITY), style)


def apply_mode(rgb: np.ndarray, mode: str, luts: dict[str, np.ndarray]) -> np.ndarray:
    """`rgb` with `mode`'s curves applied. `(..., 3)` uint8 both ways.

    **No identity short-circuit, at any level.** Skipping the round trip when
    every table is the diagonal would make the "an identity curve changes
    nothing" test green while proving nothing whatever about the HSV or CMYK
    conversions, which is the one thing that test is for.
    """
    if mode == "rgb":
        return _apply_rgb(rgb, luts)
    if mode == "luminosity":
        return apply_luminosity(rgb, luts["luminosity"])
    if mode == "hsv":
        return _apply_hsv(rgb, luts)
    if mode == "cmyk":
        return _apply_cmyk(rgb, luts)
    if mode == ALPHA_MODE:
        raise ValueError("the alpha mode rewrites alpha, not colour")
    raise ValueError(f"unknown curve mode {mode!r}")


def _curve_at(lut: np.ndarray, x: np.ndarray) -> np.ndarray:
    """`lut` read at fractional positions in 0..255, linearly between
    entries. Exact on the identity table, which is what lets a round-trip
    mode leave an image alone."""
    return np.interp(np.clip(x, 0.0, 255.0), _GRID, lut.astype(np.float64))


def _to_uint8(values: np.ndarray) -> np.ndarray:
    return np.clip(np.floor(values + 0.5), 0, 255).astype(np.uint8)


def _apply_rgb(rgb: np.ndarray, luts: dict[str, np.ndarray]) -> np.ndarray:
    out = np.empty_like(rgb)
    for index, channel in enumerate(("red", "green", "blue")):
        out[..., index] = luts[channel][rgb[..., index]]
    return out


def apply_luminosity(rgb: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Curve the Rec.601 luma and rescale R, G and B by the same factor, so
    hue survives, and saturation too unless the colour cannot fit at its new
    brightness. The rescale is `rescale_to_luma`'s. Public
    because Levels' brightness-only mode runs its master input stage here."""
    return rescale_to_luma(rgb, lambda old: _curve_at(lut, old))


def rescale_to_luma(
    rgb: np.ndarray,
    map_luma: Callable[[np.ndarray], np.ndarray],
    *,
    toward_grey: bool = True,
) -> np.ndarray:
    """`rgb` (`(..., 3)` uint8) with every triple scaled by one factor so its
    Rec.601 luma moves to the level `map_luma` gives it, rounded half up. A
    triple that would overflow is pulled toward grey instead (see
    `_rescale_luma_chunk`), so the luma still lands within rounding; with
    `toward_grey=False` each channel is clamped instead.

    Curves, Levels and Posterize all map luma pointwise. Give the mapper
    only one chunk at a time, so even its input and output luma arrays stay
    bounded. Slice along spatial axes rather than flattening: flattening a
    crop of an RGBA layer can copy the entire RGB input first.
    """
    shape = rgb.shape[:-1]
    samples = math.prod(shape)
    if samples <= _LUMA_CHUNK:
        return _rescale_luma_chunk(rgb, map_luma, toward_grey)

    out = np.empty(rgb.shape, dtype=np.uint8)
    for axis, length in enumerate(shape):
        samples //= length  # samples in one slice along this axis
        if samples <= _LUMA_CHUNK:
            break
    step = _LUMA_CHUNK // samples
    for prefix in np.ndindex(shape[:axis]):
        for start in range(0, length, step):
            chunk = prefix + (slice(start, start + step),)
            out[chunk] = _rescale_luma_chunk(rgb[chunk], map_luma, toward_grey)
    return out


def _rescale_luma_chunk(
    rgb: np.ndarray, map_luma: Callable[[np.ndarray], np.ndarray], toward_grey: bool
) -> np.ndarray:
    """Measure, map and rescale one chunk in float64.

    **Out of gamut, a triple is pulled toward grey rather than clamped per
    channel, by default.** Scaling a saturated colour can push one channel
    past 255. Clamping that channel alone shifts the hue (up to 27 degrees measured on
    a grid of saturated swatches at Levels gamma 0.5) and lands the luma short
    of what was asked. Scaling the whole triple back down instead would make
    a lift *darken* the colour. So the overflowing triple moves along the
    line to the grey of its target luma until its largest channel is exactly
    255 (the W3C compositing spec's ClipColor): the luma lands exactly, the
    hue holds, and only saturation gives, on just the colours that cannot
    fit. That is how a brightened red turns pink rather than staying red.

    **Banding callers clamp instead** (`toward_grey=False`: Posterize's
    Luminance mode, Dither's luma target). Luma 255 fits only white, so the
    pull would turn a whole top band white and a 2-level run black and white
    (measured: two thirds of a parchment map). Clamping keeps that band's
    colour, at the cost of the hue shift and the short luma above.

    **A black pixel is the singularity**: its luma is 0, so there is no
    factor to scale by. It lifts to the uniform grey `new` asks for rather
    than dividing by zero and staying black. That is the limit along the grey
    axis only: along `(1, 0, 0)` the scaled red tends to `new / 0.299`, so a
    curve that lifts black is discontinuous there.
    """
    old = luma_values(rgb)
    new = np.broadcast_to(np.clip(map_luma(old), 0.0, 255.0), old.shape)
    black = old <= 0.0
    factor = np.where(black, 0.0, new / np.where(black, 1.0, old))
    scaled = rgb * factor[..., np.newaxis]
    np.copyto(scaled, new[..., np.newaxis], where=black[..., np.newaxis])
    peak = scaled.max(axis=-1)
    over = peak > 255.0
    if toward_grey and over.any():
        # The factor is never negative, so only the top end can overflow.
        grey = new[over][:, np.newaxis]
        pull = (255.0 - grey) / (peak[over][:, np.newaxis] - grey)
        scaled[over] = grey + (scaled[over] - grey) * pull
    return _to_uint8(scaled)


def _apply_hsv(rgb: np.ndarray, luts: dict[str, np.ndarray]) -> np.ndarray:
    """Curve hue, saturation and value, each mapped onto 0..255.

    **Hue is cyclic and the table is not.** The curve maps 0..255 onto
    0..255 with no wraparound in the interpolation, so the identity is still
    the diagonal and a user who wants a wrap draws one. Trying to make the
    spline wrap would give the curve two answers at its own endpoints.
    """
    hue, saturation, value = rgb_to_hsv(rgb.astype(np.float64) / 255.0)
    hue = _curve_at(luts["hue"], hue * 255.0) / 255.0
    saturation = _curve_at(luts["saturation"], saturation * 255.0) / 255.0
    value = _curve_at(luts["value"], value * 255.0) / 255.0
    return _to_uint8(hsv_to_rgb(hue % 1.0, saturation, value) * 255.0)


def _apply_cmyk(rgb: np.ndarray, luts: dict[str, np.ndarray]) -> np.ndarray:
    """Curve cyan, magenta, yellow and key, each mapped onto 0..255.

    **Pure black is the singularity**: `c = (1 - r - k) / (1 - k)` divides by
    zero at `k == 1`, where the ink triple is genuinely undefined rather than
    merely awkward. It is taken as `(0, 0, 0)`, the limit along the grey axis
    and the convention every CMYK conversion uses, so black round-trips to
    black instead of to a NaN that clips to white.
    """
    values = rgb.astype(np.float64) / 255.0
    key = 1.0 - np.max(values, axis=-1)
    solid = key >= 1.0
    denominator = np.where(solid, 1.0, 1.0 - key)
    inks = np.where(
        solid[..., np.newaxis],
        0.0,
        (1.0 - values - key[..., np.newaxis]) / denominator[..., np.newaxis],
    )

    curved = np.stack(
        [
            _curve_at(luts[channel], inks[..., index] * 255.0) / 255.0
            for index, channel in enumerate(("cyan", "magenta", "yellow"))
        ],
        axis=-1,
    )
    new_key = _curve_at(luts["key"], key * 255.0) / 255.0
    return _to_uint8((1.0 - curved) * (1.0 - new_key[..., np.newaxis]) * 255.0)


__all__ = [
    "ALPHA_MODE",
    "CHANNELS",
    "CurvePoints",
    "IDENTITY",
    "MODES",
    "MODE_CHANNELS",
    "STYLES",
    "alpha_lut",
    "apply_luminosity",
    "apply_mode",
    "build_lut",
    "curve_luts",
    "default_curves",
    "rescale_to_luma",
    "rgb_transform",
    "validate_points",
]
