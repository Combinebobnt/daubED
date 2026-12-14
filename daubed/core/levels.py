"""The Levels tonal remap, as pure numpy.

**Here rather than inside `ops/levels.py`** because three other surfaces need
it and none of them should reach into an operation to get it: the Levels
dialog computes its own preview, Auto Level feeds it derived input points
(`auto_values` below), and `core/palette_ops.py`'s `luma_values` is the standing precedent
for putting a function two surfaces must agree on in `core/` rather than
letting each carry its own copy.

The histogram lives next door in `core/histogram.py` rather than here, so a
surface that wants to draw one (a later Curves adjustment, for instance) does
not have to import this module's LUT maths to reach it.

**Two ways to apply the RGB master.** By default it is one more table per
channel, composed over Red, Green and Blue, as Paint.NET and GIMP do. With
`BRIGHTNESS_ONLY` set, its input stage acts on each colour's Rec.601 luma
and scales R, G and B by one factor (Curves' Luminosity rescale), so
brightening does not compress the gap between channels and pale the image;
its output stage stays per channel. `levels_transform` is the one entry
point that knows both.

**Name note**: `core/curve.py` is the Bezier flattener for the Line/Curve
tool and has nothing to do with a tone curve. A tone-curve module belongs
beside this one under its own name.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from daubed.core.histogram import mean_level, percentile_level
from daubed.core.tone_curve import apply_luminosity

#: The five knobs, per channel, in the order a dialog lays them out.
KNOBS = ("in_black", "in_white", "gamma", "out_black", "out_white")

#: `rgb` is the master, composed over the three colour channels.
CHANNELS = ("rgb", "red", "green", "blue")

#: What each knob is when nothing has been touched.
DEFAULTS: dict[str, float] = {
    "in_black": 0.0,
    "in_white": 255.0,
    "gamma": 1.0,
    "out_black": 0.0,
    "out_white": 255.0,
}

#: The one option without a channel prefix: apply the RGB master's input
#: stage to each colour's brightness, keeping hue (and saturation, where the
#: colour still fits). Unprefixed
#: so nothing that builds or parses `{channel}_{knob}` mistakes it for a knob.
BRIGHTNESS_ONLY = "brightness_only"

#: Gamma's range. Below 0.1 or above 10 the curve is a step in all but name.
#: It is its own reciprocal, so it clamps the same in either numbering.
GAMMA_RANGE = (0.1, 10.0)

#: The stored gamma's grid. Four rather than two so a value typed on either
#: numbering's 0.01 grid survives the reciprocal and reads back unchanged:
#: at two decimals 810 of the 991 values 0.10 to 10.00 do not, at four none do.
GAMMA_DECIMALS = 4

#: The three-channel identity, for an early-out comparison.
IDENTITY_LUTS = np.tile(np.arange(256, dtype=np.uint8), (3, 1))


def levels_lut(
    in_black: float,
    in_white: float,
    gamma: float,
    out_black: float,
    out_white: float,
) -> np.ndarray:
    """A 256-entry uint8 LUT. `lut[x]` is what input level `x` becomes.

    Gamma applies as `t ** gamma`, Paint.NET's convention, so a gamma above 1
    darkens the midtones: users compare this dialog against Paint.NET's, which
    was measured to number it this way. Photoshop uses the reciprocal, and
    both are in the wild, which is why a test pins a literal expected entry
    rather than a relational claim.

    `in_white <= in_black` is widened to `in_black + 1` rather than refused.
    The result is a step at `in_black`, which is the correct limit of
    squeezing the input range to nothing, and it removes the division by zero
    with no branch. `out_black > out_white` is legal and inverts the channel.

    float64 throughout, then `floor(x + 0.5)`, clip, cast: byte for byte the
    rounding `brightness_contrast.adjust` and `hue_saturation` already use.
    """
    in_white = max(float(in_white), float(in_black) + 1.0)
    x = np.arange(256, dtype=np.float64)
    span = in_white - float(in_black)
    t = np.clip((x - float(in_black)) / span, 0.0, 1.0) ** float(gamma)
    y = float(out_black) + t * (float(out_white) - float(out_black))
    return np.clip(np.floor(y + 0.5), 0, 255).astype(np.uint8)


def compose_luts(master: np.ndarray, per_channel: np.ndarray) -> np.ndarray:
    """`master[per_channel]`: the per-channel LUT first, then the master.

    The order is pinned, not incidental. The two do not commute, and the
    master histogram is drawn over the composite of the three channels, so a
    master black point read off that histogram has to act on what the channels
    have already produced.
    """
    return master[per_channel]


def channel_luts(values: Mapping[str, Any]) -> np.ndarray:
    """The `(3, 256)` Red, Green and Blue tables alone, without the master.

    With `master_lut` and `master_stages`, the single place the twenty knob
    names are read, so the operation, the dialog's preview and a test driving
    a literal dict cannot disagree about which name means which knob. A
    missing name falls back to its default, so a caller may pass only what it
    changed.
    """
    return np.stack(
        [
            levels_lut(*(_knob(values, channel, knob) for knob in KNOBS))
            for channel in ("red", "green", "blue")
        ]
    )


def master_lut(values: Mapping[str, Any]) -> np.ndarray:
    """The RGB master as one 256-entry table, input and output stage composed."""
    return levels_lut(*(_knob(values, "rgb", knob) for knob in KNOBS))


def master_stages(values: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """The master split into `(input_lut, output_lut)` for brightness-only mode.

    The input stage (black, white, gamma onto 0..255) is the non-linear part
    that pales colours, so that one goes through luma. The output stage is a
    straight line, and applied equally to all three channels it keeps hue and
    still fades, dims or inverts as its help says. Run through luma instead,
    output black 64 would send `(1, 0, 0)` to a vivid red beside a grey black.
    """
    in_black, in_white, gamma, out_black, out_white = (
        _knob(values, "rgb", knob) for knob in KNOBS
    )
    return (
        levels_lut(in_black, in_white, gamma, 0.0, 255.0),
        levels_lut(0.0, 255.0, 1.0, out_black, out_white),
    )


def luts_from_values(values: Mapping[str, Any]) -> np.ndarray:
    """The `(3, 256)` uint8 LUT set for one flat `{channel}_{knob}` mapping,
    the master composed over each channel's own table (the per-channel mode)."""
    master = master_lut(values)
    return np.stack([compose_luts(master, lut) for lut in channel_luts(values)])


def brightness_only(values: Mapping[str, Any]) -> bool:
    """Whether `values` asks for the master through brightness. Missing is off,
    so a macro step or preset from before the option keeps its meaning."""
    return bool(values.get(BRIGHTNESS_ONLY, False))


def is_identity(values: Mapping[str, Any]) -> bool:
    """Whether `values` changes no colour at all, in either mode.

    The composed tables answer for brightness mode too. They are identity
    only if the master is a bijection, and a levels table is one only with
    its input stage at identity (output inverted at most). With that stage
    at identity, brightness mode skips luma and is exactly the composed
    gather.
    """
    return np.array_equal(luts_from_values(values), IDENTITY_LUTS)


def levels_transform(values: Mapping[str, Any]):
    """The `(..., 3)` uint8 colour transform `values` describes.

    Every table is built here, eagerly, and the returned function closes over
    the arrays rather than over `values`: the dialog hands its live dict,
    which it mutates in place, and a transform already handed to the preview
    worker must not pick up a later drag.

    Off, one gather per channel through the composed tables. On, the channel
    tables first (the order `compose_luts` pins), then the master's input
    stage on the Rec.601 luma with R, G and B scaled together, then its
    output stage per channel. A gather stays local rather than importing
    `ops/palette_space`, which `core/` must not depend on.
    """
    if not brightness_only(values):
        tables = luts_from_values(values)

        def per_channel(rgb: np.ndarray) -> np.ndarray:
            return _gather(rgb, tables)

        return per_channel

    channels = channel_luts(values)
    input_lut, output_lut = master_stages(values)
    # Identity costs a float pass and returns its input exactly; skip it for speed.
    luma_stage = not np.array_equal(input_lut, IDENTITY_LUTS[0])

    def by_brightness(rgb: np.ndarray) -> np.ndarray:
        out = _gather(rgb, channels)
        if luma_stage:
            out = apply_luminosity(out, input_lut)
        return output_lut[out]

    return by_brightness


def _gather(rgb: np.ndarray, tables: np.ndarray) -> np.ndarray:
    out = np.empty_like(rgb)
    for index in range(3):
        out[..., index] = tables[index][rgb[..., index]]
    return out


def _knob(values: Mapping[str, Any], channel: str, knob: str) -> float:
    return float(values.get(f"{channel}_{knob}", DEFAULTS[knob]))


#: The share of samples Auto Level lets clip at each end of a channel.
AUTO_CLIP = 0.005


def default_values() -> dict[str, float]:
    """Every `{channel}_{knob}` at its default: gamma a float, the rest ints,
    the types the Levels options declare."""
    return {
        f"{channel}_{knob}": DEFAULTS[knob] if knob == "gamma" else int(DEFAULTS[knob])
        for channel in CHANNELS
        for knob in KNOBS
    }


def auto_values(histograms: np.ndarray, midtones: bool = False) -> dict[str, float]:
    """The full Levels values Auto Level derives from `(3, 256)` red, green
    and blue counts: each channel's input black and white at its 0.5 and 99.5
    percentile levels, every other knob, the whole RGB master included, at
    its default. Stretching each channel on its own also corrects a colour
    cast. Gamma is left at 1.0 unless `midtones`, since moving the midtones
    is a different feature from stretching the range.

    **With `midtones`** (Auto Level and Midtones), each stretched channel also
    gets the gamma that lands its mean level `mid` on middle grey:
    `ln 0.5 / ln((mid - low) / (high - low))`, clamped to `GAMMA_RANGE` and
    rounded to `GAMMA_DECIMALS`, so the dialog, a preset and the command all
    hold the same number. A mean below the middle of the range gives a gamma
    below 1, which brightens (`t ** gamma`). A mean on or outside an end
    keeps gamma 1. Balancing every channel to grey also neutralises the
    image's overall colour.

    **A channel with no range keeps its identity table**: when its low point
    is not below its high one (a solid colour, one level, or no samples at
    all), handing it to `levels_lut` would widen the white point to one above
    the black and turn a solid mid-grey black.
    """
    values = default_values()
    for channel, counts in zip(("red", "green", "blue"), histograms):
        low = percentile_level(counts, AUTO_CLIP)
        high = percentile_level(counts, 1.0 - AUTO_CLIP)
        if low is None or high is None or low >= high:
            continue
        values[f"{channel}_in_black"] = low
        values[f"{channel}_in_white"] = high
        if midtones:
            values[f"{channel}_gamma"] = _midtone_gamma(mean_level(counts), low, high)
    return values


def _midtone_gamma(mid: int | None, low: int, high: int) -> float:
    if mid is None or not low < mid < high:
        return DEFAULTS["gamma"]
    gamma = np.log(0.5) / np.log((mid - low) / (high - low))
    return float(round(min(max(gamma, GAMMA_RANGE[0]), GAMMA_RANGE[1]), GAMMA_DECIMALS))


def auto_contrast_values(histograms: np.ndarray) -> dict[str, float]:
    """The full Levels values Auto Contrast derives from `(3, 256)` red,
    green and blue counts: the RGB master's input black and white at the
    0.5 and 99.5 percentile levels of the three channels pooled, every other
    knob at its default.

    **One stretch for all three channels keeps the image's colour.** Auto
    Level stretches each channel on its own, which removes a colour cast and
    with it any tint the art meant to have: on tinted sprites it visibly
    moves the mean hue, where a shared stretch does not. The same table on
    every channel scales the gaps between them together, so hue holds and the
    range still widens.

    A pooled range with no width keeps identity, for `auto_values`' reason.
    """
    values = default_values()
    pooled = np.asarray(histograms).sum(axis=0)
    low = percentile_level(pooled, AUTO_CLIP)
    high = percentile_level(pooled, 1.0 - AUTO_CLIP)
    if low is None or high is None or low >= high:
        return values
    values["rgb_in_black"] = low
    values["rgb_in_white"] = high
    return values


#: The colour channels a point picker sets, with the name a refusal uses.
_PICK_CHANNELS = (("red", "Red"), ("green", "Green"), ("blue", "Blue"))

#: How far inside 0..1 a grey pick's levels must sit. Nearer an end the gamma
#: solving for it runs off to a step, so the pick is refused instead.
_GREY_LIMIT = 0.02

#: Rec.601 weights, the luma a grey point keeps.
_LUMA = (0.299, 0.587, 0.114)

TRANSPARENT_PICK = "That pixel is fully transparent. Pick a visible one."


def black_point_values(values: Mapping[str, Any], sample) -> dict:
    """`values` with each colour channel's input black set to `sample`'s
    level in that channel, so the picked pixel becomes black. The master is
    left alone: the pixel's own channels are what is off.

    Raises `ValueError` with a sentence for the user, keeping every value,
    when the pixel is transparent or a level would meet that channel's input
    white."""
    return _end_point(values, sample, "in_black")


def white_point_values(values: Mapping[str, Any], sample) -> dict:
    """The mirror of `black_point_values`, on each channel's input white."""
    return _end_point(values, sample, "in_white")


def _end_point(values: Mapping[str, Any], sample, knob: str) -> dict:
    if int(sample[3]) == 0:
        raise ValueError(TRANSPARENT_PICK)
    out = dict(values)
    for index, (channel, title) in enumerate(_PICK_CHANNELS):
        level = int(sample[index])
        if knob == "in_black" and level >= _knob(values, channel, "in_white"):
            raise ValueError(f"Too bright for a black point on {title}.")
        if knob == "in_white" and level <= _knob(values, channel, "in_black"):
            raise ValueError(f"Too dark for a white point on {title}.")
        out[f"{channel}_{knob}"] = level
    return out


def grey_point_values(values: Mapping[str, Any], sample) -> dict:
    """`values` with each colour channel's gamma solved so the picked pixel
    comes out neutral, at the luma it would have had at gamma 1.

    Solved through each channel's own output stage, so channels whose output
    black and white differ still land on one level: `t` is the sample through
    the channel's input points, `y = ob + t * (ow - ob)` what it outputs at
    gamma 1, `Y` the Rec.601 luma of the three `y`, and the gamma is the one
    taking `t` to `(Y - ob) / (ow - ob)`. The channels land within one level
    of each other, and meet the master as near equals in either master mode;
    a steep master widens that leftover gap, which 8-bit tables cannot avoid.

    Raises `ValueError`, keeping every value, for a transparent pixel, a
    channel with no output range, a level too near either end of its range,
    or a gamma outside the option's range."""
    if int(sample[3]) == 0:
        raise ValueError(TRANSPARENT_PICK)
    stages = []
    for index, (channel, title) in enumerate(_PICK_CHANNELS):
        in_black, in_white, _gamma, out_black, out_white = (
            _knob(values, channel, knob) for knob in KNOBS
        )
        if out_white == out_black:
            raise ValueError(f"{title} has no output range to balance.")
        t = (float(sample[index]) - in_black) / max(in_white - in_black, 1.0)
        if not _GREY_LIMIT <= t <= 1.0 - _GREY_LIMIT:
            raise ValueError(f"Too dark or too bright on {title} for a grey point.")
        stages.append((channel, title, t, out_black, out_white))
    target = sum(
        weight * (out_black + t * (out_white - out_black))
        for weight, (_c, _n, t, out_black, out_white) in zip(_LUMA, stages)
    )
    out = dict(values)
    low, high = GAMMA_RANGE
    for channel, title, t, out_black, out_white in stages:
        u = (target - out_black) / (out_white - out_black)
        if not _GREY_LIMIT <= u <= 1.0 - _GREY_LIMIT:
            raise ValueError(f"{title} cannot reach that grey.")
        gamma = round(np.log(u) / np.log(t), GAMMA_DECIMALS)
        if not low <= gamma <= high:
            raise ValueError(f"{title} would need a gamma outside {low:g} to {high:g}.")
        out[f"{channel}_gamma"] = float(gamma)
    return out
