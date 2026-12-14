"""Pure functions over a `Palette`: no document mutation, no Qt.

Feeds the Recolour Entries dialog (`ui/palette_dialogs.py`), which reads
`index_counts` for its pixel-count footnote and builds its change dict
through `shifted_entries`/`set_entries` before handing it to
`Palette.with_entries`.

`hsl_shift_rgb` is also the RGB transform behind the Hue/Saturation
adjustment (`ops/hue_saturation.py`): one shared routine rather than two, so
Recolour Entries' "Shift by" mode and the standalone operation, under its
default Perceptual method, always agree on what a given
hue/saturation/lightness amount means. `shifted_entries` runs
it over at most 256 palette rows; the operation runs it over a whole
truecolour document, potentially millions of pixels, which is why this is a
vectorised numpy routine rather than the per-entry `colorsys` loop it
replaces here (`core/palette_sort.py`'s `_hsv_keys` docstring explains why
that loop was fine at 256 rows and explicitly notes the reasoning does not
transfer to a per-pixel path).

`hsl_shift_ranges_rgb` extends it with six hue ranges (Reds through
Magentas), each carrying its own amounts weighted by a trapezoid over the
colour's original hue and, optionally, linear bands on its chroma and
lightness. Master-only input takes the same arithmetic, so it
cannot drift from `hsl_shift_rgb`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from daubed.core.document import Document
from daubed.core.gradient import lerp_rgba
from daubed.core.layer import PixelKind
from daubed.core.progress import check_cancelled

#: `1/6`, `1/3`, `2/3`: the breakpoints `colorsys.hls_to_rgb`'s `_v` helper
#: uses to place red, green and blue a third of a turn apart around the hue
#: circle. Named so the vectorised form below reads against the same
#: constants the standard library's own source does.
_ONE_SIXTH = 1.0 / 6.0
_ONE_THIRD = 1.0 / 3.0
_TWO_THIRD = 2.0 / 3.0


def _rgb_to_hls(rgb01: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised `colorsys.rgb_to_hls`, elementwise over `(..., 3)` floats
    in 0..1. Division-by-zero on a grey pixel (`rangec == 0`, where the
    standard library returns early) is masked out afterwards rather than
    guarded with a branch, since a branch has no vectorised shape.

    The saturation denominator is `2.0 - sumc`, as CPython 3.11.0 to 3.11.4
    write it. Other releases write `2.0 - maxc - minc`, an ulp apart on some
    colours, so the result here does not depend on the interpreter."""
    red, green, blue = rgb01[..., 0], rgb01[..., 1], rgb01[..., 2]
    maxc = np.maximum(np.maximum(red, green), blue)
    minc = np.minimum(np.minimum(red, green), blue)
    sumc = maxc + minc
    rangec = maxc - minc
    lightness = sumc / 2.0

    grey = rangec == 0
    safe_rangec = np.where(grey, 1.0, rangec)
    safe_sumc = np.where(sumc == 0, 1.0, sumc)
    safe_sumc2 = np.where((2.0 - sumc) == 0, 1.0, 2.0 - sumc)
    saturation = np.where(lightness <= 0.5, rangec / safe_sumc, rangec / safe_sumc2)

    rc = (maxc - red) / safe_rangec
    gc = (maxc - green) / safe_rangec
    bc = (maxc - blue) / safe_rangec
    hue = np.where(
        red == maxc,
        bc - gc,
        np.where(green == maxc, 2.0 + rc - bc, 4.0 + gc - rc),
    )
    hue = (hue / 6.0) % 1.0

    hue = np.where(grey, 0.0, hue)
    saturation = np.where(grey, 0.0, saturation)
    return hue, lightness, saturation


def _hls_v(m1: np.ndarray, m2: np.ndarray, hue: np.ndarray) -> np.ndarray:
    """Vectorised form of `colorsys.hls_to_rgb`'s private `_v` helper."""
    hue = hue % 1.0
    return np.where(
        hue < _ONE_SIXTH,
        m1 + (m2 - m1) * hue * 6.0,
        np.where(
            hue < 0.5,
            m2,
            np.where(hue < _TWO_THIRD, m1 + (m2 - m1) * (_TWO_THIRD - hue) * 6.0, m1),
        ),
    )


def _hls_to_rgb(
    hue: np.ndarray, lightness: np.ndarray, saturation: np.ndarray
) -> np.ndarray:
    """Vectorised `colorsys.hls_to_rgb`, elementwise, stacked back into
    `(..., 3)`."""
    grey = saturation == 0.0
    m2 = np.where(
        lightness <= 0.5,
        lightness * (1.0 + saturation),
        lightness + saturation - lightness * saturation,
    )
    m1 = 2.0 * lightness - m2
    red = _hls_v(m1, m2, hue + _ONE_THIRD)
    green = _hls_v(m1, m2, hue)
    blue = _hls_v(m1, m2, hue - _ONE_THIRD)
    red = np.where(grey, lightness, red)
    green = np.where(grey, lightness, green)
    blue = np.where(grey, lightness, blue)
    return np.stack([red, green, blue], axis=-1)


#: The two ways Hue / Saturation can read its Saturation and Lightness amounts.
#: Perceptual scales chroma around each colour's Rec.601 luma and blends
#: lightness all the way to white or black (Paint.NET's Hue / Saturation);
#: HSL scales HLS saturation and moves HLS lightness half way (GIMP's). Hue is
#: the same HLS rotation under both, and Midtones the same HLS lightness curve.
METHOD_PERCEPTUAL = "perceptual"
METHOD_HSL = "hsl"
DEFAULT_METHOD = METHOD_PERCEPTUAL

#: Perceptual saturation's factor at +100 is `1 + UPPER_GAIN`, so the top of the
#: slider is four times the chroma, as Paint.NET's 200 is. Below 0 the factor
#: falls linearly to 0 (grey) at -100.
UPPER_GAIN = 3.0

#: The amount range Saturation, Lightness and Midtones are clamped to once
#: master and every range's weighted share have been summed.
AMOUNT_LIMIT = 100.0

#: The amount that halves or doubles the Midtones gamma.
MIDTONES_DOUBLING = 50.0

_LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114])


def saturation_factor(amount):
    """Perceptual Saturation's chroma factor for a -100..100 amount (clamped):
    0 at -100, 1 at 0, `1 + UPPER_GAIN` at +100, linear on each side."""
    v = np.clip(np.asarray(amount, dtype=np.float64), -AMOUNT_LIMIT, AMOUNT_LIMIT) / 100.0
    return np.where(v <= 0.0, 1.0 + v, 1.0 + UPPER_GAIN * v)


def lightness_amount(amount):
    """Perceptual Lightness's blend fraction for a -100..100 amount (clamped):
    above 0 the share of the way to white, below 0 (negative) to black."""
    return np.clip(np.asarray(amount, dtype=np.float64), -AMOUNT_LIMIT, AMOUNT_LIMIT) / 100.0


def midtones_gamma(amount):
    """HLS lightness exponent for a -100..100 amount: +50 lifts with gamma
    0.5, -50 darkens with gamma 2, and 0 is the identity."""
    v = np.clip(np.asarray(amount, dtype=np.float64), -AMOUNT_LIMIT, AMOUNT_LIMIT)
    return 2.0 ** (-v / MIDTONES_DOUBLING)


def _scale_chroma(rgb01: np.ndarray, factor) -> np.ndarray:
    """Each channel's distance from the colour's luma, times `factor`, clipped.
    Written `c * f + Y * (1 - f)` rather than `Y + (c - Y) * f` because only
    this form returns `c` exactly at f = 1, which keeps hue-only edits
    byte-identical to a plain HLS rotation."""
    f = np.asarray(factor, dtype=np.float64)[..., np.newaxis]
    luma = (rgb01 @ _LUMA_WEIGHTS)[..., np.newaxis]
    return np.clip(rgb01 * f + luma * (1.0 - f), 0.0, 1.0)


def _blend_lightness(rgb01: np.ndarray, amount) -> np.ndarray:
    """Blend towards white by `amount` above 0, towards black below."""
    a = np.asarray(amount, dtype=np.float64)[..., np.newaxis]
    return np.where(a >= 0.0, rgb01 + (1.0 - rgb01) * a, rgb01 * (1.0 + a))


def _to_uint8(rgb01: np.ndarray) -> np.ndarray:
    return np.clip(np.round(rgb01 * 255.0), 0, 255).astype(np.uint8)


def hsl_shift_rgb(
    rgb: np.ndarray,
    *,
    hue: float | np.ndarray = 0.0,
    saturation: float | np.ndarray = 0.0,
    lightness: float | np.ndarray = 0.0,
    midtones: float | np.ndarray = 0.0,
    method: str = DEFAULT_METHOD,
) -> np.ndarray:
    """Shift every colour in `rgb` (`(..., 3)` uint8): `hue` in degrees,
    `saturation` and `lightness` as -100..100 amounts (clamped), 0 the
    identity, read by `method` (`METHOD_PERCEPTUAL` or `METHOD_HSL`).
    `midtones` also takes -100..100; it shapes HLS lightness without moving
    black or white and runs before the Lightness blend under either method.
    Round-trips through float and rounds once at the end.

    Each amount is a scalar or an array shaped `rgb.shape[:-1]`, one per
    colour; the arithmetic is elementwise either way, so an array full of
    one value gives the same bytes as that value passed as a scalar. Hue
    alone gives the same bytes under both methods.

    A plain per-pixel colour function with no neighbourhood dependency, like
    `brightness_contrast.adjust`: every output element depends only on the
    matching input element, so this needs no windowed seam and no tiling to
    run over a whole document.
    """
    rgb01 = rgb.astype(np.float64) / 255.0
    return _apply_amounts(rgb01, _rgb_to_hls(rgb01), hue, saturation, lightness, midtones, method)


def _apply_amounts(rgb01, hls, hue, saturation, lightness, midtones, method) -> np.ndarray:
    """The apply-and-round half of `hsl_shift_rgb`, shared with
    `hsl_shift_ranges_rgb` so both run the same arithmetic. `hls` is the
    input colour's, already computed by the caller for its own use."""
    saturation = np.clip(np.asarray(saturation, dtype=np.float64), -AMOUNT_LIMIT, AMOUNT_LIMIT)
    lightness = np.clip(np.asarray(lightness, dtype=np.float64), -AMOUNT_LIMIT, AMOUNT_LIMIT)
    hue = np.asarray(hue, dtype=np.float64)
    if method == METHOD_HSL:
        return _to_uint8(_apply_hsl(hls, hue, saturation, lightness, midtones))
    if method != METHOD_PERCEPTUAL:
        raise ValueError(f"unknown Hue / Saturation method {method!r}")
    # Saturation before hue, as Paint.NET runs them: swapping these two
    # statements is the whole of the order choice.
    out01, hls = _perceptual_saturation(rgb01, hls, saturation)
    out01 = _rotate_hue(out01, hls, hue)
    if np.any(midtones):
        out01 = _midtones(out01, None if np.any(hue) else hls, midtones)
    return _to_uint8(_blend_lightness(out01, lightness_amount(lightness)))


def _perceptual_saturation(rgb01, hls, saturation):
    """`rgb01` with its chroma scaled, plus the HLS that still describes it
    (`None` once scaled, since scaling moved it)."""
    factor = saturation_factor(saturation)
    if np.all(factor == 1.0):
        return rgb01, hls
    return _scale_chroma(rgb01, factor), None


def _rotate_hue(rgb01, hls, hue):
    """`rgb01` rotated by `hue` degrees in HLS. `hls` is reused when it still
    describes `rgb01`, and nothing is converted at all when every hue is 0."""
    if not np.any(hue):
        return rgb01
    h, lightness_val, s = hls if hls is not None else _rgb_to_hls(rgb01)
    # `_rgb_to_hls` can read s as 1 + 1ulp (max 255, min above 0); unclipped,
    # that moves a hue-only result by a level on a few hundred colours.
    return _hls_to_rgb(
        (h + hue / 360.0) % 1.0, np.clip(lightness_val, 0.0, 1.0), np.clip(s, 0.0, 1.0)
    )


def _midtones(rgb01, hls, amount):
    """Shape HLS lightness, preserving hue, saturation and the endpoints."""
    h, lightness_val, s = hls if hls is not None else _rgb_to_hls(rgb01)
    lifted = np.clip(lightness_val, 0.0, 1.0) ** midtones_gamma(amount)
    result = _hls_to_rgb(h, lifted, np.clip(s, 0.0, 1.0))
    # A round trip can move an off-grid float from Perceptual Saturation.
    return np.where((np.asarray(amount) == 0)[..., np.newaxis], rgb01, result)


def _apply_hsl(hls, hue, saturation, lightness, midtones) -> np.ndarray:
    """The HSL method in one HLS pass: saturation times `1 + v/100`, lightness
    curved by Midtones before blending half way, `v/200`, towards 1 or 0."""
    h, lightness_val, s = hls
    s = np.clip(s * (1.0 + saturation / 100.0), 0.0, 1.0)
    if np.any(midtones):
        lightness_val = np.clip(lightness_val, 0.0, 1.0) ** midtones_gamma(midtones)
    w = lightness / 200.0
    lightness_val = np.where(
        w >= 0.0, lightness_val + (1.0 - lightness_val) * w, lightness_val * (1.0 + w)
    )
    return _hls_to_rgb((h + hue / 360.0) % 1.0, np.clip(lightness_val, 0.0, 1.0), s)


#: The six hue ranges, in hue order starting from the one that wraps through 0.
RANGE_NAMES = ("reds", "yellows", "greens", "cyans", "blues", "magentas")

#: Chroma (max minus min channel, 0..1) at which a range's weight reaches full
#: strength. Below it the weight ramps linearly down to 0 at grey.
CHROMA_RAMP = 0.1


@dataclass(frozen=True)
class HueRangeBounds:
    """Where a hue range sits on the hue circle, in degrees.

    The core runs forward from `core_start` to `core_end` (both 0..359,
    either may be the larger, so a core can straddle 0) and weighs 1. Each
    falloff is a width (0..180) beyond its core edge over which the weight
    ramps linearly to 0. Equal core endpoints give a zero-width core, a
    single hue, never the full circle. Widths rather than two more angles
    mean no set of individually valid values can put the markers out of order.
    """

    core_start: float
    core_end: float
    falloff_left: float
    falloff_right: float

    @property
    def core_width(self) -> float:
        return (self.core_end - self.core_start) % 360.0


@dataclass(frozen=True)
class BandBounds:
    """A linear band on 0..100: full weight from `low` to `high` inclusive,
    falling linearly to 0 across `falloff_low` below and `falloff_high` above.

    A range's saturation band measures chroma (max minus min channel) and its
    lightness band HLS lightness, both of the original colour, as percent.
    """

    low: float = 0.0
    high: float = 100.0
    falloff_low: float = 0.0
    falloff_high: float = 0.0

    @property
    def is_unlimited(self) -> bool:
        return min(self.low, self.high) <= 0 and max(self.low, self.high) >= 100


#: No limit: every value weighs exactly 1.
ANY_BAND = BandBounds()


def band_weights(values, band: BandBounds) -> np.ndarray:
    """How strongly each value in `values` (percent, clipped to 0..100 first,
    since float error puts HLS lightness slightly over 1) sits in `band`.
    `low > high` is read with the two swapped. A zero falloff is a hard edge."""
    v = np.clip(np.asarray(values, dtype=np.float64), 0.0, 100.0)
    low, high = sorted((float(band.low), float(band.high)))
    below = max(0.0, float(band.falloff_low))
    above = max(0.0, float(band.falloff_high))
    under = low - v
    over = v - high
    return np.where(
        (under <= 0) & (over <= 0),
        1.0,
        np.where(
            under > 0,
            np.clip(1.0 - under / (below or 1.0), 0.0, 1.0) * (under < below),
            np.clip(1.0 - over / (above or 1.0), 0.0, 1.0) * (over < above),
        ),
    )


@dataclass(frozen=True)
class HueRangeEdit:
    """One range's hue, saturation, lightness and midtones amounts in the
    units `hsl_shift_rgb` takes, along with its hue bounds and saturation and
    lightness bands that further limit which colours it reaches."""

    bounds: HueRangeBounds
    hue: float = 0.0
    saturation: float = 0.0
    lightness: float = 0.0
    saturation_band: BandBounds = ANY_BAND
    lightness_band: BandBounds = ANY_BAND
    midtones: float = 0.0

    @property
    def is_identity(self) -> bool:
        return self.hue == self.saturation == self.lightness == self.midtones == 0


#: Photoshop's defaults: 30-degree cores 60 degrees apart, 30-degree falloffs,
#: so neighbouring ramps cross and the six weights sum to 1 at every hue.
DEFAULT_RANGE_BOUNDS = {
    "reds": HueRangeBounds(345, 15, 30, 30),
    "yellows": HueRangeBounds(45, 75, 30, 30),
    "greens": HueRangeBounds(105, 135, 30, 30),
    "cyans": HueRangeBounds(165, 195, 30, 30),
    "blues": HueRangeBounds(225, 255, 30, 30),
    "magentas": HueRangeBounds(285, 315, 30, 30),
}


def normalised_bounds(bounds: HueRangeBounds) -> HueRangeBounds:
    """`bounds` with its core endpoints taken modulo 360 and negative
    falloffs read as 0. When core plus both falloffs would lap the circle,
    the falloffs shrink in proportion until the total is exactly 360.

    Without the shrink, the right falloff would overrun the left one and the
    weight would jump where the two meet, instead of ramping down to 0.
    """
    start = float(bounds.core_start) % 360.0
    end = float(bounds.core_end) % 360.0
    left = max(0.0, float(bounds.falloff_left))
    right = max(0.0, float(bounds.falloff_right))
    room = 360.0 - (end - start) % 360.0
    if left + right > room:
        scale = room / (left + right)
        left, right = left * scale, right * scale
        # Rounding can leave the pair a hair over, and a second pass would
        # then scale again: saved bounds must read back as themselves.
        while left + right > room:
            if right >= left:
                right = math.nextafter(right, 0.0)
            else:
                left = math.nextafter(left, 0.0)
    return HueRangeBounds(start, end, left, right)


def hue_range_weights(hue_degrees, bounds: HueRangeBounds) -> np.ndarray:
    """How strongly each hue in `hue_degrees` (any shape, any real value,
    read modulo 360) belongs to the range: 1 across the core, falling
    linearly to 0 across each falloff, 0 beyond. A zero falloff is a hard
    edge. Hue only: `hsl_shift_ranges_rgb` applies the grey gate on top."""
    b = normalised_bounds(bounds)
    hue = np.asarray(hue_degrees, dtype=np.float64)
    into_core = (hue - b.core_start) % 360.0
    past_end = (hue - b.core_end) % 360.0
    before_start = (b.core_start - hue) % 360.0
    # Dividing by a zero falloff would put NaN in the unused branch of np.where.
    right = 1.0 - past_end / (b.falloff_right or 1.0)
    left = 1.0 - before_start / (b.falloff_left or 1.0)
    return np.where(
        into_core <= b.core_width,
        1.0,
        np.where(
            past_end < b.falloff_right,
            right,
            np.where(before_start < b.falloff_left, left, 0.0),
        ),
    )


def chroma_gate(chroma) -> np.ndarray:
    """The grey gate on a hue range's weight: 0 at grey, rising linearly to 1
    at `CHROMA_RAMP`. `chroma` is max minus min channel, 0..1."""
    return np.minimum(1.0, chroma / CHROMA_RAMP)


def measure_colours(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(hue_degrees, chroma, lightness)` of each colour in `rgb` (`(..., 3)`
    uint8), as `range_weights` reads them: hue 0..360, chroma (max minus min
    channel) and HLS lightness both 0..1, all float64."""
    rgb01 = rgb.astype(np.float64) / 255.0
    hue, lightness, _saturation = _rgb_to_hls(rgb01)
    return hue * 360.0, rgb01.max(axis=-1) - rgb01.min(axis=-1), lightness


def range_weights(
    hue_degrees,
    chroma,
    lightness,
    bounds: HueRangeBounds | None,
    saturation_band: BandBounds = ANY_BAND,
    lightness_band: BandBounds = ANY_BAND,
    *,
    gate=None,
) -> np.ndarray:
    """How strongly each colour belongs to one colour range: the hue weight
    under `bounds`, gated by chroma so a grey never counts as a hue, times
    the saturation (chroma) and lightness band weights. The inputs are
    `measure_colours`'s. `bounds=None` is any hue, with no gate, so "any hue,
    saturation 0 to 10" is the greys. `gate` is `chroma_gate(chroma)` when
    the caller already holds it.

    The one definition of a range's reach: Hue / Saturation's ranges and the
    Recolour Wizard's Colour range regions both call it, so they cannot drift.
    """
    if bounds is None:
        weight = np.ones(np.shape(chroma), dtype=np.float64)
    else:
        if gate is None:
            gate = chroma_gate(chroma)
        weight = gate * hue_range_weights(hue_degrees, bounds)
    if not saturation_band.is_unlimited:
        weight = weight * band_weights(chroma * 100.0, saturation_band)
    if not lightness_band.is_unlimited:
        weight = weight * band_weights(lightness * 100.0, lightness_band)
    return weight


def hsl_shift_ranges_rgb(
    rgb: np.ndarray,
    *,
    hue: float = 0.0,
    saturation: float = 0.0,
    lightness: float = 0.0,
    midtones: float = 0.0,
    ranges=(),
    method: str = DEFAULT_METHOD,
) -> np.ndarray:
    """`hsl_shift_rgb` with per-hue-range amounts on top of the master ones.

    `hue`, `saturation`, `lightness` and `midtones` are the master amounts, applied to
    every colour exactly as `hsl_shift_rgb` applies them. Each `HueRangeEdit`
    in `ranges` adds its own amounts scaled by its weight at the colour's
    original hue, so overlapping ranges add, in slider units. The summed
    saturation, lightness and midtones are clamped to -100..100 before they
    are applied, so master 80 plus a full-weight range at 80 is 100, not 160.
    With every range amount 0 the output is byte-identical to `hsl_shift_rgb`
    with the master amounts.

    **Range weights are gated by chroma**, `min(1, chroma / CHROMA_RAMP)`.
    A grey reads as hue 0, so ungated it would sit fully in Reds; a near-grey
    has an arbitrary hue, so a range's lightness or hue change would land on
    it beside an untouched grey of almost the same colour. Chroma, not HLS
    saturation, because saturation reads 1.0 on a near-black like `(5,0,0)`.
    Master is not gated, so master lightness and midtones still reach greys.
    """
    rgb01 = rgb.astype(np.float64) / 255.0
    hls = _rgb_to_hls(rgb01)
    amounts = _range_amounts(rgb01, hls, hue, saturation, lightness, midtones, ranges)
    return _apply_amounts(rgb01, hls, *amounts, method)


def _range_amounts(rgb01, hls, hue, saturation, lightness, midtones, ranges):
    """Per-colour hue, saturation, lightness and midtones: master plus each
    active range's amounts times its hue, chroma gate and band weights at
    the input colour."""
    h = hls[0]
    shape = rgb01.shape[:-1]
    hue_delta = np.full(shape, float(hue))
    saturation_delta = np.full(shape, float(saturation))
    lightness_delta = np.full(shape, float(lightness))
    midtones_delta = np.full(shape, float(midtones))
    active = [edit for edit in ranges if not edit.is_identity]
    if active:
        chroma = rgb01.max(axis=-1) - rgb01.min(axis=-1)
        gate = chroma_gate(chroma)
        hue_degrees = h * 360.0
        for edit in active:
            weight = range_weights(
                hue_degrees,
                chroma,
                hls[1],
                edit.bounds,
                edit.saturation_band,
                edit.lightness_band,
                gate=gate,
            )
            hue_delta += weight * float(edit.hue)
            saturation_delta += weight * float(edit.saturation)
            lightness_delta += weight * float(edit.lightness)
            midtones_delta += weight * float(edit.midtones)
    return hue_delta, saturation_delta, lightness_delta, midtones_delta


def colorize_rgb(
    rgb: np.ndarray, *, hue: float, saturation: float
) -> np.ndarray:
    """Set every colour in `rgb` (`(..., 3)` uint8) to one absolute `hue`
    (degrees) and `saturation` (0..100), carrying each colour's own HSL
    lightness through unchanged.

    **Absolute, which is why this cannot be `hsl_shift_rgb` with arguments.**
    That routine rotates each pixel's own hue and scales the saturation it
    already has; this one collapses every input hue onto a single output hue.
    Measured on `[255,0,0] [0,255,0] [0,0,255] [255,255,0]`, this returns
    `[64,149,191]` four times where the relative form returns four different
    hues.

    Saturation 0 is not a no-op: it desaturates to the HSL lightness, which
    differs from `luma_rgb`'s Rec.601 answer on any saturated colour.
    """
    rgb01 = rgb.astype(np.float64) / 255.0
    _h, lightness, _s = _rgb_to_hls(rgb01)
    h = np.full_like(lightness, (hue / 360.0) % 1.0)
    s = np.full_like(lightness, min(max(saturation / 100.0, 0.0), 1.0))
    out01 = _hls_to_rgb(h, lightness, s)
    return np.clip(np.round(out01 * 255.0), 0, 255).astype(np.uint8)


def tint_rgb(
    rgb: np.ndarray, *, colour: tuple[int, int, int], amount: float
) -> np.ndarray:
    """Blend every colour in `rgb` (`(..., 3)` uint8) toward `colour` by
    `amount` (0..100 percent).

    A straight linear blend, deliberately not HSL maths: it washes contrast
    out toward one colour rather than preserving the ramp the way
    `colorize_rgb` does, which is the reason both exist. Only `colour`'s
    first three components are read; an alpha would have nothing to blend
    against, since this is handed RGB alone.
    """
    target = np.array([int(v) for v in colour[:3]], dtype=np.float64)
    factor = min(max(amount / 100.0, 0.0), 1.0)
    blended = rgb.astype(np.float64) * (1.0 - factor) + target * factor
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def luma_values(rgb: np.ndarray) -> np.ndarray:
    """Rec.601 luma per colour in `rgb` (`(..., 3)` uint8), as float.

    The perceptual weighting, not a channel mean: a mean puts pure blue and
    pure green at the same brightness, which is the one thing a luminance
    ordering is looked at to tell apart. Shared with `palette_sort`'s
    "Sort by Luminance" so the ordering and the Greyscale adjustment
    cannot disagree about what luminance means.
    """
    values = rgb.astype(np.float64)
    return 0.299 * values[..., 0] + 0.587 * values[..., 1] + 0.114 * values[..., 2]


def luma_rgb(rgb: np.ndarray) -> np.ndarray:
    """`luma_values` rounded, clipped and broadcast back to three channels."""
    grey = np.clip(np.round(luma_values(rgb)), 0, 255).astype(np.uint8)
    return np.repeat(grey[..., np.newaxis], 3, axis=-1)


# Colours per chunk, so the float64 scratch stays a few MB on a large layer.
_HUE_LUMA_CHUNK = 1 << 18

#: Largest channel index 0/1/2 -> reds/greens/blues, as `RANGE_NAMES` indices.
_PRIMARY_RANGE_OF_CHANNEL = (0, 2, 4)
#: Smallest channel index 0/1/2 -> cyans/magentas/yellows.
_SECONDARY_RANGE_OF_CHANNEL = (3, 5, 1)


def hue_weighted_grey(rgb: np.ndarray, offsets, measure, encode) -> np.ndarray:
    """A grey with a signed percent offset per hue range, in any grey's space.

    `measure(chunk)` returns `(values, grey)`: the chunk's three channels and
    its plain grey, both float64 in the space the grey is a weighted sum in.
    `encode(result)` turns the corrected grey back into levels 0..255. The
    channel ordering is read from the bytes, so a `measure` whose transfer is
    strictly increasing picks the same ranges. `hue_weighted_luma_rgb`
    explains the decomposition.
    """
    d = np.asarray(offsets, dtype=np.float64) / 100.0
    primary = d[list(_PRIMARY_RANGE_OF_CHANNEL)]
    secondary = d[list(_SECONDARY_RANGE_OF_CHANNEL)]
    rgb = np.asarray(rgb)
    if rgb.ndim == 1:
        return hue_weighted_grey(rgb[np.newaxis], offsets, measure, encode)[0]
    out = np.empty(rgb.shape, dtype=np.uint8)
    # Chunk over the leading axis: a strided view into RGBA is never copied whole.
    step = max(1, _HUE_LUMA_CHUNK // max(1, math.prod(rgb.shape[1:-1])))
    for start in range(0, rgb.shape[0], step):
        check_cancelled()
        chunk = rgb[start:start + step]
        values, result = measure(chunk)
        high = values.max(axis=-1)
        low = values.min(axis=-1)
        mid = values.sum(axis=-1) - high - low
        result += (mid - low) * secondary[chunk.argmin(axis=-1)]
        result += (high - mid) * primary[chunk.argmax(axis=-1)]
        out[start:start + step] = encode(result)[..., np.newaxis]
    return out


def _luma_measure(chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return chunk.astype(np.float64), luma_values(chunk)


def _luma_encode(result: np.ndarray) -> np.ndarray:
    return np.clip(np.round(result), 0, 255)


def hue_weighted_luma_rgb(rgb: np.ndarray, offsets) -> np.ndarray:
    """Rec.601 grey with a signed percent offset per hue range, as `luma_rgb`.

    `offsets` holds six percentages in `RANGE_NAMES` order. The grey is
    `luma + (mid - min) * d_secondary + (max - mid) * d_primary`, where the
    largest channel picks the primary (reds, greens, blues) and the smallest
    picks the secondary (yellows when blue is smallest, cyans for red,
    magentas for green). Any weights summing to 1 decompose exactly that way,
    so all-zero offsets give `luma_rgb`'s result on every colour; the
    correction is added to `luma_values` rather than re-deriving luma from
    absolute weights, because that re-derivation rounds differently on a few
    thousand colours. Greys never move, and a tie between two channels is
    harmless because the term whose hue is ambiguous then has zero width.
    """
    return hue_weighted_grey(rgb, offsets, _luma_measure, _luma_encode)


def _tone_curve_lut() -> np.ndarray:
    levels = np.arange(256, dtype=np.float64)[:, np.newaxis] / 255.0
    lut = np.floor(255.0 * levels ** np.array([0.8, 1.0, 1.2])).astype(np.uint8)
    lut.flags.writeable = False
    return lut


#: Grey level -> warm RGB: red lifted by a 0.8 power, blue lowered by 1.2,
#: green left at the grey, each floored. Ends at black and white unchanged.
SEPIA_TONE_CURVE = _tone_curve_lut()

#: The classic photo sepia matrix, applied to encoded (not linear) values.
SEPIA_MATRIX = np.array(
    [
        [0.393, 0.769, 0.189],
        [0.349, 0.686, 0.168],
        [0.272, 0.534, 0.131],
    ]
)


def sepia_tone_curve_rgb(rgb: np.ndarray) -> np.ndarray:
    """Sepia by a tone curve on `luma_rgb`'s grey, `(..., 3)` uint8 in and out.

    The green channel is the grey itself, so it equals Greyscale exactly.
    Never clips, and keeps the image's brightness.
    """
    return SEPIA_TONE_CURVE[luma_rgb(rgb)[..., 0]]


def sepia_matrix_rgb(rgb: np.ndarray) -> np.ndarray:
    """Sepia by `SEPIA_MATRIX`, `(..., 3)` uint8 in and out.

    Brighter and yellower than the tone curve: its red and green rows sum
    past 1, so red clips from grey 189 and green from 212, and highlights go
    cream. Blue's row sums under 1 and never clips.
    """
    toned = np.round(rgb.astype(np.float64) @ SEPIA_MATRIX.T)
    return np.clip(toned, 0, 255).astype(np.uint8)


def index_counts(document: Document) -> np.ndarray:
    """Per-index pixel count across every layer, or an empty array if the
    document is not indexed.

    Lifted out of `convert.renumbering_warning`, which now calls this instead
    of counting a second time: two implementations of "how many pixels use
    index N" would disagree exactly once.
    """
    if document.kind is not PixelKind.INDEX8 or document.palette is None:
        return np.zeros(0, dtype=np.int64)
    entries = len(document.palette)
    counts = np.zeros(entries, dtype=np.int64)
    for layer in document.layers:
        if layer.pixels.size:
            counts += np.bincount(layer.pixels.ravel(), minlength=entries)[:entries]
    return counts


def shifted_entries(
    entries: np.ndarray,
    indices,
    *,
    hue: float = 0.0,
    saturation: float = 0.0,
    lightness: float = 0.0,
) -> dict[int, tuple[int, int, int, int]]:
    """A `{index: rgba}` change dict shifting each named entry's colour by the
    given hue, saturation and lightness amounts (`hsl_shift_rgb`'s default
    Perceptual method), feeding `Palette.with_entries`.

    Round-trips through float and clamps to 0..255. **Alpha is never
    touched**: a hue shift that silently made a transparent index opaque is
    the hole-punching failure class this program exists to prevent.
    """
    indices = list(indices)
    selected = entries[indices]
    shifted_rgb = hsl_shift_rgb(
        selected[:, :3], hue=hue, saturation=saturation, lightness=lightness
    )
    changes: dict[int, tuple[int, int, int, int]] = {}
    for position, index in enumerate(indices):
        red, green, blue = (int(v) for v in shifted_rgb[position])
        alpha = int(selected[position, 3])
        changes[index] = (red, green, blue, alpha)
    return changes


def colorized_entries(
    entries: np.ndarray, indices, *, hue: float, saturation: float
) -> dict[int, tuple[int, int, int, int]]:
    """A `{index: rgba}` change dict setting each named entry to an absolute
    hue and saturation, feeding `Palette.with_entries`.

    Modelled on `shifted_entries`, not on `set_entries`: **alpha is never
    touched**, so a colorize cannot make a transparent index opaque and punch
    a hole in the image.
    """
    return _recoloured_entries(
        entries, indices, lambda rgb: colorize_rgb(rgb, hue=hue, saturation=saturation)
    )


def tinted_entries(
    entries: np.ndarray, indices, *, colour: tuple[int, int, int], amount: float
) -> dict[int, tuple[int, int, int, int]]:
    """A `{index: rgba}` change dict blending each named entry toward
    `colour`, feeding `Palette.with_entries`. Carries alpha across untouched,
    for the reason `colorized_entries` states."""
    return _recoloured_entries(
        entries, indices, lambda rgb: tint_rgb(rgb, colour=colour, amount=amount)
    )


def ramped_entries(
    entries: np.ndarray, indices, start_rgb, end_rgb
) -> dict[int, tuple[int, int, int, int]]:
    """A `{index: rgba}` change dict filling the named entries with an even
    RGB ramp from `start_rgb` to `end_rgb`, feeding `Palette.with_entries`.

    **By rank in `indices`, never by index value**: the entry at rank `i` of
    `N` gets `t = i / (N - 1)`, so a gapped set such as (2, 3, 9) still ramps
    in three even steps. Callers pass `indices` sorted, which makes the ramp
    run in index order. The lerp and its rounding are the Gradient tool's
    (`lerp_rgba`). Carries each entry's own alpha across untouched, for the
    reason `colorized_entries` states: a ramp over the transparent index must
    not make it opaque. One index gets `start_rgb`; none gives no changes.
    """
    indices = list(indices)
    count = len(indices)
    if not count:
        return {}
    t = np.arange(count, dtype=np.float64) / max(count - 1, 1)
    ramp = lerp_rgba((*start_rgb[:3], 255), (*end_rgb[:3], 255), t.reshape(1, -1))[0, :, :3]
    return _recoloured_entries(entries, indices, lambda _rgb: ramp)


def _recoloured_entries(
    entries: np.ndarray, indices, transform
) -> dict[int, tuple[int, int, int, int]]:
    """Run an RGB-only transform over the named entries, keeping each one's
    existing alpha. The shared body of the change-dict builders above."""
    indices = list(indices)
    selected = entries[indices]
    new_rgb = transform(selected[:, :3])
    changes: dict[int, tuple[int, int, int, int]] = {}
    for position, index in enumerate(indices):
        red, green, blue = (int(v) for v in new_rgb[position])
        changes[index] = (red, green, blue, int(selected[position, 3]))
    return changes


def set_entries(
    entries: np.ndarray, indices, rgba: tuple[int, int, int, int]
) -> dict[int, tuple[int, int, int, int]]:
    """A `{index: rgba}` change dict setting every named entry to the same
    colour, feeding `Palette.with_entries`."""
    return {int(index): tuple(int(v) for v in rgba) for index in indices}


__all__ = [
    "AMOUNT_LIMIT",
    "ANY_BAND",
    "CHROMA_RAMP",
    "DEFAULT_METHOD",
    "DEFAULT_RANGE_BOUNDS",
    "METHOD_HSL",
    "METHOD_PERCEPTUAL",
    "RANGE_NAMES",
    "SEPIA_MATRIX",
    "SEPIA_TONE_CURVE",
    "UPPER_GAIN",
    "BandBounds",
    "HueRangeBounds",
    "HueRangeEdit",
    "band_weights",
    "chroma_gate",
    "colorize_rgb",
    "colorized_entries",
    "hsl_shift_ranges_rgb",
    "hsl_shift_rgb",
    "hue_range_weights",
    "hue_weighted_grey",
    "hue_weighted_luma_rgb",
    "index_counts",
    "normalised_bounds",
    "luma_rgb",
    "luma_values",
    "lightness_amount",
    "measure_colours",
    "midtones_gamma",
    "ramped_entries",
    "range_weights",
    "saturation_factor",
    "sepia_matrix_rgb",
    "sepia_tone_curve_rgb",
    "set_entries",
    "shifted_entries",
    "tint_rgb",
    "tinted_entries",
]
