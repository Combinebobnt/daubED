"""Slow, obviously-correct per-pixel reference for Hue / Saturation's two
methods, kept beside the vectorised `core.palette_ops` routines as their
oracle. No daubED imports, on purpose: an oracle that shares code with what
it checks cannot disagree with it.

Both functions take daubED's units: `hue` in degrees, `saturation`,
`lightness` and `midtones` from -100 to 100 with 0 the identity.

**Perceptual** (Paint.NET's Hue / Saturation). Saturation scales each
channel's distance from the pixel's Rec.601 luma by a factor `f`, `1 + v/100`
below 0 and `1 + 3v/100` above (Paint.NET's own dialog stretches its upper
half the same way, so its 200 is four times the chroma), then clips to 0..1.
Hue rotates in HLS. Lightness blends towards white above 0 and towards black
below, by `|v|/100`. `order` says which of saturation and hue runs first:
`"SHL"` (saturation, hue, lightness; Paint.NET's) or `"HSL"`.

**HSL** (GIMP's Hue-Saturation). One HLS pass: hue rotates, HLS saturation
scales by `1 + v/100`, and lightness moves half way: `w = v/200`, blending
`L` towards 1 above 0 and towards 0 below.

Midtones (daubED's extension) applies a power curve to HLS L before the
Lightness blend in either method.

Both round once at the end. Exact float maths, so a real Paint.NET or GIMP
export sits within a level or two of these, not byte for byte.
"""

from __future__ import annotations

import colorsys

import numpy as np

LUMA_WEIGHTS = (0.299, 0.587, 0.114)
UPPER_GAIN = 3.0


def _clip01(value: float) -> float:
    return min(max(value, 0.0), 1.0)


def _rotate_hue(rgb, hue):
    h, light, s = colorsys.rgb_to_hls(*rgb)
    # colorsys can read s as 1 + 1ulp when one channel is 255.
    return colorsys.hls_to_rgb((h + hue / 360.0) % 1.0, _clip01(light), _clip01(s))


def _scale_chroma(rgb, saturation):
    v = saturation / 100.0
    factor = 1.0 + v if v <= 0 else 1.0 + UPPER_GAIN * v
    luma = sum(w * c for w, c in zip(LUMA_WEIGHTS, rgb))
    return tuple(_clip01(luma + (c - luma) * factor) for c in rgb)


def _blend_lightness(rgb, lightness):
    a = lightness / 100.0
    if a >= 0:
        return tuple(c + (1.0 - c) * a for c in rgb)
    return tuple(c * (1.0 + a) for c in rgb)


def _to_bytes(rgb):
    return [int(min(max(round(c * 255.0), 0), 255)) for c in rgb]


def _per_pixel(rgb_uint8, colour_fn) -> np.ndarray:
    src = np.asarray(rgb_uint8, dtype=np.uint8)
    flat = src.reshape(-1, 3)
    out = np.empty_like(flat)
    for i, pixel in enumerate(flat):
        out[i] = _to_bytes(colour_fn(tuple(int(c) / 255.0 for c in pixel)))
    return out.reshape(src.shape)


def apply_perceptual(
    rgb_uint8, hue=0, saturation=0, lightness=0, order="SHL", *, midtones=0
) -> np.ndarray:
    """Perceptual method over `(..., 3)` uint8, in daubED's units."""
    if order not in ("SHL", "HSL"):
        raise ValueError(order)

    def colour(rgb):
        if order == "SHL":
            rgb = _scale_chroma(rgb, saturation)
            rgb = _rotate_hue(rgb, hue)
        else:
            rgb = _rotate_hue(rgb, hue)
            rgb = _scale_chroma(rgb, saturation)
        if midtones:
            h, light, s = colorsys.rgb_to_hls(*rgb)
            rgb = colorsys.hls_to_rgb(h, _clip01(light) ** (2 ** (-midtones / 50)), _clip01(s))
        return _blend_lightness(rgb, lightness)

    return _per_pixel(rgb_uint8, colour)


def apply_hsl(rgb_uint8, hue=0, saturation=0, lightness=0, *, midtones=0) -> np.ndarray:
    """HSL method over `(..., 3)` uint8, in daubED's units."""

    def colour(rgb):
        h, light, s = colorsys.rgb_to_hls(*rgb)
        s = _clip01(s * (1.0 + saturation / 100.0))
        if midtones:
            light **= 2 ** (-midtones / 50)
        w = lightness / 200.0
        light = light + (1.0 - light) * w if w >= 0 else light * (1.0 + w)
        return colorsys.hls_to_rgb((h + hue / 360.0) % 1.0, _clip01(light), s)

    return _per_pixel(rgb_uint8, colour)
