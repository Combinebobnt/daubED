"""Unmixing a background colour out of pixels into partial alpha.

A pixel P seen over a background B is explained by a foreground colour Q at
opacity a when `P = a * Q + (1 - a) * B`. Many (Q, a) pairs do that; the
smallest a that keeps Q inside 0..255 is the one GIMP's and Krita's Color to
Alpha pick, and the one `key_opacity` computes, per channel then the largest.

Everything runs on stored straight 8-bit values, the space `flatten_rgba`
composites in, so an opaque result composited back over the key reproduces
the original exactly. That exactness rests on recovering Q from the
quantised opacity, not the exact one: from the exact one, about a third of
random colours on a mid-tone key come back a step off. Quantising *up*
(`quantise_opacity`) also keeps Q inside 0..255 by construction, where
rounding to nearest overshoots it by under half a step on millions of
colours and leans on the final rounding to absorb that. Opacity stays
float64: the exhaustive check was measured in float64 only.

Qt-free and document-free: arrays in, arrays out.
"""

from __future__ import annotations

import numpy as np


def key_opacity(rgb: np.ndarray, key) -> np.ndarray:
    """The smallest opacity in 0..1 that reproduces each pixel over `key`.

    `rgb` is `(..., 3)` 0..255 values; `key` is three of them.
    """
    background = np.asarray(key, dtype=np.float64)[:3]
    # A key channel at 255 (or 0) has nothing above (below) it in 8 bits; guard as 1 anyway.
    room_above = 255.0 - background
    room_below = background.copy()
    room_above[room_above <= 0] = 1.0
    room_below[room_below <= 0] = 1.0
    diff = np.asarray(rgb, dtype=np.float64) - background
    opacity = np.maximum(diff / room_above, -diff / room_below)
    return opacity.max(axis=-1)


def remap_opacity(a: np.ndarray, low: float, high: float) -> np.ndarray:
    """Map `a <= low` to 0, `a >= high` to 1, linearly between.

    Crossed thresholds (`low >= high`) do not divide: the first test wins, so
    the result is a hard key at `low`.
    """
    a = np.asarray(a, dtype=np.float64)
    if low <= 0.0 and high >= 1.0:
        return a
    span = high - low
    if span > 0:
        ramp = (a - low) / span
    else:
        ramp = np.ones_like(a)
    return np.where(a <= low, 0.0, np.where(a >= high, 1.0, ramp))


def quantise_opacity(a: np.ndarray) -> np.ndarray:
    """8-bit alpha rounded up, so the recovered colour provably stays in range."""
    scaled = np.ceil(np.asarray(a, dtype=np.float64) * 255.0 - 1e-9)
    return np.clip(scaled, 0, 255).astype(np.uint8)


def recover_colour(rgb: np.ndarray, background, a: np.ndarray) -> np.ndarray:
    """The foreground `B + (P - B) / a`, clipped and rounded half up to uint8.

    `background` is one colour or a per-pixel `(..., 3)` array. Where `a` is
    0 there is no foreground; the pixel's own colour is returned there.
    """
    pixel = np.asarray(rgb, dtype=np.float64)
    back = np.asarray(background, dtype=np.float64)
    if back.ndim == 1:
        back = back[:3]
    opacity = np.asarray(a, dtype=np.float64)[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        colour = np.where(
            opacity > 0, back + (pixel - back) / np.where(opacity > 0, opacity, 1.0), pixel
        )
    return np.floor(np.clip(colour, 0.0, 255.0) + 0.5).astype(np.uint8)


def masked_alpha(alpha: np.ndarray, factor: np.ndarray) -> np.ndarray:
    """`alpha * factor / 255`, rounded, for two 0..255 arrays of any integer type."""
    wide_alpha = np.asarray(alpha).astype(np.uint16)
    wide_factor = np.asarray(factor).astype(np.uint16)
    # 255 * 255 + 127 fits in uint16 without wrapping.
    return (wide_alpha * wide_factor + 127) // 255


__all__ = ["key_opacity", "masked_alpha", "quantise_opacity", "recover_colour", "remap_opacity"]
