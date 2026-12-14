"""Vectorised RGB to HSV and back, over float arrays in 0..1.

Shared by Curves' HSV mode (`core/tone_curve.py`) and the wand's per-channel
match (`core/colour_match.py`), so "Hue", "Saturation" and "Value" mean the
same numbers wherever the program shows those words.
"""

from __future__ import annotations

import numpy as np


def rgb_to_hsv(rgb01: np.ndarray):
    """Vectorised RGB to HSV over `(..., 3)` floats in 0..1.

    Returns `(hue, saturation, value)`, each in 0..1 and in the input's float
    dtype.

    **Hue is undefined at saturation 0** (a grey has no direction on the
    wheel) and is reported as 0 there, matching `colorsys` and
    `palette_ops._rgb_to_hls`. The division that would produce it is masked
    out rather than branched around, since a branch has no vectorised shape.
    """
    red, green, blue = rgb01[..., 0], rgb01[..., 1], rgb01[..., 2]
    maxc = np.maximum(np.maximum(red, green), blue)
    minc = np.minimum(np.minimum(red, green), blue)
    spread = maxc - minc

    grey = spread == 0.0
    safe_spread = np.where(grey, 1.0, spread)
    safe_maxc = np.where(maxc == 0.0, 1.0, maxc)

    saturation = np.where(maxc == 0.0, 0.0, spread / safe_maxc)
    rc = (maxc - red) / safe_spread
    gc = (maxc - green) / safe_spread
    bc = (maxc - blue) / safe_spread
    hue = np.where(
        red == maxc,
        bc - gc,
        np.where(green == maxc, 2.0 + rc - bc, 4.0 + gc - rc),
    )
    hue = (hue / 6.0) % 1.0
    return np.where(grey, 0.0, hue), saturation, maxc


def hsv_to_rgb(hue: np.ndarray, saturation: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Vectorised HSV to RGB, stacked back into `(..., 3)` floats in 0..1."""
    sector = np.floor(hue * 6.0)
    offset = hue * 6.0 - sector
    p = value * (1.0 - saturation)
    q = value * (1.0 - saturation * offset)
    t = value * (1.0 - saturation * (1.0 - offset))
    index = (sector.astype(np.int64) % 6)[..., np.newaxis]
    options = np.stack(
        [
            np.stack([value, t, p], axis=-1),
            np.stack([q, value, p], axis=-1),
            np.stack([p, value, t], axis=-1),
            np.stack([p, q, value], axis=-1),
            np.stack([t, p, value], axis=-1),
            np.stack([value, p, q], axis=-1),
        ],
        axis=0,
    )
    picked = np.take_along_axis(options, index[np.newaxis, ...], axis=0)[0]
    grey = np.broadcast_to(value[..., np.newaxis], picked.shape)
    return np.where((saturation == 0.0)[..., np.newaxis], grey, picked)


__all__ = ["hsv_to_rgb", "rgb_to_hsv"]
