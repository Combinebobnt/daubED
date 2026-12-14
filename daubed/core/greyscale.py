"""Luminance greys: Y weighted in linear light, then encoded back to sRGB.

`palette_ops.luma_rgb` (Rec.601 luma) weights the encoded byte values, which
is what Greyscale, Sort by Luminance and Sepia use. Luminance weights linear
light instead, so a saturated colour keeps more of its brightness: pure red,
green and blue go to 130, 220 and 70 here against luma's 76, 149 and 29.
Greys map to themselves under both, since each set of weights sums to 1.

Lives apart from `palette_ops` because the transfer functions are in
`gradient_map`, which imports `palette_ops`.
"""

from __future__ import annotations

import numpy as np

from daubed.core.gradient_map import linear_to_srgb, srgb_to_linear
from daubed.core.palette_ops import hue_weighted_grey

#: Y of D50-adapted linear sRGB, as GIMP 2.10's Luminance desaturate uses (exact on a
#: 4096-colour cube, 1/255 on a photo); the D65 Rec.709 weights are up to 7/255 away.
LUMINANCE_WEIGHTS = (0.22248840, 0.71690369, 0.06060791)

_LINEAR = srgb_to_linear(np.arange(256))
_LINEAR.flags.writeable = False


def _linear_and_luminance(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    linear = _LINEAR[np.asarray(rgb)]
    r, g, b = LUMINANCE_WEIGHTS
    return linear, r * linear[..., 0] + g * linear[..., 1] + b * linear[..., 2]


def _encode(linear: np.ndarray) -> np.ndarray:
    """Linear light as rounded sRGB levels, clamped by `linear_to_srgb`."""
    return np.floor(linear_to_srgb(linear) + 0.5)


def luminance_rgb(rgb: np.ndarray) -> np.ndarray:
    """Luminance grey of `rgb` (`(..., 3)` uint8), broadcast to three channels."""
    _linear, grey = _linear_and_luminance(rgb)
    out = _encode(grey).astype(np.uint8)
    return np.repeat(out[..., np.newaxis], 3, axis=-1)


def hue_weighted_luminance_rgb(rgb: np.ndarray, offsets) -> np.ndarray:
    """`luminance_rgb` with a signed percent offset per hue range.

    The same decomposition as `palette_ops.hue_weighted_luma_rgb`, measured in
    linear light: the channel widths are linear, so +100 adds a hue's full
    linear share. The correction lands on the same grey expression
    `luminance_rgb` rounds, so all-zero offsets give its result bit for bit.
    """
    return hue_weighted_grey(rgb, offsets, _linear_and_luminance, _encode)


__all__ = ["LUMINANCE_WEIGHTS", "hue_weighted_luminance_rgb", "luminance_rgb"]
