"""Color Balance: shift each RGB channel separately in the shadows, midtones
and highlights.

Adapted from GIMP's `gimpoperationcolorbalance.c`, Copyright (C) 2007 Michael
Natterer, GPL-3.0-or-later.

Three axes (Cyan-Red, Magenta-Green, Yellow-Blue) each move one channel only:
R, G and B respectively. Each axis carries a value per tonal range, in -1..1,
and each range's value is weighted by a mask over the input's HSL lightness
`L = (max + min) / 2`, then scaled by 0.7:

- shadows: `clamp((L - b) / -a + 0.5, 0, 1)`
- midtones: `clamp((L - b) / a + 0.5, 0, 1) * clamp((L + b - 1) / -a + 0.5, 0, 1)`
- highlights: `clamp((L + b - 1) / a + 0.5, 0, 1)`

with `a = 0.25` (ramp width) and `b = 0.333` (ramp centre, mirrored at
`1 - b` for the highlights). The two ramps do not overlap, so the three masks
sum to 1 at every lightness: the same value in all three ranges is a uniform
`0.7 * value` shift. The shifted channel is clamped to 0..1.

With Preserve Luminosity on (GIMP's default), the result is converted to HSL,
its lightness is overwritten with the input's, and it is converted back.

GIMP works in non-linear sRGB floats, as this does. The HSL conversion is the
one `palette_ops` already uses for Hue/Saturation and Colorize, so all three
agree on what lightness means. Results round half-up (`floor(x + 0.5)`) and
clip to 0..255, as `brightness_contrast.adjust` does.
"""

from __future__ import annotations

import numpy as np

from daubed.core.palette_ops import _hls_to_rgb, _rgb_to_hls

#: The masks' ramp width (`a` in GIMP's source).
RAMP_WIDTH = 0.25
#: Where the shadows/midtones ramp is centred (`b`); the highlights ramp sits
#: at `1 - b`.
RAMP_CENTRE = 0.333
#: Scales every range's shift, so a full +1.0 moves a channel by 0.7 of its
#: range rather than all of it.
SCALE = 0.7

#: `(shadows, midtones, highlights)`, each in -1..1.
RangeValues = tuple[float, float, float]
_ZERO: RangeValues = (0.0, 0.0, 0.0)


def tone_masks(
    lightness: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The shadows, midtones and highlights weights for each HSL `lightness`
    (0..1), before `SCALE`. They sum to 1 everywhere."""
    a, b = RAMP_WIDTH, RAMP_CENTRE
    shadows = np.clip((lightness - b) / -a + 0.5, 0.0, 1.0)
    midtones = np.clip((lightness - b) / a + 0.5, 0.0, 1.0) * np.clip(
        (lightness + b - 1.0) / -a + 0.5, 0.0, 1.0
    )
    highlights = np.clip((lightness + b - 1.0) / a + 0.5, 0.0, 1.0)
    return shadows, midtones, highlights


def color_balance_rgb(
    rgb: np.ndarray,
    *,
    cyan_red: RangeValues = _ZERO,
    magenta_green: RangeValues = _ZERO,
    yellow_blue: RangeValues = _ZERO,
    preserve_luminosity: bool = True,
) -> np.ndarray:
    """Apply Color Balance to `rgb` (`(..., 3)` uint8). Each axis is a
    `(shadows, midtones, highlights)` triple in -1..1.

    All three ranges are taken at once, so a caller wanting the full nine
    values has them; a caller exposing one range fills that slot and leaves
    the other two at 0.

    Preserve Luminosity runs an HSL round trip even when every value is 0,
    as GIMP does. Measured over the full 24-bit cube, that round trip hands
    back every input exactly, so all-zero values are an identity either way.
    """
    rgb01 = rgb.astype(np.float64) / 255.0
    _h, lightness, _s = _rgb_to_hls(rgb01)
    weights = np.stack(tone_masks(lightness), axis=-1) * SCALE

    out01 = np.empty_like(rgb01)
    for channel, values in enumerate((cyan_red, magenta_green, yellow_blue)):
        shift = weights @ np.asarray(values, dtype=np.float64)
        out01[..., channel] = np.clip(rgb01[..., channel] + shift, 0.0, 1.0)

    if preserve_luminosity:
        hue, _l, saturation = _rgb_to_hls(out01)
        out01 = _hls_to_rgb(hue, lightness, saturation)

    return np.clip(np.floor(out01 * 255.0 + 0.5), 0, 255).astype(np.uint8)
