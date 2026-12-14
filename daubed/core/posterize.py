"""Posterize arithmetic: snap values to a few equal-spaced levels.

Qt-free, like the rest of `core/`. `ops/posterize.py` is the operation shell.

**Levels are equal-spaced in code values, not in lightness.** sRGB's transfer
curve already approximates lightness: equal code steps at 4 levels land on
0, 85, 170, 255, where equal CIE L* steps would be 0, 78, 162, 255, within
about ten codes everywhere. Equal steps in linear light would be the outlier
(half of linear light is code 188), and no editor bands that way. So this
matches every other editor and the rest of this program's adjustments.

**What a perceptual mode actually buys is the axis, not the spacing.**
Snapping each channel on its own moves them independently and so shifts
hue; `luminance_posterize` bands one brightness value and holds hue, through
the same rescale Curves' Luminosity mode uses.

**Rounding is half up, in integers, so ties are pinned.** At 7 levels the
first step is exactly 42.5 codes; `np.round` would send it to 42 by rounding
half to even, and a table with some ties going each way reads as a defect.
"""

from __future__ import annotations

import numpy as np

from daubed.core.tone_curve import rescale_to_luma

#: The level counts an option may ask for. 2 is the fewest that bands at
#: all; above 64 the steps are four codes apart and the effect is invisible.
LEVELS_RANGE = (2, 64)


def band_codes(values: np.ndarray, n: int) -> np.ndarray:
    """`values` (0 to 255) snapped to `n` equal-spaced levels, as uint8.

    `round_half_up(round_half_up(v * (n - 1) / 255) * 255 / (n - 1))`, in
    integer arithmetic for integer input so the ties above cannot move. Float
    input (a luma) takes its level as `floor(x * (n - 1) / 255 + 0.5)`.
    """
    steps = int(n) - 1
    if steps < 1:
        raise ValueError(f"posterize needs at least 2 levels, got {n}")
    values = np.asarray(values)
    if np.issubdtype(values.dtype, np.integer):
        level = (values.astype(np.int64) * steps * 2 + 255) // (2 * 255)
    else:
        level = np.floor(values.astype(np.float64) * steps / 255.0 + 0.5).astype(np.int64)
    level = np.clip(level, 0, steps)
    return ((level * 255 * 2 + steps) // (2 * steps)).astype(np.uint8)


def posterize_luts(red: int, green: int, blue: int) -> np.ndarray:
    """One `band_codes` table per channel, `(3, 256)` uint8, in R, G, B order,
    the shape `palette_space.lut_transform` takes."""
    ramp = np.arange(256, dtype=np.uint8)
    return np.stack([band_codes(ramp, count) for count in (red, green, blue)])


def luminance_posterize(rgb: np.ndarray, n: int) -> np.ndarray:
    """`rgb` (`(..., 3)` uint8) with its Rec.601 luma banded to `n` levels
    and every triple rescaled onto its band, holding hue.

    A saturated colour rescaled past 255 clamps, so its luma can fall short
    of its band and its hue shift. Pulling toward grey, as Curves does, would
    turn the whole top band (luma 255) white instead. And pure red has
    luma 76, so at 2 levels it goes to black here where per-channel
    posterizing keeps it red.
    """
    return rescale_to_luma(
        rgb, lambda old: band_codes(old, n).astype(np.float64), toward_grey=False
    )


__all__ = ["LEVELS_RANGE", "band_codes", "luminance_posterize", "posterize_luts"]
