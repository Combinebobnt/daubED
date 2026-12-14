"""Metallize math: material presets as gradient stops, and the per-colour
transform that maps each colour's luma onto one.

A metallic look here is a tone remap and nothing more. Each colour's luma
goes through a Levels curve (input black, white and midtones), which pushes
the contrast hard while keeping the shading in order, then optionally
through a cosine band curve, then onto a material's colour ramp
(`core/gradient_map.py`). No light is placed and no surface is modelled, so
it runs per colour, in palette space on an indexed document.

**Gold and the Levels defaults were fitted, not guessed.** They come from a
least-squares fit against a hand-made gold (Colorize with a gold hue, then
Levels) on a real sprite: six stops plus black 20, white 220 and
midtones 1.5 reproduce it within about 3 RGB units per pixel. The other
materials copy gold's structure (a deep tinted shadow, a saturated mid-tone,
a pale highlight) and are tuned by eye, so they are expected to move.
"""

from __future__ import annotations

import numpy as np

from daubed.core.gradient_map import GradientStops, build_ramp, luma_index
from daubed.core.levels import levels_lut

#: Material presets, as gradient stops from shadow to highlight.
MATERIALS: dict[str, GradientStops] = {
    "chrome": (
        (0, (4, 5, 8)),
        (72, (40, 46, 60)),
        (126, (110, 122, 142)),
        (169, (190, 202, 220)),
        (234, (240, 246, 255)),
        (255, (255, 255, 255)),
    ),
    "steel": (
        (0, (16, 16, 17)),
        (72, (68, 70, 72)),
        (126, (112, 114, 116)),
        (169, (150, 152, 155)),
        (234, (196, 198, 200)),
        (255, (226, 228, 230)),
    ),
    "gold": (
        (0, (10, 7, 1)),
        (72, (69, 47, 9)),
        (126, (162, 112, 22)),
        (169, (255, 176, 33)),
        (234, (254, 254, 168)),
        (255, (255, 255, 255)),
    ),
    "bronze": (
        (0, (14, 7, 2)),
        (72, (76, 42, 14)),
        (126, (146, 88, 34)),
        (169, (198, 132, 58)),
        (234, (236, 200, 140)),
        (255, (252, 236, 200)),
    ),
    "copper": (
        (0, (14, 5, 2)),
        (72, (84, 32, 14)),
        (126, (160, 70, 36)),
        (169, (220, 112, 64)),
        (234, (255, 196, 160)),
        (255, (255, 240, 228)),
    ),
    "plastic": (
        (0, (20, 0, 0)),
        (72, (110, 8, 8)),
        (126, (180, 20, 20)),
        (169, (220, 40, 40)),
        (234, (250, 160, 160)),
        (255, (255, 255, 255)),
    ),
}


def band_table(bands: int, shift: float) -> np.ndarray:
    """A `(256,)` uint8 table taking a tone to a ramp position.

    Bands 0 is the identity. Otherwise `t = 0.5 + 0.5 cos(2 pi (bands * l +
    shift))` for tone `l` in 0..1, so shift 0 gives `bands` full
    light-dark-light oscillations (the chrome shape) and shift 0..1 slides
    them through one period.
    """
    if bands == 0:
        return np.arange(256, dtype=np.uint8)
    tone = np.arange(256, dtype=np.float64) / 255.0
    t = 0.5 + 0.5 * np.cos(2.0 * np.pi * (bands * tone + shift))
    return np.rint(t * 255.0).astype(np.uint8)


def metallize_table(
    stops, black: int, white: int, midtones: float, bands: int, shift: float
) -> np.ndarray:
    """The `(256, 3)` table taking a luma index to its metal colour: Levels,
    then the band curve, then the ramp `stops` builds, folded into one."""
    # Midtones keeps its fitted meaning (above 1 brightens), the reverse of Levels' Gamma.
    tone = levels_lut(black, white, 1.0 / midtones, 0, 255)
    return build_ramp(stops)[band_table(bands, shift)[tone]]


def metallize_transform(
    stops,
    black: int,
    white: int,
    midtones: float,
    bands: int,
    shift: float,
    mix: float,
):
    """An `RgbTransform`: luma through `metallize_table`, then lerped `mix`
    (0..1) of the way from the original colour.

    A truecolour layer pays one lookup per pixel. The mix rounds with
    `np.rint`, the Gradient tool's convention.
    """
    table = metallize_table(stops, black, white, midtones, bands, shift)

    def transform(rgb: np.ndarray) -> np.ndarray:
        metal = table[luma_index(rgb)]
        if mix >= 1.0:
            return metal
        original = rgb.astype(np.float64)
        mixed = original + (metal.astype(np.float64) - original) * mix
        return np.rint(np.clip(mixed, 0.0, 255.0)).astype(np.uint8)

    return transform


__all__ = ["MATERIALS", "band_table", "metallize_table", "metallize_transform"]
