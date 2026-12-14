"""Color Balance, Simple method: one flat offset per channel.

Reproduces the behaviour of BoltBait's Color Balance script for Paint.NET (the
CodeLab source from the Paint.NET forum, whose header reads v5.1) from its
observed output; no code from it was used. Outputs of that script, recorded
outside Paint.NET, are the golden test data.

Each slider is a whole number in -100..100 and moves its own channel by that
many levels (Cyan / Red moves R, Magenta / Green moves G, Yellow / Blue moves
B). It also moves the other two channels the opposite way by half as much,
halved towards zero, so +3 takes 1 from each of the others and -3 gives 1.
The three sliders' offsets add up per channel, and the sum is added to every
pixel's channel and clipped to 0..255 once, at the end. Nothing depends on the
pixel's own colour, so the same three settings shift a shadow and a highlight
by the same amount.
"""

from __future__ import annotations

import numpy as np


def _half_towards_zero(value: int) -> int:
    return value // 2 if value >= 0 else -(-value // 2)


def channel_offsets(cyan_red: int, magenta_green: int, yellow_blue: int) -> tuple[int, int, int]:
    """The `(r, g, b)` levels these slider values add, before clipping."""
    sliders = (int(cyan_red), int(magenta_green), int(yellow_blue))
    halves = [_half_towards_zero(value) for value in sliders]
    total_half = sum(halves)
    return tuple(value - (total_half - half) for value, half in zip(sliders, halves))


def color_balance_simple_rgb(
    rgb: np.ndarray, cyan_red: int, magenta_green: int, yellow_blue: int
) -> np.ndarray:
    """Apply the Simple method to `rgb` (`(..., 3)` uint8)."""
    offsets = np.asarray(channel_offsets(cyan_red, magenta_green, yellow_blue), dtype=np.int16)
    shifted = rgb.astype(np.int16) + offsets
    return np.clip(shifted, 0, 255).astype(np.uint8)


__all__ = ["channel_offsets", "color_balance_simple_rgb"]
