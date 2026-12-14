"""Integer rounding shared by the colour-averaging effects."""

from __future__ import annotations

import numpy as np


def round_half_even(numerator, denominator):
    """`numerator / denominator` rounded to the nearest integer, ties to even,
    computed exactly in integers. `denominator` must be positive."""
    q, r = np.divmod(numerator, denominator)
    return q + ((2 * r > denominator) | ((2 * r == denominator) & (q % 2 == 1)))


__all__ = ["round_half_even"]
