"""Integer tap addressing shared by neighbourhood kernels and inverse warps."""

from enum import Enum

import numpy as np

from daubed.core.geometry import clamp_indices


class EdgeBehaviour(Enum):
    CLAMP = "clamp"
    WRAP = "wrap"
    MIRROR = "mirror"
    TRANSPARENT = "transparent"


def remap_axis(coords: np.ndarray, size: int, edge: EdgeBehaviour):
    """Return safe gather indices and, for Transparent only, a validity mask.

    Mirror does not repeat the end pixel. The caller supplies the value for
    missing taps, since an indexed plane's transparent byte need not be zero.
    """
    if edge is EdgeBehaviour.CLAMP:
        return clamp_indices(coords, size), None
    if edge is EdgeBehaviour.WRAP:
        return coords % size, None
    if edge is EdgeBehaviour.MIRROR:
        if size == 1:
            return np.zeros_like(coords), None
        period = 2 * (size - 1)
        folded = coords % period
        return np.where(folded < size, folded, period - folded), None
    if edge is EdgeBehaviour.TRANSPARENT:
        return np.clip(coords, 0, max(size - 1, 0)), (coords >= 0) & (coords < size)
    raise ValueError(f"unknown edge behaviour {edge!r}")
