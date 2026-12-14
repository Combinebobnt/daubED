"""A slow, obviously-correct `separable`, the oracle its tests compare against.

Each tap is a fresh whole-array `take` with clamped indices, accumulated from
zeros, then the same half-up rounding and clip the real kernel applies. Kept
deliberately allocating and unstripped, so no change to the real kernel's
buffering or strip walk can move this and the result it checks together.
"""

from __future__ import annotations

import numpy as np

from daubed.core.geometry import clamp_indices


def allocating_separable(weights_1d, *, round_output=True):
    weights = np.asarray(weights_1d, dtype=np.float64)
    half = weights.size // 2

    def _convolve_axis(array, axis):
        size = array.shape[axis]
        acc = np.zeros(array.shape, dtype=np.float64)
        for offset, weight in zip(range(-half, half + 1), weights):
            idx = clamp_indices(np.arange(size) + offset, size)
            acc += np.take(array, idx, axis=axis) * weight
        return acc

    def _kernel(array):
        dtype = array.dtype
        pass1 = _convolve_axis(array.astype(np.float64), axis=1)
        pass2 = _convolve_axis(pass1, axis=0)
        if not round_output:
            return pass2.astype(dtype)
        rounded = np.floor(pass2 + 0.5)
        if np.issubdtype(dtype, np.integer):
            info = np.iinfo(dtype)
            rounded = np.clip(rounded, info.min, info.max)
        return rounded.astype(dtype)

    return _kernel


def spy_strips(monkeypatch) -> list:
    """Record each strip list `separable` asks `_strips` for, in call order."""
    from daubed.ops import kernel as kernel_module

    calls = []
    real = kernel_module._strips

    def spy(rows, row_bytes):
        strips = real(rows, row_bytes)
        calls.append(strips)
        return strips

    monkeypatch.setattr(kernel_module, "_strips", spy)
    return calls
