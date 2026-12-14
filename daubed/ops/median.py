"""Rank truecolour neighbours or vote on raw indices of matching opacity.

Each tile packs one channel at a time in contiguous neighbourhood order.
Ineligible samples sort after all bytes. Uniform opacity can use a fixed rank
and partition just that rank; mixed opacity needs one rank per centre.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from daubed.core.geometry import Rect
from daubed.core.options import IntOption, OptionState
from daubed.core.palette import Palette
from daubed.ops.base import CATEGORY_NOISE, MENU_EFFECTS, Operation
from daubed.ops.kernel import (
    EdgeBehaviour,
    Kernel,
    apply_kernel,
    kernel_preview,
    read_window,
    tiled,
    unplaced,
)

_EDGE = EdgeBehaviour.CLAMP
_TILE = 96
_SCHEMA = (
    IntOption(
        name="radius",
        label="Radius",
        minimum=1,
        maximum=4,
        default=1,
        suffix=" px",
        tip="How far to look for neighbours of the same opacity.",
        slider=True,
    ),
    IntOption(
        name="percentile",
        label="Percentile",
        minimum=0,
        maximum=100,
        default=50,
        suffix=" %",
        tip="Rank each RGB channel separately: 0 picks the minimum, 50 the median, 100 the "
            "maximum.",
        slider=True,
    ),
)


def _vote(samples: np.ndarray, centre: np.ndarray, visible: np.ndarray) -> np.ndarray:
    """Find unique modes by ending runs of equal indices, not by palette order."""
    samples.sort(axis=-1)
    result = centre.copy()
    top = np.zeros_like(centre)
    tie = np.zeros_like(visible)
    run = np.ones_like(centre)
    for i in range(samples.shape[-1]):
        index = samples[..., i]
        continues = index == samples[..., i + 1] if i + 1 < samples.shape[-1] else False
        end = ~np.asarray(continues) & (index < 256)
        wins = end & (run > top)
        tie = (tie & ~wins) | (end & (run == top))
        np.copyto(result, index, where=wins, casting="unsafe")
        np.copyto(top, run, where=wins)
        run = np.where(continues, run + 1, 1)
    return np.where(visible & ~tie, result, centre)


def median_kernel(radius: int, percentile: int, palette: Palette | None = None) -> Kernel:
    """Build a clamped square median. On indexed windows, ignore percentile."""
    side = 2 * radius + 1
    lut = None
    if palette is not None:
        # Missing entries act like alpha zero for eligibility, and stay untouched.
        lut = np.zeros(256, dtype=np.uint8)
        lut[:len(palette)] = palette.entries[:, 3]

    def filter_window(window: np.ndarray) -> np.ndarray:
        h, w = window.shape[:2]
        padded = read_window(window, Rect(-radius, -radius, w + 2 * radius, h + 2 * radius), _EDGE)
        alpha = padded[..., 3] if lut is None else lut[padded[..., 0]]
        reference = alpha[radius:radius + h, radius:radius + w]
        visible = reference != 0
        out = window.copy()
        if not visible.any():
            return out

        uniform = bool(np.all(alpha == alpha[0, 0]))
        eligible = None if uniform else (
            sliding_window_view(alpha, (side, side)) == reference[..., None, None]
        )

        def pack(channel: int) -> np.ndarray:
            values = sliding_window_view(padded[..., channel], (side, side))
            if uniform:
                packed = np.array(values, order="C", copy=True)
            else:
                packed = np.full(values.shape, 256, dtype=np.uint16)
                np.copyto(packed, values, where=eligible)
            return packed.reshape(h, w, side * side)

        if lut is not None:
            out[..., 0] = _vote(pack(0), window[..., 0], visible)
        elif uniform:
            count = side * side
            rank = min(count - 1, percentile * count // 100)
            for channel in range(3):
                values = pack(channel)
                values.partition(rank, axis=-1)
                out[..., channel] = values[..., rank]
        else:
            count = eligible.sum(axis=(-2, -1), dtype=np.int16)
            rank = np.minimum(count - 1, percentile * count // 100)[..., None]
            for channel in range(3):
                values = pack(channel)
                values.sort(axis=-1)
                ranked = np.take_along_axis(values, rank, axis=-1)[..., 0]
                np.copyto(out[..., channel], ranked, where=visible, casting="unsafe")
        return out

    return filter_window


class MedianOperation(Operation):
    name = "median"
    icon = "effect-median"
    title = "Median..."
    menu = MENU_EFFECTS
    category = CATEGORY_NOISE
    long_running = True
    presets = True
    help_page = "09-changing-the-whole-image"
    status_tip = (
        "Remove isolated colour noise by ranking nearby colours or voting on existing palette "
        "indices."
    )

    def options_schema(self):
        return _SCHEMA

    def option_state(self, name, document=None):
        state = super().option_state(name, document)
        if name == "percentile" and document is not None and document.palette is not None:
            return OptionState(
                False,
                state.value,
                "Indexed images vote on existing indices instead of ranking colours.",
            )
        return state

    def _kernel(self, values, document, progress=None):
        radius, percentile = (opt.clamp(values.get(opt.name, opt.default)) for opt in _SCHEMA)
        kernel = median_kernel(radius, percentile, document.palette)
        return tiled(
            unplaced(kernel), radius=radius, edge=_EDGE, tile=_TILE, progress=progress
        ), radius

    def preview_window(self, values, document):
        kernel, radius = self._kernel(values, document)
        return kernel_preview(document, kernel, radius=radius, edge=_EDGE)

    def apply(self, document, values, progress) -> bool:
        kernel, radius = self._kernel(values, document, progress)
        return apply_kernel(document, kernel, radius=radius, edge=_EDGE, description="Median")


__all__ = ["MedianOperation", "median_kernel"]
