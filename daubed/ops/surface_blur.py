"""Surface Blur: smooth similar colours without averaging across RGB edges.

The range gate compares straight RGB, including hue changes that a luma gate
would miss. Colour is normalized by the sum of the alpha-weighted taps, not
by the unweighted Gaussian sum. Neither the alpha plane nor RGB hidden under
zero alpha is written. No premultiply/unpremultiply trip through uint8 is
needed, so even very low alpha does not quantize a flat colour.

Only one offset's scratch is live at a time. The pure kernel clamps at its
own input boundary; the matching halos in Apply and preview keep this rule
from seeing an artificial tile or selection edge. Each pixel visits offsets
in the same order regardless of window shape or worker count.
"""

from __future__ import annotations

from math import exp

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.options import IntOption
from daubed.core.progress import Progress
from daubed.ops.base import CATEGORY_BLUR_SHARPEN, MENU_EFFECTS, Availability, Operation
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
# Limit in-flight work at the maximum radius (121 taps per tile).
_TILE = 128
_RADIUS = IntOption(
    name="radius",
    label="Radius",
    minimum=1,
    maximum=5,
    default=2,
    suffix=" px",
    tip="How far the smoothing reaches in each direction. A larger radius smooths a wider area.",
    slider=True,
)
_THRESHOLD = IntOption(
    name="threshold",
    label="Threshold",
    minimum=0,
    maximum=255,
    default=24,
    tip=(
        "RGB difference in steps from 0 to 255. Neighbours at or above this "
        "difference do not contribute. Zero leaves the image unchanged."
    ),
    slider=True,
)


def _round_rgb(values: np.ndarray, scratch: np.ndarray) -> None:
    """Round a nonnegative float64 RGB quotient half up, then clamp in place."""
    # Adding 0.5 before floor can round an adjacent float below a half up too.
    np.modf(values, out=(scratch, values))
    np.add(values, scratch >= 0.5, out=values)
    np.clip(values, 0, 255, out=values)


def surface_blur_kernel(radius: int, threshold: int) -> Kernel:
    """Return a pure square Gaussian/range kernel for straight uint8 RGBA.

    Radius is positive, sigma is radius / 2, and threshold is in 0..255.
    To tile this kernel, use `unplaced` and a clamp halo equal to `radius`.
    The only shared state is the tuple of spatial weights, so callers can
    reuse the kernel across concurrent tiles.
    """
    if radius < 1 or not 0 <= threshold <= 255:
        raise ValueError("Surface Blur requires a positive radius and a threshold in 0..255")
    scale = 2 / radius**2
    taps = tuple(
        (dy + radius, dx + radius, exp(-(dy * dy + dx * dx) * scale))
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
    )

    def _kernel(window: np.ndarray) -> np.ndarray:
        if window.ndim != 3 or window.shape[2] != 4 or window.dtype != np.uint8:
            raise ValueError("Surface Blur requires an (h, w, 4) uint8 RGBA array")
        result = window.copy()
        # At threshold 1 only identical RGB contributes, also a no-op.
        if threshold <= 1 or not window.size:
            return result
        visible = window[:, :, 3] != 0
        if not visible.any():
            return result
        height, width = visible.shape
        padded = read_window(window, Rect(0, 0, width, height).expanded(radius), _EDGE)
        # Planar, signed scratch makes each channel's differences contiguous within rows.
        padded = padded.transpose(2, 0, 1).astype(np.int16, order="C")
        centre_rgb = padded[:3, radius : radius + height, radius : radius + width]

        numerator = np.zeros((3, height, width), dtype=np.float64)
        denominator = np.zeros((height, width), dtype=np.float64)
        distance = np.empty((height, width), dtype=np.int16)
        difference = np.empty_like(distance)
        weight = np.empty_like(denominator)
        weighted = np.empty_like(denominator)

        for dy, dx, spatial in taps:
            sample = padded[:, dy : dy + height, dx : dx + width]
            np.subtract(sample[0], centre_rgb[0], out=distance)
            np.abs(distance, out=distance)
            for c in (1, 2):
                np.subtract(sample[c], centre_rgb[c], out=difference)
                np.abs(difference, out=difference)
                np.maximum(distance, difference, out=distance)
            # The common /threshold in the range weight cancels in the quotient.
            np.subtract(threshold, distance, out=distance)
            np.maximum(distance, 0, out=distance)
            np.multiply(distance, sample[3], dtype=np.float64, out=weight)
            weight *= spatial
            denominator += weight
            for c in range(3):
                np.multiply(weight, sample[c], out=weighted)
                numerator[c] += weighted

        for c in range(3):
            value = numerator[c]
            # The centre contributes a positive weight anywhere visible is true.
            np.divide(value, denominator, out=value, where=visible)
            _round_rgb(value, weighted)
            np.copyto(result[:, :, c], value, where=visible, casting="unsafe")
        return result

    return _kernel


class SurfaceBlurOperation(Operation):
    name = "surface_blur"
    icon = "effect-surface-blur"
    title = "Surface Blur..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_BLUR_SHARPEN
    presets = True
    long_running = True
    status_tip = (
        "Smooth grain within similar colours while preserving strong edges. Truecolour only."
    )

    def options_schema(self) -> tuple[IntOption, ...]:
        return _RADIUS, _THRESHOLD

    def availability(self, document) -> Availability:
        if document.palette is not None:
            return Availability(
                False, "Surface Blur averages colours. Use Image > Convert to Truecolour first."
            )
        return Availability(True)

    def _kernel(self, values, document, *, progress: Progress | None = None):
        if not self.availability(document).enabled:
            return None
        radius, threshold = (
            option.clamp(values.get(option.name, option.default))
            for option in self.options_schema()
        )
        kernel = tiled(
            unplaced(surface_blur_kernel(radius, threshold)),
            radius=radius,
            edge=_EDGE,
            tile=_TILE,
            **({} if progress is None else {"progress": progress}),
        )
        return kernel, radius

    def preview_window(self, values, document):
        built = self._kernel(values, document)
        if built is None:
            return None
        kernel, radius = built
        return kernel_preview(document, kernel, radius=radius, edge=_EDGE)

    def apply(self, document, values, progress: Progress) -> bool:
        built = self._kernel(values, document, progress=progress)
        if built is None:
            return False
        kernel, radius = built
        return apply_kernel(document, kernel, radius=radius, edge=_EDGE, description="Surface Blur")


__all__ = ["SurfaceBlurOperation", "surface_blur_kernel"]
