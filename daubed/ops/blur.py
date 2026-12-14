"""Gaussian Blur: a separable convolution over premultiplied RGBA.

Truecolour only, greyed with a reason on an indexed document (the same class
of refusal `Invert` and `Brightness/Contrast` already use for a whole-palette
edit: averaging invents a colour that is not in the palette, so this is
greyed rather than silently converting the document).

**Radius drives the kernel via `sigma = radius / 2`**, a standard rule of
thumb: it keeps the kernel's fixed support (`radius` pixels each side, so
`2*radius+1` weights) covering roughly four standard deviations of the
distribution, which is effectively all of its mass, without the support
growing needlessly wide relative to what the user asked for. The sampled
weights are then normalised to sum to 1.

**Straight vs premultiplied RGBA, the trap this module exists to avoid.**
`core/convert.py`'s `to_rgba` produces *straight* alpha, and a truecolour
layer stores it the same way, so a fully-transparent pixel can carry
arbitrary, real RGB: a Doom palette's transparent index (usually 247,
which repeats the black at index 0) can duplicate an opaque colour, so an
indexed sprite converted to truecolour keeps exactly that shape. Blurring straight RGB and alpha
independently lets an invisible pixel's colour bleed into a neighbouring
visible pixel's edge the moment the kernel spans both. The fix: premultiply
(`rgb * alpha/255`) before convolving, run all four channels (premultiplied
RGB plus alpha) through the same convolution pass, then unpremultiply the
result (`rgb / (alpha/255)`). Where the blurred alpha comes out 0 there is no
sensible unpremultiply and the RGB there is invisible regardless, so it is
set to 0 rather than divided.

Reuses `ops/kernel.py`'s `separable` for the actual two-pass convolution
rather than reimplementing it, so the tested accumulation/rounding logic
(float64, round half away from zero) stays in one place: this module only
wraps it with the premultiply/unpremultiply steps either side.

**Premultiplying and unpremultiplying both round-trip through uint8**, since
that is `separable`'s own input/output dtype, so a uniform region at partial
alpha can shift by a unit or two even where nothing visibly changes (200 at
alpha 128 premultiplies to 100, unpremultiplies back to 199, not 200). This
is a real, small precision cost of reusing `separable` as-is rather than
building a float-carrying variant, not a bug: it never invents a colour
across a transparent edge, which is the property this module exists to hold.
"""

from __future__ import annotations

import numpy as np

from daubed.core.options import IntOption
from daubed.ops.base import CATEGORY_BLUR_SHARPEN, MENU_EFFECTS, Availability, Operation
from daubed.ops.kernel import (
    EdgeBehaviour,
    Kernel,
    apply_kernel,
    kernel_preview,
    separable,
    tiled,
    unplaced,
)

DEFAULT_RADIUS = 4
RADIUS_RANGE = (1, 50)

INDEXED_UNAVAILABLE_REASON = (
    "This document is indexed: blurring would average between palette "
    "entries and invent a colour that is not in the palette. Use Image > "
    "Convert to Truecolour first."
)


def gaussian_weights(radius: int) -> np.ndarray:
    """The normalised 1-D Gaussian weights for `radius`: length `2*radius+1`,
    centred on offset zero, `sigma = radius / 2`. See the module docstring
    for why that ratio was chosen."""
    sigma = max(radius / 2.0, 1e-6)
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.exp(-(offsets * offsets) / (2.0 * sigma * sigma))
    return weights / weights.sum()


def premultiply(window: np.ndarray) -> np.ndarray:
    """`window`'s straight RGBA to premultiplied RGBA, same `(h, w, 4)`
    uint8 shape. Rounded half away from zero and clipped, matching the
    rounding convention `ops/kernel.py`'s `separable` itself uses."""
    rgb = window[:, :, :3].astype(np.float64)
    alpha = window[:, :, 3].astype(np.float64)
    scale = alpha / 255.0
    premultiplied_rgb = np.clip(np.floor(rgb * scale[:, :, None] + 0.5), 0, 255)
    result = np.empty_like(window)
    result[:, :, :3] = premultiplied_rgb.astype(np.uint8)
    result[:, :, 3] = window[:, :, 3]
    return result


def unpremultiply(window: np.ndarray) -> np.ndarray:
    """`premultiply`'s inverse: premultiplied RGBA back to straight RGBA.

    Where the alpha channel is 0, there is no sensible division, so the RGB
    there is set to 0 rather than divided by zero: that pixel is fully
    invisible either way, so the fallback value can never be seen.
    """
    alpha = window[:, :, 3].astype(np.float64)
    scale = alpha / 255.0
    has_alpha = scale > 0
    safe_scale = np.where(has_alpha, scale, 1.0)
    straight_rgb = window[:, :, :3].astype(np.float64) / safe_scale[:, :, None]
    straight_rgb = np.clip(np.floor(straight_rgb + 0.5), 0, 255)
    result = np.empty_like(window)
    result[:, :, :3] = np.where(has_alpha[:, :, None], straight_rgb, 0).astype(np.uint8)
    result[:, :, 3] = window[:, :, 3]
    return result


def premultiplied_blur_kernel(weights: np.ndarray) -> Kernel:
    """Premultiply, run `separable(weights)`, unpremultiply: the `Kernel`
    `apply` wraps in `unplaced` and hands to `tiled`. Position-blind, so it
    stays directly callable. See the module docstring for why premultiplying
    is not optional."""
    convolve = separable(weights)

    def _kernel(window: np.ndarray) -> np.ndarray:
        return unpremultiply(convolve(premultiply(window)))

    return _kernel


class BlurOperation(Operation):
    name = "blur"
    title = "Blur..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_BLUR_SHARPEN
    icon = "effect-blur"
    status_tip = (
        "Soften the image with a Gaussian blur. Truecolour only: blurring "
        "would invent colours between palette entries on an indexed document."
    )

    def options_schema(self) -> tuple[IntOption, ...]:
        minimum, maximum = RADIUS_RANGE
        return (
            IntOption(
                name="radius",
                label="Radius",
                minimum=minimum,
                maximum=maximum,
                default=DEFAULT_RADIUS,
                suffix=" px",
                tip="How far the blur reaches. Sigma is derived as radius / 2.",
                slider=True,
            ),
        )

    def availability(self, document) -> Availability:
        if document.palette is not None:
            return Availability(False, INDEXED_UNAVAILABLE_REASON)
        return Availability(True)

    def _kernel(self, values, document):
        """`(kernel, radius, edge)` for the seam, or None on an indexed
        document. The one builder both `apply` and the preview run."""
        if document.palette is not None:
            return None
        radius = int(values.get("radius", DEFAULT_RADIUS))
        weights = gaussian_weights(radius)
        kernel = tiled(
            unplaced(premultiplied_blur_kernel(weights)),
            radius=radius,
            edge=EdgeBehaviour.CLAMP,
            tile=256,
        )
        return kernel, radius, EdgeBehaviour.CLAMP

    def preview_window(self, values, document):
        built = self._kernel(values, document)
        if built is None:
            return None
        kernel, radius, edge = built
        return kernel_preview(document, kernel, radius=radius, edge=edge)

    def apply(self, document, values) -> bool:
        built = self._kernel(values, document)
        if built is None:
            return False
        kernel, radius, edge = built
        return apply_kernel(
            document, kernel, radius=radius, edge=edge, description="Gaussian Blur"
        )


__all__ = [
    "BlurOperation",
    "gaussian_weights",
    "premultiplied_blur_kernel",
    "premultiply",
    "unpremultiply",
]
