"""Sharpen: an unsharp mask over an alpha-weighted blur.

`original + amount * (original - blurred)`, truecolour only, greyed with a
reason on an indexed document: amplifying the difference between two
neighbouring colours lands between palette entries by construction, so there
is no honest indexed answer short of inventing colours the palette does not
hold.

**The blur inside the mask is alpha-weighted, not premultiplied, and that is
the one decision this module exists to record.** `ops/blur.py`'s
premultiplied convolution is right for a blur and wrong here. Unsharp-masking
premultiplied RGB and then dividing by an *unchanged* alpha modulates the
result by `alpha_sharp / alpha`, so a region of constant colour under an alpha
ramp comes out with a colour ring along the ramp, manufactured out of nothing.
Dividing by the *sharpened* alpha instead only trades that for a black fringe
wherever the sharpened alpha undershoots to zero while the original alpha was
small. Normalised (alpha-weighted) convolution has neither failure:
`blur_rgb = 255 * convolve(rgb * alpha/255) / convolve(alpha)` is the local
average of *visible* colour only, so a transparent neighbour contributes no
weight at all and constant colour under any alpha ramp reproduces itself
exactly. It is one `separable` call over the same four channels, so it costs
nothing beyond the divide.

That divide is also why this is the first caller to pass
`round_output=False`: where a neighbourhood is mostly transparent the
denominator is small, and at `conv_alpha == 3` a half-unit rounding error in
the numerator becomes a 42-level error in the blurred colour, which the amount
factor then multiplies by up to five.

**Alpha is an option, off by default.** Colour detail sharpens while the
silhouette the artist authored stays byte-identical unless the box is ticked.
RGB is written only where the *original* alpha is non-zero: a fully
transparent pixel's hidden RGB is real content in this program, so there is no
reason to disturb it for something nothing can see.

`EdgeBehaviour.CLAMP` is not a free choice here: `separable` clamps
internally, so anything else would make a tiled run diverge from an untiled
one.
"""

from __future__ import annotations

import numpy as np

from daubed.core.options import BoolOption, IntOption
from daubed.ops.base import CATEGORY_BLUR_SHARPEN, MENU_EFFECTS, Availability, Operation
from daubed.ops.blur import gaussian_weights
from daubed.ops.kernel import (
    EdgeBehaviour,
    Kernel,
    apply_kernel,
    kernel_preview,
    separable,
    tiled,
    unplaced,
)

DEFAULT_RADIUS = 2
RADIUS_RANGE = (1, 50)
DEFAULT_AMOUNT = 100
AMOUNT_RANGE = (0, 500)
DEFAULT_SHARPEN_ALPHA = False

#: What the tile wrap runs at, matching Blur's: this is the same shape of
#: work, one convolution over four channels plus a divide. Measured on a
#: 5000x5000 truecolour canvas: 1.09 s at radius 4 and 5.13 s at radius 50,
#: against Blur's own 0.75 s and 4.77 s on the same canvas, so 1.45x and 1.08x
#: of the blur it is built from.
TILE = 256

INDEXED_UNAVAILABLE_REASON = (
    "This document is indexed: sharpening amplifies the difference between "
    "neighbouring colours and lands between palette entries, inventing a "
    "colour that is not in the palette. Use Image > Convert to Truecolour "
    "first."
)


def _round_u8(values: np.ndarray) -> np.ndarray:
    """Round half away from zero, matching `ops/kernel.py`'s `separable` and
    `ops/brightness_contrast.py`. The caller clips first."""
    return np.floor(values + 0.5).astype(np.uint8)


def alpha_weighted_unsharp_kernel(
    weights: np.ndarray, amount: float, sharpen_alpha: bool
) -> Kernel:
    """The unsharp mask itself. Position-blind, so it stays directly callable
    and `apply` wraps it in `unplaced`. `amount` is the fraction, not the
    percentage: `apply` converts. See the module docstring for why the blur
    is alpha-weighted rather than premultiplied."""
    convolve = separable(weights, round_output=False)

    def _kernel(window: np.ndarray) -> np.ndarray:
        rgb = window[:, :, :3].astype(np.float64)
        alpha = window[:, :, 3].astype(np.float64)

        stack = np.empty(window.shape, dtype=np.float64)
        stack[:, :, :3] = rgb * (alpha[:, :, None] / 255.0)
        stack[:, :, 3] = alpha
        blurred = convolve(stack)

        weight = blurred[:, :, 3]
        visible = weight > 0
        safe = np.where(visible, weight, 1.0)
        blur_rgb = 255.0 * blurred[:, :, :3] / safe[:, :, None]

        sharp_rgb = rgb + amount * (rgb - blur_rgb)
        keep = visible[:, :, None] & (alpha[:, :, None] > 0)
        sharp_rgb = np.where(keep, np.clip(sharp_rgb, 0.0, 255.0), rgb)

        out = np.empty_like(window)
        out[:, :, :3] = _round_u8(sharp_rgb)
        if sharpen_alpha:
            sharp_alpha = np.clip(alpha + amount * (alpha - weight), 0.0, 255.0)
            out[:, :, 3] = _round_u8(sharp_alpha)
        else:
            out[:, :, 3] = window[:, :, 3]
        return out

    return _kernel


class SharpenOperation(Operation):
    name = "sharpen"
    title = "Sharpen..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_BLUR_SHARPEN
    icon = "effect-sharpen"
    presets = True
    status_tip = (
        "Harden colour detail with an unsharp mask. Truecolour only: "
        "sharpening would invent colours between palette entries on an "
        "indexed document."
    )

    def options_schema(self):
        radius_min, radius_max = RADIUS_RANGE
        amount_min, amount_max = AMOUNT_RANGE
        return (
            IntOption(
                name="radius",
                label="Radius",
                minimum=radius_min,
                maximum=radius_max,
                default=DEFAULT_RADIUS,
                suffix=" px",
                tip="How far the mask looks for detail. Sigma is derived as radius / 2.",
                slider=True,
            ),
            IntOption(
                name="amount",
                label="Amount",
                minimum=amount_min,
                maximum=amount_max,
                default=DEFAULT_AMOUNT,
                suffix=" %",
                tip="100 % is one full unsharp pass. 0 % changes nothing at all.",
                slider=True,
            ),
            BoolOption(
                name="sharpen_alpha",
                label="Sharpen transparent edges",
                default=DEFAULT_SHARPEN_ALPHA,
                tip=(
                    "Off leaves the silhouette exactly as it was and sharpens "
                    "only colour. On tightens the alpha edge too."
                ),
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
        amount = int(values.get("amount", DEFAULT_AMOUNT)) / 100.0
        sharpen_alpha = bool(values.get("sharpen_alpha", DEFAULT_SHARPEN_ALPHA))
        weights = gaussian_weights(radius)
        kernel = tiled(
            unplaced(alpha_weighted_unsharp_kernel(weights, amount, sharpen_alpha)),
            radius=radius,
            edge=EdgeBehaviour.CLAMP,
            tile=TILE,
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
        return apply_kernel(document, kernel, radius=radius, edge=edge, description="Sharpen")


__all__ = ["SharpenOperation", "alpha_weighted_unsharp_kernel"]
