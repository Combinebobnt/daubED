"""Glow: a bloom, screening a blurred and brightened copy back over the layer.

Nothing here is new arithmetic. The Gaussian weights come from `ops/blur.py`,
the brighten from `ops/brightness_contrast.py`, the premultiplied convolution
from `premultiplied_blur_kernel`, and the composite from `core/flatten.py`.
Truecolour only, refused with a reason on an indexed document exactly as Blur
is: a blur and a screen both average between palette entries and invent
colours the palette does not hold.

**Brightness and contrast apply to the copy only, never to the original**, and
clip to 0..255 before the blur. That is what makes the intermediate
byte-identical to running Brightness/Contrast and then Blur as two separate
operations, which is the oracle the tests check against.

**Both Spread modes composite through `flatten_rgba`; only what survives of
the result differs.** Hand-rolling the contained branch as
`cb + (B(cb, cs) - cb) * alpha_s` is algebraically the same thing wherever the
backdrop is opaque but **not arithmetically**: `flatten_rgba` finishes with
`np.rint` (half to even) while `separable` and `adjust` round half away from
zero, so a second formula would disagree with the first by a byte at exact .5
boundaries. The cross-check that the two modes agree on an opaque document
would then go red on correct code. Routing both through the compositor makes
that agreement exact by construction, and keeps "what a stack of layers means"
defined in one place.

*Contained* (the default) writes the window's original alpha back **and
restores the original RGB wherever that alpha is 0**. The second half is not
cosmetic: leaving the halo's colour behind under alpha 0 plants hidden RGB
that a later Set All Alpha to Max would reveal as a ghost, which is exactly
the hazard `blur.unpremultiply` already refuses by zeroing. *Spread* keeps the
composite as it stands, so the blurred copy's own alpha lands and the halo
grows into the transparent margin by roughly the radius.

Edge behaviour is `CLAMP` with no validity mask. Drop Shadow zeroes
out-of-canvas cells before its blur because a shadow is a silhouette whose
coverage would otherwise be manufactured off-canvas; Glow is Blur with a
composite on the end, and Blur clamps. A validity mask here would make a glow
dimmer at the canvas border than the blur it is built from, which reads as a
defect against the sibling effect.

sRGB, on stored values, with no linearisation: that is the project-wide
position, and a linear-light bloom would disagree with every other editor
opening the same file.
"""

from __future__ import annotations

import numpy as np

from daubed.core.blend import BlendMode
from daubed.core.flatten import flatten_rgba
from daubed.core.geometry import Size
from daubed.core.layer import Layer
from daubed.core.options import BoolOption, IntOption
from daubed.ops.base import CATEGORY_EDGES, MENU_EFFECTS, Availability, Operation
from daubed.ops.blur import gaussian_weights, premultiplied_blur_kernel
from daubed.ops.brightness_contrast import adjust
from daubed.ops.kernel import (
    EdgeBehaviour,
    Kernel,
    apply_kernel,
    kernel_preview,
    tiled,
    unplaced,
)

DEFAULT_RADIUS = 6
RADIUS_RANGE = (1, 50)
DEFAULT_BRIGHTNESS = 10
DEFAULT_CONTRAST = 10
DEFAULT_SPREAD = False
#: Brightness and Contrast both; Brightness / Contrast itself reaches further.
OPTION_RANGE = (-100, 100)

#: What Blur measured best at, and this is the same shape of work. Measured
#: on a 5000x5000 truecolour canvas: 2.1 s at the default radius 6 and 11.3 s
#: at radius 50, against Blur's own 4.8 s at radius 50. The gap is the
#: compositor: `flatten_rgba` is deliberately the slow, obvious float64
#: implementation, and routing both Spread modes through it is what makes
#: them agree byte for byte. Worth knowing before anyone reads radius 50 on a
#: huge canvas as a defect.
TILE = 256

INDEXED_UNAVAILABLE_REASON = (
    "This document is indexed: a glow blurs and screens, which averages "
    "between palette entries and invents a colour that is not in the "
    "palette. Use Image > Convert to Truecolour first."
)


def blurred_copy(
    window: np.ndarray, weights: np.ndarray, *, brightness: int, contrast: int
) -> np.ndarray:
    """The glow source: `window` brightened, then blurred. Straight RGBA in,
    straight RGBA out.

    Public rather than a step buried inside `glow_kernel`, because it is the
    half a test can compare against a pair of shipped operations run in
    sequence; a closure would leave that control with nothing to reach.

    The brightened copy carries the window's **original alpha** unchanged:
    brightness must not manufacture coverage.
    """
    source = np.empty_like(window)
    source[:, :, :3] = adjust(window[:, :, :3], brightness, contrast)
    source[:, :, 3] = window[:, :, 3]
    return premultiplied_blur_kernel(weights)(source)


def glow_kernel(
    weights: np.ndarray, *, brightness: int, contrast: int, spread: bool
) -> Kernel:
    """Blur a brightened copy and screen it back over the original.

    One composite path for both Spread modes, through `flatten_rgba`: see the
    module docstring for why a hand-rolled contained branch would disagree by
    a byte at .5 boundaries and make the modes-agree cross-check fail on
    correct code.
    """

    def _kernel(window: np.ndarray) -> np.ndarray:
        blurred = blurred_copy(window, weights, brightness=brightness, contrast=contrast)
        # The Size passed is the *window's* own, never the document's:
        # `_check_layer_sizes` compares it against `layer.size`, which is
        # derived from `pixels.shape`, and a tile is not the whole canvas.
        composited = flatten_rgba(
            [
                Layer(pixels=window.copy()),
                Layer(pixels=blurred, blend_mode=BlendMode.SCREEN),
            ],
            Size(window.shape[1], window.shape[0]),
        )
        if spread:
            return composited

        out = composited.copy()
        out[:, :, 3] = window[:, :, 3]
        invisible = window[:, :, 3] == 0
        out[invisible] = window[invisible]
        return out

    return _kernel


class GlowOperation(Operation):
    name = "glow"
    title = "Glow..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_EDGES
    icon = "effect-glow"
    presets = True
    status_tip = (
        "Screen a blurred, brightened copy back over the layer. Truecolour "
        "only: a glow would invent colours between palette entries on an "
        "indexed document."
    )

    def options_schema(self):
        radius_min, radius_max = RADIUS_RANGE
        option_min, option_max = OPTION_RANGE
        return (
            IntOption(
                name="radius",
                label="Radius",
                minimum=radius_min,
                maximum=radius_max,
                default=DEFAULT_RADIUS,
                suffix=" px",
                tip="How far the bloom reaches. Sigma is derived as radius / 2.",
                slider=True,
            ),
            IntOption(
                name="brightness",
                label="Brightness",
                minimum=option_min,
                maximum=option_max,
                default=DEFAULT_BRIGHTNESS,
                tip="How much the copy is lifted before it is blurred.",
                slider=True,
                gradient="brightness-delta",
            ),
            IntOption(
                name="contrast",
                label="Contrast",
                minimum=option_min,
                maximum=option_max,
                default=DEFAULT_CONTRAST,
                tip="Raising this is what isolates the highlights that bloom.",
                slider=True,
                gradient="contrast-delta",
            ),
            BoolOption(
                name="spread",
                label="Spread past edges",
                default=DEFAULT_SPREAD,
                tip=(
                    "Off keeps the silhouette byte-identical and only lights "
                    "pixels that already exist. On lets a halo grow outward."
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
        brightness = int(values.get("brightness", DEFAULT_BRIGHTNESS))
        contrast = int(values.get("contrast", DEFAULT_CONTRAST))
        spread = bool(values.get("spread", DEFAULT_SPREAD))
        weights = gaussian_weights(radius)
        kernel = glow_kernel(
            weights, brightness=brightness, contrast=contrast, spread=spread
        )
        return (
            tiled(unplaced(kernel), radius=radius, edge=EdgeBehaviour.CLAMP, tile=TILE),
            radius,
            EdgeBehaviour.CLAMP,
        )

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
        return apply_kernel(document, kernel, radius=radius, edge=edge, description="Glow")


__all__ = ["GlowOperation", "blurred_copy", "glow_kernel"]
