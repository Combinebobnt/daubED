"""Spatial photo corrections. Geometry and neighbourhoods belong to the
document, not to the selection, preview window, or operation tile.
"""

import numpy as np

from daubed.core.gradient_map import linear_to_srgb
from daubed.core.options import IntOption
from daubed.core.photo_corrections import (
    LINEAR_LEVELS,
    encode_tone,
    linear_luminance,
    map_tone,
    rounded_byte,
    smoothstep,
)
from daubed.core.progress import Progress
from daubed.ops.base import (
    CATEGORY_BLUR_SHARPEN,
    CATEGORY_STYLIZE,
    MENU_EFFECTS,
    Availability,
    Operation,
)
from daubed.ops.blur import gaussian_weights
from daubed.ops.kernel import (
    EdgeBehaviour,
    apply_kernel,
    kernel_preview,
    separable,
    tiled,
    unplaced,
)
from daubed.ops.photo_adjustments import resolve_values

_EDGE = EdgeBehaviour.CLAMP


def vignette_kernel(doc_rect, amount, size, softness, center_x, center_y):
    """Apply an elliptical exposure fade at absolute pixel centres."""
    half_w, half_h = doc_rect.w / 2, doc_rect.h / 2
    cx = doc_rect.x + half_w + (doc_rect.w - 1) * center_x / 200
    cy = doc_rect.y + half_h + (doc_rect.h - 1) * center_y / 200
    lo, hi = size / 100, (size + softness) / 100

    def render(window, rect, step=1):
        x = (rect.x + step * np.arange(window.shape[1]) + 0.5 - cx) / half_w
        y = (rect.y + step * np.arange(window.shape[0]) + 0.5 - cy) / half_h
        weight = smoothstep(lo, hi, np.sqrt(x * x + (y * y)[:, None]))
        gain = np.exp2(2 * amount / 100 * weight)
        out = window.copy()
        visible = (window[..., 3] != 0) & (weight != 0)
        for channel in range(3):
            new = rounded_byte(linear_to_srgb(LINEAR_LEVELS[window[..., channel]] * gain))
            np.copyto(out[..., channel], new, where=visible)
        return out

    return render


def local_contrast_kernel(radius, amount):
    """Compare encoded Rec.709 luminance to a Gaussian mean of visible colour.

    Using one tone plane avoids the coloured halos of independent RGB masks.
    Dividing by blurred coverage keeps hidden RGB out and constant colours
    constant even across a transparency ramp. Float planes are tile-local.
    """
    convolve = separable(gaussian_weights(radius), round_output=False)

    def render(window):
        rgb = window[..., :3]
        alpha = window[..., 3]
        linear = LINEAR_LEVELS[rgb]
        luminance = linear_luminance(linear)
        tone = encode_tone(luminance)
        planes = np.empty((*tone.shape, 2), dtype=np.float64)
        planes[..., 1] = alpha / 255.0
        planes[..., 0] = tone * planes[..., 1]
        mean = convolve(planes)
        weight = mean[..., 1]
        base = np.divide(mean[..., 0], weight, out=tone.copy(), where=weight > 0)
        target = np.clip(tone + np.clip((tone - base) * (amount / 100), -0.10, 0.10), 0, 1)
        target[alpha == 0] = tone[alpha == 0]
        out = window.copy()
        out[..., :3] = map_tone(rgb, linear, luminance, tone, target)
        return out

    return render


class _PhotoEffect(Operation):
    menu = MENU_EFFECTS
    help_page = "09-changing-the-whole-image"
    presets = True
    _schema = ()

    def options_schema(self):
        return self._schema

    def availability(self, document):
        if document.palette is not None:
            return Availability(
                False,
                "This effect varies colour with position. Use Image > Convert to Truecolour first.",
            )
        return Availability(True)

    def _build(self, values, document, progress=None):
        if not self.availability(document).enabled:
            return None
        amount, *settings = resolve_values(self._schema, values)
        if amount == 0:
            return None
        placed, radius = self._placed_kernel(document, amount, *settings)
        return tiled(placed, radius=radius, edge=_EDGE, progress=progress), radius

    def preview_window(self, values, document):
        if not self.availability(document).enabled:
            return None
        built = self._build(values, document)
        if built is None:
            pixels = document.active_layer.pixels
            return lambda rect, step=1: pixels[
                rect.y : rect.bottom : step, rect.x : rect.right : step
            ].copy()
        kernel, radius = built
        return kernel_preview(document, kernel, radius=radius, edge=_EDGE)

    def _apply(self, document, values, progress=None):
        built = self._build(values, document, progress)
        if built is None:
            return False
        kernel, radius = built
        return apply_kernel(document, kernel, radius=radius, edge=_EDGE,
                            description=self.title.removesuffix("..."))


class VignetteOperation(_PhotoEffect):
    name = "vignette"
    icon = "effect-vignette"
    title = "Vignette..."
    category = CATEGORY_STYLIZE
    pointwise_window = True
    status_tip = "Darken or brighten the edges of a truecolour image with an elliptical fade."
    _schema = (
        IntOption(
            "amount",
            "Amount",
            -100,
            100,
            0,
            "Negative darkens the edges; positive brightens them.",
            " %",
            slider=True,
        ),
        IntOption(
            "size", "Size", 0, 100, 50, "Radius at which the fade begins.", " %", slider=True
        ),
        IntOption(
            "softness",
            "Softness",
            1,
            100,
            50,
            "Width of the fade before it reaches full strength.",
            " %",
            slider=True,
        ),
        IntOption(
            "center_x",
            "Center X",
            -100,
            100,
            0,
            "Move the centre horizontally, from the leftmost pixel to the rightmost.",
            " %",
            slider=True,
        ),
        IntOption(
            "center_y",
            "Center Y",
            -100,
            100,
            0,
            "Move the centre vertically, from the topmost pixel to the bottommost.",
            " %",
            slider=True,
        ),
    )

    def _placed_kernel(self, document, amount, size, softness, center_x, center_y):
        return vignette_kernel(document.rect, amount, size, softness, center_x, center_y), 0

    def apply(self, document, values):
        return self._apply(document, values)


class LocalContrastOperation(_PhotoEffect):
    name = "local_contrast"
    icon = "effect-local-contrast"
    title = "Local Contrast..."
    category = CATEGORY_BLUR_SHARPEN
    long_running = True
    preview_default = False
    status_tip = "Increase or soften contrast around wider details without changing transparency."
    _schema = (
        IntOption(
            "amount",
            "Amount",
            -100,
            100,
            0,
            "Positive increases local contrast; negative softens it.",
            " %",
            slider=True,
        ),
        IntOption(
            "radius",
            "Radius",
            4,
            50,
            24,
            "Neighbourhood reach in pixels. Larger radii affect broader detail.",
            " px",
            slider=True,
        ),
    )

    def _placed_kernel(self, document, amount, radius):
        return unplaced(local_contrast_kernel(radius, amount)), radius

    def apply(self, document, values, progress: Progress):
        return self._apply(document, values, progress)
