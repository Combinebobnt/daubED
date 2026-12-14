"""Colour to Alpha: unmix one background colour into soft transparency.

Glows, smoke, fire and antialiased sprites drawn over one flat colour become
a layer with real partial alpha that composites onto any background. Each
pixel gets the smallest opacity that reproduces it over the key and the
colour that goes with it (`core/unmix.py`), so at the default thresholds an
opaque result composited back over the key gives the original bytes.

**A separate command from Colour to Transparency, on purpose.** That one is a
binary key that never writes partial alpha and is safe on indexed art; this
one exists to write partial alpha and altered colour, so choosing it is the
asking. Indexed documents are refused: partial alpha has no index.

Existing alpha is multiplied, not replaced, and a pixel already at alpha 0 is
left byte-identical, hidden colour included, so Set All Alpha to Max reveals
what it would have before. A pixel whose result is fully transparent keeps
its colour too, as Colour to Transparency leaves it. Only "Transparent at or
below" trades exactness for a cleaner matte: where the remap lowers the
opacity, the recovered colour is clipped and no longer recomposites exactly.
"Opaque at or above" only raises it, so the match over the key survives.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from daubed.core.options import ColourOption, IntOption
from daubed.core.progress import Progress
from daubed.core.unmix import (
    key_opacity,
    masked_alpha,
    quantise_opacity,
    recover_colour,
    remap_opacity,
)
from daubed.ops.base import CATEGORY_ALPHA, MENU_ADJUSTMENTS, Availability, Operation
from daubed.ops.kernel import CommitProgress, EdgeBehaviour, apply_kernel, kernel_preview, tiled

DEFAULT_KEY_COLOUR = (0, 0, 0, 255)
DEFAULT_TRANSPARENT_BELOW = 0
DEFAULT_OPAQUE_ABOVE = 100
_EDGE = EdgeBehaviour.CLAMP
_INDEXED_REASON = (
    "Colour to Alpha writes partial transparency, which an indexed image cannot hold. "
    "Use Image > Convert to Truecolour first, or use Colour to Transparency."
)


def _unmix(window, _rect, _step=1, *, key, low, high):
    result = window.copy()
    alpha = window[..., 3]
    visible = alpha > 0
    if not visible.any():
        return result
    rgb = window[..., :3]
    alpha8 = quantise_opacity(remap_opacity(key_opacity(rgb, key), low, high))
    # alpha8 == 255 keeps the pixel (masked_alpha returns the old alpha); 0 keeps RGB.
    recolour = visible & (alpha8 > 0) & (alpha8 < 255)
    if recolour.any():
        recovered = recover_colour(rgb, key, alpha8 / 255.0)
        result[..., :3] = np.where(recolour[..., None], recovered, rgb)
    result[..., 3] = np.where(visible, masked_alpha(alpha, alpha8), alpha)
    return result


def _operation_kernel(values, progress=None):
    key = tuple(values.get("key_colour", DEFAULT_KEY_COLOUR))[:3]
    low = values.get("transparent_below", DEFAULT_TRANSPARENT_BELOW) / 100.0
    high = values.get("opaque_above", DEFAULT_OPAQUE_ABOVE) / 100.0
    candidate = partial(_unmix, key=np.asarray(key, dtype=np.float64), low=low, high=high)
    return tiled(candidate, radius=0, edge=_EDGE, progress=progress)


class ColourToAlphaOperation(Operation):
    name = "colour_to_alpha"
    icon = "adjust-colour-to-alpha"
    title = "Colour to Alpha..."
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_ALPHA
    help_page = "09-changing-the-whole-image"
    presets = True
    pointwise_window = True
    long_running = True
    status_tip = (
        "Unmix one background colour into soft transparency, keeping what was drawn over it. "
        "Truecolour only. For a hard cut-out of one key colour, use Colour to Transparency."
    )

    def options_schema(self):
        return (
            ColourOption(
                "key_colour", "Key colour", DEFAULT_KEY_COLOUR,
                tip="The background colour to remove. Its alpha is ignored.",
            ),
            IntOption(
                "transparent_below", "Transparent at or below", 0, 100, DEFAULT_TRANSPARENT_BELOW,
                suffix=" %", slider=True, tip=(
                    "Pixels this close to the key become fully transparent. Above 0 % trades "
                    "exact recompositing for a cleaner matte. If it reaches Opaque at or above, "
                    "the result is a hard key at this value."
                ),
            ),
            IntOption(
                "opaque_above", "Opaque at or above", 0, 100, DEFAULT_OPAQUE_ABOVE,
                suffix=" %", slider=True, tip=(
                    "Pixels this far from the key keep their alpha and colour. Below 100 % "
                    "makes more of the layer solid; it still matches exactly over the key."
                ),
            ),
        )

    def availability(self, document):
        if document.palette is not None:
            return Availability(False, _INDEXED_REASON)
        return Availability(True)

    def preview_window(self, values, document):
        if not self.can_run(document, values).enabled:
            return None
        return kernel_preview(document, _operation_kernel(values), radius=0, edge=_EDGE)

    def apply(self, document, values, progress: Progress) -> bool:
        if not self.can_run(document, values).enabled:
            return False
        commit = CommitProgress(progress)
        return apply_kernel(
            document, _operation_kernel(values, commit), radius=0, edge=_EDGE,
            description="Colour to Alpha", before_write=commit.before_write,
        )


__all__ = ["ColourToAlphaOperation"]
