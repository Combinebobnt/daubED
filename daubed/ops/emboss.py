"""Emboss: relief from the slope of one height channel, lit from one angle.

Truecolour only, greyed with a reason on an indexed document: the relief
invents greys and shades between palette entries by construction.

**The height field.** `H` is float64 0..255. Brightness (the default) reads
`luma * alpha / 255`, unrounded so a small luma step keeps its slope. The
alpha weight makes a transparent neighbour read as height 0, so a sprite's
silhouette is a raised edge, and it keeps a pixel's hidden RGB under alpha 0
out of the result. Silhouette reads alpha alone: only the shape's edge is
bevelled, and interior shading is ignored.

**The relief.** `u = (cos a, sin a)` points toward the light, in Drop
Shadow's convention (0 is +x, increasing clockwise on screen since y points
down), and `r = (H(p - h*u) - H(p + h*u)) / 255`, so a face sloping down
toward the light reads positive and is lit.

**`H` at a fractional offset is sampled bilinearly, not rounded.** Rounding
the offset collapses all 360 angles at height 1 to 8 distinct results; with
one constant offset the bilinear stencil is a fixed set of at most 8 taps.
The interpolation is written in lerp form, `a + f * (b - a)`, per axis,
never as the weighted sum `a * (1 - f) + b * f`: the lerp returns exactly `a`
when `a == b`, so a flat area gives `r == 0.0` exactly. The weighted sum sums
the two mirrored samples in different orders and leaves `r` an ulp below
zero at many angles, which rounds a flat grey to 127. Zero-weight taps are
dropped, and an offset within 1e-9 of a whole pixel is snapped to it, so the
axis angles read exactly `h` pixels away and never tap `h + 1`.

**Output** is written only where the original alpha is above 0; alpha itself
is never written, and fully transparent pixels keep their hidden RGB.

- Grey (the classic filter): `g = clip(0.5 + amount * r / 2, 0, 1)` as grey
  RGB, so a flat area is 128 and at 100 % a full 0-to-255 step reaches
  exactly white or black.
- Shade: each channel becomes Hard Light of itself under `g`, through
  `core/blend.py`, which is the Grey relief laid over the image in a Hard
  Light layer. Hard Light rather than Overlay because Overlay branches on the
  backdrop, so near-white and near-black areas would take almost no relief.
  `g` stays unrounded: 0.5 is the exact identity, where a rounded 128 is
  0.502 and lightens every flat pixel by up to a level.

The constants and defaults are tuning, not decisions.

`EdgeBehaviour.CLAMP`, so a tiled run stays bit-identical to an untiled one
and the canvas border reads as flat rather than as an edge.
"""

from __future__ import annotations

import math

import numpy as np

from daubed.core.blend import blend_separable
from daubed.core.geometry import Rect
from daubed.core.layer import BlendMode
from daubed.core.options import ChoiceOption, IntOption
from daubed.core.palette_ops import luma_values
from daubed.ops.base import CATEGORY_STYLIZE, MENU_EFFECTS, Availability, Operation
from daubed.ops.kernel import (
    EdgeBehaviour,
    Kernel,
    apply_kernel,
    kernel_preview,
    read_window,
    tiled,
    unplaced,
)

SOURCE_BRIGHTNESS = "brightness"
SOURCE_SILHOUETTE = "silhouette"
SOURCE_CHOICES = (
    (SOURCE_BRIGHTNESS, "Brightness"),
    (SOURCE_SILHOUETTE, "Silhouette"),
)
STYLE_GREY = "grey"
STYLE_SHADE = "shade"
STYLE_CHOICES = (
    (STYLE_GREY, "Grey relief"),
    (STYLE_SHADE, "Shade colours"),
)

DEFAULT_ANGLE = 225
ANGLE_RANGE = (0, 359)
DEFAULT_HEIGHT = 1
HEIGHT_RANGE = (1, 20)
DEFAULT_AMOUNT = 100
AMOUNT_RANGE = (0, 500)
DEFAULT_SOURCE = SOURCE_BRIGHTNESS
DEFAULT_STYLE = STYLE_GREY

#: Sharpen's tile, for the same shape of work. Measured on a 5000x5000
#: truecolour canvas: 0.46 s at the defaults, 0.78 s for Shade at height 4 and
#: 0.93 s at height 20 (both at 30 degrees, the full 8-tap stencil), against
#: 0.81 to 1.04 s for Sharpen at radius 4 in the same interleaved run.
TILE = 256

#: How close to a whole pixel an offset must be to be read as one.
_SNAP = 1e-9

INDEXED_UNAVAILABLE_REASON = (
    "This document is indexed: embossing invents greys and shades between "
    "palette entries, colours that are not in the palette. Use Image > "
    "Convert to Truecolour first."
)


def _round_u8(values: np.ndarray) -> np.ndarray:
    """Round half away from zero, matching `ops/sharpen.py`. The caller clips first."""
    return np.floor(values + 0.5).astype(np.uint8)


def _snapped(value: float) -> float:
    nearest = round(value)
    return float(nearest) if abs(value - nearest) < _SNAP else value


def relief_offset(angle_degrees: int, height: int) -> tuple[float, float]:
    """`h * u`, the `(dx, dy)` from a pixel toward the light, snapped to a
    whole pixel where it is within float noise of one."""
    radians = math.radians(angle_degrees)
    return _snapped(height * math.cos(radians)), _snapped(height * math.sin(radians))


def _bilinear(padded: np.ndarray, pad: int, shape: tuple[int, int], dx: float, dy: float):
    """`H(p + (dx, dy))` for every `p` in a `shape` array that `padded` holds
    inset by `pad`. Lerp form on each axis; zero-weight taps are never read."""
    height, width = shape
    x0, y0 = math.floor(dx), math.floor(dy)
    fx, fy = dx - x0, dy - y0

    def tap(row: int, col: int) -> np.ndarray:
        return padded[pad + row : pad + row + height, pad + col : pad + col + width]

    def along_x(row: int) -> np.ndarray:
        a = tap(row, x0)
        return a if fx == 0 else a + fx * (tap(row, x0 + 1) - a)

    top = along_x(y0)
    return top if fy == 0 else top + fy * (along_x(y0 + 1) - top)


def emboss_kernel(angle: int, height: int, amount: float, source: str, style: str) -> Kernel:
    """The relief itself. Position-blind, so it stays directly callable and
    `apply` wraps it in `unplaced`. `amount` is the fraction, not the
    percentage. Reaches at most `height` pixels on each axis."""
    dx, dy = relief_offset(angle, height)

    def _kernel(window: np.ndarray) -> np.ndarray:
        rgb = window[:, :, :3]
        alpha = window[:, :, 3].astype(np.float64)
        if source == SOURCE_SILHOUETTE:
            field = alpha
        else:
            field = luma_values(rgb) * alpha / 255.0

        rows, cols = field.shape
        padded = read_window(
            field[:, :, None], Rect(-height, -height, cols + 2 * height, rows + 2 * height),
            EdgeBehaviour.CLAMP,
        )[:, :, 0]
        toward = _bilinear(padded, height, field.shape, dx, dy)
        away = _bilinear(padded, height, field.shape, -dx, -dy)
        relief = (away - toward) / 255.0
        grey = np.clip(0.5 + amount * relief / 2.0, 0.0, 1.0)

        if style == STYLE_SHADE:
            shaded = blend_separable(
                BlendMode.HARD_LIGHT, rgb.astype(np.float64) / 255.0, grey[:, :, None]
            )
            new_rgb = _round_u8(np.clip(shaded * 255.0, 0.0, 255.0))
        else:
            new_rgb = np.repeat(_round_u8(grey * 255.0)[:, :, None], 3, axis=2)

        out = window.copy()
        out[:, :, :3] = np.where((window[:, :, 3] > 0)[:, :, None], new_rgb, rgb)
        return out

    return _kernel


class EmbossOperation(Operation):
    name = "emboss"
    title = "Emboss..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_STYLIZE
    icon = "effect-emboss"
    presets = True
    status_tip = (
        "Raise edges into relief, lit from one angle. Truecolour only: the "
        "relief would invent colours between palette entries on an indexed "
        "document."
    )

    def options_schema(self):
        angle_min, angle_max = ANGLE_RANGE
        height_min, height_max = HEIGHT_RANGE
        amount_min, amount_max = AMOUNT_RANGE
        return (
            IntOption(
                name="angle",
                label="Light from",
                minimum=angle_min,
                maximum=angle_max,
                default=DEFAULT_ANGLE,
                suffix=" deg",
                tip=(
                    "Where the light comes from: 0 is the right, increasing "
                    "clockwise on screen. Drop Shadow's angle is where the "
                    "shadow falls, so its 45 matches 225 here."
                ),
                slider=True,
            ),
            IntOption(
                name="height",
                label="Height",
                minimum=height_min,
                maximum=height_max,
                default=DEFAULT_HEIGHT,
                suffix=" px",
                tip="How wide the bevel is: how far each side of a pixel the slope is read.",
                slider=True,
            ),
            IntOption(
                name="amount",
                label="Amount",
                minimum=amount_min,
                maximum=amount_max,
                default=DEFAULT_AMOUNT,
                suffix=" %",
                tip="How strong the relief is. At 100 % a full black-to-white step reaches white.",
                slider=True,
            ),
            ChoiceOption(
                name="source",
                label="Source",
                choices=SOURCE_CHOICES,
                default=DEFAULT_SOURCE,
                tip=(
                    "Brightness raises bright areas and the shape's edge. "
                    "Silhouette bevels only the edge and ignores interior shading."
                ),
            ),
            ChoiceOption(
                name="style",
                label="Style",
                choices=STYLE_CHOICES,
                default=DEFAULT_STYLE,
                tip=(
                    "Grey relief replaces the colours with the classic grey "
                    "emboss. Shade colours lays that relief over the image in "
                    "Hard Light, keeping its colours."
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
        angle = int(values.get("angle", DEFAULT_ANGLE))
        height = int(values.get("height", DEFAULT_HEIGHT))
        amount = int(values.get("amount", DEFAULT_AMOUNT)) / 100.0
        source = str(values.get("source", DEFAULT_SOURCE))
        style = str(values.get("style", DEFAULT_STYLE))
        kernel = tiled(
            unplaced(emboss_kernel(angle, height, amount, source, style)),
            radius=height,
            edge=EdgeBehaviour.CLAMP,
            tile=TILE,
        )
        return kernel, height, EdgeBehaviour.CLAMP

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
        return apply_kernel(document, kernel, radius=radius, edge=edge, description="Emboss")


__all__ = ["EmbossOperation", "emboss_kernel", "relief_offset"]
