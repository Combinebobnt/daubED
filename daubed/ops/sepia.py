"""Sepia: a warm monochrome tone, by one of three methods, at an adjustable
intensity.

Palette space on an indexed document, pixel space on a truecolour one: see
`palette_space.apply_rgb_transform`, which this only supplies the RGB
transform for.

**This owns no colour maths of its own, on purpose.** Each method is a
routine in `core.palette_ops`, so none can drift from what the routines it
builds on mean:

- Tone curve (`sepia_tone_curve_rgb`) warms Greyscale's grey with a power
  curve per channel; its green channel *is* Greyscale's output.
- Classic matrix (`sepia_matrix_rgb`) is the well-known photo sepia matrix
  on the encoded values.
- Colorize is Greyscale followed by `colorize_rgb` at a fixed warm hue and
  low saturation.

The only thing this adds is the intensity blend.

**Tone curve is the default** because it keeps the image's brightness and
never clips, where the matrix clips red from grey 189 and green from 212 and
so loses the highlights' separation. A macro step, saved recipe step, preset
or script call with no `method`, or an unknown one, reads as the default, the same rule as
Hue / Saturation's: a step recorded before Method existed therefore gives
Tone curve, not the Colorize look it was recorded with.

**The blend is against the original input, not against the grey
intermediate**, which is why it is an outer step here rather than a
`strength` argument on the routines. An intensity slider means "how far
from the untouched image", so at 50 a saturated blue must come back half
blue; blending grey against sepia instead would send it to a half-toned grey
with the blue already gone, which is a different and wrong operation. None
of the three routines therefore takes a strength argument at all.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from daubed.core.options import ChoiceOption, IntOption
from daubed.core.palette_ops import (
    colorize_rgb,
    luma_rgb,
    sepia_matrix_rgb,
    sepia_tone_curve_rgb,
)
from daubed.ops.base import (
    CATEGORY_COLOUR,
    MENU_ADJUSTMENTS,
    WRITES_PALETTE_ON_INDEXED,
    Availability,
    Operation,
)
from daubed.ops.palette_space import (
    apply_rgb_transform,
    refuse_indexed_selection,
    unchanged,
)

DESCRIPTION = "Sepia"

INTENSITY_RANGE = (0, 100)
DEFAULT_INTENSITY = 100

#: The warm hue and low saturation the Colorize method tones the grey to. A
#: photographic sepia sits in the orange-brown range at a low saturation;
#: pushing either much higher reads as an orange colorize rather than as age.
SEPIA_HUE = 30
SEPIA_SATURATION = 35

METHOD_TONE_CURVE = "tone_curve"
METHOD_MATRIX = "matrix"
METHOD_COLORIZE = "colorize"
DEFAULT_METHOD = METHOD_TONE_CURVE

#: `(value, label)` per method, in the order the Method combo lists them.
METHOD_CHOICES = (
    (METHOD_TONE_CURVE, "Tone curve"),
    (METHOD_MATRIX, "Classic matrix"),
    (METHOD_COLORIZE, "Colorize"),
)

METHOD_TIP = (
    "How the warm tone is made. Tone curve warms a grey copy gently and keeps "
    "the image's brightness (matches Paint.NET). Classic matrix is the "
    "well-known photo sepia: brighter and yellower, with highlights going "
    "cream (matches GIMP). Colorize tones a grey copy with a fixed "
    "orange-brown."
)


def method_of(values) -> str:
    """The method `values` names, a missing or unknown one reading as the
    default, so a literal dict passed to `apply` cannot raise mid-transform."""
    method = str(values.get("method", DEFAULT_METHOD))
    return method if method in dict(METHOD_CHOICES) else DEFAULT_METHOD


def _colorize_sepia(rgb: np.ndarray) -> np.ndarray:
    return colorize_rgb(luma_rgb(rgb), hue=SEPIA_HUE, saturation=SEPIA_SATURATION)


_TONERS = {
    METHOD_TONE_CURVE: sepia_tone_curve_rgb,
    METHOD_MATRIX: sepia_matrix_rgb,
    METHOD_COLORIZE: _colorize_sepia,
}


def adjust(rgb: np.ndarray, intensity: int, method: str = DEFAULT_METHOD) -> np.ndarray:
    """The RGB transform `apply_rgb_transform` runs: tone by `method`, then
    blend back toward the original by `100 - intensity`."""
    toned = _TONERS[method_of({"method": method})](rgb)
    factor = min(max(intensity / 100.0, 0.0), 1.0)
    blended = rgb.astype(np.float64) * (1.0 - factor) + toned.astype(np.float64) * factor
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


class SepiaOperation(Operation):
    name = "sepia"
    writes = WRITES_PALETTE_ON_INDEXED
    title = "Sepia..."
    help_page = "03-indexed-images-and-palettes"
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_COLOUR
    icon = "adjust-sepia"
    presets = True
    status_tip = (
        "Give the image a warm monochrome tone. Recolours the palette on an "
        "indexed image."
    )

    def options_schema(self) -> tuple[ChoiceOption | IntOption, ...]:
        minimum, maximum = INTENSITY_RANGE
        return (
            ChoiceOption(
                name="method",
                label="Method",
                choices=METHOD_CHOICES,
                default=DEFAULT_METHOD,
                tip=METHOD_TIP,
            ),
            IntOption(
                name="intensity",
                label="Intensity",
                minimum=minimum,
                maximum=maximum,
                default=DEFAULT_INTENSITY,
                suffix=" %",
                tip="How far from the original image the toning goes.",
                slider=True,
                gradient="sepia-intensity",
            ),
        )

    def availability(self, document) -> Availability:
        return refuse_indexed_selection(document)

    def preview_transform(self, values, document):
        """The same transform `apply` runs, or `unchanged` at intensity 0,
        where `apply` declines to record anything."""
        intensity = int(values.get("intensity", DEFAULT_INTENSITY))
        if intensity == 0:
            return unchanged
        return partial(adjust, intensity=intensity, method=method_of(values))

    def apply(self, document, values) -> bool:
        transform = self.preview_transform(values, document)
        if transform is unchanged:
            # Recording a no-op would put an undo step in front of the user
            # that appears to do nothing when they take it.
            return False
        return apply_rgb_transform(document, transform, description=DESCRIPTION)


__all__ = [
    "DEFAULT_METHOD",
    "METHOD_CHOICES",
    "METHOD_COLORIZE",
    "METHOD_MATRIX",
    "METHOD_TONE_CURVE",
    "SepiaOperation",
    "adjust",
    "method_of",
]
