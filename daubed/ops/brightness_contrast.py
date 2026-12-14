"""Brightness/Contrast: an additive shift and a multiply about mid-grey.

The formula is pinned rather than left to discretion: brightness in -255..255
is added directly to each channel; contrast in -100..400 multiplies the
channel's distance from mid-grey by `1 + contrast/100` (so -100 flattens to
mid-grey, +100 doubles the spread and +400 multiplies it by five). Both run
in float64, the result is rounded half-up (`floor(x + 0.5)`, not numpy's own
round-half-to-even) and clipped to 0..255 before casting back to uint8. Alpha
is passed through unmodified by `palette_space.apply_rgb_transform`, which
this only supplies the RGB transform for.

That is the Per channel method: each channel's own distance from mid-grey
is stretched. Shift together stretches the pixel's Rec.601 luma `Y` instead
and moves all three channels by the one shift that gives, so the gaps
between a colour's channels stay put until one clips. It is computed as
`floor((v - 128) * factor + 128 + brightness + (Y - v) * (factor - 1) + 0.5)`,
which is `v + (Y - 128)(factor - 1) + brightness` written as the Per channel
expression plus a correction: on a grey, `Y` (snapped to 9 decimals to drop
float noise) equals `v` exactly, the correction is exactly 0.0, and the
result is bitwise Per channel's. The plain form disagrees on thousands of
grey results at exact .5 ties. Each channel's rounded shift is then
replaced by the pixel's median one, since float noise can round the three
apart at a tie; on a grey all three are already equal. `Y` is left unrounded to the level because
at +400 a half-level rounding error in it would come out two levels off.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from daubed.core.options import ChoiceOption, IntOption
from daubed.core.palette_ops import luma_values
from daubed.ops.base import (
    CATEGORY_TONE,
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

DESCRIPTION = "Brightness / Contrast"

#: Past 255 either way no colour can move further at contrast 0.
BRIGHTNESS_RANGE = (-255, 255)

#: -100 is already flat mid-grey (lower would only invert); +400 leaves the
#: common -100..100 a usable share of the slider.
CONTRAST_RANGE = (-100, 400)

METHOD_PER_CHANNEL = "per_channel"
METHOD_TOGETHER = "together"
#: `(value, label)` per method, in the order the Method combo lists them.
METHOD_CHOICES = (
    (METHOD_PER_CHANNEL, "Per channel"),
    (METHOD_TOGETHER, "Shift together"),
)
DEFAULT_METHOD = METHOD_PER_CHANNEL


def adjust(
    rgb: np.ndarray, brightness: int, contrast: int, method: str = DEFAULT_METHOD
) -> np.ndarray:
    """The pinned formula, vectorised. Per channel uses each channel's own
    distance from mid-grey, Shift together the pixel's luma distance; see the
    module docstring for why each step is shaped this way."""
    if method not in (METHOD_PER_CHANNEL, METHOD_TOGETHER):
        raise ValueError(f"unknown Brightness / Contrast method {method!r}")
    factor = 1.0 + contrast / 100.0
    values = rgb.astype(np.float64)
    shifted = (values - 128.0) * factor + 128.0 + brightness
    if method == METHOD_TOGETHER:
        luma = np.round(luma_values(rgb), 9)[..., np.newaxis]
        shifted = shifted + (luma - values) * (factor - 1.0)
        # Float noise can round the channels apart at a .5 tie; one shift each.
        shift = np.median(np.floor(shifted + 0.5) - values, axis=-1, keepdims=True)
        return np.clip(values + shift, 0, 255).astype(np.uint8)
    rounded = np.floor(shifted + 0.5)
    return np.clip(rounded, 0, 255).astype(np.uint8)


class BrightnessContrastOperation(Operation):
    name = "brightness_contrast"
    writes = WRITES_PALETTE_ON_INDEXED
    title = "Brightness / Contrast..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_TONE
    icon = "adjust-brightness-contrast"
    presets = True
    status_tip = (
        "Shift and stretch every colour around mid-grey. Alpha and the "
        "palette length are untouched."
    )

    def options_schema(self) -> tuple[ChoiceOption | IntOption, ...]:
        return (
            ChoiceOption(
                name="method",
                label="Method",
                choices=METHOD_CHOICES,
                default=DEFAULT_METHOD,
                tip=(
                    "Per channel stretches red, green and blue each on its own, "
                    "as GIMP does, so raising contrast makes saturated colours "
                    "more saturated. Shift together moves all three by the same "
                    "amount, set by the colour's brightness, as Paint.NET does, "
                    "so the gaps between a colour's channels stay put until one "
                    "clips, and raising contrast slides a strong colour to "
                    "white or black as a block. Brightness works the same "
                    "under both."
                ),
            ),
            IntOption(
                name="brightness",
                label="Brightness",
                minimum=BRIGHTNESS_RANGE[0],
                maximum=BRIGHTNESS_RANGE[1],
                default=0,
                tip="Above 0 makes every colour lighter, below 0 darker.",
                slider=True,
                gradient="brightness-delta",
            ),
            IntOption(
                name="contrast",
                label="Contrast",
                minimum=CONTRAST_RANGE[0],
                maximum=CONTRAST_RANGE[1],
                default=0,
                tip=(
                    "Above 0 stretches colours away from mid-grey, below 0 "
                    "flattens them towards it."
                ),
                slider=True,
                gradient="contrast-delta",
            ),
        )

    def availability(self, document) -> Availability:
        return refuse_indexed_selection(document)

    def preview_transform(self, values, document):
        """The same transform `apply` runs, or `unchanged` at 0/0, where
        `apply` declines to record anything."""
        brightness = int(values.get("brightness", 0))
        contrast = int(values.get("contrast", 0))
        if brightness == 0 and contrast == 0:
            return unchanged
        method = self.find_option("method").clamp(values.get("method", DEFAULT_METHOD))
        return partial(adjust, brightness=brightness, contrast=contrast, method=method)

    def apply(self, document, values) -> bool:
        transform = self.preview_transform(values, document)
        if transform is unchanged:
            # Recording a no-op would put an undo step in front of the user
            # that appears to do nothing when they take it.
            return False
        return apply_rgb_transform(document, transform, description=DESCRIPTION)


__all__ = [
    "BRIGHTNESS_RANGE",
    "CONTRAST_RANGE",
    "DEFAULT_METHOD",
    "METHOD_CHOICES",
    "METHOD_PER_CHANNEL",
    "METHOD_TOGETHER",
    "BrightnessContrastOperation",
    "adjust",
]
