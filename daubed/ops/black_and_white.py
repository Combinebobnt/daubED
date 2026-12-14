"""Greyscale: Rec.601 luma, broadcast to three channels. No parameters.

Palette space on an indexed document, pixel space on a truecolour one: see
`palette_space.apply_rgb_transform`, which this only supplies the RGB
transform for.

**This is the one place the recolouring adjustments deliberately disagree.**
Colorize at saturation 0 desaturates to the HSL lightness, which sends pure
red to 128; this sends it to 76. Luma is the right answer for a greyscale
conversion because HSL lightness ignores how bright a channel actually reads:
it puts pure red, pure green and pure blue at the same 128, so a saturated
sprite desaturated that way flattens into a near-uniform grey with its
shapes gone. The weights are shared with "Sort by Luminance" through
`core.palette_ops.luma_values`, so the ordering and this cannot drift apart.

No no-op guard is needed: `apply_rgb_transform`'s own `array_equal` check
already returns `False` for an image that is already grey.
"""

from __future__ import annotations

from daubed.core.palette_ops import luma_rgb
from daubed.ops.base import (
    CATEGORY_COLOUR,
    MENU_ADJUSTMENTS,
    WRITES_PALETTE_ON_INDEXED,
    Availability,
    Operation,
)
from daubed.ops.palette_space import apply_rgb_transform, refuse_indexed_selection

DESCRIPTION = "Greyscale"


class BlackAndWhiteOperation(Operation):
    name = "black_and_white"
    writes = WRITES_PALETTE_ON_INDEXED
    title = "Greyscale"
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_COLOUR
    icon = "adjust-black-and-white"
    status_tip = (
        "Convert to a full range of greys by perceptual luma. Indices, alpha "
        "and palette length are kept."
    )

    def availability(self, document) -> Availability:
        return refuse_indexed_selection(document)

    def preview_transform(self, values, document):
        return luma_rgb

    def apply(self, document, values) -> bool:
        return apply_rgb_transform(
            document, self.preview_transform(values, document), description=DESCRIPTION
        )


__all__ = ["BlackAndWhiteOperation"]
