"""Square box average with exact alpha-weighted sums and one byte conversion."""

import numpy as np

from daubed.core.options import IntOption
from daubed.core.progress import Progress
from daubed.ops.base import CATEGORY_BLUR_SHARPEN, MENU_EFFECTS, Availability, Operation
from daubed.ops.blur import INDEXED_UNAVAILABLE_REASON
from daubed.ops.kernel import EdgeBehaviour, read_window
from daubed.ops.warp import Gather, apply_warp, warp_preview

_EDGE = EdgeBehaviour.CLAMP
_TILE = 128
_RADIUS = IntOption("radius", "Radius", 0, 100, 4, suffix=" px", slider=True,
                    tip="Average every pixel in a square reaching this far in each direction.")


def _sum_axis(values, side):
    """Sum complete windows down the first axis, using the supplied halo."""
    prefix = np.zeros((values.shape[0] + 1, *values.shape[1:]), dtype=np.int64)
    np.cumsum(values, axis=0, out=prefix[1:])
    return prefix[side:] - prefix[:-side]


def box_blur_kernel(radius):
    side = 2*radius + 1
    area = side**2

    def kernel(window):
        premult = window.astype(np.int64)
        premult[..., :3] *= premult[..., 3:]
        sums = _sum_axis(_sum_axis(premult.swapaxes(0, 1), side).swapaxes(0, 1), side)
        alpha = sums[..., 3:]
        rounded_alpha = (alpha + area//2) // area
        rgb = sums[..., :3]
        rgb += alpha//2
        np.floor_divide(rgb, alpha, out=rgb, where=rounded_alpha != 0)
        np.copyto(rgb, 0, where=rounded_alpha == 0)
        alpha[...] = rounded_alpha
        return sums.astype(np.uint8)

    return kernel


class BoxBlurOperation(Operation):
    name = "box_blur"
    icon = "effect-box-blur"
    title = "Box Blur..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_BLUR_SHARPEN
    status_tip = "Soften colours with an evenly weighted square. Truecolour only."
    long_running = True
    presets = True

    def options_schema(self):
        return (_RADIUS,)

    def availability(self, document):
        return Availability(True) if document.palette is None else Availability(
            False, INDEXED_UNAVAILABLE_REASON,
        )

    @staticmethod
    def _radius(values, document):
        return 0 if document.rect.w == document.rect.h == 1 else _RADIUS.clamp(
            values.get("radius", _RADIUS.default),
        )

    @staticmethod
    def _gather(radius):
        if not radius:
            return Gather(None)
        kernel = box_blur_kernel(radius)

        def render(source, rect, step):
            # Only materialize the halo of each output tile, not of the viewport or layer.
            return kernel(read_window(source, rect.expanded(radius), _EDGE))[::step, ::step]

        return Gather(render, _TILE)

    def preview_window(self, values, document):
        if not self.availability(document).enabled:
            return None
        return warp_preview(document, self._gather(self._radius(values, document)))

    def apply(self, document, values, progress: Progress) -> bool:
        if not self.availability(document).enabled:
            return False
        return apply_warp(document, self._gather(self._radius(values, document)),
                          description="Box Blur", progress=progress)
