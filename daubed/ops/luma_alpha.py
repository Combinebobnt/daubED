"""Pointwise RGBA channel operations on stored straight colour and alpha.

Luma to Alpha masks the existing alpha; only the donor operation replaces
it. Both use the windowed kernel seam so preview and Apply use the same
selection blend, including hidden RGB and exact coverage endpoints.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from daubed.core.histogram import luma_levels
from daubed.core.options import BoolOption, ChoiceOption, OptionState
from daubed.core.progress import Progress
from daubed.core.unmix import masked_alpha
from daubed.ops.base import CATEGORY_ALPHA, MENU_ADJUSTMENTS, Availability, Operation
from daubed.ops.kernel import CommitProgress, EdgeBehaviour, apply_kernel, kernel_preview, tiled

_DEFAULT_MODE = "luma_to_alpha"
_EDGE = EdgeBehaviour.CLAMP
_INDEXED_REASON = "Luma / Alpha needs truecolour pixels. Use Image > Convert to Truecolour first."


def _luma(window):
    return luma_levels(window[..., :3]).astype(np.uint16)


def _luma_to_alpha(window, _rect, _step=1, *, lift):
    result = window.copy()
    luma = _luma(window)
    alpha = window[..., 3]
    result[..., 3] = masked_alpha(alpha, luma)
    if lift:
        liftable = (alpha > 0) & (luma > 0)
        divisor = luma[liftable, None]
        rgb = window[liftable, :3].astype(np.uint16)
        lifted = (rgb * 255 + divisor // 2) // divisor
        result[liftable, :3] = np.minimum(lifted, 255)
    return result


def _alpha_to_grey(window, _rect, _step=1):
    result = np.empty_like(window)
    result[..., :3] = window[..., 3, None]
    result[..., 3] = 255
    return result


def _operation_kernel(values, progress=None):
    mode = values.get("mode", _DEFAULT_MODE)
    if mode == _DEFAULT_MODE:
        candidate = partial(_luma_to_alpha, lift=bool(values.get("lift_rgb", False)))
    elif mode == "alpha_to_grey":
        candidate = _alpha_to_grey
    else:
        raise ValueError(f"unknown luma / alpha mode {mode!r}")
    return tiled(candidate, radius=0, edge=_EDGE, progress=progress)


def alpha_from_layer_kernel(source: np.ndarray, mode: str, *, progress: Progress | None = None):
    """Build the radius-zero placed kernel for raw donor alpha or masked luma.

    Borrow the caller's validated canvas-sized pixel buffer. A stepped edge
    tile is defined by its sample count, not the rectangle's padded extent.
    Read the same sample positions from both layers without copying the donor.
    """
    if mode not in ("alpha", "luma"):
        raise ValueError(f"unknown alpha source mode {mode!r}")
    if source.ndim != 3 or source.shape[-1] != 4 or source.dtype != np.uint8:
        raise ValueError("the alpha source must be an RGBA uint8 buffer")

    def candidate(window, rect, step=1):
        height, width = window.shape[:2]
        donor = source[rect.y : rect.y + height * step : step,
                       rect.x : rect.x + width * step : step]
        alpha = donor[..., 3]
        result = window.copy()
        result[..., 3] = alpha if mode == "alpha" else masked_alpha(alpha, _luma(donor))
        return result

    return tiled(candidate, radius=0, edge=_EDGE, progress=progress)


class LumaAlphaOperation(Operation):
    name = "luma_alpha"
    icon = "adjust-luma-alpha"
    title = "Luma / Alpha..."
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_ALPHA
    help_page = "09-changing-the-whole-image"
    presets = True
    pointwise_window = True
    long_running = True
    status_tip = (
        "Mask alpha with brightness, or turn alpha into an opaque grey image. Truecolour only."
    )

    def options_schema(self):
        return (
            ChoiceOption(
                "mode", "Mode",
                ((_DEFAULT_MODE, "Luma to Alpha"), ("alpha_to_grey", "Alpha to Grey")),
                _DEFAULT_MODE, tip=(
                    "Luma to Alpha multiplies existing alpha by brightness. Alpha to Grey replaces "
                    "the layer with opaque greys, including black where it was transparent. "
                    "Duplicate the layer first if you want to keep the original."
                ),
            ),
            BoolOption("lift_rgb", "Lift RGB off black", False, tip=(
                "Brighten RGB as alpha falls to avoid darkening neutral colours again over black. "
                "Strong colours can clip; their original appearance is not guaranteed."
            )),
        )

    def availability(self, document):
        if document.palette is not None:
            return Availability(False, _INDEXED_REASON)
        return Availability(True)

    def option_state(self, name, document=None):
        if name == "lift_rgb" and self.option("mode") == "alpha_to_grey":
            return OptionState(False, self.option(name), "Only used in Luma to Alpha.")
        return super().option_state(name, document)

    def dialog_option_visible(self, name, values, document):
        if name == "lift_rgb":
            return values.get("mode", _DEFAULT_MODE) == _DEFAULT_MODE
        return None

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
            description="Luma / Alpha", before_write=commit.before_write,
        )


__all__ = ["LumaAlphaOperation", "alpha_from_layer_kernel"]
