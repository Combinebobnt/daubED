"""Normal Map: encode an alpha-weighted height field for GZDoom materials.

Sobel derivatives in image axes (x right, y down) are divided by eight so a
ramp reads height change per pixel. Its outward normal is (-depth * hx,
-depth * hy, 1), with y reversed for green up. Height stays float64 through
the blur so gradual ramps do not turn back into byte steps.

Gaussian and Sobel together read `smoothing + 1` pixels out. Use the same
edge rule in the kernel, tiles and preview/commit halo so a window cut out
of the image renders the same bytes as the whole image.
"""

from __future__ import annotations

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.options import BoolOption, ChoiceOption, IntOption
from daubed.core.palette_ops import luma_values
from daubed.core.progress import Progress
from daubed.ops.base import CATEGORY_TEXTURE, MENU_EFFECTS, Availability, Operation
from daubed.ops.blur import gaussian_weights
from daubed.ops.kernel import (
    CommitProgress,
    EdgeBehaviour,
    Kernel,
    apply_kernel,
    kernel_preview,
    read_window,
    tiled,
    unplaced,
)

_RGB_CHANNELS = {"red": 0, "green": 1, "blue": 2}
INDEXED_UNAVAILABLE_REASON = (
    "This document is indexed: a normal map is truecolour data, not colours "
    "from the palette. Use Image > Convert to Truecolour first, or run "
    "Effects > Texture > Normal Map from the menu, which makes a new image."
)

_SOURCE = ChoiceOption(
    name="source", label="Height from", default="brightness",
    choices=(("brightness", "Brightness"), ("red", "Red"), ("green", "Green"),
             ("blue", "Blue"), ("alpha", "Alpha")),
    tip="Use brightness or one colour channel for height, weighted by opacity. Alpha uses opacity "
        "alone.",
)
_DEPTH = IntOption(
    name="depth", label="Depth", minimum=1, maximum=100, default=8, suffix=" px", slider=True,
    tip="How many pixels a full black-to-white rise stands. At 8 px, relief is visible on a 128 "
        "px texture.",
)
_SMOOTHING = IntOption(
    name="smoothing",
    label="Smoothing",
    minimum=0,
    maximum=20,
    default=0,
    suffix=" px",
    slider=True,
    tip="Blur the heights before finding their slopes, so small specks do not become bumps.",
)
_INVERT = BoolOption(
    name="invert", label="Invert height", default=False,
    tip="Make dark areas high instead of bright ones. With Alpha, make transparent areas high "
        "instead.",
)
_GREEN = ChoiceOption(
    name="green", label="Green channel", default="up",
    choices=(("up", "Up (OpenGL, GZDoom)"), ("down", "Down (DirectX)")),
    tip="Choose which way the green channel points. Use Up for GZDoom.",
)
_WRAP = BoolOption(
    name="wrap", label="Wrap around edges", default=True,
    tip="Read across opposite edges so normals continue across a tiled texture.",
)


def encode_normals(n: np.ndarray) -> np.ndarray:
    """Encode unit XYZ vectors for GZDoom's `(byte - 128) / 127` decode."""
    return np.clip(np.floor(127.0 * n + 128.0 + 0.5), 0, 255).astype(np.uint8)


def _blur_height(field: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Convolve only where the input already has a full halo, without rounding."""
    rows, cols = field.shape
    reach = len(weights) - 1
    wide, high = cols - reach, rows - reach
    horizontal = field[:, :wide] * weights[0]
    scratch = np.empty_like(horizontal)
    for i, weight in enumerate(weights[1:], 1):
        np.multiply(field[:, i : i + wide], weight, out=scratch)
        horizontal += scratch
    blurred = horizontal[:high] * weights[0]
    scratch = scratch[:high]
    for i, weight in enumerate(weights[1:], 1):
        np.multiply(horizontal[i : i + high], weight, out=scratch)
        blurred += scratch
    return blurred


def normal_map_kernel(
    source: str, depth: int, smoothing: int, invert: bool, green: str, edge: EdgeBehaviour,
) -> Kernel:
    """Position-blind RGBA kernel. On a full write the output is opaque."""
    radius = smoothing + 1
    weights = gaussian_weights(smoothing) if smoothing else None
    y_scale = depth / 8.0 if green == "up" else -depth / 8.0

    def _kernel(window: np.ndarray) -> np.ndarray:
        rows, cols = window.shape[:2]
        alpha = window[..., 3].astype(np.float64) / 255.0
        if source == "alpha":
            height = 1.0 - alpha if invert else alpha
        else:
            channel = (luma_values(window[..., :3]) if source == "brightness"
                       else window[..., _RGB_CHANNELS[source]])
            height = channel / 255.0
            if invert:
                height = 1.0 - height
            height *= alpha

        field = read_window(
            height[..., None], Rect(-radius, -radius, cols + 2 * radius, rows + 2 * radius),
            edge,
        )[..., 0]
        if weights is not None:
            field = _blur_height(field, weights)

        # Sobel: the difference across each axis, weighted 1:2:1 on the other.
        dx = field[:, 2:] - field[:, :-2]
        dy = field[2:, :] - field[:-2, :]
        nx = (dx[:-2] + 2.0 * dx[1:-1] + dx[2:]) * (-depth / 8.0)
        ny = (dy[:, :-2] + 2.0 * dy[:, 1:-1] + dy[:, 2:]) * y_scale
        nz = 1.0 / np.sqrt(nx * nx + ny * ny + 1.0)
        out = np.empty_like(window)
        out[..., :3] = encode_normals(np.stack((nx * nz, ny * nz, nz), axis=-1))
        out[..., 3] = 255
        return out

    return _kernel


class NormalMapOperation(Operation):
    name = "normal_map"
    title = "Normal Map..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_TEXTURE
    icon = "effect-normal-map"
    opens_new_image = True
    presets = True
    # At 5000 x 5000, maximum smoothing takes over a second in either path.
    preview_default = False
    long_running = True
    status_tip = (
        "Make a normal map for GZDoom materials from the image's brightness, "
        "as a new truecolour image."
    )

    def options_schema(self):
        return _SOURCE, _DEPTH, _SMOOTHING, _INVERT, _GREEN, _WRAP

    def availability(self, document) -> Availability:
        if document.palette is not None:
            return Availability(False, INDEXED_UNAVAILABLE_REASON)
        return Availability(True)

    def _kernel(self, values, document, *, progress: Progress | None = None):
        if document.palette is not None:
            return None
        source, depth, smoothing, invert, green, wrap = (
            option.clamp(values.get(option.name, option.default))
            for option in self.options_schema()
        )
        radius = smoothing + 1
        edge = EdgeBehaviour.WRAP if wrap else EdgeBehaviour.CLAMP
        kernel = normal_map_kernel(source, depth, smoothing, invert, green, edge)
        placed = tiled(unplaced(kernel), radius=radius, edge=edge, tile=256, progress=progress)
        return placed, radius, edge

    def preview_window(self, values, document):
        built = self._kernel(values, document)
        if built is None:
            return None
        kernel, radius, edge = built
        return kernel_preview(document, kernel, radius=radius, edge=edge)

    def apply(self, document, values, progress: Progress) -> bool:
        commit = CommitProgress(progress)
        built = self._kernel(values, document, progress=commit)
        if built is None:
            return False
        kernel, radius, edge = built
        return apply_kernel(
            document, kernel, radius=radius, edge=edge, description="Normal Map",
            before_write=commit.before_write,
        )
