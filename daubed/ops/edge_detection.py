"""Detect edges in premultiplied brightness, colour channels, or alpha.

The cascade extends the original source with CLAMP once, then computes valid
blur, gradient and peak-comparison regions, each one pixel smaller per side.
Thin compares the undirected gradient before projecting it onto the requested
angle. Its asymmetric tie rule keeps one side of a flat-topped ridge, with the
same side chosen regardless of contrast polarity. Thresholding precedes the
per-channel max filter, so only surviving edges can grow.

The kernel uses integer numerators held in float64 through the stencils.
Delaying their division keeps equal-luma samples and equal gradient components
exact, including around partial alpha. The operation runs this work per tile;
indexed tiles gather only the requested source channels from a small LUT, and
paint the chosen index without mapping it back from a colour.
"""

from __future__ import annotations

import math

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.options import ChoiceOption, ColourOption, IndexOption, IntOption, OptionState
from daubed.core.palette import Palette
from daubed.core.stamp import composite_over
from daubed.ops.base import CATEGORY_EDGES, MENU_EFFECTS, Operation
from daubed.ops.kernel import (
    EdgeBehaviour,
    Kernel,
    apply_kernel,
    kernel_preview,
    read_window,
    tiled,
    unplaced,
)
from daubed.ops.morphology import dilate_values

TILE = 256
_EDGE = EdgeBehaviour.CLAMP
_INDEXED_OUTPUT = "Indexed images paint edges with the chosen palette index."
_SCHEMA = (
    ChoiceOption(
        name="operator", label="Operator", default="sobel",
        choices=(("sobel", "Sobel"), ("prewitt", "Prewitt"), ("scharr", "Scharr"),
                 ("laplacian", "Laplacian"), ("thin", "Thin (Canny-style)")),
        tip=("Choose how to measure changes between neighbours. Thin smooths first and "
             "keeps local gradient peaks, without tracing weak connected edges."),
    ),
    ChoiceOption(
        name="source", label="Source", default="luma",
        choices=(("luma", "Brightness"), ("rgb", "Colour channels"), ("alpha", "Alpha")),
        tip=("Brightness measures Rec.601 luma; Colour channels also sees equal-brightness "
             "hue changes. Both weight colour by alpha. Alpha ignores colour entirely."),
    ),
    ChoiceOption(
        name="direction", label="Direction", default="all",
        choices=(("all", "All"), ("angle", "One angle")),
        tip="Measure changes in every direction or across one angle. Laplacian always uses All.",
    ),
    IntOption(
        name="angle", label="Angle", minimum=0, maximum=179, default=0, suffix=" deg",
        tip=("Direction across an edge when One angle is chosen: 0 detects vertical lines, "
             "90 detects horizontal lines, increasing clockwise on screen."),
        slider=True,
    ),
    IntOption(
        name="threshold", label="Threshold", minimum=0, maximum=100, default=15, suffix=" %",
        tip="Keep nonzero responses at or above this percentage of a full-scale step.",
        slider=True,
    ),
    IntOption(
        name="grow", label="Grow by", minimum=0, maximum=8, default=0, suffix=" px",
        tip="Add this many pixels on each side of detected edges, using a square neighbourhood.",
        slider=True,
    ),
    ChoiceOption(
        name="rgba_output", label="Output", default="magnitude",
        choices=(("magnitude", "Grey magnitude"), ("transparent", "Coloured edges on transparent"),
                 ("ink", "Ink over original"), ("inverted", "Dark lines on light")),
        tip=("Choose the truecolour result. Indexed images instead use Edge index. "
             "When replayed, the target document uses its own kind's output settings."),
    ),
    ColourOption(
        name="ink_colour", label="Ink colour", default=(0, 0, 0, 255),
        tip="The RGBA colour painted over detected edges when Ink over original is chosen.",
    ),
    IndexOption(
        name="edge_index", label="Edge index", minimum=0, maximum=255, default=0,
        tip=("The exact index painted on indexed images. Choosing a transparent entry "
             "erases the detected pixels; choosing a partially transparent one retains its alpha."),
    ),
)

_GRADIENTS = {
    "sobel": ((1, 2, 1), 4),
    "prewitt": ((1, 1, 1), 3),
    "scharr": ((3, 10, 3), 16),
    "thin": ((1, 2, 1), 3 * 16),  # Compensate the peak and the unnormalised blur.
}
_SOURCE_SCALE = {"luma": 255000, "rgb": 255, "alpha": 1}
_HALF_BIN_TAN = math.tan(math.pi / 8)


def resolve_edge_index(value: int, palette: Palette | None) -> int:
    """Clamp a stored or draft edge index without changing that setting."""
    return max(0, min(len(palette) - 1 if palette is not None else 255, int(value)))


def _source_values(rgba: np.ndarray, source: str) -> np.ndarray:
    """One or three channel numerators, in `_SOURCE_SCALE` units per byte."""
    alpha = rgba[..., 3:4]
    if source == "alpha":
        return alpha.astype(np.float64)
    if source == "rgb":
        return np.multiply(rgba[..., :3], alpha, dtype=np.float64)
    r, g, b = np.moveaxis(rgba[..., :3], -1, 0)
    luma = 299 * r.astype(np.float64) + 587 * g.astype(np.float64) + 114 * b.astype(np.float64)
    return luma[..., None] * alpha


def _smooth(field: np.ndarray) -> np.ndarray:
    """Valid separable binomial smoothing, scaled by 16 until normalisation."""
    across = field[:, :-2] + 2 * field[:, 1:-1] + field[:, 2:]
    return across[:-2] + 2 * across[1:-1] + across[2:]


def _gradient(field: np.ndarray, weights: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    outer, middle, _ = weights
    dx = field[:, 2:] - field[:, :-2]
    dy = field[2:] - field[:-2]
    gx = outer * (dx[:-2] + dx[2:]) + middle * dx[1:-1]
    gy = outer * (dy[:, :-2] + dy[:, 2:]) + middle * dy[:, 1:-1]
    return gx, gy


def _normal_axis(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Bins 0..3 at 0, 45, 90 and 135 degrees, halfway ties going clockwise."""
    x, y = np.abs(gx), np.abs(gy)
    shallow, steep = x * _HALF_BIN_TAN, y * _HALF_BIN_TAN
    same_sign = (gx < 0) == (gy < 0)
    return np.where(
        same_sign,
        np.where(y < shallow, 0, np.where(x <= steep, 2, 1)),
        np.where(y <= shallow, 0, np.where(x < steep, 2, 3)),
    )


def _thin_peaks(gx: np.ndarray, gy: np.ndarray, magnitude: np.ndarray) -> np.ndarray:
    axes = _normal_axis(gx[1:-1, 1:-1], gy[1:-1, 1:-1])
    h, w = axes.shape[:2]
    centre = magnitude[1:-1, 1:-1]
    keep = np.zeros(axes.shape, dtype=bool)
    for axis, (dy, dx) in enumerate(((0, 1), (1, 1), (1, 0), (-1, 1))):
        forward = magnitude[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        backward = magnitude[1 - dy : 1 - dy + h, 1 - dx : 1 - dx + w]
        keep |= (axes == axis) & (centre > forward) & (centre >= backward)
    return keep  # centre > forward implies centre > 0.


def _responses(field: np.ndarray, operator: str, angle: int | None) -> tuple[np.ndarray, int]:
    """The valid response window and operator scale, before threshold and growth."""
    if operator == "laplacian":
        centre = field[1:-1, 1:-1]
        delta = ((field[:-2, 1:-1] - centre) + (field[2:, 1:-1] - centre)
                 + (field[1:-1, :-2] - centre) + (field[1:-1, 2:] - centre))
        return np.abs(delta), 4

    weights, scale = _GRADIENTS[operator]
    thin = operator == "thin"
    gx, gy = _gradient(_smooth(field) if thin else field, weights)
    magnitude = np.hypot(gx, gy) if thin or angle is None else None
    if angle is None:
        response = magnitude
    elif angle == 0:
        response = np.abs(gx)
    elif angle == 90:
        response = np.abs(gy)
    elif angle in (45, 135):
        # Cancel perpendicular gradients before scaling, even at threshold zero.
        diagonal = gx + gy if angle == 45 else gy - gx
        response = np.abs(diagonal) * math.sqrt(0.5)
    else:
        radians = math.radians(angle)
        response = np.abs(gx * math.cos(radians) + gy * math.sin(radians))
    if thin:
        response = np.where(_thin_peaks(gx, gy, magnitude), response[1:-1, 1:-1], 0)
    return response, scale


def _strongest(response: np.ndarray) -> np.ndarray:
    return response[..., 0] if response.shape[2] == 1 else response.max(axis=2)


def _round_u8(values: np.ndarray) -> np.ndarray:
    return np.floor(values + 0.5).astype(np.uint8)


def _paint_rgba(window, response, strongest, byte_scale, output, ink_colour):
    if output == "ink":
        return composite_over(window, ink_colour, strongest > 0)

    level = _round_u8(strongest / byte_scale)
    if output == "transparent":
        rgb = np.divide(
            255 * response, strongest[..., None], out=np.zeros_like(response),
            where=level[..., None] != 0,
        )
        out = np.empty_like(window)
        out[..., :3] = _round_u8(rgb)
        out[..., 3] = level
        return out

    out = window.copy()
    grey = 255 - level if output == "inverted" else level
    np.copyto(out[..., :3], grey[..., None], where=window[..., 3:4] != 0)
    return out


def _reach(operator: str, grow: int) -> int:
    return (3 if operator == "thin" else 1) + grow


def edge_detection_kernel(
    *, operator: str, source: str, direction: str, angle: int, threshold: int, grow: int,
    rgba_output: str, ink_colour: tuple[int, int, int, int], edge_index: int,
    palette: Palette | None = None,
) -> Kernel:
    """Build a position-blind detector for RGBA or `(h, w, 1)` index windows.

    Options are already resolved, including the palette bound on `edge_index`.
    A direct call supplies the same clamped halo the tiled seam would provide.
    """
    radius = _reach(operator, grow)
    projection = angle if direction == "angle" else None
    lut = None
    if palette is not None:
        entries = _source_values(palette.entries, source)
        # Match the palette's zero-alpha padding for an out-of-table byte.
        lut = np.zeros((256, entries.shape[-1]), dtype=entries.dtype)
        lut[:len(palette)] = entries

    def detect(window: np.ndarray) -> np.ndarray:
        h, w = window.shape[:2]
        padded = read_window(window, Rect(-radius, -radius, w + 2 * radius, h + 2 * radius), _EDGE)
        field = _source_values(padded, source) if lut is None else lut[padded[..., 0]]
        response, scale = _responses(field, operator, projection)
        byte_scale = scale * _SOURCE_SCALE[source]
        full_scale = 255 * byte_scale
        np.minimum(response, full_scale, out=response)
        if threshold:
            response[_strongest(response) < threshold * full_scale / 100] = 0
        if grow:
            size = 2 * grow + 1
            # Ignore the clamped intermediate fringe: its maxima cannot reach this inset.
            response = dilate_values(response, width=size, height=size)[grow:-grow, grow:-grow]
        strongest = _strongest(response)
        if lut is not None:
            out = window.copy()
            out[strongest > 0, 0] = edge_index
            return out
        return _paint_rgba(window, response, strongest, byte_scale, rgba_output, ink_colour)

    return detect


class EdgeDetectionOperation(Operation):
    name = "edge_detection"
    title = "Edge Detection..."
    menu = MENU_EFFECTS
    category = CATEGORY_EDGES
    icon = "effect-edge-detection"
    dialog = "edge_detection"
    presets = True
    help_page = "09-changing-the-whole-image"
    status_tip = (
        "Turn colour boundaries or a silhouette into line art, or paint them with a palette index."
    )

    def options_schema(self):
        return _SCHEMA

    def option_state(self, name: str, document=None) -> OptionState:
        state = super().option_state(name, document)
        if document is None:
            return state
        palette = document.palette
        if name == "edge_index":
            if palette is None:
                return OptionState(False, state.value, "Edge index is only used on indexed images.")
            return OptionState(True, resolve_edge_index(state.value, palette))
        if palette is not None and name in ("rgba_output", "ink_colour"):
            return OptionState(False, state.value, _INDEXED_OUTPUT)
        return state

    def _kernel(self, values, document):
        """Resolve the schema and the target's palette once for preview or apply."""
        settings = {
            opt.name: opt.clamp(values.get(opt.name, opt.default)) for opt in self.options_schema()
        }
        palette = document.palette
        settings["edge_index"] = resolve_edge_index(settings["edge_index"], palette)
        radius = _reach(settings["operator"], settings["grow"])
        kernel = edge_detection_kernel(**settings, palette=palette)
        return tiled(unplaced(kernel), radius=radius, edge=_EDGE, tile=TILE), radius

    def preview_window(self, values, document):
        kernel, radius = self._kernel(values, document)
        return kernel_preview(document, kernel, radius=radius, edge=_EDGE)

    def apply(self, document, values) -> bool:
        kernel, radius = self._kernel(values, document)
        return apply_kernel(
            document, kernel, radius=radius, edge=_EDGE, description="Edge Detection"
        )


__all__ = ["EdgeDetectionOperation", "edge_detection_kernel", "resolve_edge_index"]
