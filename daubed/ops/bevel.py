"""Light the inward distance band of a layer silhouette or a selection.

The height field is distance from the edge between pixel centres. Its clipped
gradient supplies direction, not strength: a profile shapes the strength
within the chosen width, and depth scales it. One extra pixel of halo lets
the gradient's neighbours see their full distance reach. Canvas validity is
separate from pixel reads, so clamped samples past the canvas are background
even when index 0 is visible. The kernel defines the shape; the shared write
mask clips and blends the candidate once, including feathered coverage.
"""

from __future__ import annotations

import numpy as np

from daubed.core.options import ChoiceOption, ColourOption, IndexOption, IntOption, OptionState
from daubed.core.palette import LUT_SIZE
from daubed.core.progress import Progress
from daubed.ops.base import CATEGORY_STYLIZE, MENU_EFFECTS, Operation
from daubed.ops.distance_field import distance_to_background
from daubed.ops.emboss import relief_offset
from daubed.ops.kernel import EdgeBehaviour, PlacedKernel, apply_kernel, kernel_preview, tiled

TILE = 256
_EDGE = EdgeBehaviour.CLAMP
_RAMP_TIP = (
    "Choose the endpoints of a palette ramp from the Palette panel; save the range "
    "as a preset to reuse it. A number beyond the palette uses its last entry."
)
_SCHEMA = (
    ChoiceOption("source", "Shape from", (("silhouette", "Layer silhouette"),
                                          ("selection", "Selection")), "silhouette",
                 tip="Follow the layer's visible outline, or the selected part of it. "
                     "Selection uses the layer silhouette if nothing is selected."),
    IntOption("width", "Width", 1, 32, 3, suffix=" px", slider=True,
              tip="How many document pixels the bevel reaches inward from the edge."),
    IntOption("depth", "Depth", 0, 100, 75, suffix=" %", slider=True,
              tip="Strength of the lighting. Zero leaves the pixels unchanged."),
    IntOption("angle", "Light from", 0, 359, 225, suffix=" deg", slider=True,
              tip="Where the light comes from: 0 is the right, increasing clockwise on screen."),
    ChoiceOption("profile", "Profile", (("flat", "Flat"), ("round", "Round"),
                                        ("ridge", "Ridge"), ("pillow", "Pillow")), "flat",
                 tip="Flat keeps its strength, Round fades inward, Ridge reverses the inner "
                     "half, and Pillow softens both ends."),
    ColourOption("highlight_colour", "Highlight colour", (255, 255, 255, 255),
                 tip="Tint for sides facing the light. Swatch alpha scales the tint only."),
    ColourOption("shadow_colour", "Shadow colour", (0, 0, 0, 255),
                 tip="Tint for sides facing away. Swatch alpha scales the tint only."),
    IndexOption("shadow_index", "Shadow index", 0, 255, 0, tip=_RAMP_TIP),
    IndexOption("highlight_index", "Highlight index", 0, 255, 0, tip=_RAMP_TIP),
)


def _ramp_luts(alphas, shadow_index, highlight_index):
    """Pack ordered equal-alpha groups, with each index's start, rank and reach.

    The groups together hold at most 256 entries. A source absent from the
    ramp, transparent, or alone in its group has no legal move.
    """
    last = len(alphas) - 1
    start, end = min(shadow_index, last), min(highlight_index, last)
    step = 1 if start <= end else -1
    groups = {}
    for index in range(start, end + step, step):
        alpha = alphas[index]
        if alpha:
            groups.setdefault(alpha, []).append(index)

    # An imported index byte past the palette is transparent and cannot move.
    starts = np.zeros(LUT_SIZE, dtype=np.int16)
    ranks = np.zeros_like(starts)
    reaches = np.zeros_like(starts)
    packed = []
    for group in groups.values():
        if len(group) > 1:
            starts[group] = len(packed)
            ranks[group] = np.arange(len(group))
            reaches[group] = len(group) - 1
            packed.extend(group)
    return starts, ranks, reaches, np.asarray(packed, dtype=np.uint8)


def _bevel_kernel(
    doc_rect, selection, width, depth, angle, profile, highlight_colour, shadow_colour,
    visible, ramp,
) -> PlacedKernel:
    lx, ly = relief_offset(angle, 1)
    depth_fraction = depth / 100.0
    if visible is None:
        tints = tuple(np.asarray(colour, dtype=np.float64)
                      for colour in (shadow_colour, highlight_colour))
    else:
        starts, ranks, reaches, packed = ramp

    def shade(window, rect):
        indices = window[:, :, 0]
        shape = window[:, :, 3] > 0 if visible is None else visible[indices]
        valid = rect.intersect(doc_rect).translated(-rect.x, -rect.y)
        if valid.is_empty:
            return window
        if valid.w != rect.w or valid.h != rect.h:
            shape[:valid.y] = False
            shape[valid.bottom:] = False
            shape[:, :valid.x] = False
            shape[:, valid.right:] = False
        if selection is not None:
            contour = selection.window(rect)
            if contour is not None:
                shape &= contour
        if not shape.any() or shape.all():
            return window

        z = distance_to_background(~shape, width)
        np.subtract(z, 0.5, out=z)
        np.clip(z, 0, width, out=z)

        # All callers crop away the outermost cells of this placed window.
        band = shape[1:-1, 1:-1] & (z[1:-1, 1:-1] < width)
        if visible is not None:
            band &= reaches[indices[1:-1, 1:-1]] > 0
        y, x = np.nonzero(band)
        if not y.size:
            return window
        y += 1
        x += 1
        nx = z[y, x - 1] - z[y, x + 1]
        ny = z[y - 1, x] - z[y + 1, x]
        norm = np.hypot(nx, ny)
        light = np.divide(nx * lx + ny * ly, norm, out=np.zeros_like(norm), where=norm != 0)
        if profile != "flat":
            t = z[y, x] / width
            if profile == "round":
                light *= 1.0 - t
            elif profile == "ridge":
                light *= np.where(t <= 0.5, 1.0, -1.0)
            else:  # pillow
                light *= 4.0 * t * (1.0 - t)
        light *= depth_fraction
        np.clip(light, -1.0, 1.0, out=light)

        result = window.copy()
        if visible is None:
            for tint, side in zip(tints, (light < 0, light > 0)):
                if tint[3] == 0 or not side.any():
                    continue
                rows, cols = y[side], x[side]
                rgb = window[rows, cols, :3].astype(np.float64)
                strength = np.abs(light[side]) * (tint[3] / 255.0)
                mixed = rgb + (tint[:3] - rgb) * strength[:, None]
                result[rows, cols, :3] = np.floor(np.clip(mixed, 0.0, 255.0) + 0.5)
        else:
            source = indices[y, x]
            reach = reaches[source]
            steps = np.floor(np.abs(light) * reach + 0.5).astype(np.int16)
            rank = np.clip(ranks[source] + np.where(light > 0, steps, -steps), 0, reach)
            result[y, x, 0] = packed[starts[source] + rank]
        return result

    return shade


class BevelOperation(Operation):
    name = "bevel"
    title = "Bevel..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_STYLIZE
    icon = "effect-bevel"
    presets = True
    # A wide bevel on a densely cut large layer can take nearly a second.
    long_running = True
    status_tip = "Light an inward band along the layer or selection edge without changing alpha."

    def options_schema(self):
        return _SCHEMA

    def option_state(self, name, document=None):
        state = super().option_state(name, document)
        if document is not None:
            if name in ("shadow_index", "highlight_index") and document.palette is None:
                return OptionState(
                    False, state.value, "Ramp indices are only used on indexed images."
                )
            if name in ("shadow_colour", "highlight_colour") and document.palette is not None:
                return OptionState(
                    False, state.value, "Tint colours are only used on truecolour images."
                )
        return state

    def _kernel(self, values, document, *, progress=None):
        """One builder for preview and apply; an impossible edit needs no halo."""
        settings = {opt.name: opt.clamp(values.get(opt.name, opt.default)) for opt in _SCHEMA}
        if settings["depth"] == 0:
            return None
        palette = document.palette
        ramp = None
        if palette is not None:
            ramp = _ramp_luts(palette.alphas, settings["shadow_index"], settings["highlight_index"])
            if not ramp[-1].size:
                return None
        elif not (settings["highlight_colour"][3] or settings["shadow_colour"][3]):
            return None

        selection = document.selection if settings["source"] == "selection" else None
        width = settings["width"]
        kernel = _bevel_kernel(
            document.rect, selection, width, settings["depth"], settings["angle"],
            settings["profile"], settings["highlight_colour"], settings["shadow_colour"],
            None if palette is None else palette.opaque_lut, ramp,
        )
        radius = width + 1
        return tiled(kernel, radius=radius, edge=_EDGE, tile=TILE, progress=progress), radius, _EDGE

    def preview_window(self, values, document):
        built = self._kernel(values, document)
        if built is None:
            # Keep the Preview checkbox when defaults happen to be a no-op,
            # notably the initial 0 to 0 indexed ramp.
            pixels = document.active_layer.pixels
            return lambda rect: pixels[rect.slices()].copy()
        kernel, radius, edge = built
        return kernel_preview(document, kernel, radius=radius, edge=edge)

    def apply(self, document, values, progress: Progress) -> bool:
        built = self._kernel(values, document, progress=progress)
        if built is None:
            return False
        kernel, radius, edge = built
        return apply_kernel(document, kernel, radius=radius, edge=edge, description="Bevel")
