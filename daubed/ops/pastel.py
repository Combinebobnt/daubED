"""Pastel follows local brightness contours with short, grainy strokes.

The gradient and taps both read the original layer, so their radii do not
add. Colour donors clamp to the canvas and contribute by alpha. Procedural
grain instead exists at all document coordinates, including past the canvas
edge: sharing chalk taps makes a streak, while the separate paper field adds
uncorrelated texture. Neither field follows the crop or tile origin.
"""

from __future__ import annotations

import math

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.noise import ST_PASTEL_CHALK, ST_PASTEL_PAPER, clamp_round, hash32_grid, uniform
from daubed.core.options import IntOption
from daubed.ops.base import CATEGORY_STYLIZE, MENU_EFFECTS, Availability, Operation
from daubed.ops.kernel import (
    CommitProgress,
    EdgeBehaviour,
    PlacedKernel,
    apply_kernel,
    kernel_preview,
    read_window,
    tiled,
)

_EDGE = EdgeBehaviour.CLAMP
# Keep the per-worker gradient, taper and hash scratch small.
TILE = 128
_DIRECTIONS = ((1, 0), (1, 1), (0, 1), (1, -1))
_SCHEMA = (
    IntOption(name="radius", label="Stroke radius", minimum=2, maximum=12, default=4,
              suffix=" px", slider=True,
              tip="How far to sample along each side of a stroke, in image pixels (approximately "
                  "on diagonals)."),
    IntOption(name="strength", label="Strength", minimum=0, maximum=100, default=75,
              suffix=" %", slider=True,
              tip="How much Pastel, including grain, replaces the original. 0 changes nothing."),
    IntOption(name="grain", label="Grain", minimum=0, maximum=100, default=50,
              suffix=" %", slider=True,
              tip="How strong the chalk and paper textures are. 0 keeps the wash and strokes "
                  "without grain."),
    IntOption(name="seed", label="Seed", minimum=0, maximum=99999, default=1,
              slider=True, randomize_on_open=True,
              tip="Changes grain only. Enter the same number to repeat it. "
                  "A new one is picked each time this dialog opens."),
)
INDEXED_UNAVAILABLE_REASON = (
    "This document is indexed: Pastel creates colours between palette entries. "
    "Use Image > Convert to Truecolour first."
)


def _taps(radius: int, dx: int, dy: int) -> tuple[tuple[int, int], ...]:
    # Deduplicate digital diagonals: at radius 2 both distances land a pixel away.
    scale = math.hypot(dx, dy)
    half = radius // 2
    distances = dict.fromkeys(round(d / scale) for d in (0, -half, half, -radius, radius))
    return tuple((d * dx, d * dy) for d in distances)


def pastel_kernel(radius: int, strength: int, grain: int, seed: int) -> PlacedKernel:
    """Build a clamped, document-placed RGBA kernel. Amounts are whole percentages."""
    taps = tuple(_taps(radius, dx, dy) for dx, dy in _DIRECTIONS)

    def paint(window: np.ndarray, rect: Rect) -> np.ndarray:
        out = window.copy()
        visible = window[..., 3] != 0
        if strength == 0 or not visible.any():
            return out

        h, w = visible.shape
        pad = radius
        padded = read_window(window, Rect(-pad, -pad, w + 2 * pad, h + 2 * pad), _EDGE).astype(
            np.int32
        )
        alpha = padded[..., 3]
        luma = (299 * padded[..., 0] + 587 * padded[..., 1] + 114 * padded[..., 2] + 500) // 1000

        def stencil(field, x, y):
            return field[pad + y:pad + y + h, pad + x:pad + x + w]

        centre = stencil(luma, 0, 0)

        def contrast(x, y):
            return stencil(alpha, x, y) * (stencil(luma, x, y) - centre)

        gx = (contrast(1, 0) - contrast(-1, 0)).astype(np.int64)
        gy = (contrast(0, 1) - contrast(0, -1)).astype(np.int64)
        # A common factor of two normalizes diagonal vs. cardinal squared dots.
        score = (2 * gx**2, (gx + gy)**2, 2 * gy**2, (gx - gy)**2)
        direction = np.argmin(score, axis=0)
        direction[(gx == 0) & (gy == 0)] = 1

        padded[..., :3] *= alpha[..., None]
        donors = padded.reshape(-1, 4)
        pitch = padded.shape[1]
        if grain:
            xs = np.arange(rect.x - pad, rect.x + w + pad)[None, :]
            ys = np.arange(rect.y - pad, rect.y + h + pad)[:, None]
            chalk = uniform(hash32_grid(xs, ys, seed, ST_PASTEL_CHALK)).ravel()
            paper = uniform(
                hash32_grid(xs[:, pad : pad + w], ys[pad : pad + h], seed, ST_PASTEL_PAPER)
            ).ravel()

        dest = out.reshape(-1, 4)
        for d, offsets in enumerate(taps):
            idx = np.flatnonzero(visible & (direction == d))
            if not idx.size:
                continue
            row, col = np.divmod(idx, w)
            source = (row + pad) * pitch + col + pad
            totals = donors[source]
            if grain:
                texture = chalk[source]
            for dx, dy in offsets[1:]:
                tap = source + dy * pitch + dx
                totals += donors[tap]
                if grain:
                    texture += chalk[tap]

            weight = totals[:, 3:4]
            denominator = 20 * weight * 100
            # Wash is (17 * stroke + 705) / 20; keep the untextured blend exact at ties.
            numerator = (100 - strength) * (20 * weight) * dest[idx, :3]
            numerator += strength * (17 * totals[:, :3] + 705 * weight)
            if grain:
                noise = 32 * (2 * texture / len(offsets) - 1) + 16 * (2 * paper[idx] - 1)
                numerator = numerator + (noise[:, None] * (strength * grain / 10000) * denominator)
            dest[idx, :3] = clamp_round(numerator / denominator)
        return out

    return paint


class PastelOperation(Operation):
    name = "pastel"
    title = "Pastel..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_STYLIZE
    icon = "effect-pastel"
    long_running = True
    presets = True
    status_tip = "Follow brightness contours with short strokes, a chalk wash and repeatable grain."

    def options_schema(self):
        return _SCHEMA

    def availability(self, document) -> Availability:
        if document.palette is not None:
            return Availability(False, INDEXED_UNAVAILABLE_REASON)
        return Availability(True)

    def _kernel(self, values, document, progress=None):
        if document.palette is not None:
            return None
        radius, strength, grain, seed = (
            opt.clamp(values.get(opt.name, opt.default)) for opt in _SCHEMA
        )
        kernel = pastel_kernel(radius, strength, grain, seed)
        if strength == 0:
            return kernel, 0
        return tiled(kernel, radius=radius, edge=_EDGE, tile=TILE, progress=progress), radius

    def preview_window(self, values, document):
        built = self._kernel(values, document)
        if built is None:
            return None
        kernel, radius = built
        return kernel_preview(document, kernel, radius=radius, edge=_EDGE)

    def apply(self, document, values, progress) -> bool:
        checkpoint = CommitProgress(progress)
        built = self._kernel(values, document, checkpoint)
        if built is None or built[1] == 0:
            return False
        kernel, radius = built
        return apply_kernel(
            document, kernel, radius=radius, edge=_EDGE, description="Pastel",
            before_write=checkpoint.before_write,
        )


PASTEL = PastelOperation()

__all__ = ["PASTEL", "PastelOperation", "pastel_kernel"]
