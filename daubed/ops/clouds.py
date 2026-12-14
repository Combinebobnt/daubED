"""Clouds: fill with a seeded fractal noise field between two endpoints.

A generator rather than a filter: it reads no input pixels at all. That still
rides `ops/kernel.py`'s windowed seam, at radius 0, because everything else
the seam does is exactly what a generator needs anyway (write rect intersected
with the selection, the boolean write mask, the no-op guard, `touch()` before
`record_snapshot`, and the `(h, w)` to `(h, w, 1)` normalisation an indexed
layer wants). At radius 0 the read window equals the write rect, so `edge` is
inert: `CLAMP` is passed because the parameter is required, not because
anything reads past an edge.

**Nothing here converts, quantises or invents a colour on an indexed
document.** The user names both endpoints and thereby asserts they bracket a
ramp, so no ramp model has to be inferred from the palette. `Ramp` walks the
inclusive index run between the two, in whichever direction they were named;
`Dither` Bayer-thresholds the field and writes only the two endpoints
themselves. If the named run spans the transparent index, cells landing on it
render as holes: that is the endpoint choice the user made, and silently
stepping over an index would be the pick-a-nearby-colour behaviour this
program exists not to do.

`render` is live on both document kinds. On truecolour, `Dither` writes flat
colour A or colour B per pixel, which is the same 1-bit look the indexed mode
gives.

The Noise basis chooses the pattern and Fractal shapes each octave before
it is summed. Neither changes how the endpoints are painted. Because the
field is anchored to the canvas, a preview below 1:1 can draw only the
pixels it shows. The kernel is a `SteppedKernel`: a sampled pixel gets the
same value as in the full render.
"""

from __future__ import annotations

import numpy as np

from daubed.core.noise import (
    BASIS_CELL_EDGES,
    BASIS_CELLS,
    BASIS_PERLIN,
    BASIS_SIMPLEX,
    BASIS_VALUE,
    FRACTAL_FBM,
    FRACTAL_RIDGED,
    FRACTAL_TURBULENCE,
    cloud_field,
)
from daubed.core.options import (
    BoolOption,
    ChoiceOption,
    ColourOption,
    IndexOption,
    IntOption,
    OptionState,
)
from daubed.core.stamp import stipple_mask
from daubed.ops.base import CATEGORY_RENDER, MENU_EFFECTS, Availability, Operation
from daubed.ops.kernel import EdgeBehaviour, SteppedKernel, apply_kernel, kernel_preview, tiled

DEFAULT_SCALE = 32
SCALE_RANGE = (2, 256)
DEFAULT_ROUGHNESS = 50
ROUGHNESS_RANGE = (0, 100)
DEFAULT_SEED = 1
SEED_RANGE = (0, 99999)
DEFAULT_TILEABLE = False

BASIS_CHOICES = (
    (BASIS_VALUE, "Value"),
    (BASIS_PERLIN, "Perlin"),
    (BASIS_SIMPLEX, "Simplex"),
    (BASIS_CELLS, "Cells"),
    (BASIS_CELL_EDGES, "Cell edges"),
)
FRACTAL_CHOICES = (
    (FRACTAL_FBM, "fBm"),
    (FRACTAL_TURBULENCE, "Turbulence"),
    (FRACTAL_RIDGED, "Ridged"),
)

#: What the tile wrap runs at, matching Blur's. Measured serial on a 5000x5000
#: truecolour canvas at Scale 32 (five octaves): 7.1 s untileable and 5.4 s
#: tileable, against 1.0 s at 2048x2048 and 0.05 s at 512x512. Well past the
#: point where the threaded seam earns its keep, so the kernel is wrapped
#: rather than run serially: the same 5000x5000 render takes 1.07 s wrapped,
#: and peak memory falls from 2.4 GB to 0.59 GB with it. The field is a pure
#: function of absolute document coordinates, so the tiled result is
#: bit-identical to the serial one.
#:
#: Threaded 2048x2048 RGBA apply, Scale 32, Roughness 50, fBm, median of four
#: runs on Ryzen 7950X3D: Value 171 ms, Perlin 217 ms, Simplex 243 ms,
#: Cells 261 ms and Cell edges 283 ms. All are below 2x the Value time.
TILE = 256

RENDER_RAMP = "ramp"
RENDER_DITHER = "dither"
RENDER_CHOICES = ((RENDER_RAMP, "Ramp"), (RENDER_DITHER, "Dither"))
DEFAULT_RENDER = RENDER_RAMP

DEFAULT_INDEX_A = 0
DEFAULT_INDEX_B = 15
DEFAULT_COLOUR_A = (0, 0, 0, 255)
DEFAULT_COLOUR_B = (255, 255, 255, 255)

INDEX_OPTION_UNAVAILABLE_REASON = (
    "This document is truecolour, so it has no palette to take an index "
    "from. The two colour buttons below name the endpoints instead."
)
COLOUR_OPTION_UNAVAILABLE_REASON = (
    "This document is indexed, so a colour would have to be quantised back "
    "to an index. The two index rows above name the endpoints instead."
)


def _ramp_indices(field: np.ndarray, index_a: int, index_b: int) -> np.ndarray:
    """`field` bucketed onto the inclusive index run from `index_a` to
    `index_b`, in that direction: field 0 gives A, field 1 gives B.

    `abs(b - a) + 1` buckets, not `abs(b - a)`: the run is inclusive of both
    ends, so a run from 3 to 5 has three entries to reach, not two.
    """
    steps = abs(index_b - index_a) + 1
    bucket = np.minimum((field * steps).astype(np.int64), steps - 1)
    direction = 1 if index_b >= index_a else -1
    return (index_a + direction * bucket).astype(np.uint8)


def _lerp_colour(field: np.ndarray, colour_a, colour_b) -> np.ndarray:
    """A straight (non-premultiplied) per-channel lerp from A to B, alpha
    included, so "one colour fading to nothing" works by giving endpoint B an
    alpha of 0."""
    start = np.asarray(colour_a, dtype=np.float64)
    end = np.asarray(colour_b, dtype=np.float64)
    ramp = start + (end - start) * field.astype(np.float64)[:, :, None]
    return np.floor(np.clip(ramp, 0.0, 255.0) + 0.5).astype(np.uint8)


def _kernel_for(document, values) -> SteppedKernel:
    """The `SteppedKernel` that renders the field into a window.

    A module-level factory rather than a closure inside `apply` so a test can
    construct the same kernel and wrap it in `tiled(...)` itself, which is
    what the tiling bit-identity control needs to reach.
    """
    scale = int(values.get("scale", DEFAULT_SCALE))
    roughness = int(values.get("roughness", DEFAULT_ROUGHNESS))
    seed = int(values.get("seed", DEFAULT_SEED))
    tileable = bool(values.get("tileable", DEFAULT_TILEABLE))
    basis = str(values.get("basis", BASIS_VALUE))
    fractal = str(values.get("fractal", FRACTAL_FBM))
    render = str(values.get("render", DEFAULT_RENDER))
    size = document.size
    palette = document.palette

    if palette is not None:
        top = max(0, len(palette) - 1)
        index_a = max(0, min(top, int(values.get("index_a", DEFAULT_INDEX_A))))
        index_b = max(0, min(top, int(values.get("index_b", DEFAULT_INDEX_B))))
    else:
        colour_a = values.get("colour_a", DEFAULT_COLOUR_A)
        colour_b = values.get("colour_b", DEFAULT_COLOUR_B)

    def _kernel(window: np.ndarray, rect, step: int = 1) -> np.ndarray:
        field = cloud_field(
            rect,
            size,
            scale=scale,
            roughness=roughness,
            seed=seed,
            tileable=tileable,
            basis=basis,
            fractal=fractal,
            step=step,
        )
        if palette is not None:
            if render == RENDER_DITHER:
                painted = stipple_mask(field, rect.x, rect.y, step=step)
                out = np.where(painted, np.uint8(index_b), np.uint8(index_a))
            else:
                out = _ramp_indices(field, index_a, index_b)
            return out.astype(np.uint8)[:, :, None]
        if render == RENDER_DITHER:
            painted = stipple_mask(field, rect.x, rect.y, step=step)
            return np.where(
                painted[:, :, None],
                np.asarray(colour_b, dtype=np.uint8),
                np.asarray(colour_a, dtype=np.uint8),
            ).astype(np.uint8)
        return _lerp_colour(field, colour_a, colour_b)

    return _kernel


class CloudsOperation(Operation):
    name = "clouds"
    title = "Clouds..."
    help_page = "03-indexed-images-and-palettes"
    menu = MENU_EFFECTS
    category = CATEGORY_RENDER
    icon = "effect-clouds"
    presets = True
    pointwise_window = True
    status_tip = (
        "Fill between two colours with Value, Perlin, Simplex, Cells or Cell edges noise. "
        "Indices stay authoritative and the palette is untouched."
    )

    def options_schema(self):
        scale_min, scale_max = SCALE_RANGE
        rough_min, rough_max = ROUGHNESS_RANGE
        seed_min, seed_max = SEED_RANGE
        return (
            ChoiceOption(
                name="basis",
                label="Noise",
                choices=BASIS_CHOICES,
                default=BASIS_VALUE,
                tip=(
                    "Value is the original soft noise. Perlin and Simplex use gradients "
                    "for smooth clouds. Cells shade around points; Cell edges trace the borders."
                ),
            ),
            ChoiceOption(
                name="fractal",
                label="Fractal",
                choices=FRACTAL_CHOICES,
                default=FRACTAL_FBM,
                tip=(
                    "fBm layers the noise as is. Turbulence folds each octave into veins; "
                    "Ridged brightens those veins into ridges."
                ),
            ),
            IntOption(
                name="scale",
                label="Scale",
                minimum=scale_min,
                maximum=scale_max,
                default=DEFAULT_SCALE,
                suffix=" px",
                tip="The largest feature size. Smaller octaves are derived from it.",
                slider=True,
            ),
            IntOption(
                name="roughness",
                label="Roughness",
                minimum=rough_min,
                maximum=rough_max,
                default=DEFAULT_ROUGHNESS,
                suffix=" %",
                tip="How much each finer octave contributes. 0 is one smooth octave.",
                slider=True,
            ),
            IntOption(
                name="seed",
                label="Seed",
                minimum=seed_min,
                maximum=seed_max,
                default=DEFAULT_SEED,
                tip=(
                    "Which field to generate. Typing a different number is the re-roll."
                    " A new one is picked each time this dialog opens."
                ),
                slider=True,
                randomize_on_open=True,
            ),
            ChoiceOption(
                name="render",
                label="Render",
                choices=RENDER_CHOICES,
                default=DEFAULT_RENDER,
                tip=(
                    "Ramp walks the run between the two endpoints. Dither writes "
                    "only the endpoints themselves, ordered."
                ),
            ),
            BoolOption(
                name="tileable",
                label="Tileable",
                default=DEFAULT_TILEABLE,
                tip=(
                    "Wrap the field at the canvas edge, not at a selection edge. "
                    "Rounding the period nudges the effective Scale. "
                    "Simplex cannot wrap, so it ignores this."
                ),
            ),
            IndexOption(
                name="index_a",
                label="Index A",
                minimum=0,
                maximum=255,
                default=DEFAULT_INDEX_A,
                tip="The palette index the field's low end renders as.",
            ),
            IndexOption(
                name="index_b",
                label="Index B",
                minimum=0,
                maximum=255,
                default=DEFAULT_INDEX_B,
                tip="The palette index the field's high end renders as.",
            ),
            ColourOption(
                name="colour_a",
                label="Colour A",
                default=DEFAULT_COLOUR_A,
                tip="The RGBA colour the field's low end renders as.",
            ),
            ColourOption(
                name="colour_b",
                label="Colour B",
                default=DEFAULT_COLOUR_B,
                tip="The RGBA colour the field's high end renders as.",
            ),
        )

    def option_state(self, name: str, document=None) -> OptionState:
        """Grey whichever endpoint pair does not apply to `document`.

        Mirrors `ops/outline.py`'s override: check only the names this
        operation cares about and defer to the base behaviour otherwise,
        including when `document` is `None`, where neither pair can be said
        to be wrong yet.
        """
        if name in ("index_a", "index_b") and document is not None and document.palette is None:
            return OptionState(False, self.option(name), reason=INDEX_OPTION_UNAVAILABLE_REASON)
        colour_pair = name in ("colour_a", "colour_b")
        if colour_pair and document is not None and document.palette is not None:
            return OptionState(False, self.option(name), reason=COLOUR_OPTION_UNAVAILABLE_REASON)
        return super().option_state(name, document)

    def availability(self, document) -> Availability:
        # A pixel edit a selection genuinely narrows, exactly like Outline and
        # Morphology: this must not call refuse_indexed_selection, which is
        # for whole-palette edits only.
        return Availability(True)

    def _kernel(self, values, document):
        """`(kernel, radius, edge)` for the seam: the one builder both `apply`
        and the preview run. Radius 0: the field is a function of position."""
        kernel = tiled(
            _kernel_for(document, values),
            radius=0,
            edge=EdgeBehaviour.CLAMP,
            tile=TILE,
        )
        return kernel, 0, EdgeBehaviour.CLAMP

    def preview_window(self, values, document):
        kernel, radius, edge = self._kernel(values, document)
        return kernel_preview(document, kernel, radius=radius, edge=edge)

    def apply(self, document, values) -> bool:
        kernel, radius, edge = self._kernel(values, document)
        return apply_kernel(document, kernel, radius=radius, edge=edge, description="Clouds")


__all__ = ["CloudsOperation"]
