"""Scatter Colours: replace a random share of pixels with values drawn from a
weighted pool the user defines.

**Pick, not perturb**, which is the distinction from Add Noise: Add Noise
nudges the value already there, so its output depends on what was
underneath and it cannot put index 4 beside index 200. This picks a value
from the pool outright, so a replaced pixel's new value depends only on its
position, the seed and the pool.

On an indexed document the pool is palette indices and the result is those
indices written as they are, so nothing is requantised. On a truecolour one
the pool is RGB colours. One `PoolOption` holds both lists, and the dialog
shows whichever the open document uses.

Rides `ops/kernel.py`'s windowed seam at radius 0, as Add Noise does, and
**everything is a pure function of absolute document coordinates**: a tiled
render is byte-identical to a serial one, and a selected render equals the
matching sub-window of an unselected one. Anchoring the hash to the window
would make the speckle shift as a selection moves.

**"Transparent" means alpha 0, never "equals the transparent index".** Some
real palettes carry two alpha-0 entries and a document's transparent index
names only the lowest, so the eligibility test reads the palette's alphas,
padded as invisible past the palette's end (which is how an out-of-range
index already displays). With "Onto transparent" off an
alpha-0 pixel is never touched; on, it is. On truecolour a visible pixel
keeps its own alpha and an alpha-0 one that is written gets alpha 255. On
indexed the written index brings its own alpha, so a pool naming an alpha-0
index punches holes, deliberately, since the user named it: the same choice
Clouds makes for a run spanning the transparent index.

**An index entry past the end of the open palette is dropped, not clamped**,
and the remaining weights share the picks between them. Clamping would move
its weight onto the last entry, which on some palettes is the transparent
one. With no entry left the operation records nothing.
"""

from __future__ import annotations

import numpy as np

from daubed.core.noise import coverage_mask, weighted_pick
from daubed.core.options import BoolOption, IntOption, PoolOption
from daubed.ops.base import CATEGORY_NOISE, MENU_EFFECTS, Availability, Operation
from daubed.ops.kernel import EdgeBehaviour, SteppedKernel, apply_kernel, kernel_preview, tiled

DEFAULT_DENSITY = 10
DENSITY_RANGE = (0, 100)
DEFAULT_SEED = 1
SEED_RANGE = (0, 99999)

#: Salt and pepper: black and white on Doom's palette (indices 0 and 4) and
#: on truecolour.
DEFAULT_POOL = {
    "indices": ((0, 1), (4, 1)),
    "colours": (((0, 0, 0), 1), ((255, 255, 255), 1)),
}

#: Matching Add Noise's tile wrap; one hash pair per pixel is lighter than
#: its grain, so this is about memory per tile rather than speed.
TILE = 256


def usable_indices(pool: dict, palette) -> tuple[tuple[int, int], ...]:
    """The pool's index entries that name an entry `palette` has."""
    count = len(palette)
    return tuple((index, weight) for index, weight in pool["indices"] if index < count)


def _kernel_for(document, values) -> SteppedKernel:
    """The `SteppedKernel` that scatters over a window. A module-level
    factory so a test can wrap it in `tiled(...)` itself."""
    pool = values.get("pool", DEFAULT_POOL)
    density = int(values.get("density", DEFAULT_DENSITY))
    seed = int(values.get("seed", DEFAULT_SEED))
    onto_transparent = bool(values.get("onto_transparent", False))
    palette = document.palette

    if palette is not None:
        entries = usable_indices(pool, palette)
        # 256 entries, False past the palette's end.
        visible = palette.opaque_lut
    else:
        entries = pool["colours"]
    pool_values = np.array([value for value, _weight in entries], dtype=np.uint8)
    weights = [weight for _value, weight in entries]

    def _kernel(window: np.ndarray, rect, step: int = 1) -> np.ndarray:
        if not entries:
            return window.copy()
        xx = np.arange(rect.x, rect.x + rect.w, step, dtype=np.int64)[None, :]
        yy = np.arange(rect.y, rect.y + rect.h, step, dtype=np.int64)[:, None]
        gated = coverage_mask(xx, yy, seed, density)
        picked = pool_values[weighted_pick(xx, yy, seed, weights)]

        if palette is not None:
            indices = window[:, :, 0]
            eligible = gated if onto_transparent else gated & visible[indices]
            return np.where(eligible, picked, indices).astype(np.uint8)[:, :, None]

        alpha = window[:, :, 3]
        eligible = gated if onto_transparent else gated & (alpha != 0)
        out = window.copy()
        out[:, :, :3] = np.where(eligible[:, :, None], picked, window[:, :, :3])
        out[:, :, 3] = np.where(eligible & (alpha == 0), 255, alpha)
        return out

    return _kernel


class ScatterColoursOperation(Operation):
    name = "scatter"
    title = "Scatter Colours..."
    help_page = "03-indexed-images-and-palettes"
    menu = MENU_EFFECTS
    category = CATEGORY_NOISE
    icon = "effect-scatter"
    presets = True
    pointwise_window = True
    status_tip = (
        "Replace a random share of pixels with colours picked from a weighted "
        "pool: palette indices on an indexed image, RGB colours on a truecolour one."
    )

    def options_schema(self):
        density_min, density_max = DENSITY_RANGE
        seed_min, seed_max = SEED_RANGE
        return (
            PoolOption(
                name="pool",
                label="Colours",
                default=DEFAULT_POOL,
                tip=(
                    "The colours to scatter, each with a weight: an entry with twice"
                    " the weight is picked about twice as often."
                ),
            ),
            IntOption(
                name="density",
                label="Density",
                minimum=density_min,
                maximum=density_max,
                default=DEFAULT_DENSITY,
                suffix=" %",
                tip="What share of the pixels is replaced. 0 changes nothing.",
                slider=True,
            ),
            IntOption(
                name="seed",
                label="Seed",
                minimum=seed_min,
                maximum=seed_max,
                default=DEFAULT_SEED,
                tip=(
                    "Which scatter to generate. Drag the slider or type an exact number;"
                    " the same number always gives the same scatter."
                    " A new one is picked each time this dialog opens."
                ),
                slider=True,
                randomize_on_open=True,
            ),
            BoolOption(
                name="onto_transparent",
                label="Onto transparent",
                default=False,
                tip=(
                    "Off leaves fully transparent pixels alone. On scatters onto them"
                    " too, making them visible."
                ),
            ),
        )

    def availability(self, document) -> Availability:
        # A pixel edit a selection narrows, like Add Noise; writing indices the
        # palette already has is not requantisation.
        return Availability(True)

    def _kernel(self, values, document):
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
        return apply_kernel(
            document, kernel, radius=radius, edge=edge, description="Scatter Colours"
        )


__all__ = ["DEFAULT_POOL", "ScatterColoursOperation", "usable_indices"]
