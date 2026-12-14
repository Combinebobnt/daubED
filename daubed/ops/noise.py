"""Add Noise: film-grain perturbation of the pixels that are already there.

The distinction from Clouds is the whole design: Clouds *fills* a generated
field over whatever was underneath, this *perturbs* what is underneath. Two
operations, two menu rows, one shared `core/noise.py`.

Like Clouds, it rides `ops/kernel.py`'s windowed seam at radius 0, because
noise is pointwise and everything else the seam provides (write rect
intersected with the selection, the write mask, the no-op guard, `touch()`
before `record_snapshot`, the `(h, w)` to `(h, w, 1)` normalisation) is
exactly what this needs. At radius 0 the read window equals the write rect, so
`edge` is inert and `CLAMP` is passed only because the parameter is required.

**Everything here is a pure function of absolute document coordinates.** The
grain at a pixel depends on where that pixel is on the canvas and on nothing
else, so a tiled render is byte-identical to a serial one and a selected
render equals the matching sub-window of an unselected one. Anchoring to the
window instead would make the grain shift as a selection moves, which reads as
a seam at the selection boundary rather than as an error. It is also why a
preview below 1:1 can draw only the pixels it shows: the kernel is a
`SteppedKernel`, and a sampled pixel gets the grain it gets in the full render.
Active Cells mix that pixel grain with grain from a generated site. Sites
read no source pixels, so this is still a radius-zero kernel. The Off and
zero-cell-amount paths generate only the original pixel grain.

**On an indexed document the noise is confined to a run the user names.** Only
pixels whose index already lies in the inclusive run between the two endpoints
are perturbed, and the result is clamped back into that run: naming both ends
is itself the assertion that they bracket a shade ramp, so no ramp model has
to be inferred from the palette. Pixels outside the run are untouched. If the
run spans the transparent index, jittered pixels can land on it and render as
holes, which is the same recorded choice Clouds makes: quietly stepping over
an index is the pick-a-nearby-colour behaviour this program exists not to do.

**The indexed amplitude is rescaled into run units**, `sigma_idx = sigma8 *
(run_len - 1) / 255`, so one Intensity means the same *proportion* of the
available range on a seven-step run as on a 0..255 channel. The consequence
worth knowing rather than discovering: on a short run the default Intensity of
16 is close to inert, about 0.28 steps of sigma on an eight-entry run, so most
pixels round to no change at all. Indexed work wants Intensity in the 50 to
100 range, and the status tip says so.

**Alpha is never perturbed, and a fully transparent pixel passes straight
through.** Writing colour under an alpha of 0 would plant RGB nobody asked for
into pixels nobody can see, and the sibling Set All Alpha to Max is exactly
what would later reveal it.

The amplitude is daubED's own calibration and is **not** a match for any other
program's Add Noise. The gain and the 1.5 exponent are one calibration
decision, not two knobs: a recalibration moves both together.

The arithmetic is from the author's own Paint.NET plugin, dedicated to the
public domain under CC0-1.0.
"""

from __future__ import annotations

import math

import numpy as np

from daubed.core import noise_cells
from daubed.core.noise import (
    ST_PIXEL,
    clamp_round,
    coverage_mask,
    gauss_grid,
)
from daubed.core.noise_cells import CellNoise
from daubed.core.options import ChoiceOption, IndexOption, IntOption, OptionState
from daubed.core.progress import Progress
from daubed.ops.base import CATEGORY_NOISE, MENU_EFFECTS, Availability, Operation
from daubed.ops.kernel import (
    CommitProgress,
    EdgeBehaviour,
    SteppedKernel,
    apply_kernel,
    kernel_preview,
    tiled,
)

DEFAULT_INTENSITY = 16
INTENSITY_RANGE = (0, 100)
DEFAULT_SATURATION = 0
SATURATION_RANGE = (0, 400)
DEFAULT_COVERAGE = 100
COVERAGE_RANGE = (0, 100)
DEFAULT_SEED = 1
SEED_RANGE = (0, 99999)
DEFAULT_INDEX_A = 0
DEFAULT_INDEX_B = 15

#: Amplitude per unit of Intensity. Gain and the `sqrt` exponent below are one
#: calibration decision settled together, not two independent knobs.
NOISE_GAIN = 0.16

#: What the tile wrap runs at, matching Blur's and Clouds'. Thirteen hash
#: evaluations per truecolour pixel is heavy enough to need it: measured
#: serial at 5000x5000 truecolour, one pass takes 4.45 s and peaks at 3.9 GB,
#: where the same render wrapped takes 1.40 s and peaks at 0.52 GB. Tiled is
#: bit-identical, since every value is a pure function of absolute document
#: coordinates. Indexed is cheaper (one gaussian, not three): 0.43 s at
#: 5000x5000, against 0.23 s truecolour and 0.08 s indexed at 2048x2048.
TILE = 256

INDEX_OPTION_UNAVAILABLE_REASON = (
    "This document is truecolour, so there is no index run to confine the "
    "noise to. Every visible pixel is perturbed instead."
)
SATURATION_OPTION_UNAVAILABLE_REASON = (
    "This document is indexed, and an index has no colour channels to "
    "decorrelate, so the noise is monochrome by construction."
)
CELL_OPTIONS = (
    "cell_amount", "cell_min", "cell_max", "cell_variation", "cell_softness", "cell_stretch",
)
CELL_SIZE_TIP = (
    "Claim diameter before other cells clip it or Stretch reshapes it. "
    "Either order works: the smaller number is the lower bound."
)
FACTORY_KEYS = ("intensity", "saturation", "coverage", "cell_mode", *CELL_OPTIONS)


def grain_sigma(intensity: int) -> float:
    """The grain's standard deviation in 0..255 channel units."""
    return NOISE_GAIN * intensity * math.sqrt(intensity)


def _kernel_for(document, values) -> SteppedKernel:
    """The `SteppedKernel` that perturbs a window.

    A module-level factory rather than a closure inside `apply`, so a test can
    build the same kernel and wrap it in `tiled(...)` itself. Everything it
    computes is a pure function of the absolute document coordinates it is
    handed, which is what makes a tiled render byte-identical to a serial one.
    """
    intensity = int(values.get("intensity", DEFAULT_INTENSITY))
    saturation = int(values.get("saturation", DEFAULT_SATURATION))
    coverage = int(values.get("coverage", DEFAULT_COVERAGE))
    seed = int(values.get("seed", DEFAULT_SEED))
    sigma8 = grain_sigma(intensity)
    sat_f = saturation / 100.0
    palette = document.palette
    cells = CellNoise.from_values(values) if intensity and coverage else None

    if palette is not None:
        top = max(0, len(palette) - 1)
        first = max(0, min(top, int(values.get("index_a", DEFAULT_INDEX_A))))
        second = max(0, min(top, int(values.get("index_b", DEFAULT_INDEX_B))))
        # The run is a set, not a direction: swapping the endpoints names the
        # same run, unlike Clouds' ramp where the order is the gradient.
        low, high = min(first, second), max(first, second)

    def _kernel(window: np.ndarray, rect, step: int = 1) -> np.ndarray:
        xx = np.arange(rect.x, rect.x + rect.w, step, dtype=np.int64)[None, :]
        yy = np.arange(rect.y, rect.y + rect.h, step, dtype=np.int64)[:, None]
        gated = coverage_mask(xx, yy, seed, coverage)

        if palette is not None:
            indices = window[:, :, 0].astype(np.int64)
            run_length = high - low + 1
            sigma_idx = sigma8 * (run_length - 1) / 255.0
            deviation = gauss_grid(xx, yy, seed, ST_PIXEL | 0x00)
            if cells is not None:
                deviation, = cells.mix(xx, yy, seed, [deviation])
            jittered = np.clip(
                np.rint(indices + deviation * sigma_idx), float(low), float(high)
            )
            in_run = (indices >= low) & (indices <= high)
            out = np.where(gated & in_run, jittered, indices)
            return out.astype(np.uint8)[:, :, None]

        rgb = window[:, :, :3].astype(np.float64)
        alpha = window[:, :, 3]
        draws = [gauss_grid(xx, yy, seed, ST_PIXEL | (channel << 4)) for channel in range(3)]
        if cells is not None:
            draws = cells.mix(xx, yy, seed, draws)
        mean = (draws[0] + draws[1] + draws[2]) / 3.0
        # Variance is deliberately not renormalised across `sat_f`: at 0 the
        # three channels move together and the grain is pure luma, at 1 they
        # are independent, and the amplitude difference between those is the
        # visible point of the control.
        deviations = np.stack([mean + (draw - mean) * sat_f for draw in draws], axis=2)

        perturbed = clamp_round(rgb + deviations * sigma8)
        # `kernel_window` blends these clamped bytes through feather coverage.
        # The plugin instead scales the deviation before rounding and clipping.
        write = gated & (alpha != 0)
        out = np.empty_like(window)
        out[:, :, :3] = np.where(write[:, :, None], perturbed, window[:, :, :3])
        out[:, :, 3] = alpha
        return out

    return _kernel


class AddNoiseOperation(Operation):
    name = "noise"
    title = "Add Noise..."
    help_page = "03-indexed-images-and-palettes"
    menu = MENU_EFFECTS
    category = CATEGORY_NOISE
    icon = "effect-noise"
    presets = True
    long_running = True
    pointwise_window = True
    factory_presets = tuple(
        (key, title, dict(zip(FACTORY_KEYS, settings)))
        for key, title, settings in (
            ("film", "Film grain", (16, 0, 100, "off", 100, 6, 12, 50, 30, 100)),
            ("sensor", "Sensor noise", (24, 120, 100, "off", 100, 6, 12, 50, 30, 100)),
            ("blotchy", "Blotchy grain", (45, 0, 100, "organic", 85, 10, 32, 20, 45, 100)),
            ("tv", "TV grain", (52, 25, 85, "stretched", 80, 3, 10, 30, 20, 25)),
        )
    )
    legacy_preset_defaults = {"cell_mode": "off"}
    dialog_sections = (
        ("Grain", ("coverage", "saturation", "seed", "index_a", "index_b")),
        ("Cells", CELL_OPTIONS),
    )
    dialog_ranges = (("cell_min", "cell_max", "Size range", "px"),)
    status_tip = (
        "Add fine, blotchy or stretched grain. On a truecolour image alpha is "
        "unchanged and fully transparent pixels are left alone. On an indexed image "
        "noise stays in the index run you name, where Intensity 50 to 100 is the useful range."
    )

    def options_schema(self):
        intensity_min, intensity_max = INTENSITY_RANGE
        saturation_min, saturation_max = SATURATION_RANGE
        coverage_min, coverage_max = COVERAGE_RANGE
        seed_min, seed_max = SEED_RANGE
        return (
            IntOption(
                name="intensity",
                label="Intensity",
                minimum=intensity_min,
                maximum=intensity_max,
                default=DEFAULT_INTENSITY,
                tip="How strong the grain is. 0 changes nothing at all.",
                slider=True,
            ),
            IntOption(
                name="saturation",
                label="Colour saturation",
                minimum=saturation_min,
                maximum=saturation_max,
                default=DEFAULT_SATURATION,
                suffix=" %",
                tip="0 is grey grain. Higher values let the channels move apart.",
                slider=True,
            ),
            IntOption(
                name="coverage",
                label="Coverage",
                minimum=coverage_min,
                maximum=coverage_max,
                default=DEFAULT_COVERAGE,
                suffix=" %",
                tip="What fraction of pixels the grain reaches at all.",
                slider=True,
            ),
            IntOption(
                name="seed",
                label="Seed",
                minimum=seed_min,
                maximum=seed_max,
                default=DEFAULT_SEED,
                tip=(
                    "Type an exact Seed to reproduce the same grain."
                    " A new one is picked each time this dialog opens."
                ),
                slider=True,
                randomize_on_open=True,
            ),
            IndexOption(
                name="index_a",
                label="Index A",
                minimum=0,
                maximum=255,
                default=DEFAULT_INDEX_A,
                tip="One end of the palette run the noise is confined to.",
            ),
            IndexOption(
                name="index_b",
                label="Index B",
                minimum=0,
                maximum=255,
                default=DEFAULT_INDEX_B,
                tip="The other end of that run. The order makes no difference.",
            ),
            ChoiceOption(
                "cell_mode",
                "Structure",
                (
                    ("off", "Off"),
                    ("blocks", "Blocks"),
                    ("organic", "Organic"),
                    ("stretched", "Stretched"),
                ),
                noise_cells.DEFAULT_CELL_MODE,
                tip="Off gives fine grain. Blocks, Organic and Stretched group it into patches.",
            ),
            IntOption(
                "cell_amount",
                "Cell amount",
                *noise_cells.CELL_PERCENT_RANGE,
                noise_cells.DEFAULT_CELL_AMOUNT,
                suffix=" %",
                slider=True,
                tip="How strongly cells shape the grain. 0 gives ordinary fine grain.",
            ),
            IntOption(
                "cell_min",
                "First size endpoint",
                *noise_cells.CELL_SIZE_RANGE,
                noise_cells.DEFAULT_CELL_MIN,
                tip=CELL_SIZE_TIP,
            ),
            IntOption(
                "cell_max",
                "Second size endpoint",
                *noise_cells.CELL_SIZE_RANGE,
                noise_cells.DEFAULT_CELL_MAX,
                tip=CELL_SIZE_TIP,
            ),
            IntOption(
                "cell_variation",
                "Within-cell variation",
                *noise_cells.CELL_PERCENT_RANGE,
                noise_cells.DEFAULT_CELL_VARIATION,
                suffix=" %",
                slider=True,
                tip="How much fine grain remains inside a cell. 100 gives only fine grain.",
            ),
            IntOption(
                "cell_softness",
                "Edge softness",
                *noise_cells.CELL_PERCENT_RANGE,
                noise_cells.DEFAULT_CELL_SOFTNESS,
                suffix=" %",
                slider=True,
                tip="Fade cells into fine grain at the rims and where neighbours meet.",
            ),
            IntOption(
                "cell_stretch",
                "Stretch X:Y",
                *noise_cells.CELL_STRETCH_RANGE,
                noise_cells.DEFAULT_CELL_STRETCH,
                suffix=" %",
                slider=True,
                tip="100 is unstretched. Less stretches vertically; more stretches horizontally.",
            ),
        )

    def dialog_section_reason(self, title, values, document):
        if title == "Cells" and values["cell_mode"] == "off":
            return "Choose Blocks, Organic or Stretched under Structure to enable Cells."
        return ""

    def dialog_option_visible(self, name, values, document):
        if name == "cell_stretch":
            return values["cell_mode"] == "stretched"
        if document is not None:
            if name in ("index_a", "index_b"):
                return document.palette is not None
            if name == "saturation":
                return document.palette is None
        return None

    def option_state(self, name: str, document=None) -> OptionState:
        """Grey whichever control the open document cannot give a meaning to.

        Same shape as `ops/outline.py`'s override: check only the names this
        operation cares about, return the effective value rather than the
        stored one, and defer to the base behaviour otherwise, including when
        `document` is `None`.
        """
        if name in ("index_a", "index_b") and document is not None and document.palette is None:
            return OptionState(False, self.option(name), reason=INDEX_OPTION_UNAVAILABLE_REASON)
        if name == "saturation" and document is not None and document.palette is not None:
            return OptionState(
                False, self.option(name), reason=SATURATION_OPTION_UNAVAILABLE_REASON
            )
        return super().option_state(name, document)

    def availability(self, document) -> Availability:
        # A pixel edit a selection genuinely narrows, exactly like Outline,
        # Morphology and Clouds: this must not call refuse_indexed_selection,
        # which answers the different question of a whole-palette edit.
        # Writing a value already present in the palette is not requantisation.
        return Availability(True)

    def _kernel(self, values, document, *, progress=None):
        """`(kernel, radius, edge)` for the seam: the one builder both `apply`
        and the preview run. Radius 0, since grain reads no neighbours."""
        kernel = tiled(
            _kernel_for(document, values),
            radius=0,
            edge=EdgeBehaviour.CLAMP,
            tile=TILE,
            progress=progress,
        )
        return kernel, 0, EdgeBehaviour.CLAMP

    def preview_window(self, values, document):
        kernel, radius, edge = self._kernel(values, document)
        return kernel_preview(document, kernel, radius=radius, edge=edge)

    def apply(self, document, values, progress: Progress) -> bool:
        if (int(values.get("intensity", DEFAULT_INTENSITY)) == 0
                or int(values.get("coverage", DEFAULT_COVERAGE)) == 0):
            return False
        commit = CommitProgress(progress)
        kernel, radius, edge = self._kernel(values, document, progress=commit)
        return apply_kernel(document, kernel, radius=radius, edge=edge,
                            description="Add Noise", before_write=commit.before_write)


__all__ = ["AddNoiseOperation", "NOISE_GAIN", "grain_sigma"]
