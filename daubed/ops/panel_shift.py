"""Integer canvas-period shifts, with no resampling or palette lookup.

The full-source Gather seam stages selected destinations without narrowing the
donor layer. Preview tiles (even at reduced zoom) read the same original bytes
as Apply. Slices builds a one-dimensional, seed-stable band map from the
canvas origin; neither a selection nor a viewport changes the pattern.
"""

import numpy as np

from daubed.core.options import ChoiceOption, IntOption, OptionState
from daubed.core.progress import Progress
from daubed.ops.base import CATEGORY_DISTORT, MENU_EFFECTS, Availability, Operation
from daubed.ops.warp import Gather, apply_warp, warp_preview

_TILE = 256
_DIRECTIONS = (("horizontal", "Horizontal"), ("vertical", "Vertical"))
_MODE = ChoiceOption(
    "mode",
    "Mode",
    (("wrap", "Wrap"), ("slices", "Slices")),
    "wrap",
    tip="Wrap moves the layer as one piece. Slices shifts adjoining bands independently.",
)
_BANDS = ChoiceOption("bands", "Bands", _DIRECTIONS, "horizontal",
                      tip="Horizontal bands slide left or right; vertical bands slide up or down.")
_THICKNESS = IntOption(
    "max_thickness",
    "Max Band Thickness",
    1,
    256,
    12,
    suffix=" px",
    slider=True,
    tip="The largest thickness a band can have. The last band ends at the canvas edge.",
)
_SHIFT = IntOption(
    "max_shift",
    "Max Shift",
    0,
    4096,
    8,
    suffix=" px",
    slider=True,
    tip="The farthest each band can move in either direction. 0 leaves every band in place.",
)
_SEED = IntOption("seed", "Seed", 0, 99999, 1, slider=True, randomize_on_open=True,
                  tip="The same seed gives the same bands and shifts at the same settings. "
                      "A new one is picked each time this dialog opens.")
_DIRECTION = ChoiceOption("direction", "Direction", _DIRECTIONS, "horizontal",
                          tip="Which axis all three colour channels move along.")
_SCANLINES = IntOption(
    "scanlines",
    "Scanlines",
    0,
    100,
    0,
    suffix=" %",
    slider=True,
    tip="Darken every other canvas row, even with zero channel shifts. 0 turns scanlines off.",
)
_INDEXED_REASON = ("RGB Split requires a truecolour layer: combining channels can create colours "
                   "that are not in the palette. Use Image > Convert to Truecolour first.")


def _offset(name, label, tip):
    return IntOption(name, label, -99999, 99999, 0, suffix=" px", tip=tip)


def _coords(rect, step):
    return np.arange(rect.y, rect.bottom, step), np.arange(rect.x, rect.right, step)


def _donor(positions, shift, period):
    return (positions - shift) % period


def _band_shifts(length, thickness, shift, seed):
    rng = np.random.PCG64(seed)
    result = np.empty(length, dtype=np.intp)
    start = 0
    while start < length:
        end = min(length, start + 1 + int(rng.random_raw()) % thickness)
        result[start:end] = int(rng.random_raw()) % (2 * shift + 1) - shift
        start = end
    return result


class _CanvasShift(Operation):
    menu = MENU_EFFECTS
    category = CATEGORY_DISTORT
    help_page = "09-changing-the-whole-image"
    long_running = True
    pointwise_window = True
    presets = True

    def _gather(self, values, document):
        settings = {option.name: option.clamp(values.get(option.name, option.default))
                    for option in self.options_schema()}
        return Gather(
            self._renderer(settings, document.size), tile_samples=_TILE, tile_pixels=_TILE
        )

    def preview_window(self, values, document):
        if not self.availability(document).enabled:
            return None
        return warp_preview(document, self._gather(values, document))

    def apply(self, document, values, progress: Progress) -> bool:
        if not self.availability(document).enabled:
            return False
        return apply_warp(document, self._gather(values, document), progress=progress,
                          description=self.title.removesuffix("..."))


class PanelShiftOperation(_CanvasShift):
    name = "panel_shift"
    title = "Panel Shift..."
    icon = "effect-panel-shift"
    status_tip = "Wrap pixels around the canvas edges, as one piece or in seeded bands."

    def options_schema(self):
        return (
            _MODE,
            _offset("dx", "Horizontal offset", "Positive moves right, negative moves left."),
            _offset("dy", "Vertical offset", "Positive moves down, negative moves up."),
            _BANDS, _THICKNESS, _SHIFT, _SEED,
        )

    def option_state(self, name, document=None):
        value = self.option(name)
        slices = self.option("mode") == "slices"
        if slices and name in ("dx", "dy"):
            return OptionState(False, value, "Only used in Wrap mode.")
        if not slices and name in ("bands", "max_thickness", "max_shift", "seed"):
            return OptionState(False, value, "Only used in Slices mode.")
        return OptionState(True, value)

    @staticmethod
    def _renderer(values, size):
        if values["mode"] == "wrap":
            dx, dy = values["dx"] % size.w, values["dy"] % size.h
            if not (dx or dy):
                return None

            def wrap(source, rect, step):
                y, x = _coords(rect, step)
                return source[_donor(y, dy, size.h)[:, None], _donor(x, dx, size.w)]

            return wrap

        horizontal = values["bands"] == "horizontal"
        length, period = (size.h, size.w) if horizontal else (size.w, size.h)
        if not values["max_shift"] or period == 1:
            return None
        shifts = _band_shifts(length, values["max_thickness"], values["max_shift"], values["seed"])

        def slices(source, rect, step):
            y, x = _coords(rect, step)
            if horizontal:
                return source[y[:, None], _donor(x, shifts[y, None], period)]
            return source[_donor(y[:, None], shifts[x], period), x]

        return slices


class RgbSplitOperation(_CanvasShift):
    name = "rgb_split"
    title = "RGB Split..."
    icon = "effect-rgb-split"
    status_tip = (
        "Wrap red, green and blue separately, with optional scanlines and unchanged alpha. "
        "Truecolour only."
    )

    def options_schema(self):
        return (
            _DIRECTION,
            *(_offset(f"{colour.lower()}_shift", f"{colour} Shift",
                      f"Move {colour.lower()} only. Positive moves right or down; negative moves "
                      "the other way.")
              for colour in ("Red", "Green", "Blue")),
            _SCANLINES,
        )

    def availability(self, document):
        if document.palette is not None:
            return Availability(False, _INDEXED_REASON)
        return Availability(True)

    @staticmethod
    def _renderer(values, size):
        horizontal = values["direction"] == "horizontal"
        period = size.w if horizontal else size.h
        shifts = tuple(values[key] % period for key in ("red_shift", "green_shift", "blue_shift"))
        strength = values["scanlines"]
        if not (any(shifts) or strength):
            return None

        def split(source, rect, step):
            y, x = _coords(rect, step)
            out = source[rect.y:rect.bottom:step, rect.x:rect.right:step].copy()
            visible = out[..., 3] != 0
            for channel, shift in enumerate(shifts):
                if shift:
                    yy = y if horizontal else _donor(y, shift, period)
                    xx = _donor(x, shift, period) if horizontal else x
                    donors = (yy[:, None], xx)
                    np.copyto(out[..., channel], source[donors + (channel,)],
                              where=visible & (source[donors + (3,)] != 0))
            if strength:
                scan = visible & ((y % 2) != 0)[:, None]
                rgb = out[..., :3][scan].astype(np.uint16)
                out[..., :3][scan] = (rgb * (100 - strength) + 50) // 100
            return out

        return split
