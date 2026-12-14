"""The Recolour Wizard's regions: which colours of an image each one reaches,
and the recipe (an ordered list of regions, each with its own steps) on disk.

**A region is a colour criterion, never a place.** Whole image, a colour
range (hue, saturation and lightness limits), a run of palette indices, or
everything the other regions leave. Coordinates do not transfer to the next
sprite; a criterion does, which is what makes a recipe repeatable.

**Weights are measured on the starting image**, by whoever runs the recipe,
and never on the result of an earlier region: "reds to blue, then blues to
green" must leave the former reds blue.

**A colour range's reach is Hue / Saturation's own weight function**
(`palette_ops.range_weights`), called here rather than copied, so a region
and a hue range with the same numbers select the same colours.

**The measurement is kept compact and exact.** Hue is float64 because the
weight function reads it that way; chroma and lightness are rebuilt per band
from each pixel's largest and smallest channel, a byte each, with the same
arithmetic the one-shot conversion uses. At 5000x5000 that is about 275 MB
held against 570 MB for three float64 planes, and a criterion change measured
about 0.4 s on four threads.

**Steps are opaque here.** `core/` imports nothing from `ops/`, so a step is
anything with `to_json_ready()`, and `Recipe.from_json_ready` is handed the
parser for one. `ops/recolour_chain.py` binds the macro step parser.

Qt-free, like the rest of `core/`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from daubed.core.bands import run_bands
from daubed.core.palette_ops import (
    ANY_BAND,
    BandBounds,
    HueRangeBounds,
    measure_colours,
    normalised_bounds,
    range_weights,
)

FORMAT = "daubed-recolour-recipe"
VERSION = 1

KIND_WHOLE = "whole_image"
KIND_COLOUR = "colour_range"
KIND_INDICES = "palette_indices"
KIND_REST = "everything_else"

#: Every region kind, in the order the Add menu offers them.
KINDS = (KIND_WHOLE, KIND_COLOUR, KIND_INDICES, KIND_REST)

#: What a region is called until the user names it.
KIND_TITLES = {
    KIND_WHOLE: "Whole image",
    KIND_COLOUR: "Colour range",
    KIND_INDICES: "Palette indices",
    KIND_REST: "Everything else",
}

#: The quick sliders use the same ranges as their adjustments.
QUICK_LIMITS = {
    "hue": (-180, 180),
    "saturation": (-100, 100),
    "lightness": (-100, 100),
    "brightness": (-255, 255),
    "contrast": (-100, 400),
}

#: The widest a hue falloff can be, as `HueRangeBounds` documents.
MAX_HUE_FALLOFF = 180.0

#: The last palette index an indexed image can hold.
MAX_INDEX = 255

#: Pixels per band of a truecolour measurement, so the float64 scratch of one
#: band stays a few MB.
BAND_PIXELS = 1 << 18

_HUE_KEYS = ("hue_start", "hue_end", "hue_falloff_left", "hue_falloff_right")
_BAND_KNOBS = ("low", "high", "falloff_low", "falloff_high")


class RecipeError(ValueError):
    """A recipe, or a file claiming to hold one, is not a shape this build
    can read. Raised at load or construction, never while a recipe runs."""


class RecipeVersionError(RecipeError):
    """A recipe whose `version` this build does not read. `version` is the
    value the data carried, so a caller can word the refusal its own way."""

    def __init__(self, message: str, version: Any):
        super().__init__(message)
        self.version = version


def _clamped(value: float, low: float, high: float) -> float:
    return min(max(float(value), low), high)


def _band(band: BandBounds) -> BandBounds:
    return BandBounds(*(_clamped(getattr(band, knob), 0.0, 100.0) for knob in _BAND_KNOBS))


@dataclass(frozen=True)
class Quick:
    """Hue / Saturation's master amounts, then Brightness / Contrast,
    applied before the region's own steps. An all-zero group is skipped."""

    hue: int = 0
    saturation: int = 0
    lightness: int = 0
    brightness: int = 0
    contrast: int = 0

    def __post_init__(self):
        for knob, (low, high) in QUICK_LIMITS.items():
            object.__setattr__(self, knob, int(round(_clamped(getattr(self, knob), low, high))))

    @property
    def is_zero(self) -> bool:
        return not any(getattr(self, knob) for knob in QUICK_LIMITS)


@dataclass(frozen=True)
class Region:
    """One region: a kind, the criterion that kind reads, the quick sliders
    and the steps run on what it reaches.

    Out-of-range criterion numbers are clamped on construction (a hue taken
    modulo 360), and the fields a kind does not read are reset to their
    defaults, so two regions that select the same colours compare equal.
    `hue=None` on a colour range is any hue.
    """

    kind: str
    name: str = ""
    enabled: bool = True
    hue: HueRangeBounds | None = None
    saturation: BandBounds = ANY_BAND
    lightness: BandBounds = ANY_BAND
    first_index: int = 0
    last_index: int = MAX_INDEX
    quick: Quick = Quick()
    steps: tuple = ()

    def __post_init__(self):
        if self.kind not in KINDS:
            raise RecipeError(f"{self.kind!r} is not a region kind this program has")
        if not isinstance(self.name, str):
            raise RecipeError(f"a region's name must be text, not {self.name!r}")
        if not isinstance(self.enabled, bool):
            raise RecipeError(f"a region's 'enabled' must be true or false, not {self.enabled!r}")
        hue, saturation, lightness = None, ANY_BAND, ANY_BAND
        first, last = 0, MAX_INDEX
        if self.kind == KIND_COLOUR:
            if self.hue is not None:
                hue = normalised_bounds(
                    HueRangeBounds(
                        self.hue.core_start,
                        self.hue.core_end,
                        _clamped(self.hue.falloff_left, 0.0, MAX_HUE_FALLOFF),
                        _clamped(self.hue.falloff_right, 0.0, MAX_HUE_FALLOFF),
                    )
                )
            saturation, lightness = _band(self.saturation), _band(self.lightness)
        elif self.kind == KIND_INDICES:
            first, last = sorted(
                int(round(_clamped(index, 0, MAX_INDEX)))
                for index in (self.first_index, self.last_index)
            )
        for name, value in (
            ("hue", hue),
            ("saturation", saturation),
            ("lightness", lightness),
            ("first_index", first),
            ("last_index", last),
            ("steps", tuple(self.steps)),
        ):
            object.__setattr__(self, name, value)

    @property
    def label(self) -> str:
        """The region's name, or its kind's title while it has none."""
        return self.name.strip() or KIND_TITLES[self.kind]

    @property
    def criterion(self) -> tuple:
        """Everything that decides which colours the region reaches: equal
        criteria give equal weights on the same image."""
        bands = (self.saturation, self.lightness)
        return (self.kind, self.hue, *bands, self.first_index, self.last_index)

    @property
    def is_colour_defined(self) -> bool:
        """Whether the region picks colours out, so Everything else is what
        it leaves. Whole image and Everything else itself do not."""
        return self.kind in (KIND_COLOUR, KIND_INDICES)

    def to_json_ready(self) -> dict:
        data: dict[str, Any] = {"kind": self.kind, "name": self.name, "enabled": self.enabled}
        if self.kind == KIND_COLOUR:
            data["any_hue"] = self.hue is None
            if self.hue is not None:
                data.update(
                    hue_start=_tidy(self.hue.core_start),
                    hue_end=_tidy(self.hue.core_end),
                    hue_falloff_left=_tidy(self.hue.falloff_left),
                    hue_falloff_right=_tidy(self.hue.falloff_right),
                )
            for prefix, band in (("saturation", self.saturation), ("lightness", self.lightness)):
                for knob in _BAND_KNOBS:
                    data[f"{prefix}_{knob}"] = _tidy(getattr(band, knob))
        elif self.kind == KIND_INDICES:
            data.update(first_index=self.first_index, last_index=self.last_index)
        data["quick"] = {knob: getattr(self.quick, knob) for knob in QUICK_LIMITS}
        data["steps"] = [step.to_json_ready() for step in self.steps]
        return data


def _tidy(value: float) -> int | float:
    """A whole number as an int, so a hand-edited file reads `345`, not `345.0`."""
    value = float(value)
    return int(value) if value.is_integer() else value


def _number(data: Mapping, key: str, default: float | None, where: str) -> float:
    """`data[key]` as a finite number, `default` when the key is absent, or
    `RecipeError` naming it. A bool is refused although Python counts it as one."""
    if key not in data:
        if default is None:
            raise RecipeError(f"{where} needs a '{key}' number")
        return default
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RecipeError(f"{where}: '{key}' must be a number, not {value!r}")
    try:
        number = float(value)
    except OverflowError:
        # An integer of hundreds of digits, which JSON reads and a float cannot hold.
        raise RecipeError(f"{where}: '{key}' is too large to be a usable number") from None
    if not math.isfinite(number):
        raise RecipeError(f"{where}: '{key}' is {value!r}, which is not a usable number")
    return number


def _band_from(data: Mapping, prefix: str, where: str) -> BandBounds:
    return BandBounds(
        *(
            _number(data, f"{prefix}_{knob}", float(getattr(ANY_BAND, knob)), where)
            for knob in _BAND_KNOBS
        )
    )


def _region_from(entry: Any, number: int, parse_step: Callable[[Any, int], Any]) -> Region:
    if not isinstance(entry, dict):
        raise RecipeError(f"region {number} is a {type(entry).__name__}, not an object")
    where = f"region {number}"
    kind = entry.get("kind")
    if kind not in KINDS:
        raise RecipeError(f"{where}: {kind!r} is not a region kind this program has")
    fields: dict[str, Any] = {
        "kind": kind,
        "name": entry.get("name", ""),
        "enabled": entry.get("enabled", True),
    }
    if kind == KIND_COLOUR:
        any_hue = entry.get("any_hue", False)
        if not isinstance(any_hue, bool):
            raise RecipeError(f"{where}: 'any_hue' must be true or false, not {any_hue!r}")
        if not any_hue:
            fields["hue"] = HueRangeBounds(
                _number(entry, "hue_start", None, where),
                _number(entry, "hue_end", None, where),
                _number(entry, "hue_falloff_left", 0.0, where),
                _number(entry, "hue_falloff_right", 0.0, where),
            )
        fields["saturation"] = _band_from(entry, "saturation", where)
        fields["lightness"] = _band_from(entry, "lightness", where)
    elif kind == KIND_INDICES:
        fields["first_index"] = _number(entry, "first_index", 0.0, where)
        fields["last_index"] = _number(entry, "last_index", float(MAX_INDEX), where)
    quick = entry.get("quick", {})
    if not isinstance(quick, dict):
        raise RecipeError(f"{where}: 'quick' is a {type(quick).__name__}, not an object")
    fields["quick"] = Quick(*(_number(quick, knob, 0.0, f"{where} quick") for knob in QUICK_LIMITS))
    steps = entry.get("steps", [])
    if not isinstance(steps, list):
        raise RecipeError(f"{where} needs a 'steps' list, not a {type(steps).__name__}")
    try:
        fields["steps"] = tuple(
            parse_step(step, index) for index, step in enumerate(steps, start=1)
        )
        return Region(**fields)
    except RecipeError as exc:
        if str(exc).startswith(where):
            raise
        raise RecipeError(f"{where}: {exc}") from exc
    except ValueError as exc:
        # A step parser's own error type, a `MacroError` in practice.
        raise RecipeError(f"{where}: {exc}") from exc


def valid_name(name: Any) -> bool:
    """Whether `name` can be a recipe's file stem: non-empty text naming a
    file directly inside the recipes directory, never a path out of it."""
    return (
        isinstance(name, str)
        and bool(name.strip())
        and not name.startswith(".")
        and "/" not in name
        and "\\" not in name
        and "\0" not in name
    )


@dataclass(frozen=True)
class Recipe:
    """A named, titled, non-empty list of regions, at most one of them
    Everything else. The name is the file stem, never a field in the file."""

    name: str
    title: str
    regions: tuple[Region, ...]

    def __post_init__(self):
        if not valid_name(self.name):
            raise RecipeError(f"{self.name!r} cannot name a recipe file")
        if not isinstance(self.title, str) or not self.title.strip():
            raise RecipeError(f"recipe {self.name!r} needs a non-empty title")
        regions = tuple(self.regions)
        if not regions:
            raise RecipeError(f"recipe {self.name!r} has no regions")
        for region in regions:
            if not isinstance(region, Region):
                raise RecipeError(
                    f"recipe {self.name!r} holds a {type(region).__name__}, not a region"
                )
        if sum(region.kind == KIND_REST for region in regions) > 1:
            raise RecipeError(
                f"recipe {self.name!r} has more than one {KIND_TITLES[KIND_REST]} region"
            )
        object.__setattr__(self, "regions", regions)

    def to_json_ready(self) -> dict:
        """Plain dicts, lists and scalars, for the store to serialise."""
        return {
            "format": FORMAT,
            "version": VERSION,
            "title": self.title,
            "regions": [region.to_json_ready() for region in self.regions],
        }

    @classmethod
    def from_json_ready(
        cls, data: Any, name: str, parse_step: Callable[[Any, int], Any]
    ) -> Recipe:
        """The inverse of `to_json_ready`. `parse_step(entry, number)` turns
        one step's JSON into a step, raising `ValueError` on a bad one.
        Raises `RecipeError` on any malformed shape: the whole file is
        refused, never partly loaded."""
        if not isinstance(data, dict):
            raise RecipeError(f"a recipe file holds an object, not a {type(data).__name__}")
        if data.get("format") != FORMAT:
            raise RecipeError(f"not a recolour recipe file: 'format' is {data.get('format')!r}")
        version = data.get("version")
        # JSON has one number type, so a whole `1.0` is version 1; a bool is not.
        if isinstance(version, float) and version.is_integer():
            version = int(version)
        if not isinstance(version, int) or isinstance(version, bool) or version != VERSION:
            raise RecipeVersionError(
                f"recipe file version {version!r} is not one this build reads "
                f"(it reads version {VERSION})",
                version,
            )
        title = data.get("title")
        if not isinstance(title, str):
            raise RecipeError("a recipe file needs a text 'title'")
        regions = data.get("regions")
        if not isinstance(regions, list):
            raise RecipeError("a recipe file needs a 'regions' list")
        return cls(
            name=name,
            title=title,
            regions=tuple(
                _region_from(entry, number, parse_step)
                for number, entry in enumerate(regions, start=1)
            ),
        )


# ----------------------------------------------------------------------
# Weights
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class PixelMeasure:
    """A truecolour layer's colours as the weight function reads them,
    measured once and shared by every region: hue in degrees (float64), each
    pixel's largest and smallest channel (uint8), and whether it shows at
    all (alpha above 0)."""

    hue: np.ndarray
    high: np.ndarray
    low: np.ndarray
    visible: np.ndarray

    @property
    def shape(self) -> tuple[int, int]:
        return self.hue.shape

    @property
    def nbytes(self) -> int:
        return self.hue.nbytes + self.high.nbytes + self.low.nbytes + self.visible.nbytes


def _row_bands(shape: Sequence[int]) -> list[tuple[int, int]]:
    height, width = int(shape[0]), int(shape[1])
    rows = max(1, BAND_PIXELS // max(1, width))
    return [(top, min(top + rows, height)) for top in range(0, height, rows)]


def measure_pixels(rgba: np.ndarray) -> PixelMeasure:
    """`rgba` (`(h, w, 4)` straight uint8) measured for `pixel_weights`."""
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"a pixel measurement needs (h, w, 4) RGBA, got {rgba.shape}")
    shape = rgba.shape[:2]
    hue = np.empty(shape, dtype=np.float64)
    high = np.empty(shape, dtype=np.uint8)
    low = np.empty(shape, dtype=np.uint8)
    visible = np.empty(shape, dtype=bool)

    def band(top: int, bottom: int) -> None:
        rgb = rgba[top:bottom, :, :3]
        hue[top:bottom] = measure_colours(rgb)[0]
        high[top:bottom] = rgb.max(axis=-1)
        low[top:bottom] = rgb.min(axis=-1)
        visible[top:bottom] = rgba[top:bottom, :, 3] > 0

    run_bands(band, _row_bands(shape), lambda _top, _bottom: None)
    return PixelMeasure(hue, high, low, visible)


def _colour_range_weights(region: Region, hue, high, low) -> np.ndarray:
    """`range_weights` from a hue plane and the largest and smallest channel.
    The same arithmetic as `measure_colours`, so the same floats: dividing by
    255 keeps the order, and lightness is HLS's half sum."""
    top = high.astype(np.float64) / 255.0
    bottom = low.astype(np.float64) / 255.0
    return range_weights(
        hue, top - bottom, (top + bottom) / 2.0, region.hue, region.saturation, region.lightness
    )


def _fill_pixel_weights(region: Region, measure: PixelMeasure, out: np.ndarray, scale: float):
    if region.kind != KIND_COLOUR:
        raise ValueError(f"a {KIND_TITLES[region.kind]} region has no per-pixel weights")

    def band(top: int, bottom: int) -> None:
        rows = slice(top, bottom)
        weights = _colour_range_weights(
            region, measure.hue[rows], measure.high[rows], measure.low[rows]
        )
        weights = weights * measure.visible[rows]
        out[rows] = np.rint(weights * scale) if scale != 1.0 else weights

    run_bands(band, _row_bands(measure.shape), lambda _top, _bottom: None)
    return out


def pixel_weights(region: Region, measure: PixelMeasure) -> np.ndarray:
    """How strongly each pixel belongs to a Colour range `region`: float32
    `(h, w)` in 0..1, and 0 on a fully transparent pixel."""
    return _fill_pixel_weights(region, measure, np.empty(measure.shape, dtype=np.float32), 1.0)


def pixel_coverage(region: Region, measure: PixelMeasure) -> np.ndarray:
    """`pixel_weights` as the uint8 coverage a selection holds, rounded to
    the nearest 255th, without a full-size float plane in between."""
    return _fill_pixel_weights(region, measure, np.empty(measure.shape, dtype=np.uint8), 255.0)


def entry_weights(region: Region, palette) -> np.ndarray:
    """How strongly each palette entry belongs to `region`: float64 `(N,)`
    in 0..1. A Colour range measures the entry's colour and a Palette indices
    region its position; either weighs a fully transparent entry 0. Two
    entries of one colour weigh the same in a Colour range by construction."""
    entries = np.asarray(palette.entries)
    count = len(entries)
    if region.kind == KIND_COLOUR:
        rgb = entries[:, :3]
        weights = _colour_range_weights(
            region, measure_colours(rgb)[0], rgb.max(axis=-1), rgb.min(axis=-1)
        )
    elif region.kind == KIND_INDICES:
        index = np.arange(count)
        weights = ((index >= region.first_index) & (index <= region.last_index)).astype(np.float64)
    else:
        raise ValueError(f"a {KIND_TITLES[region.kind]} region has no per-entry weights")
    return weights * (entries[:, 3] > 0)


def remainder(weights: Sequence[np.ndarray], shape: Sequence[int], dtype=np.float64) -> np.ndarray:
    """What the colour-defined regions leave: one minus the largest of
    `weights` at each place, in their own scale (uint8 coverage out of 255,
    floats out of 1). Nothing to leave out is everything, at `shape`."""
    full = 255 if np.dtype(dtype) == np.uint8 else 1.0
    if not weights:
        return np.full(tuple(shape), full, dtype=dtype)
    most = weights[0]
    for other in weights[1:]:
        most = np.maximum(most, other)
    return (full - most).astype(dtype, copy=False)


__all__ = [
    "BAND_PIXELS",
    "FORMAT",
    "KINDS",
    "KIND_COLOUR",
    "KIND_INDICES",
    "KIND_REST",
    "KIND_TITLES",
    "KIND_WHOLE",
    "MAX_INDEX",
    "QUICK_LIMITS",
    "VERSION",
    "PixelMeasure",
    "Quick",
    "Recipe",
    "RecipeError",
    "RecipeVersionError",
    "Region",
    "entry_weights",
    "measure_pixels",
    "pixel_coverage",
    "pixel_weights",
    "remainder",
    "valid_name",
]
