"""Threshold assigns two outputs from one cutoff in the active layer.

Unlike a palette-space tone adjustment, this writes indexed pixels, not the
palette. The radius-zero kernel shares selection masking and feather blending
with preview and commit, so no histogram or composite drives classification.
"""

from __future__ import annotations

import numpy as np

from daubed.core.options import ChoiceOption, ColourOption, IndexOption, IntOption, OptionState
from daubed.core.threshold import (
    AUTO_INDEX,
    indexed_lookup,
    resolve_indexed_endpoints,
    threshold_rgba,
)
from daubed.ops.base import CATEGORY_TONE, MENU_ADJUSTMENTS, WRITES_ACTIVE, Availability, Operation
from daubed.ops.kernel import EdgeBehaviour, apply_kernel, kernel_preview, tiled

_EDGE = EdgeBehaviour.CLAMP
_SOURCES = (
    ("luma", "Brightness"),
    ("red", "Red"),
    ("green", "Green"),
    ("blue", "Blue"),
    ("alpha", "Alpha"),
)


class _OpaqueColourOption(ColourOption):
    """Store the normal RGBA tuple for presets and macros, but never swatch alpha."""

    def clamp(self, value) -> tuple[int, int, int, int]:
        return (*super().clamp(value)[:3], 255)


_SOURCE = ChoiceOption(
    "source", "Source", _SOURCES, "luma",
    tip=(
        "Brightness uses rounded Rec.601 luma. Brightness and RGB channels leave fully "
        "transparent pixels alone. Alpha includes them and writes opaque colours on truecolour, "
        "so a transparent pixel below the cutoff becomes visible."
    ),
)
_CUTOFF = IntOption(
    "cutoff", "Cutoff", 0, 255, 128,
    tip=("Levels below the cutoff take the first output. "
         "The cutoff itself and higher levels take the second."),
)
_LOW_COLOUR = _OpaqueColourOption(
    "low_colour", "Below cutoff", (0, 0, 0, 255),
    tip="RGB output below the cutoff. Swatch alpha is not used.",
)
_HIGH_COLOUR = _OpaqueColourOption(
    "high_colour", "At or above cutoff", (255, 255, 255, 255),
    tip="RGB output at or above the cutoff. Swatch alpha is not used.",
)
_LOW_INDEX = IndexOption(
    "low_index", "Below cutoff", AUTO_INDEX, 255, AUTO_INDEX,
    tip=("Output index below the cutoff. Auto picks the darkest eligible entry. "
         "Zero-alpha output is transparent."),
)
_HIGH_INDEX = IndexOption(
    "high_index", "At or above cutoff", AUTO_INDEX, 255, AUTO_INDEX,
    tip=("Output index at or above the cutoff. Auto picks the lightest eligible entry. "
         "Zero-alpha output is transparent."),
)


def _value(option, values):
    return values.get(option.name, option.default)


def _parameters(document, values):
    source = _SOURCE.clamp(_value(_SOURCE, values))
    cutoff = _CUTOFF.clamp(_value(_CUTOFF, values))
    if document.palette is not None:
        endpoints = resolve_indexed_endpoints(
            document.palette, _value(_LOW_INDEX, values), _value(_HIGH_INDEX, values),
        )
    else:
        endpoints = (
            _LOW_COLOUR.clamp(_value(_LOW_COLOUR, values))[:3],
            _HIGH_COLOUR.clamp(_value(_HIGH_COLOUR, values))[:3],
        )
    return source, cutoff, endpoints


class ThresholdOperation(Operation):
    name = "threshold"
    title = "Threshold..."
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_TONE
    icon = "adjust-threshold"
    dialog = "threshold"
    help_page = "09-changing-the-whole-image"
    presets = True
    writes = WRITES_ACTIVE
    pointwise_window = True
    status_tip = "Assign two colours or indices by a brightness, channel or alpha cutoff."

    def options_schema(self):
        return (_SOURCE, _CUTOFF, _LOW_COLOUR, _HIGH_COLOUR, _LOW_INDEX, _HIGH_INDEX)

    def option_state(self, name, document=None):
        state = super().option_state(name, document)
        if document is not None:
            if document.palette is None and name in {"low_index", "high_index"}:
                return OptionState(
                    False, state.value, "Index outputs are only used on indexed images.",
                )
            if document.palette is not None and name in {"low_colour", "high_colour"}:
                return OptionState(
                    False, state.value, "RGB outputs are only used on truecolour images.",
                )
        return state

    def can_open(self, document):
        return super().can_run(document, {})

    def can_run(self, document, values=None):
        ready = self.can_open(document)
        if not ready.enabled:
            return ready
        try:
            _parameters(document, self.options if values is None else values)
        except (ValueError, TypeError, OverflowError) as exc:
            return Availability(False, str(exc))
        return ready

    def _kernel(self, document, values):
        if not self.can_open(document).enabled:
            return None
        try:
            source, cutoff, endpoints = _parameters(document, values)
        except (ValueError, TypeError, OverflowError):
            return None
        if document.palette is not None:
            lookup = indexed_lookup(document.palette, source, cutoff, *endpoints)

            def render(window, _rect, _step=1):
                return lookup[window]

        else:
            colours = np.asarray(endpoints, dtype=np.uint8)
            colours.flags.writeable = False

            def render(window, _rect, _step=1):
                return threshold_rgba(window, source, cutoff, colours)

        return tiled(render, radius=0, edge=_EDGE)

    def preview_window(self, values, document):
        kernel = self._kernel(document, values)
        return None if kernel is None else kernel_preview(document, kernel, radius=0, edge=_EDGE)

    def apply(self, document, values) -> bool:
        kernel = self._kernel(document, values)
        return kernel is not None and apply_kernel(
            document, kernel, radius=0, edge=_EDGE, description="Threshold",
        )
