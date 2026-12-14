"""Match Colours: recolour toward another image's colour statistics.

The reference is stored as one option value, its mean and covariance
(`ColourStatsOption`), so the look is a preset, records into a macro, is a
Recolour Wizard step and repeats, each target matched from its own
statistics. The dialog only picks a source and measures it.

The target's statistics are the active layer's pixels within the selection
(coverage as weight) on a truecolour image, and the usage-weighted palette
on an indexed one, since the palette edit recolours every layer at once.
"""

from __future__ import annotations

import weakref

from daubed.core.colour_stats import (
    EMPTY,
    Moments,
    match_transform,
    moments_from_value,
    moments_of_palette,
    moments_of_rgba,
)
from daubed.core.options import BoolOption, ColourStatsOption, IntOption
from daubed.core.palette_ops import index_counts
from daubed.ops.base import (
    CATEGORY_COLOUR,
    MENU_ADJUSTMENTS,
    WRITES_PALETTE_ON_INDEXED,
    Availability,
    Operation,
)
from daubed.ops.layer_memo import indexed_key, memoised, truecolour_key
from daubed.ops.palette_space import apply_rgb_transform, refuse_indexed_selection, unchanged

NO_REFERENCE_REASON = "Choose a source image or layer to match first."
NOTHING_TO_MEASURE_REASON = "There are no visible pixels here to recolour."
SOURCE_HELP = (
    "The image or layer whose colours to match. Choosing one measures its "
    "visible colours; a preset keeps those measurements, not the image."
)

# Derived data, not operation state: the target's moments per layer, keyed on
# what they were counted from, because the dialog asks on every slider tick
# and a cold count of a 5000-square layer takes most of a second.
_TARGET_MEMO: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _truecolour_moments(document) -> Moments:
    layer = document.active_layer
    selection = document.selection

    def count():
        if selection is None:
            return moments_of_rgba(layer.pixels)
        rect = selection.bounds.intersect(document.rect)
        if rect.is_empty:
            return EMPTY
        return moments_of_rgba(layer.pixels[rect.slices()], selection.coverage_window(rect))

    return memoised(_TARGET_MEMO, layer, truecolour_key(document), count)


def _indexed_moments(document) -> Moments:
    layers = document.layers
    if not layers:
        return EMPTY
    palette = document.palette
    return memoised(_TARGET_MEMO, layers[0], indexed_key(document),
                    lambda: moments_of_palette(palette, index_counts(document)))


def target_moments(document) -> Moments:
    """The statistics Match Colours moves: see the module docstring."""
    if document.palette is not None:
        return _indexed_moments(document)
    return _truecolour_moments(document)


class MatchColoursOperation(Operation):
    name = "match_colours"
    icon = "adjust-match-colours"
    title = "Match Colours..."
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_COLOUR
    writes = WRITES_PALETTE_ON_INDEXED
    dialog = "match_colours"
    help_page = "09-changing-the-whole-image"
    presets = True
    status_tip = (
        "Recolour toward another image's colours, matching their average and spread. "
        "Recolours the whole palette on an indexed image."
    )

    schema = (
        ColourStatsOption("reference", "Source", default=(), tip=SOURCE_HELP),
        IntOption(
            "strength",
            "Strength",
            0,
            100,
            100,
            suffix=" %",
            slider=True,
            tip="How far to move toward the source's colours. 0% leaves the image unchanged.",
        ),
        BoolOption(
            "keep_brightness",
            "Keep brightness",
            False,
            tip=(
                "Keep each colour's original brightness and take only hue and saturation "
                "from the match. A colour too bright to fit pales toward grey."
            ),
        ),
    )

    def options_schema(self):
        return self.schema

    def availability(self, document):
        return refuse_indexed_selection(document)

    def can_open(self, document):
        return super().can_run(document, {})

    def can_run(self, document, values=None):
        values = self.options if values is None else values
        ready = super().can_run(document, values)
        if not ready.enabled:
            return ready
        if not values.get("reference", ()):
            return Availability(False, NO_REFERENCE_REASON)
        if target_moments(document).is_empty:
            return Availability(False, NOTHING_TO_MEASURE_REASON)
        return ready

    def _transform(self, values, document):
        reference = moments_from_value(values.get("reference", ()))
        strength = int(values.get("strength", 100))
        if reference.is_empty or strength <= 0:
            return unchanged
        transform = match_transform(
            target_moments(document), reference, strength,
            bool(values.get("keep_brightness", False)),
        )
        return transform

    def preview_transform(self, values, document):
        return self._transform(values, document)

    def apply(self, document, values) -> bool:
        if not self.can_run(document, values).enabled:
            return False
        transform = self._transform(values, document)
        if transform is unchanged:
            return False
        return apply_rgb_transform(document, transform, description="Match Colours")


__all__ = [
    "MatchColoursOperation",
    "NOTHING_TO_MEASURE_REASON",
    "NO_REFERENCE_REASON",
    "target_moments",
]
