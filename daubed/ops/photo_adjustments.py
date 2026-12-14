"""Pointwise photo corrections, on layer RGB or the whole indexed palette."""

from daubed.core.options import FloatOption, IntOption
from daubed.core.photo_corrections import (
    chunk_rgb,
    gain_tables,
    shadows_highlights_rgb,
    vibrance_rgb,
)
from daubed.ops.base import (
    CATEGORY_COLOUR,
    CATEGORY_TONE,
    MENU_ADJUSTMENTS,
    WRITES_PALETTE_ON_INDEXED,
    Operation,
)
from daubed.ops.palette_space import (
    apply_rgb_transform,
    lut_transform,
    refuse_indexed_selection,
    unchanged,
)


def resolve_values(schema, values):
    return tuple(option.clamp(values.get(option.name, option.default)) for option in schema)


class _PhotoAdjustment(Operation):
    menu = MENU_ADJUSTMENTS
    writes = WRITES_PALETTE_ON_INDEXED
    help_page = "09-changing-the-whole-image"
    presets = True
    _schema = ()

    def options_schema(self):
        return self._schema

    def availability(self, document):
        return refuse_indexed_selection(document)

    def preview_transform(self, values, document):
        if not self.availability(document).enabled:
            return None
        return self._transform(*resolve_values(self._schema, values))

    def apply(self, document, values):
        transform = self.preview_transform(values, document)
        if transform is None or transform is unchanged:
            return False
        return apply_rgb_transform(document, transform, description=self.title.removesuffix("..."))


class VibranceOperation(_PhotoAdjustment):
    name = "vibrance"
    icon = "adjust-vibrance"
    title = "Vibrance..."
    category = CATEGORY_COLOUR
    status_tip = "Boost muted colours more than saturated ones, or reduce saturation."
    _schema = (IntOption("amount", "Amount", -100, 100, 0, status_tip, "%", slider=True),)

    def _transform(self, amount):
        if amount == 0:
            return unchanged
        return lambda rgb: chunk_rgb(rgb, lambda chunk: vibrance_rgb(chunk, amount / 100))


class ExposureOperation(_PhotoAdjustment):
    name = "exposure"
    icon = "adjust-exposure"
    title = "Exposure..."
    category = CATEGORY_TONE
    status_tip = (
        "Change exposure in stops. One positive stop doubles the light, not the RGB values."
    )
    _schema = (
        FloatOption(
            "exposure", "Exposure", -4, 4, 0, tip=status_tip, suffix=" EV", step=0.1, slider=True
        ),
    )

    def _transform(self, exposure):
        if exposure == 0:
            return unchanged
        return lut_transform(gain_tables((2**exposure,) * 3))


class ShadowsHighlightsOperation(_PhotoAdjustment):
    name = "shadows_highlights"
    icon = "adjust-shadows-highlights"
    title = "Shadows/Highlights..."
    category = CATEGORY_TONE
    status_tip = (
        "Brighten or darken shadows and highlights independently without moving the middle tone."
    )
    _schema = (
        IntOption("shadows", "Shadows", -100, 100, 0,
                  "Raise to open dark tones. Does not change the brighter half.", "%", slider=True),
        IntOption("highlights", "Highlights", -100, 100, 0,
                  "Lower to tame bright tones. Does not recover clipped detail.", "%", slider=True),
    )

    def _transform(self, shadows, highlights):
        if shadows == highlights == 0:
            return unchanged
        return lambda rgb: chunk_rgb(
            rgb, lambda chunk: shadows_highlights_rgb(chunk, shadows / 100, highlights / 100)
        )
