"""Metallize: a material look (chrome, gold, plastic and others) from a
tone remap (Levels, then a material ramp), with no lighting model.

Palette space on an indexed document, pixel space on a truecolour one,
through `palette_space.apply_rgb_transform`; alpha untouched. The maths is
`core/metallize.py`, built on Gradient Map's ramp.

**Material seeds the gradient; it does not hold it.** Picking a material
moves the Gradient stops to that preset, and editing the stops moves
Material to Custom, both through `follow_edit`. Only the stops reach the
transform, so a run is reproducible from the gradient alone and a recorded
macro replays exactly what was shown. A user's own preset goes through the
preset row like any other operation's; a Material is only a built-in seed.

**Bands are optional and off by default.** At Bands 0 the tones keep their
order, which is what keeps a sprite's shading readable; Band shift has
nothing to slide then, so it has no effect.

**Mix 0 is a no-op**: the preview is `palette_space.unchanged` itself and
`apply` records nothing.
"""

from __future__ import annotations

from typing import Any

from daubed.core.gradient_map import drawn_ramp
from daubed.core.metallize import MATERIALS, metallize_transform
from daubed.core.options import (
    ChoiceOption,
    FloatOption,
    GradientOption,
    IntOption,
)
from daubed.ops.base import (
    CATEGORY_COLOUR,
    MENU_ADJUSTMENTS,
    WRITES_PALETTE_ON_INDEXED,
    Availability,
    Operation,
)
from daubed.ops.levels import GAMMA_RANGE
from daubed.ops.palette_space import (
    apply_rgb_transform,
    refuse_indexed_selection,
    unchanged,
)

DESCRIPTION = "Metallize"

CUSTOM = "custom"
DEFAULT_MATERIAL = "chrome"

MATERIAL_CHOICES = (
    ("chrome", "Chrome"),
    ("steel", "Steel"),
    ("gold", "Gold"),
    ("bronze", "Bronze"),
    ("copper", "Copper"),
    ("plastic", "Plastic"),
    (CUSTOM, "Custom"),
)


class MetallizeOperation(Operation):
    name = "metallize"
    writes = WRITES_PALETTE_ON_INDEXED
    title = "Metallize..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_COLOUR
    icon = "adjust-metallize"
    presets = True
    status_tip = (
        "Give the image a metallic or plastic look by pushing its tones "
        "through Levels onto a material ramp. Recolours the palette on an "
        "indexed image."
    )

    def options_schema(self):
        return (
            ChoiceOption(
                name="material",
                label="Material",
                choices=MATERIAL_CHOICES,
                default=DEFAULT_MATERIAL,
                tip="Sets the gradient to a material preset. Editing the stops makes it Custom.",
            ),
            GradientOption(
                name="gradient",
                label="Gradient",
                default=MATERIALS[DEFAULT_MATERIAL],
                tip=(
                    "The material's ramp, shadow to highlight. Click to add a "
                    "stop, drag to move it, right-click or Delete to remove it."
                ),
            ),
            IntOption(
                name="black",
                label="Black point",
                minimum=0,
                maximum=254,
                default=20,
                tip=(
                    "Levels' input black point. With Bands at 0, tones at or "
                    "below it take the ramp's darkest colour."
                ),
                slider=True,
            ),
            IntOption(
                name="white",
                label="White point",
                minimum=1,
                maximum=255,
                default=220,
                tip=(
                    "Levels' input white point. With Bands at 0, tones at or "
                    "above it take the ramp's brightest colour."
                ),
                slider=True,
            ),
            FloatOption(
                name="midtones",
                label="Midtones",
                minimum=GAMMA_RANGE[0],
                maximum=GAMMA_RANGE[1],
                default=1.5,
                decimals=2,
                # The arrows move a tenth; typing keeps the 0.01 grid.
                step=0.1,
                tip="Above 1 brightens the midtones, below 1 darkens them.",
                slider=True,
            ),
            IntOption(
                name="bands",
                label="Bands",
                minimum=0,
                maximum=4,
                default=0,
                tip=(
                    "Folds the tones into this many light and dark bands, for "
                    "a polished chrome look. 0 keeps the shading in order."
                ),
                slider=True,
            ),
            IntOption(
                name="shift",
                label="Band shift",
                minimum=0,
                maximum=100,
                default=0,
                suffix=" %",
                tip="Slides the bands along the tones, through one full band.",
                slider=True,
            ),
            IntOption(
                name="mix",
                label="Mix",
                minimum=0,
                maximum=100,
                default=100,
                suffix=" %",
                tip="How much of the effect replaces the original colours.",
                slider=True,
            ),
        )

    def availability(self, document) -> Availability:
        return refuse_indexed_selection(document)

    def follow_edit(self, values: dict[str, Any], name: str) -> dict[str, Any]:
        """A material moves the stops to its preset; an edit to the stops
        that leaves them off the material's preset moves Material to Custom."""
        if name == "material":
            material = values.get("material")
            if material in MATERIALS:
                return {**values, "gradient": MATERIALS[material]}
            return values
        if name == "gradient":
            preset = MATERIALS.get(values.get("material"))
            if preset is None or tuple(values.get("gradient", ())) != preset:
                return {**values, "material": CUSTOM}
        return values

    def preset_swatch(self, values: dict[str, Any]):
        """`Operation.preset_swatch`: the stops a preset holds, else its
        material's. None for a preset with neither."""
        if "gradient" in values:
            return drawn_ramp(self._effective(values)["gradient"])
        if values.get("material") in MATERIALS:
            return drawn_ramp(MATERIALS[values["material"]])
        return None

    def _effective(self, values: dict[str, Any]) -> dict:
        """Every value filled through its option's `clamp`."""
        return {
            option.name: option.clamp(values.get(option.name, option.default))
            for option in self.options_schema()
        }

    def preview_transform(self, values: dict[str, Any], document):
        """The same transform `apply` runs, or `unchanged` itself at Mix 0."""
        effective = self._effective(values)
        if effective["mix"] == 0:
            return unchanged
        return metallize_transform(
            effective["gradient"],
            black=effective["black"],
            white=effective["white"],
            midtones=effective["midtones"],
            bands=effective["bands"],
            shift=effective["shift"] / 100.0,
            mix=effective["mix"] / 100.0,
        )

    def apply(self, document, values) -> bool:
        transform = self.preview_transform(values, document)
        if transform is unchanged:
            return False
        return apply_rgb_transform(document, transform, description=DESCRIPTION)


__all__ = ["CUSTOM", "MATERIAL_CHOICES", "MetallizeOperation"]
