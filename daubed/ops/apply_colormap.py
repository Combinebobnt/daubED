"""Apply Colormap bakes one light-table row into the indexed pixels.

The Palette Preview dock shows a sprite under a COLORMAP row or a computed
fog without changing it; this writes that view into the active layer, so a
pre-darkened texture variant or a fogged decal is a saved file rather than a
display mode. It writes indices, never the palette.

**Two sources.** A *computed* table is rebuilt at apply time from the target
document's own palette and the fade colour (`core/palette_view.py`'s
`computed_light_table`), so a preset or a macro replayed on another palette
yields that palette's table. A *loaded* table applies the stored `remap`
alone: the 256 indices of the row picked from a COLORMAP, FOGMAP or Boom
colormap, kept as data so it applies with no file open. `row` sits beside it
for display only.

**Coverage never changes.** A pixel keeps its alpha at every level, and a
table entry that would change it is resolved by the landing guard
(`core/index_remap.py`): Doom's own rows send the usual transparent 247 to 0 or 4, and
seventeen of its 34 rows send an opaque index to 0.

Indexed documents with a 256-colour palette only, the dock's own rule: a
row's targets past a short palette's end have no colour.
"""

from __future__ import annotations

import numpy as np

from daubed.core.index_remap import apply_indices, guarded_table, landing_count
from daubed.core.options import ChoiceOption, ColourOption, IntOption, OptionState, RemapOption
from daubed.core.palette_view import COMPUTED_ROWS, computed_light_table
from daubed.ops.base import (
    CATEGORY_COLOUR,
    MENU_ADJUSTMENTS,
    WRITES_ACTIVE,
    Availability,
    Operation,
)
from daubed.ops.kernel import EdgeBehaviour, apply_kernel, kernel_preview, tiled, write_rect_for

_EDGE = EdgeBehaviour.CLAMP

NEEDS_INDEXED = "Apply Colormap remaps palette indices. Convert the image to indexed first."
COMPUTED_ROW_REFUSAL = (
    "A computed table has rows 0 to 31; the invulnerability row comes from a loaded COLORMAP."
)
DESCRIPTION = "Apply Colormap"


def needs_256(count: int) -> str:
    return (
        f"Apply Colormap needs a 256-colour palette; this image's has {count}. "
        "A row's targets past a short palette's end have no colour."
    )


class _OpaqueColourOption(ColourOption):
    """Store the normal RGBA tuple for presets and macros, but never swatch alpha."""

    def clamp(self, value) -> tuple[int, int, int, int]:
        return (*super().clamp(value)[:3], 255)


SOURCE = ChoiceOption(
    "source", "Source", (("computed", "Computed light"), ("loaded", "Loaded table")), "computed",
    tip=(
        "Computed light builds the table from this image's palette and the fade colour, "
        "as a software renderer does for a fogged sector. Loaded table applies a row read "
        "from a COLORMAP, FOGMAP or Boom colormap."
    ),
)
FADE = _OpaqueColourOption(
    "fade", "Fade colour", (0, 0, 0, 255),
    tip="The colour a computed table fades towards. Swatch alpha is not used.",
)
ROW = IntOption(
    "row", "Row", 0, 255, 0, slider=True,
    tip="The light level: row 0 is full brightness. A computed table has rows 0 to 31.",
)
REMAP = RemapOption(
    "remap", "Table row",
    tip=(
        "The loaded row's 256 indices, kept so a preset or macro step applies "
        "with no file open."
    ),
)
GUARD = ChoiceOption(
    "onto_transparent", "Onto transparent",
    (("nearest", "Nearest same-alpha colour"), ("leave", "Leave unchanged")), "nearest",
    tip=(
        "What a pixel does when its row entry would change its transparency, such as an "
        "opaque colour sent to the transparent index. Nearest takes the closest colour "
        "with the pixel's own alpha; Leave unchanged keeps the pixel as it is."
    ),
)


def _value(option, values):
    return values.get(option.name, option.default)


def requested_table(document, values) -> np.ndarray | tuple[int, ...]:
    """The row asked for, before the landing guard. Raises `ValueError`."""
    source = SOURCE.clamp(_value(SOURCE, values))
    if source == "computed":
        row = ROW.clamp(_value(ROW, values))
        if row >= COMPUTED_ROWS:
            raise ValueError(COMPUTED_ROW_REFUSAL)
        fade = FADE.clamp(_value(FADE, values))[:3]
        return computed_light_table(document.palette, fade)[row]
    return REMAP.clamp(_value(REMAP, values))


def guarded(document, values):
    """The `GuardedTable` this run applies to `document`. Raises `ValueError`."""
    policy = GUARD.clamp(_value(GUARD, values))
    return guarded_table(document.palette, requested_table(document, values), policy)


def landing_pixels(document, values, layers=None) -> int:
    """How many pixels the run at `values` would land on a different alpha,
    over the active layer or the layers at indices `layers`, inside the
    selection. Raises `ValueError` where `can_run` refuses the values."""
    return count_landings(document, guarded(document, values), layers)


def count_landings(document, table, layers=None) -> int:
    """`landing_pixels` for an already guarded `table`."""
    if not table.landed:
        return 0
    rect = write_rect_for(document.rect, document.selection)
    if rect.is_empty:
        return 0
    mask = None if document.selection is None else document.selection.window(rect)
    indices = (document.active_index,) if not layers else tuple(layers)
    total = 0
    for index in indices:
        pixels = document.layers[index].pixels
        total += landing_count(pixels[rect.slices()], table, mask)
    return total


def landing_text(count: int, policy: str, *, done: bool) -> str:
    """The landing count in words, for the dialog (`done=False`) or the
    status bar after a run."""
    if count == 0:
        return (
            "No pixel changed its transparency." if done
            else "No pixel would change its transparency."
        )
    pixels = "1 pixel" if count == 1 else f"{count} pixels"
    if policy == "leave":
        verb = "was" if count == 1 else "were"
        if done:
            return f"{pixels} would have changed transparency and {verb} left unchanged."
        return f"{pixels} would change transparency and stay unchanged."
    if done:
        return f"{pixels} would have changed transparency and took the nearest same-alpha colour."
    return f"{pixels} would change transparency and take the nearest same-alpha colour."


class ApplyColormapOperation(Operation):
    name = "apply_colormap"
    title = "Apply Colormap..."
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_COLOUR
    icon = "adjust-apply-colormap"
    dialog = "apply_colormap"
    help_page = "09-changing-the-whole-image"
    presets = True
    writes = WRITES_ACTIVE
    pointwise_window = True
    status_tip = (
        "Bake a light level or colormap row into the indexed pixels, "
        "keeping transparency where it is."
    )

    def options_schema(self):
        return (SOURCE, FADE, ROW, REMAP, GUARD)

    def option_state(self, name, document=None):
        state = super().option_state(name, document)
        if name == "fade" and self.option("source") != "computed":
            return OptionState(
                False, state.value, "The fade colour is used by a computed table only.",
            )
        return state

    def dialog_option_visible(self, name, values, document):
        if name == "remap":
            return SOURCE.clamp(_value(SOURCE, values)) == "loaded"
        return None

    def availability(self, document):
        if document.palette is None:
            return Availability(False, NEEDS_INDEXED)
        if len(document.palette) != 256:
            return Availability(False, needs_256(len(document.palette)))
        return Availability(True)

    def can_open(self, document):
        return super().can_run(document, {})

    def can_run(self, document, values=None):
        ready = self.can_open(document)
        if not ready.enabled:
            return ready
        try:
            guarded(document, self.options if values is None else values)
        except (ValueError, TypeError, OverflowError) as exc:
            return Availability(False, str(exc))
        return ready

    def run_report(self, document, values, layers=None) -> str:
        try:
            count = landing_pixels(document, values, layers)
        except (ValueError, TypeError, OverflowError):
            return ""
        return landing_text(count, GUARD.clamp(_value(GUARD, values)), done=True)

    def _kernel(self, document, values):
        if not self.can_open(document).enabled:
            return None
        try:
            remap = guarded(document, values)
        except (ValueError, TypeError, OverflowError):
            return None

        def render(window, _rect, _step=1):
            return apply_indices(window, remap)

        return tiled(render, radius=0, edge=_EDGE)

    def preview_window(self, values, document):
        kernel = self._kernel(document, values)
        return None if kernel is None else kernel_preview(document, kernel, radius=0, edge=_EDGE)

    def apply(self, document, values) -> bool:
        kernel = self._kernel(document, values)
        return kernel is not None and apply_kernel(
            document, kernel, radius=0, edge=_EDGE, description=DESCRIPTION,
        )


__all__ = [
    "COMPUTED_ROW_REFUSAL",
    "DESCRIPTION",
    "NEEDS_INDEXED",
    "ApplyColormapOperation",
    "count_landings",
    "guarded",
    "landing_pixels",
    "landing_text",
    "needs_256",
    "requested_table",
]
