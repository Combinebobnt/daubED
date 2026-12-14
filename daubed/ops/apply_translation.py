"""Apply Translation bakes a ZDoom `Translation` string into the indexed pixels.

A modder recolours a monster or player variant by writing a DECORATE
`Translation` such as `"112:127=96:111"`. This builds the table that string
makes (`core/translation.py`) against the image's own palette and writes it
into the active layer's indices, so the variant becomes a saved sprite. It
writes indices, never the palette.

**Each engine's arithmetic.** Zandronum and UZDoom round a range a little
differently and only UZDoom reads `#` and `@` clauses, so the engine is an
option, and the table is rebuilt from the text at apply time: a preset or a
macro replayed on another palette yields that palette's table.

**Coverage never changes**, as in Apply Colormap: a pixel keeps its alpha at
every level, and a table entry that would change it is resolved by the
landing guard (`core/index_remap.py`).

Indexed documents only, with a palette of any length: a clause naming an
index past the palette's end is refused, naming the clause.
"""

from __future__ import annotations

from dataclasses import replace

from daubed.core.index_remap import apply_indices, guarded_table
from daubed.core.options import ChoiceOption, TextOption
from daubed.core.translation import ENGINES, translation_table
from daubed.ops.apply_colormap import GUARD as _COLORMAP_GUARD
from daubed.ops.apply_colormap import count_landings, landing_text
from daubed.ops.base import (
    CATEGORY_COLOUR,
    MENU_ADJUSTMENTS,
    WRITES_ACTIVE,
    Availability,
    Operation,
)
from daubed.ops.kernel import EdgeBehaviour, apply_kernel, kernel_preview, tiled

_EDGE = EdgeBehaviour.CLAMP

NEEDS_INDEXED = "Apply Translation remaps palette indices. Convert the image to indexed first."
DESCRIPTION = "Apply Translation"

TRANSLATION = TextOption(
    "translation", "Translation", "",
    tip=(
        'A DECORATE Translation value, such as "112:127=96:111", '
        '"128:143=[255,0,0]:[64,0,0]". Quotes and a leading Translation keyword '
        "may be pasted with it. Later clauses override earlier ones."
    ),
)
ENGINE = ChoiceOption(
    "engine", "Engine", ENGINES, "zandronum",
    tip=(
        "Whose arithmetic builds the table. The two can round a range one index "
        "apart, and only UZDoom reads # (colourise) and @ (tint) clauses."
    ),
)
GUARD = replace(
    _COLORMAP_GUARD,
    tip=(
        "What a pixel does when the translation would change its transparency, such as "
        "an opaque colour sent to the transparent index. Nearest takes the closest colour "
        "with the pixel's own alpha; Leave unchanged keeps the pixel as it is."
    ),
)


def _value(option, values):
    return values.get(option.name, option.default)


def translation_text(values) -> str:
    """The `translation` value, or `ValueError` saying why it is not text."""
    try:
        return TRANSLATION.clamp(_value(TRANSLATION, values))
    except ValueError as exc:
        raise ValueError(f"The translation cannot be used: {exc}.") from None


def requested_table(document, values):
    """The table the translation makes, before the landing guard. Raises
    `ValueError` (a `TranslationError` names the clause at fault)."""
    engine = ENGINE.clamp(_value(ENGINE, values))
    return translation_table(translation_text(values), document.palette, engine)


def guarded(document, values):
    """The `GuardedTable` this run applies to `document`. Raises `ValueError`."""
    policy = GUARD.clamp(_value(GUARD, values))
    return guarded_table(document.palette, requested_table(document, values), policy)


def landing_pixels(document, values, layers=None) -> int:
    """`apply_colormap.landing_pixels` for a translation."""
    return count_landings(document, guarded(document, values), layers)


class ApplyTranslationOperation(Operation):
    name = "apply_translation"
    title = "Apply Translation..."
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_COLOUR
    icon = "adjust-apply-translation"
    dialog = "apply_translation"
    help_page = "09-changing-the-whole-image"
    presets = True
    writes = WRITES_ACTIVE
    pointwise_window = True
    status_tip = (
        "Bake a ZDoom Translation string into the indexed pixels, "
        "keeping transparency where it is."
    )

    def options_schema(self):
        return (TRANSLATION, ENGINE, GUARD)

    def availability(self, document):
        if document.palette is None:
            return Availability(False, NEEDS_INDEXED)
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
    "DESCRIPTION",
    "NEEDS_INDEXED",
    "ApplyTranslationOperation",
    "guarded",
    "landing_pixels",
    "requested_table",
    "translation_text",
]
