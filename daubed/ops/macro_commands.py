"""The closed set of document-local commands a macro can replay.

Layer navigation is view state and creates no history item. Selection changes
are edits and use the same undo commands as the window, never model mutators.
Image switches are deliberately absent: a replay already has one target image.

**A command may carry values**, declared as an options schema the way an
operation's are, and resolved through the same `resolve_value` at replay. The
region commands use them: Select by Colour, Select Palette Range and Feather
Selection each set the selection from their values, and the steps after them
act inside it, since every operation already honours the selection. A command
is still not an `Operation`: it writes no pixels, has no presets and is not
provenance tagged.

**A region command that leaves nothing selected raises `RegionEmpty`** rather
than deselecting. A deselect would let every later step act on the whole
layer: "recolour the reds" on an image with no reds would recolour everything.
A command that changes nothing (adding an empty match to a selection, a
feather with no edge to soften) is a no-op instead.

The window's menu commands call the same `run` a replay does, so the two
paths cannot drift apart on what a step means.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

from daubed.core.geometry import Rect
from daubed.core.history import commands
from daubed.core.layer import PixelKind
from daubed.core.layer_navigation import layer_target
from daubed.core.match_options import (
    ALPHA_MODE_OPTION,
    ALPHA_MODE_SCHEMA,
    match_spec_from,
    tolerance_options,
)
from daubed.core.options import ChoiceOption, ColourOption, IntOption
from daubed.core.progress import NULL_PROGRESS, Progress
from daubed.core.region import (
    colour_mask,
    index_range_mask,
    inverted,
    region_selection,
)
from daubed.core.selection import (
    COMBINE_CHOICES,
    COMBINE_OPTION,
    Selection,
    SelectionMode,
)
from daubed.ops.base import OperationRefused

#: Why Feather Selection cannot run on an indexed image, for the menu command
#: and a macro step alike.
FEATHER_SELECTION_INDEXED = (
    "This image is indexed: a feathered selection selects pixels partly, and "
    "an indexed pixel cannot be changed by a fraction. Use Image > Convert to "
    "Truecolour first."
)
FEATHER_NEEDS_SELECTION = "Feather Selection needs a selection to soften."
#: The refusal when a feather leaves nothing selected at all.
FEATHER_SELECTION_NOTHING_LEFT = (
    "Feathering by that radius leaves nothing selected. Use a smaller radius."
)
#: The refusal when a feather would change nothing, as for Select All.
FEATHER_SELECTION_NO_EDGE = (
    "Nothing to feather: every edge of the selection is an edge of the image."
)
#: Photoshop's warning when a feather leaves no pixel at or above 50%.
FEATHER_SELECTION_BELOW_HALF = (
    "No pixels are more than 50% selected, so the selection edges will not "
    "be visible."
)
PALETTE_RANGE_NEEDS_INDEXED = "Select Palette Range needs an indexed image."
NO_LAYER = "There is no layer to match on."


class RegionEmpty(OperationRefused):
    """A selection command would leave nothing selected. `reason` is
    user-worded and names the command."""


def nothing_left(title: str) -> str:
    return (
        f"{title} left nothing selected, so the steps after it would have "
        "applied to the whole layer"
    )


@dataclass(frozen=True)
class MacroCommand:
    """One command a macro step can name.

    `run(document, values, progress)` returns whether anything changed.
    `options` is the values schema, empty for most; `availability(document,
    values)` is a user-worded refusal or "". `sets_selection` tells
    `macro.check` to simulate the step's selection, and `long_running` asks
    for a progress dialog around a replay holding it.
    """

    title: str
    run: Callable[..., bool]
    moves_layer: bool = False
    options: tuple = ()
    availability: Callable[[Any, dict], str] | None = None
    sets_selection: bool = False
    long_running: bool = False

    def options_schema(self) -> tuple:
        """The values schema, under the name an operation's goes by, so a
        reader resolving either needs no branch."""
        return self.options

    def refusal(self, document, values: dict) -> str:
        return self.availability(document, values) if self.availability else ""


def _select_layer(document, values=None, progress=NULL_PROGRESS, *, which: str) -> bool:
    target = layer_target(document, which)
    changed = target != document.active_index or document.active_group is not None
    document.active_group = None
    document.active_index = target
    return changed


def _select_all(document, values=None, progress=NULL_PROGRESS) -> bool:
    return commands.set_selection(
        document, Selection.from_rect(document.rect), description="Select All"
    )


def _deselect(document, values=None, progress=NULL_PROGRESS) -> bool:
    return commands.set_selection(document, None, description="Deselect")


def _set_region(document, selection, title: str) -> bool:
    if selection is None:
        raise RegionEmpty(nothing_left(title))
    return commands.set_selection(document, selection, description=title)


def _active_layer(document):
    if not document.layers:
        return None
    return document.layers[document.active_index]


def _needs_layer(document, values) -> str:
    return "" if _active_layer(document) is not None else NO_LAYER


def colour_region(document, values: dict) -> Selection | None:
    """The selection Select by Colour would leave on `document` with
    `values`, or None for nothing. For the dialog's preview as well as `run`."""
    layer = _active_layer(document)
    mask = colour_mask(
        layer,
        document.palette if layer.kind is PixelKind.INDEX8 else None,
        values[COLOUR_OPTION],
        match_spec_from(values),
        values[ALPHA_MODE_OPTION],
    )
    return region_selection(mask, document.selection, SelectionMode(values[COMBINE_OPTION]))


def palette_range_region(document, values: dict) -> Selection | None:
    """`colour_region` for Select Palette Range."""
    mask = index_range_mask(
        _active_layer(document), values[FIRST_OPTION], values[LAST_OPTION], document.palette
    )
    return region_selection(mask, document.selection, SelectionMode(values[COMBINE_OPTION]))


def _select_colour(document, values, progress=NULL_PROGRESS) -> bool:
    return _set_region(document, colour_region(document, values), SELECT_COLOUR_TITLE)


def _palette_range_refusal(document, values) -> str:
    layer = _active_layer(document)
    if layer is None:
        return NO_LAYER
    if layer.kind is not PixelKind.INDEX8:
        return PALETTE_RANGE_NEEDS_INDEXED
    return ""


def _select_palette_range(document, values, progress=NULL_PROGRESS) -> bool:
    return _set_region(document, palette_range_region(document, values), PALETTE_RANGE_TITLE)


def _invert_selection(document, values=None, progress=NULL_PROGRESS) -> bool:
    return _set_region(
        document, inverted(document.selection, document.size), INVERT_TITLE
    )


def _feather_refusal(document, values) -> str:
    if document.selection is None:
        return FEATHER_NEEDS_SELECTION
    if document.palette is not None:
        return FEATHER_SELECTION_INDEXED
    return ""


def feather_region(
    document, values: dict, progress: Progress = NULL_PROGRESS
) -> Selection:
    """The selection Feather Selection would leave, for the dialog's preview
    as well as `run`. May be `is_empty`, or equal to the current selection
    when there is no edge to soften."""
    from daubed.ops.feather import feather_selection

    return feather_selection(
        document.selection,
        values[RADIUS_OPTION],
        Rect.from_size(document.size),
        progress=progress,
    )


def _feather(document, values, progress: Progress = NULL_PROGRESS) -> bool:
    feathered = feather_region(document, values, progress)
    if feathered.is_empty:
        raise RegionEmpty(nothing_left(FEATHER_TITLE))
    return commands.set_selection(document, feathered, description=FEATHER_TITLE)


SELECT_COLOUR_TITLE = "Select by Colour"
PALETTE_RANGE_TITLE = "Select Palette Range"
INVERT_TITLE = "Invert Selection"
FEATHER_TITLE = "Feather Selection"

COLOUR_OPTION = "colour"
FIRST_OPTION = "first"
LAST_OPTION = "last"
RADIUS_OPTION = "radius"

COMBINE_SCHEMA = ChoiceOption(
    name=COMBINE_OPTION,
    label="Mode",
    choices=COMBINE_CHOICES,
    default=SelectionMode.REPLACE.value,
    tip="How the matched pixels combine with the current selection.",
)

COLOUR_TOLERANCE_TIP = (
    "How far a colour may be from the chosen one and still be selected, on "
    "red, green, blue and alpha alike. 0 % matches the colour exactly; on an "
    "indexed image every palette entry holding it is selected."
)


def _colour_options() -> tuple:
    return (
        ColourOption(
            name=COLOUR_OPTION,
            label="Colour",
            default=(0, 0, 0, 255),
            tip="The colour to select. Every pixel of the active layer near it is selected.",
        ),
        ALPHA_MODE_SCHEMA,
        *tolerance_options("selected", tip=COLOUR_TOLERANCE_TIP),
        COMBINE_SCHEMA,
    )


def _palette_range_options() -> tuple:
    return (
        IntOption(
            name=FIRST_OPTION,
            label="First index",
            minimum=0,
            maximum=255,
            default=0,
            tip="The first palette index to select, inclusive.",
        ),
        IntOption(
            name=LAST_OPTION,
            label="Last index",
            minimum=0,
            maximum=255,
            default=255,
            tip="The last palette index to select, inclusive. Either order works.",
        ),
        COMBINE_SCHEMA,
    )


def _feather_options() -> tuple:
    from daubed.ops.feather import DEFAULT_RADIUS, RADIUS_RANGE

    return (
        IntOption(
            name=RADIUS_OPTION,
            label="Radius",
            minimum=RADIUS_RANGE[0],
            maximum=RADIUS_RANGE[1],
            default=DEFAULT_RADIUS,
            suffix=" px",
            tip="How far the selection's edge fades out, in pixels.",
            slider=True,
        ),
    )


MACRO_COMMANDS = {
    "layer-select-above": MacroCommand(
        "Select Layer Above", partial(_select_layer, which="above"), True
    ),
    "layer-select-below": MacroCommand(
        "Select Layer Below", partial(_select_layer, which="below"), True
    ),
    "layer-select-top": MacroCommand(
        "Select Top Layer", partial(_select_layer, which="top"), True
    ),
    "layer-select-bottom": MacroCommand(
        "Select Bottom Layer", partial(_select_layer, which="bottom"), True
    ),
    "edit-select-all": MacroCommand("Select All", _select_all, sets_selection=True),
    "edit-deselect": MacroCommand("Deselect", _deselect),
    "edit-invert-selection": MacroCommand(
        INVERT_TITLE, _invert_selection, sets_selection=True
    ),
    "edit-select-colour": MacroCommand(
        SELECT_COLOUR_TITLE,
        _select_colour,
        options=_colour_options(),
        availability=_needs_layer,
        sets_selection=True,
    ),
    "edit-select-palette-range": MacroCommand(
        PALETTE_RANGE_TITLE,
        _select_palette_range,
        options=_palette_range_options(),
        availability=_palette_range_refusal,
        sets_selection=True,
    ),
    "edit-feather-selection": MacroCommand(
        FEATHER_TITLE,
        _feather,
        options=_feather_options(),
        availability=_feather_refusal,
        sets_selection=True,
        long_running=True,
    ),
}


__all__ = [
    "COLOUR_OPTION",
    "FEATHER_NEEDS_SELECTION",
    "FEATHER_SELECTION_BELOW_HALF",
    "FEATHER_SELECTION_INDEXED",
    "FEATHER_SELECTION_NO_EDGE",
    "FEATHER_SELECTION_NOTHING_LEFT",
    "FIRST_OPTION",
    "LAST_OPTION",
    "MACRO_COMMANDS",
    "MacroCommand",
    "PALETTE_RANGE_NEEDS_INDEXED",
    "RADIUS_OPTION",
    "RegionEmpty",
    "colour_region",
    "feather_region",
    "nothing_left",
    "palette_range_region",
]
