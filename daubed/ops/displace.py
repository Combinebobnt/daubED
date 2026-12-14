"""Displace by Map: shift the active layer's pixels by another image's values.

`core/displace.py` reads the map and builds the inverse map; this module is
the document-shaped wrapper around it, and the write is the same full-source
gather every Distort effect uses, so Edge, Sampling, the selection and the
indexed rules behave exactly as they do there.

Not a registry `Operation`: its input is another image's pixels, taken as a
`SourceSnapshot` a dialog owns, which cannot be a stored value. So it has no
presets, cannot be recorded in a macro and is not what Repeat Last Effect
repeats. The map may be on any palette: only its colours are read.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

from daubed.core.displace import (
    CHANNELS_BRIGHTNESS,
    CHANNELS_RED_GREEN,
    FIT_STRETCH,
    FIT_TILE,
    displace_mapper,
    displacement_fields,
)
from daubed.core.edges import EdgeBehaviour
from daubed.core.image_source import SourceSnapshot
from daubed.core.layer import layer_refusal
from daubed.core.options import ChoiceOption, IntOption
from daubed.core.progress import NULL_PROGRESS, Progress
from daubed.core.warp import NEAREST
from daubed.ops.distort import EDGE_OPTION, SAMPLING_OPTION, effective_edge
from daubed.ops.warp import Warp, apply_warp

DESCRIPTION = "Displace by Map"

_AMOUNT_TIP = (
    "How far the map moves the image, in pixels: a black map pixel moves it the full "
    "amount {black} and a white one almost as far {white}. Mid grey and transparent map "
    "pixels leave it where it is, and a negative amount swaps the two directions."
)

OPTIONS = (
    ChoiceOption(
        name="channels",
        label="Map reads",
        choices=((CHANNELS_BRIGHTNESS, "Brightness"), (CHANNELS_RED_GREEN, "Red and green")),
        default=CHANNELS_BRIGHTNESS,
        tip=(
            "Brightness moves both directions by how light the map is. Red and green "
            "reads the map's red for the horizontal move and its green for the vertical one."
        ),
    ),
    IntOption(
        name="horizontal",
        label="Horizontal",
        minimum=-256,
        maximum=256,
        default=8,
        suffix=" px",
        tip=_AMOUNT_TIP.format(white="right", black="left"),
        slider=True,
    ),
    IntOption(
        name="vertical",
        label="Vertical",
        minimum=-256,
        maximum=256,
        default=8,
        suffix=" px",
        tip=_AMOUNT_TIP.format(white="down", black="up"),
        slider=True,
    ),
    ChoiceOption(
        name="fit",
        label="Map size",
        choices=((FIT_STRETCH, "Stretch to fit"), (FIT_TILE, "Tile")),
        default=FIT_STRETCH,
        tip=(
            "Stretch to fit scales the map over the whole canvas. Tile repeats it at "
            "its own size from the top-left corner."
        ),
    ),
    EDGE_OPTION,
    SAMPLING_OPTION,
)


@dataclass(frozen=True)
class Settings:
    channels: str = CHANNELS_BRIGHTNESS
    horizontal: int = 8
    vertical: int = 8
    fit: str = FIT_STRETCH
    edge: str = EDGE_OPTION.default
    sampling: str = SAMPLING_OPTION.default


def settings_from(values: Mapping) -> Settings:
    """`values` clamped through `OPTIONS`, missing names at their defaults."""
    return Settings(**{
        option.name: option.clamp(values.get(option.name, option.default)) for option in OPTIONS
    })


def displace_refusal(document) -> str:
    """Why Displace by Map cannot write to `document`'s active layer, or ""."""
    return layer_refusal(document.active_layer, document)


def map_fields(snapshot: SourceSnapshot, channels: str):
    """The displacement fields of `snapshot`, read through its palette if it has one."""
    return displacement_fields(snapshot.rgba, channels)


def displace_warp(document, fields, settings: Settings) -> Warp:
    """The request a Distort effect would make for these fields and settings:
    indexed images copy one index, and Transparent needs a clear entry."""
    fx, fy = fields
    palette = document.palette
    return Warp(
        displace_mapper(
            fx, fy, document.size, settings.horizontal, settings.vertical, settings.fit
        ),
        EdgeBehaviour(effective_edge(settings.edge, palette)),
        sampling=NEAREST if palette is not None else settings.sampling,
        clear_index=None if palette is None else palette.transparent_index,
    )


def apply_displace(
    document,
    warp: Warp,
    *,
    progress: Progress = NULL_PROGRESS,
    before_write: Callable[[], None] | None = None,
) -> bool:
    """Record `warp` on `document`'s active layer as one undo step. Returns
    whether anything changed. `before_write` runs after the gather and before
    the write. Raises `ValueError` if the layer refuses."""
    if reason := displace_refusal(document):
        raise ValueError(reason)
    return apply_warp(
        document, warp, description=DESCRIPTION, progress=progress, before_write=before_write,
    )


__all__ = [
    "CHANNELS_BRIGHTNESS",
    "CHANNELS_RED_GREEN",
    "DESCRIPTION",
    "FIT_STRETCH",
    "FIT_TILE",
    "OPTIONS",
    "Settings",
    "apply_displace",
    "displace_refusal",
    "displace_warp",
    "map_fields",
    "settings_from",
]
