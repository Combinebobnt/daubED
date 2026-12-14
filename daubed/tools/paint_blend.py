"""The Blend option a paint tool shares: one schema entry, one effective value.

A tool adopts it by adding `blend_option()` to its schema (imported from
`paint_options`, with its Anti-alias and Hardness siblings), dispatching
`"blend"` in `option_state` to `blend_option_state`, and compositing through
`paint_composite` with `blend_for_layer`. Brush, Spray, Line, Fill and Text
composite one colour at a coverage that way; the Gradient, whose ramp carries a colour and
alpha per pixel, composites through `paint_source` instead.

**Per stroke, not per dab.** The Brush and the Spray recompute every write from the
stroke's `before` snapshot with a coverage that accumulates over the stroke,
so a Multiply stroke crossing itself darkens once and a second stroke darkens
again. That is the same picture as painting the stroke Normal on an empty
layer set to the mode.

**Overwrite is a paint choice, not a `BlendMode`.** `BlendMode` is the layer
vocabulary (the layers panel, the flatten, every format that stores a layer's
mode), and a layer cannot overwrite the stack under it, so Overwrite is a
one-member enum of its own, listed directly after Normal. It moves each pixel
toward the colour as-is, alpha included, through
`core.stamp.composite_overwrite`, so a transparent colour erases: a clear
colour at partial coverage writes the Eraser's bytes, an opaque colour writes
Normal's at any coverage, and full coverage writes the colour verbatim.
`paint_composite` is the one place that tells it apart from a layer mode, so
`core.stamp.composite_blend` never learns the paint-only member.

**An indexed document forces Overwrite, the way the Brush's edge is forced to
Stipple there**: painting an index replaces the pixel, so an index whose
palette alpha is 128 does not composite over what it lands on, and a greyed
Normal would misstate that. Derived on every read, never written back, so a
stored Multiply survives opening an indexed file. The paint path asks the
layer, not the UI, so correctness never depends on anything having been
greyed.
"""

from __future__ import annotations

from enum import Enum

import numpy as np

from daubed.core.layer import BLEND_CHOICES, BlendMode, PixelKind
from daubed.core.options import ChoiceOption, OptionState
from daubed.core.stamp import composite_blend, composite_overwrite, composite_source


class PaintOverwrite(Enum):
    """The one Blend choice a paint tool offers that a layer cannot have."""

    OVERWRITE = "overwrite"


OVERWRITE = PaintOverwrite.OVERWRITE

#: What a paint stroke composites with: a layer blend mode, or Overwrite.
PaintMode = BlendMode | PaintOverwrite

#: The layer modes with Overwrite directly after Normal: the two choices that
#: apply no blend function sit together, and the rest keep the panel's order.
PAINT_BLEND_CHOICES = (
    BLEND_CHOICES[0],
    (OVERWRITE.value, "Overwrite"),
    *BLEND_CHOICES[1:],
)

#: Why an indexed document greys Blend. Short: it is read while hovering.
INDEXED_FORCES_OVERWRITE = (
    "An indexed image always overwrites: convert to truecolour to blend."
)


def blend_option(
    default: str = BlendMode.NORMAL.value, *, strokes: bool = True
) -> ChoiceOption:
    """`default` is Normal for a mark-making tool; a region-writing one whose
    clear colour must keep clearing (the Fill) passes `OVERWRITE.value`.
    `strokes=False` drops the tip's self-crossing sentence for a tool that
    lays down a whole region at once."""
    tip = (
        "How the paint mixes with the active layer's own pixels; on a "
        "transparent part of the layer it paints as Normal. Overwrite "
        "replaces them instead, alpha included, so a transparent colour "
        "erases."
    )
    if strokes:
        tip += " A stroke blends once, however often it crosses itself."
    return ChoiceOption(
        name="blend",
        label="Blend",
        choices=PAINT_BLEND_CHOICES,
        default=default,
        tip=tip,
    )


def _indexed(kind) -> bool:
    return kind is PixelKind.INDEX8


def _stored_mode(tool) -> PaintMode:
    value = tool.option("blend")
    if value == OVERWRITE.value:
        return OVERWRITE
    return BlendMode(value)


def blend_for_layer(tool, layer) -> PaintMode:
    """The mode a stroke on `layer` paints with: Overwrite on an indexed layer."""
    if _indexed(layer.kind):
        return OVERWRITE
    return _stored_mode(tool)


def effective_blend(tool, document) -> PaintMode:
    """`blend_for_layer` asked of a document, for the options strip."""
    if document is not None and _indexed(document.kind):
        return OVERWRITE
    return _stored_mode(tool)


def blend_option_state(tool, document) -> OptionState:
    forced = document is not None and _indexed(document.kind)
    return OptionState(
        enabled=not forced,
        value=effective_blend(tool, document).value,
        reason=INDEXED_FORCES_OVERWRITE if forced else "",
    )


def paint_composite(before, colour, coverage, mode: PaintMode):
    """`colour` onto truecolour `before` at `coverage`, in a paint `mode`.

    The arguments and conventions of `core.stamp.composite_over`. Overwrite
    goes to `composite_overwrite`, every layer mode to `composite_blend`.
    """
    if mode is OVERWRITE:
        return composite_overwrite(before, colour, coverage)
    return composite_blend(before, colour, coverage, mode)


#: Rows per band in `paint_source`. Unbanded, the composite's float32
#: temporaries come to several GB at 5000x5000; a band bounds them.
PAINT_SOURCE_BAND_ROWS = 256


def paint_source(before, source, mode: PaintMode):
    """A per-pixel `source` onto truecolour `before` in a paint `mode`.

    `paint_composite`'s sibling for a tool whose paint varies per pixel (the
    Gradient's ramp). Overwrite returns `source` itself, uncopied; a layer
    mode goes to `core.stamp.composite_source` in row bands, which give the
    same bytes since the composite is per pixel.
    """
    if mode is OVERWRITE:
        return source
    out = np.empty_like(before)
    for y in range(0, before.shape[0], PAINT_SOURCE_BAND_ROWS):
        band = slice(y, y + PAINT_SOURCE_BAND_ROWS)
        out[band] = composite_source(before[band], source[band], mode)
    return out
