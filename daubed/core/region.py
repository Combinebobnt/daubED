"""Region masks: which pixels of a layer a colour or an index range names.

The wand, the fill and Recolour match against a pixel the user clicked, and
the macro selection commands against a colour or an index range a step
carries, so the matching lives here, below `tools/` and `ops/` alike.

**`matching_value` keeps the clicked-pixel meaning of an indexed seed**: the
seed is an index, tolerance 0 compares indices, and the alpha widening reads
that index's own `opaque_lut` entry. The wand's tip promises exactly that
("0 % matches exactly, on an indexed image the same palette index").

**`colour_mask` takes a colour, not an index**, so on an indexed layer it
compares the palette's colours with the seed's, once per entry, and then looks
each pixel up. At tolerance 0 that is RGBA equality, so two palette entries
that are literal duplicates are both matched: correct for a region defined by
a colour, and the reason `index_range_mask` exists for one defined by
indices. The alpha widening is keyed on the colour's own alpha.

**An empty match is a decision, not a selection.** `region_selection` returns
None when the combine leaves nothing selected and `existing` unchanged when
the empty match changes nothing (adding or subtracting nothing). The caller
decides what "nothing selected" means for it; a macro refuses, since a
deselect there would let every later step act on the whole layer.
"""

from __future__ import annotations

import numpy as np

from daubed.core.colour_match import MatchSpec, within_rgba
from daubed.core.geometry import Size, bounding_rect_of_mask
from daubed.core.layer import Layer, PixelKind
from daubed.core.match_options import ALPHA_MODE_PREMULTIPLIED, ALPHA_MODE_STRAIGHT
from daubed.core.selection import Selection, SelectionMode, combined


def matching_value(
    layer: Layer,
    seed,
    palette,
    alpha_mode: str = ALPHA_MODE_PREMULTIPLIED,
    spec: MatchSpec | None = None,
) -> np.ndarray:
    """Every pixel of `layer` that counts as the same value as `seed`.

    The relation `tools/fill.py`'s `matching_pixels` applies, taking the seed
    as a bare value rather than a coordinate, for a caller that has a value
    and no point to read it from: an index on an indexed layer, an RGBA tuple
    or `(4,)` array otherwise.

    `spec` None or exact keeps equality. Anything wider replaces equality with
    `core.colour_match.within_rgba` and leaves the alpha-mode widening as it
    is. On an indexed layer the colours compared are the palette's, once per
    entry, and then looked up per pixel; with no palette there are no colours
    to compare, so it stays exact.
    """
    pixels = layer.pixels
    tolerant = spec is not None and not spec.is_exact
    if layer.kind is PixelKind.INDEX8:
        if tolerant and palette is not None:
            # lut_straight is padded to 256 entries like opaque_lut, so an
            # index past a short palette reads as (0, 0, 0, 0) here too.
            entries = palette.lut_straight
            same = within_rgba(entries, entries[seed], spec)[pixels]
        else:
            same = pixels == seed
        if alpha_mode == ALPHA_MODE_STRAIGHT or palette is None:
            return same
        # opaque_lut is padded to 256 entries, so an index past the end of a
        # short palette reads as transparent rather than raising, the same
        # treatment display gives it.
        clear = ~palette.opaque_lut[pixels]
        if not palette.opaque_lut[seed]:
            return same | clear
        return same & ~clear

    if tolerant:
        same = within_rgba(pixels, seed, spec)
    else:
        same = (pixels == seed).all(axis=2)
    if alpha_mode == ALPHA_MODE_STRAIGHT:
        return same
    clear = pixels[:, :, 3] == 0
    if seed[3] == 0:
        return same | clear
    return same & ~clear


def colour_mask(
    layer: Layer,
    palette,
    rgba,
    spec: MatchSpec | None = None,
    alpha_mode: str = ALPHA_MODE_PREMULTIPLIED,
) -> np.ndarray:
    """Every pixel of `layer` whose colour is within `spec` of `rgba` (four
    0..255 components, straight alpha), as a bool array.

    Truecolour is `matching_value` with the colour as its seed. Indexed
    compares the palette's colours instead of indices (module docstring), so
    an exact spec is RGBA equality and duplicate entries both match. An
    indexed layer with no palette has no colours, so nothing matches.
    """
    seed = tuple(int(c) for c in tuple(rgba)[:4])
    if layer.kind is not PixelKind.INDEX8:
        return matching_value(
            layer, np.asarray(seed, dtype=np.uint8), None, alpha_mode=alpha_mode, spec=spec
        )
    pixels = layer.pixels
    if palette is None:
        return np.zeros(pixels.shape, dtype=bool)
    entries = palette.lut_straight
    if spec is None or spec.is_exact:
        per_entry = (entries == np.asarray(seed, dtype=entries.dtype)).all(axis=1)
    else:
        per_entry = within_rgba(entries, seed, spec)
    # opaque_lut is padded to 256 entries, so indices past a short palette
    # read as transparent here as they do on display.
    clear_entry = ~palette.opaque_lut
    if alpha_mode != ALPHA_MODE_STRAIGHT:
        per_entry = per_entry | clear_entry if seed[3] == 0 else per_entry & ~clear_entry
    return per_entry[pixels]


def index_range_mask(layer: Layer, first: int, last: int, palette=None) -> np.ndarray:
    """Every pixel of an indexed `layer` whose index lies in `first..last`
    inclusive, the two taken in either order. With a palette, indices past
    its length match nothing even inside the range."""
    if layer.kind is not PixelKind.INDEX8:
        raise ValueError("an index range needs an indexed layer")
    low, high = sorted((int(first), int(last)))
    if palette is not None:
        high = min(high, len(palette) - 1)
    pixels = layer.pixels
    if high < low:
        return np.zeros(pixels.shape, dtype=bool)
    return (pixels >= low) & (pixels <= high)


def region_selection(
    mask: np.ndarray,
    existing: Selection | None,
    mode: SelectionMode,
) -> Selection | None:
    """`existing` edited by the region `mask` (document-sized bool) under
    `mode`, or None for nothing selected.

    An empty mask leaves nothing selected under Replace and Intersect, and
    leaves `existing` as it was under Add and Subtract. Otherwise the mask is
    tightened over its bounding box, so a small region carries no
    document-sized raster, and combined as a selection tool would combine it.
    """
    bounds = bounding_rect_of_mask(mask)
    if bounds.is_empty:
        if mode in (SelectionMode.REPLACE, SelectionMode.INTERSECT):
            return None
        return existing
    new = Selection.from_mask(bounds, mask[bounds.slices()])
    return combined(existing, new, mode)


def inverted(selection: Selection | None, size: Size) -> Selection | None:
    """Everything `selection` leaves out, or None if that is nothing. No
    selection inverts to everything; a feathered one inverts its coverage."""
    everything = Selection.all_of(size)
    if selection is None:
        return everything
    result = everything.combine(selection, SelectionMode.SUBTRACT)
    return None if result.is_empty else result


__all__ = [
    "colour_mask",
    "index_range_mask",
    "inverted",
    "matching_value",
    "region_selection",
]
