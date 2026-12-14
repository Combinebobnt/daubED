"""Shared machinery for the operations that run in palette space.

Adjustments run in palette space on an indexed document (256 colour
evaluations, indices untouched) and in pixel space on a truecolour one; see
`main_window.py`'s own `_build_adjustments_menu` docstring for why that split
is drawn. `apply_rgb_transform` is the one place that branches on it, so every
adjustment shares the same handling of the palette's hard invariants: within
`apply_rgb_transform` the alpha column carries tRNS and is never touched,
`trns_length` and `len(palette)` are preserved exactly rather than derived,
and a fresh array replaces `Palette.entries` rather than mutating it (it is
frozen).

**That alpha sentence is scoped to this module, not to the program.** The
sibling `alpha_space.py` writes the alpha column and only the alpha column,
for the operations whose whole subject is transparency. The two are split on
which column they touch precisely so neither one's contract has to be widened
into "sometimes RGB, sometimes alpha".

`refuse_indexed_selection` is the other half every current adjustment shares:
on an indexed document a selection cannot narrow a whole-palette edit, so it
is refused with a reason naming the palette rather than silently applied to
the whole document or silently ignored.

**A truecolour selection is gathered, unless it is feathered.** A hard
selection hands the transform only its selected pixels, the measured fast
path. A feathered one runs the transform over its whole bounds and blends the
result back through its coverage, since a partly selected pixel needs both
its old and its new colour.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from daubed.core.history import commands
from daubed.core.palette import Palette
from daubed.ops.base import Availability
from daubed.ops.kernel import masked_candidate

#: An RGB-only transform: `(N, 3)` uint8 in, `(N, 3)` uint8 out. Applied to
#: palette entries on an indexed document and to pixels on a truecolour one;
#: the alpha column never reaches it either way.
RgbTransform = Callable[[np.ndarray], np.ndarray]

SELECTION_ON_INDEXED_REASON = (
    "This adjustment recolours the whole palette; a selection cannot narrow "
    "that. Deselect first."
)


def refuse_indexed_selection(document) -> Availability:
    """Refuse when a selection exists on an indexed document, naming why.

    The settled answer for a whole-palette edit meeting a selection: greyed
    with a reason rather than applied to the whole document with a warning,
    since the latter would be indistinguishable from the silent
    convert-to-truecolour this program exists not to do.
    """
    if document.palette is not None and document.selection is not None:
        return Availability(False, SELECTION_ON_INDEXED_REASON)
    return Availability(True)


def unchanged(rgb: np.ndarray) -> np.ndarray:
    """The identity `RgbTransform`: what an adjustment previews at the values
    where its `apply` declines to record anything."""
    return rgb


def lut_transform(luts: np.ndarray) -> RgbTransform:
    """An `RgbTransform` that gathers each channel through its own 256-entry
    table, given a `(3, 256)` uint8 array.

    Beside `apply_rgb_transform` rather than in any one operation's module,
    because every table-driven adjustment wants the same three-gather
    function and two copies of it would be two chances to transpose a
    channel. The gather is shape-agnostic, so it serves both the `(N, 3)` the
    selected path hands over and the `(H, W, 3)` the whole-layer path does.
    """
    tables = np.asarray(luts, dtype=np.uint8)
    if tables.shape != (3, 256):
        raise ValueError(f"expected a (3, 256) LUT set, got {tables.shape}")

    def transform(rgb: np.ndarray) -> np.ndarray:
        out = np.empty_like(rgb)
        for channel in range(3):
            out[..., channel] = tables[channel][rgb[..., channel]]
        return out

    return transform


def apply_rgb_transform(
    document, transform: RgbTransform, *, description: str
) -> bool:
    """Run `transform` over RGB only, in whichever space this document uses,
    and record the edit. Returns whether anything changed."""
    if document.palette is not None:
        return _apply_indexed(document, transform, description)
    return _apply_truecolour(document, transform, description)


def _apply_indexed(document, transform: RgbTransform, description: str) -> bool:
    palette = document.palette
    entries = np.array(palette.entries, dtype=np.uint8, copy=True)
    new_rgb = transform(entries[:, :3])
    if np.array_equal(new_rgb, entries[:, :3]):
        return False
    entries[:, :3] = new_rgb
    # `trns_length` is carried across untouched rather than recomputed:
    # `Palette.with_entries` would derive it from the (unchanged) alpha
    # column, which happens to agree here, but stating it directly is what
    # makes "never derive it" true by construction rather than by luck.
    new_palette = Palette(entries=entries, trns_length=palette.trns_length)
    return commands.set_palette(document, new_palette, description=description)


def _apply_truecolour(document, transform: RgbTransform, description: str) -> bool:
    index = document.active_index
    layer = document.layers[index]
    region = layer.pixels[:, :, :3]
    selection = document.selection

    if selection is None:
        new_rgb = transform(region)
        if np.array_equal(new_rgb, region):
            return False
        before = layer.clone_content()
        layer.pixels[:, :, :3] = new_rgb
    elif selection.coverage is not None:
        rect = selection.bounds.intersect(document.rect)
        if rect.is_empty:
            return False
        original = layer.pixels[rect.slices()]
        candidate = original.copy()
        candidate[:, :, :3] = transform(original[:, :, :3])
        blended = masked_candidate(original, candidate, selection, rect)
        if np.array_equal(blended, original):
            return False
        before = layer.clone_content()
        layer.pixels[rect.slices()] = blended
    else:
        mask = selection.to_mask(document.size)
        if not mask.any():
            return False
        existing = region[mask]
        new_rgb = transform(existing)
        if np.array_equal(new_rgb, existing):
            return False
        before = layer.clone_content()
        region[mask] = new_rgb

    # touch() before record_snapshot, which itself does not touch: the
    # compositor's ordering rule (touch, then let the caller invalidate).
    layer.touch()
    commands.record_snapshot(document, before, index, description=description)
    return True


__all__ = [
    "SELECTION_ON_INDEXED_REASON",
    "RgbTransform",
    "apply_rgb_transform",
    "lut_transform",
    "refuse_indexed_selection",
    "unchanged",
]
