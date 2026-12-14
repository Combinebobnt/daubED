"""Color Lookup: a loaded `.cube` table applied in the document's own space.

Not a registry `Operation`: the table is loaded data a dialog owns, taken by
reference, never a file path stored as a parameter, so a replay could never
quietly read a different file (or none) under the same name. This module is
the headless half, a document plus a prepared transform in and a recorded
edit out, so preview and Apply share one refusal and one transform.

**Indexed:** the transform runs over the palette's real entries (unused ones
and the hidden RGB of transparent ones included), at most 256 evaluations
however large the image, and one replacement palette is recorded. Every
layer and frame renders through it, so nothing runs per layer. Indices,
duplicates, entry count and order, the alpha column and `trns_length` are
untouched. A selection is refused: it cannot narrow a shared palette.

**Truecolour:** the active layer's straight RGB goes through a radius-zero
pointwise kernel with alpha copied from the original, so a hard selection,
a feathered one and the preview all go through the same `ops/kernel.py`
seams as every other kernel effect.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from daubed.core.cube_lut import RgbTransform
from daubed.core.edges import EdgeBehaviour
from daubed.core.history import commands
from daubed.core.layer import layer_refusal
from daubed.core.preview import TransformPreview, WindowPreview, previewed_palette
from daubed.core.progress import Progress, check_cancelled
from daubed.ops.kernel import apply_kernel, kernel_preview, tiled
from daubed.ops.palette_space import refuse_indexed_selection

DESCRIPTION = "Color Lookup"


def color_lookup_refusal(document) -> str:
    """Why Color Lookup cannot run on `document` now, or "".

    A palette edit is not blocked by a layer's lock or visibility (it is not
    a layer edit); a truecolour edit of the active layer is.
    """
    if document.palette is not None:
        availability = refuse_indexed_selection(document)
        return "" if availability.enabled else availability.reason
    return layer_refusal(document.active_layer, document)


def _kernel(transform: RgbTransform, progress: Progress | None = None):
    def candidate(window: np.ndarray, rect, step: int = 1) -> np.ndarray:
        # The window is already sampled at `step`, so position plays no part.
        result = window.copy()
        result[..., :3] = transform(window[..., :3])
        return result

    return tiled(candidate, radius=0, edge=EdgeBehaviour.CLAMP, progress=progress)


def color_lookup_preview(document, transform: RgbTransform):
    """The canvas spec for `transform` on `document`'s current target."""
    layer = document.active_layer
    if document.palette is not None:
        return TransformPreview(layer_uid=layer.uid, transform=transform, selection=None)
    render = kernel_preview(document, _kernel(transform), radius=0, edge=EdgeBehaviour.CLAMP)
    return WindowPreview(layer.uid, render, document.selection, pointwise=True)


def apply_color_lookup(
    document,
    transform: RgbTransform,
    *,
    progress: Progress | None = None,
    before_write: Callable[[], None] | None = None,
) -> bool:
    """Record the lookup on `document`. Returns whether anything changed.

    `before_write` runs after every pixel is computed and masked and before
    anything is snapshotted or written, so a cancel or a refusal raised there
    leaves the document untouched. Raises `ValueError` if the document refuses.
    """
    if reason := color_lookup_refusal(document):
        raise ValueError(reason)
    palette = document.palette
    if palette is None:
        return apply_kernel(
            document, _kernel(transform, progress), radius=0, edge=EdgeBehaviour.CLAMP,
            description=DESCRIPTION, before_write=before_write,
        )
    # The preview's own palette construction, so the two cannot drift.
    new_palette = previewed_palette(palette, transform)
    if before_write is not None:
        before_write()
    if np.array_equal(new_palette.entries, palette.entries):
        return False
    check_cancelled()
    return commands.set_palette(document, new_palette, description=DESCRIPTION)


__all__ = [
    "DESCRIPTION",
    "apply_color_lookup",
    "color_lookup_preview",
    "color_lookup_refusal",
]
