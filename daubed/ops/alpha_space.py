"""Shared machinery for the operations that rewrite alpha rather than colour.

The sibling of `palette_space.py`, and deliberately a second module rather
than a widened `apply_rgb_transform`. That function's contract is RGB-only,
and its docstring states that the alpha column carries tRNS and never reaches
a transform; widening it would make that sentence false for every adjustment
that relies on it. So the split runs on the *column*, not on the document
kind: colour transforms go through one module, alpha transforms through this
one, and both branch on indexed-versus-truecolour the same way.

The palette's hard invariants are handled here exactly as they are there:
`trns_length` and `len(palette)` are preserved verbatim rather than derived,
and a fresh array replaces `Palette.entries` rather than mutating it (it is
frozen). Preserving `trns_length` matters more here than it does for an RGB
edit, because this module is the one that can leave every entry opaque: the
file then keeps an all-255 tRNS chunk rather than dropping it, which is the
"never derive it" rule applied consistently rather than an oversight.

A feathered truecolour selection is handled as `palette_space.py` handles
it: the transform runs over the whole bounds and blends back through the
coverage, which in premultiplied space moves alpha and leaves RGB alone.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from daubed.core.history import commands
from daubed.core.preview import alpha_transformed_palette
from daubed.ops.base import Availability
from daubed.ops.kernel import masked_candidate

#: An alpha-only transform: `(N,)` uint8 in, `(N,)` uint8 out. Applied to the
#: palette's alpha column on an indexed document and to the active layer's
#: alpha plane on a truecolour one; RGB never reaches it either way.
AlphaTransform = Callable[[np.ndarray], np.ndarray]

SELECTION_ON_INDEXED_ALPHA_REASON = (
    "This adjustment rewrites the whole palette's transparency; a selection "
    "cannot narrow that. Deselect first."
)


def refuse_indexed_selection_for_alpha(document) -> Availability:
    """Refuse when a selection exists on an indexed document, naming why.

    A separate sentence from `palette_space.SELECTION_ON_INDEXED_REASON`,
    which says "recolours the whole palette". That wording would be wrong
    here: nothing about a colour changes, only what is transparent.
    """
    if document.palette is not None and document.selection is not None:
        return Availability(False, SELECTION_ON_INDEXED_ALPHA_REASON)
    return Availability(True)


def apply_alpha_transform(
    document, transform: AlphaTransform, *, description: str
) -> bool:
    """Run `transform` over alpha only, in whichever space this document uses,
    and record the edit. Returns whether anything changed."""
    if document.palette is not None:
        return _apply_indexed(document, transform, description)
    return _apply_truecolour(document, transform, description)


def _apply_indexed(document, transform: AlphaTransform, description: str) -> bool:
    palette = document.palette
    # Shared with the live preview, which is what keeps `trns_length` carried
    # across verbatim on both sides.
    new_palette = alpha_transformed_palette(palette, transform)
    if np.array_equal(new_palette.entries[:, 3], palette.entries[:, 3]):
        return False
    return commands.set_palette(document, new_palette, description=description)


def _apply_truecolour(document, transform: AlphaTransform, description: str) -> bool:
    index = document.active_index
    layer = document.layers[index]
    plane = layer.pixels[:, :, 3]
    selection = document.selection

    if selection is None:
        new_alpha = transform(plane)
        if np.array_equal(new_alpha, plane):
            return False
        before = layer.clone_content()
        layer.pixels[:, :, 3] = new_alpha
    elif selection.coverage is not None:
        rect = selection.bounds.intersect(document.rect)
        if rect.is_empty:
            return False
        original = layer.pixels[rect.slices()]
        candidate = original.copy()
        candidate[:, :, 3] = transform(original[:, :, 3])
        blended = masked_candidate(original, candidate, selection, rect)
        if np.array_equal(blended, original):
            return False
        before = layer.clone_content()
        layer.pixels[rect.slices()] = blended
    else:
        mask = selection.to_mask(document.size)
        if not mask.any():
            return False
        existing = plane[mask]
        new_alpha = transform(existing)
        if np.array_equal(new_alpha, existing):
            return False
        before = layer.clone_content()
        plane[mask] = new_alpha

    # touch() before record_snapshot, which itself does not touch: the
    # compositor's ordering rule (touch, then let the caller invalidate).
    layer.touch()
    commands.record_snapshot(document, before, index, description=description)
    return True


__all__ = [
    "SELECTION_ON_INDEXED_ALPHA_REASON",
    "AlphaTransform",
    "apply_alpha_transform",
    "refuse_indexed_selection_for_alpha",
]
