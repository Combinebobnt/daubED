"""Merge a set of layers without changing its compositing order where it matters.

Merge Down collapses an adjacent pair; this module answers the same question
for an arbitrary set of members, possibly with non-member *between* layers
interleaved. The merged layer takes the top member's place, so every between
layer ends up beneath it. Three structural checks guard that replacement:

- **No contributing member.** The merged layer would be empty, and on an indexed
  palette with no transparent index "empty" means opaque index 0, which would
  paint over everything beneath it.
- **A non-Normal member, truecolour only, unless the members are one
  contiguous block from the bottom of their compositing context.** Source-over
  is associative, so Normal members composite in isolation to their in-context
  contribution; a blend mode would see an empty backdrop instead of the real
  one. Indexed documents never blend, so this never applies to them.
- **A between layer whose coverage meets that of a member below it.** Where
  they do not meet, at every cell either the between layer or every member
  beneath it is fully transparent, and a fully transparent cell is the identity
  under every blend mode, so reordering them changes nothing.

The checks are conservative: some refused merges would have been harmless.
Accepted indexed merges are exact. In truecolour the isolated block is
rounded to straight RGBA8 before it is composited with the remaining layers.
Even with Normal blends this can push both final straight colour and alpha
across rounding boundaries, moving a packed premultiplied channel by two
steps. Colour Dodge, Colour Burn, Overlay, Soft Light and Hard Light above
the block, or on a group containing it, can magnify that shift, so a fourth
check, last because it alone composites, measures the merge wherever one of
them could see the block and refuses past two steps
(`core/merge_rounding.py`). Merge Down rounds its pair the same way and
refuses the same way.

Members and intervening layers must have the same immediate parent. Within it,
only *contributing* layers count: their own eye is on, and in truecolour their
opacity is above 0. A hidden parent hides the result too, but must not erase
what is inside it when it is shown again.

Not methods on `Document`: neither function mutates anything, and the edit
itself is `commands.merge_layers`, one structural undo step.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from daubed.core.document import Document
from daubed.core.flatten import flatten_indices, flatten_rgba
from daubed.core.layer import BlendMode, Layer, PixelKind, blend_mode_label
from daubed.core.layer_tree import compositing_context_start

# MergeRefused lives with the rounding check so `Document` can raise it too.
from daubed.core.merge_rounding import MergeRefused, rounding_culprit  # noqa: F401

EMPTY_REFUSAL = (
    "None of the selected layers shows: each is hidden or at 0% opacity, so "
    "the merged layer would be empty. Show at least one of them first."
)
BLEND_REFUSAL = (
    'Cannot merge the selected layers: "{name}" uses the {mode} blend mode and '
    "there are other layers beneath or between the selected ones, so the merged "
    "result would not match what is on screen: blend modes are not associative. "
    'Set "{name}" to Normal first, or select a block of layers starting at the '
    "bottom of the stack."
)
GROUP_BLEND_REFUSAL = BLEND_REFUSAL.replace(
    "bottom of the stack.", "bottom of its compositing context without crossing layer groups."
)
OVERLAP_REFUSAL = (
    'Cannot merge the selected layers: "{between}" lies between them and '
    'overlaps "{member}" beneath it. The merged layer goes where "{top}" is, '
    'above "{between}", so "{member}" would cover part of it. Select '
    '"{between}" too, or merge the layers on either side of it separately.'
)
GROUP_REFUSAL = "The selected layers are in different layer groups."
ROUNDING_REFUSAL = (
    'Cannot merge the selected layers: "{name}" uses the {mode} blend mode, '
    "which magnifies the small rounding a merge makes, so the merged result "
    'would visibly differ from what is on screen. Set "{name}" to Normal or '
    "hide it while merging if that difference is acceptable."
)


def _members(document: Document, indices: Sequence[int]) -> list[int]:
    chosen = sorted(set(indices))
    if len(chosen) < 2:
        raise ValueError("merging layers needs at least two of them")
    for index in chosen:
        document.check_index(index)
    return chosen


def _contributes(document: Document, layer: Layer) -> bool:
    if not layer.visible:
        return False
    return document.kind is PixelKind.INDEX8 or layer.opacity > 0.0


def _coverage(document: Document, layer: Layer) -> np.ndarray:
    """Cells that are not fully transparent, by the compositing authority."""
    if document.kind is PixelKind.INDEX8:
        assert document.palette is not None  # guaranteed by validate()
        return document.palette.opaque_lut[layer.pixels]
    return layer.pixels[:, :, 3] > 0


def merge_refusal(document: Document, indices: Sequence[int]) -> str | None:
    """Why merging the layers at `indices` would refuse, or None if it would
    not. Fewer than two indices is a caller bug and raises plain `ValueError`.

    A query, so a caller with something to do first (landing a live tool) can
    find a refusal out and leave everything as it was.
    """
    chosen = _members(document, indices)
    layers = document.layers
    parent = layers[chosen[0]].group_uid
    if any(layer.group_uid != parent for layer in layers[chosen[0] : chosen[-1] + 1]):
        return GROUP_REFUSAL
    contributing = [i for i in chosen if _contributes(document, layers[i])]
    if not contributing:
        return EMPTY_REFUSAL

    if document.kind is not PixelKind.INDEX8:
        start = compositing_context_start(document, layers[chosen[0]])
        bottom_block = chosen == list(range(start, start + len(chosen)))
        if not bottom_block:
            for index in reversed(contributing):
                mode = layers[index].blend_mode
                if mode is not BlendMode.NORMAL:
                    message = GROUP_BLEND_REFUSAL if parent is not None else BLEND_REFUSAL
                    return message.format(
                        name=layers[index].name, mode=blend_mode_label(mode)
                    )

    members = set(chosen)
    union: np.ndarray | None = None
    covered_by: list[tuple[int, np.ndarray]] = []
    overlap: tuple[int, int] | None = None
    for index in range(chosen[0], chosen[-1] + 1):
        layer = layers[index]
        if not _contributes(document, layer):
            continue
        cover = _coverage(document, layer)
        if index in members:
            covered_by.append((index, cover))
            union = cover.copy() if union is None else (union | cover)
        elif union is not None and np.any(cover & union):
            # Topmost member beneath that this between layer actually meets.
            member = next(i for i, c in reversed(covered_by) if np.any(c & cover))
            overlap = (index, member)
    if overlap is None:
        if document.kind is PixelKind.INDEX8:
            return None
        # Last, since it is the only check that composites.
        culprit = rounding_culprit(document, chosen, merged_slot(chosen))
        if culprit is None:
            return None
        return ROUNDING_REFUSAL.format(
            name=culprit.name, mode=blend_mode_label(culprit.blend_mode)
        )
    between, member = overlap
    return OVERLAP_REFUSAL.format(
        between=layers[between].name,
        member=layers[member].name,
        top=layers[chosen[-1]].name,
    )


def merged_layer(document: Document, indices: Sequence[int]) -> Layer:
    """The one layer the members composite to in isolation, plain and frameless,
    with the bottom member's name and lock. Checks nothing: ask
    `merge_refusal` first."""
    chosen = _members(document, indices)
    members = [document.layers[i] for i in chosen]
    if document.kind is PixelKind.INDEX8:
        assert document.palette is not None  # guaranteed by validate()
        pixels = flatten_indices(members, document.size, document.palette)
    else:
        pixels = flatten_rgba(members, document.size)
    bottom = members[0]
    # No `frame=`: merged frames are neither one, so no delay carries over.
    return Layer(pixels=pixels, name=bottom.name, locked=bottom.locked, group_uid=bottom.group_uid)


def merged_slot(indices: Sequence[int]) -> int:
    """The merged layer's index: the top member's, once those below it are gone."""
    chosen = sorted(set(indices))
    return chosen[-1] - (len(chosen) - 1)
