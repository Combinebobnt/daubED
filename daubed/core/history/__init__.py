"""Undo/redo: parametric, snapshot and pixel-diff history items, and the capped history
stack.

Items are chosen by what an edit actually changes rather than by how big it is:

- `ParametricItem`: one named field moving between two values. Stores
  nothing, because the values *are* the record. Covers visibility, opacity,
  blend mode, rename, lock, frame delay, and palette edits.
- `LayerTransformItem`: one layer flipped, turned or wrapped. Stores
  nothing either: the inverse transform is the record.
- `StructuralItem`: the layer list changing shape. Covers add, delete, move,
  duplicate, merge down and the colour-kind conversions.
- `TreeItem`: both sides of a change to layer groups or their membership.
- `SnapshotItem`: one layer's whole contents. What a paint tool records.
- `MultiSnapshotItem`: several `SnapshotItem`s undone and redone as one step,
  for an edit that rewrites many layers' pixels at once.
- `PixelDiffItem`: a bounding box and an optional packed mask, holding
  whichever pixels are not currently in the layer and swapping them back in
  on each apply.
- `GroupItem`: any of the above, already pushed one at a time, folded into
  one undo step afterwards. What a macro run leaves behind.

`PixelDiffItem` only starts paying for itself at canvas sizes larger than
typical sprites.
"""

from daubed.core.history.group import GroupItem
from daubed.core.history.item import (
    FieldDamage,
    FieldsDamage,
    HistoryError,
    HistoryItem,
    StructuralDamage,
)
from daubed.core.history.parametric import LayerTransformItem, ParametricItem
from daubed.core.history.pixel_diff import PixelDiffItem
from daubed.core.history.snapshot import MultiSnapshotItem, SnapshotItem
from daubed.core.history.stack import MAX_BYTES, MAX_ITEMS, HistoryStack
from daubed.core.history.structural import DocumentScalars, StructuralItem, TreeItem

__all__ = [
    "MAX_BYTES",
    "MAX_ITEMS",
    "DocumentScalars",
    "FieldDamage",
    "FieldsDamage",
    "GroupItem",
    "HistoryError",
    "HistoryItem",
    "HistoryStack",
    "LayerTransformItem",
    "MultiSnapshotItem",
    "ParametricItem",
    "PixelDiffItem",
    "SnapshotItem",
    "StructuralDamage",
    "StructuralItem",
    "TreeItem",
]
