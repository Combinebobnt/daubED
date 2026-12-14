"""Zero-storage undo items: flips, rotates, invert, reorder, visibility, opacity,
offsets, palette edits.

The tier that stores nothing at all, just a field name and the two values it
moved between. `Layer.set_field` was written for this: it validates, it bumps
`revision`, and it returns whether anything actually changed so a no-op edit is
never recorded.

**The flips, rotates and offsets here are one layer's**, `LayerTransformItem`:
a permutation of that layer's cells, undone by the inverse permutation, so it
stores the transform and the layer's uid and nothing else. The whole-image
forms are structural instead, because they change the document's size, sprite
offset and selection along with every layer, and they replace the layers
outright.

**Reorder is not in this tier**, despite the first line above listing it.
`move_layer` edits the layer *list*, not a field on a layer, so it belongs to
the structural tier along with add, delete, duplicate and merge.

**A palette edit is zero-storage too, which is not obvious.** `Palette` is
frozen and value-immutable, so `with_entry` returns a *different object* rather
than mutating the one the document holds. Storing the old reference is
therefore a complete record of the old palette: nothing can have edited it
behind undo's back, because nothing can edit it at all. A selection is stored
on exactly the same terms.

**But "zero-storage" describes the values, not the tier**, so `nbytes` asks
them rather than assuming. A rectangular selection really is free; a raster
selection mask is not, and an item that under-reported it would sit in the
stack's byte budget rent-free.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from daubed.core.history.item import FieldDamage, HistoryError, HistoryItem

if TYPE_CHECKING:  # pragma: no cover - import cycle, typing only
    from daubed.core.document import Document
    from daubed.core.geometry import Rect
    from daubed.core.layer_transform import LayerTransform

#: The layer fields that change how a layer composites without touching a
#: pixel. Every other field (a name, a lock, a frame delay) claims nothing.
DISPLAY_FIELDS = frozenset({"opacity", "blend_mode", "visible"})


@dataclass
class ParametricItem(HistoryItem):
    """One scalar field moving between two values.

    `layer_uid` is None for a document-level field (`Document`'s
    `DOCUMENT_SCALAR_FIELDS`), and a layer's uid otherwise.
    """

    field: str
    old: Any
    new: Any
    layer_uid: int | None = None
    description: str = "Edit"
    # A group edit replaces the whole descriptor tuple; the gesture belongs
    # to one group and one field, not to that shared document field.
    group_uid: int | None = None
    group_field: str | None = None

    def apply(self, document: Document, *, forward: bool) -> None:
        value = self.new if forward else self.old
        if self.layer_uid is None:
            document.set_document_field(self.field, value)
            return
        index = document.layer_index_by_uid(self.layer_uid)
        if index is None:
            raise HistoryError(
                f"cannot replay {self.field!r}: no layer with uid "
                f"{self.layer_uid} is in this document"
            )
        document.set_layer_field(index, self.field, value)

    @property
    def damage(self) -> FieldDamage | None:
        """A `FieldDamage` for a layer's display field, else None.

        Name, lock and frame delay also change nothing on screen, but
        claiming that is a different assertion from "only where the layer
        has coverage", so they keep today's full recomposite.
        """
        if self.layer_uid is not None and self.field in DISPLAY_FIELDS:
            return FieldDamage(self.layer_uid)
        return None

    @property
    def nbytes(self) -> int:
        """Zero for the scalars, and whatever the value says otherwise.

        **"Zero-storage" is a property of the values this tier happens to
        hold, not a guarantee of the tier**, and the difference only becomes
        visible once one of them is large. A selection is the first: a
        rectangle genuinely costs nothing, but a packed raster mask is about
        3.1 MB on a 5000x5000 document (25 MB at a byte per pixel), and the
        stack budgets *bytes* and evicts on
        them, so an item reporting a flat zero would sit in a 512 MiB budget
        rent-free and quietly stop the cap meaning anything.

        Asking the value rather than listing the fields, so the next large
        one is charged without this method knowing it exists.
        """
        return getattr(self.old, "nbytes", 0) + getattr(self.new, "nbytes", 0)


@dataclass
class LayerTransformItem(HistoryItem):
    """One layer flipped, turned or wrapped, undone by the inverse transform.

    Stores no pixels: the transform is a permutation of the layer's cells, so
    the inverse restores them byte for byte. An older pixel-diff or snapshot
    item for the same layer stays valid because the stack is LIFO: by the
    time one of those replays, this item has been undone and the layer is
    back in the orientation that item recorded.

    `bounds` is the whole layer, taken from the document when the command
    records the item, and LIFO again keeps it right: whatever changes the
    canvas size later is undone before this item is.
    """

    layer_uid: int
    transform: LayerTransform
    bounds: Rect
    description: str = "Edit"

    def apply(self, document: Document, *, forward: bool) -> None:
        index = document.layer_index_by_uid(self.layer_uid)
        if index is None:
            raise HistoryError(
                f"cannot replay {self.transform.kind.value!r}: no layer with uid "
                f"{self.layer_uid} is in this document"
            )
        document.transform_layer(
            index, self.transform if forward else self.transform.inverse()
        )

    @property
    def damage(self) -> tuple[int, Rect]:
        """The layer and its whole rect, in both directions.

        A legal claim because this item wrote those pixels itself, and true
        only because `Document.transform_layer` replaces the layer's whole
        buffer. A form that moved only some of the layer's pixels (inside a
        selection, say) would have to derive its own claim, not inherit this.
        """
        return (self.layer_uid, self.bounds)
