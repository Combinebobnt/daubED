"""Whole-layer snapshot undo item, used when a layer is small enough that diffing isn't
worth it.

`Layer.clone_content()` is what this tier was written for: a deep copy that is
still *the same layer* (same uid, same revision), so the stored contents can
say which layer they belong to without the copy pretending to be a second
layer.

**A stroke pushes one of these, not one per segment.** The tool takes the
"before" clone on press and the "after" clone on release, so a hundred
interpolated dabs cost one item.

**A large layer is still snapshotted whole**, rather than declining to record.
The intended threshold above which a pixel diff pays for itself is 4 MiB per
layer, but the alternative to a large snapshot is an operation that cannot be
undone, which is worse, and the stack's budget absorbs it by evicting. A
5000x5000 RGBA layer is 100 MB per item, so the effective undo depth on a
document that size is small: a known limit, stated rather than discovered.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from daubed.core.history.item import HistoryError, HistoryItem
from daubed.core.layer import Layer

if TYPE_CHECKING:  # pragma: no cover - import cycle, typing only
    from daubed.core.document import Document


@dataclass
class SnapshotItem(HistoryItem):
    """One layer's whole contents, before and after, and optionally the
    document scalars that moved with them.

    **The scalars are what keep one gesture to one undo press.** Moving a
    selected region changes pixels *and* the selection, and recording those as
    two items would take two presses to reverse, the second of which appears to
    do nothing when taken, a defect by this stack's own standard, which is why
    `move_layer` returns early rather than record a no-op. `StructuralItem`
    carries scalars for the same reason a conversion needs them to move
    together, so this is following a precedent rather than inventing one.

    Stored as `(field, old, new)` triples rather than as a before/after pair of
    mappings, so the two sides cannot end up describing different fields. The
    fields are `Document`'s own `DOCUMENT_SCALAR_FIELDS`, replayed through
    `set_document_field` exactly as `ParametricItem` replays one.
    """

    layer_uid: int
    before: Layer
    after: Layer
    description: str = "Edit"
    scalars: tuple[tuple[str, Any, Any], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        """Refuse a field the document cannot set, **at record time**.

        `StructuralItem`'s divergence guard, for this tier's own way of going
        wrong. `apply` restores the pixels and only then walks the scalars, so
        a name `set_document_field` rejects raises *after* the layer has
        already been rewritten, and the stack has by then popped the item off
        one side without pushing it onto the other, so the edit is neither
        applied nor reversible and there is nothing left to retry. Measured,
        not feared: a bogus name leaves the pixels reverted, the scalar
        untouched, and `can_undo` and `can_redo` both false.

        Checking here makes that unreachable: an item that cannot replay
        cannot be built, so it never reaches the stack in the first place.
        """
        from daubed.core.document import DOCUMENT_SCALAR_FIELDS

        for name, _old, _new in self.scalars:
            if name not in DOCUMENT_SCALAR_FIELDS:
                raise ValueError(
                    f"{name!r} is not a settable document field, so an item "
                    "carrying it could not be replayed"
                )

    def apply(self, document: Document, *, forward: bool) -> None:
        index = document.layer_index_by_uid(self.layer_uid)
        if index is None:
            raise HistoryError(
                f"cannot replay a snapshot: no layer with uid {self.layer_uid} "
                "is in this document"
            )
        stored = self.after if forward else self.before
        target = document.layers[index]
        if stored.pixels.shape != target.pixels.shape:
            raise HistoryError(
                f"cannot replay a snapshot: stored {stored.pixels.shape}, "
                f"layer is {target.pixels.shape}"
            )
        # A copy, not the stored array itself. Handing the array over would let
        # the next stroke paint into this item's record of the past.
        target.pixels = stored.pixels.copy()
        # Not `frame`: no pixel edit changes a delay, and a delay edit records its own item.
        for name in ("name", "visible", "locked", "opacity", "blend_mode"):
            setattr(target, name, getattr(stored, name))
        # touch() rather than restoring the stored revision: revision has to
        # keep moving forward or the compositor's staleness fingerprint reads
        # an undone layer as unchanged and leaves the old pixels on screen.
        target.touch()
        for name, old, new in self.scalars:
            document.set_document_field(name, new if forward else old)
        document.touch()

    @property
    def nbytes(self) -> int:
        """The pixels, plus whatever the scalars say they cost.

        **Asking the scalars is not defensive padding**, it is the same
        correction `ParametricItem.nbytes` already carries: a rectangular
        selection is genuinely free, but a raster mask is 25 MB on a 5000x5000
        document and this item holds two of them. Reporting only the pixels
        would let a moved raster selection sit in the stack's 512 MiB budget
        rent-free, and the budget is what decides when to evict.
        """
        return (
            self.before.pixels.nbytes
            + self.after.pixels.nbytes
            + sum(
                getattr(old, "nbytes", 0) + getattr(new, "nbytes", 0)
                for _name, old, new in self.scalars
            )
        )


@dataclass
class MultiSnapshotItem(HistoryItem):
    """Several layers' whole contents, as one undo step.

    What an edit that rewrites the pixels of many layers at once records, so
    one undo press restores every layer it touched. Not `replace_all_layers`:
    that swaps in new `Layer` objects, and a layer is meant to stay the same
    object (same uid) when only its pixels change.

    Undo walks the snapshots in reverse, the mirror of the order redo applies
    them in, so each direction is the other read backwards.
    """

    items: tuple[SnapshotItem, ...]
    description: str = "Edit"

    def __post_init__(self) -> None:
        """Refuse an item that could not replay as one step, at record time.

        An empty item would be an undo press that does nothing. Two snapshots
        of one layer would each restore the whole layer, so whichever ran last
        would silently discard the other's record.
        """
        if not self.items:
            raise ValueError("a multi-layer snapshot needs at least one layer")
        uids = [item.layer_uid for item in self.items]
        if len(set(uids)) != len(uids):
            raise ValueError(
                "a multi-layer snapshot holds each layer once; got uids "
                f"{uids}"
            )

    def apply(self, document: Document, *, forward: bool) -> None:
        # Resolve every layer before rewriting any, so a missing one cannot
        # leave the document half-restored with the item already off the stack.
        for item in self.items:
            if document.layer_index_by_uid(item.layer_uid) is None:
                raise HistoryError(
                    "cannot replay a multi-layer snapshot: no layer with uid "
                    f"{item.layer_uid} is in this document"
                )
        for item in self.items if forward else reversed(self.items):
            item.apply(document, forward=forward)

    @property
    def nbytes(self) -> int:
        return sum(item.nbytes for item in self.items)
