"""Undo items for edits to the layer *list* itself: add, delete, move,
duplicate, merge down, and the two colour-kind conversions.

**Why this tier exists at all.** Five of `Document`'s six mutating methods
change the list rather than a field on a layer, and neither of the other two
tiers can replay any of them: the parametric tier sets one named field, and the
snapshot tier stores one layer's contents. Without this, an editor that has
Save also has three destructive layer commands that cannot be taken back.

**One shape covers all five, plus both conversions.** Every one of them is some
layers leaving the stack and some layers arriving:

    add        insert one, remove nothing
    delete     remove one, insert nothing
    move       remove one and insert the same object elsewhere
    duplicate  insert the copy, remove nothing
    merge      remove the two originals, insert the merged layer
    flatten    remove every layer, insert the one they composite to
    convert    remove every layer, insert its replacement, and set the
               document scalars that changed with them
    palette    move no layer at all, and set a longer palette together with
               the save bit depth it needs

**The stored objects are the point, not an optimisation.** Every item in the
stack resolves its target by `uid`, so undo and redo must put back *the same
`Layer` objects*, never freshly constructed equivalents: a reconstructed
layer takes a new uid and every other item referring to the old one goes
unresolvable. `remove_layer` and `merge_down` both hand the object back
already, so storing it costs a reference.

Indices are stored as positions in the list *before* the removals and *after*
the insertions, which is what makes the two directions symmetrical. Removals
are applied high-index-first and insertions low-index-first, so no index in
either list is invalidated by the operation before it.

**Why storing indices at all is safe here, when the other tiers resolve by
uid.** The stack is strictly last-in-first-out, so no other structural edit can
have intervened between recording this item and applying it. Anything that
did would be above it and undone first. That is a precondition, not a
coincidence, and the divergence guard below is what enforces it: applying an
item against a list it was not recorded from raises rather than deleting
whatever happens to be sitting at that index. The parametric and snapshot
tiers cannot rely on the same argument, because a *non*-structural item can
easily outlive several reorders, which is why they resolve by uid.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING

from daubed.core.color_profile import ColorProfile
from daubed.core.geometry import Point, Size
from daubed.core.history.item import HistoryError, HistoryItem, StructuralDamage
from daubed.core.layer import Layer, PixelKind
from daubed.core.layer_tree import LayerGroup, check_tree
from daubed.core.palette import Palette
from daubed.core.resolution import Resolution
from daubed.core.selection import Selection

if TYPE_CHECKING:  # pragma: no cover - import cycle, typing only
    from daubed.core.document import Document


@dataclass(frozen=True)
class DocumentScalars:
    """The document-wide fields a colour-kind conversion or a geometry edit
    moves together.

    They have to move together: `validate()` requires every layer's kind to
    match the document's, a document's selection to lie inside its own rect,
    and an indexed document to carry a palette, so a document caught between
    the old and new states of any of these is invalid rather than merely odd.
    `size`, `offsets` and `selection` are here for the same reason
    `kind`/`palette`/`save_bit_depth` already were: a crop moves all three
    together, and an undo item is exactly the "both
    sides or neither" boundary `validate()` needs.

    **No field defaults, deliberately.** A geometry or conversion call site
    that forgets one gets a loud `TypeError` at construction, not a silently
    reset field a later `validate()` call would have to notice instead.

    `source_ancillary` is the *tuple* off `Document.source.ancillary`, not a
    stored `SourceInfo` reference: `MainWindow` mutates `source.path` in place
    after a Save As, and a stored `SourceInfo` would drift out of sync with
    the document's own the moment that happened. It is `None` exactly when
    `document.source` is `None` (a blank document or one loaded from a format,
    such as BMP, that carries no provenance at all), which is what lets
    `apply_to` leave that document's total absence of a `source` alone.
    """

    kind: PixelKind
    palette: Palette | None
    save_bit_depth: int
    size: Size
    offsets: Point | None
    selection: Selection | None
    source_ancillary: tuple[tuple[str, bytes], ...] | None
    palette_order_since_load: tuple[int, ...] | None
    # Beside the order for the same reason: undoing a remap has to make the
    # indices trustworthy again for the save path's bKGD/hIST pass-through.
    indices_renumbered_since_load: bool
    # Here for the same reason `source_ancillary` is: a geometry op that
    # invalidates pHYs has to move the chunk and the typed view together, and
    # undo has to put both back. Restoring one without the other would leave a
    # resized document claiming its old physical size.
    resolution: Resolution | None
    # The same pairing again: the colour chunks in `source_ancillary` and this
    # typed view of them have to change and be restored as one.
    color_profile: ColorProfile | None

    @classmethod
    def of(cls, document: Document) -> DocumentScalars:
        return cls(
            kind=document.kind,
            palette=document.palette,
            save_bit_depth=document.save_bit_depth,
            size=document.size,
            offsets=document.offsets,
            selection=document.selection,
            source_ancillary=(
                document.source.ancillary if document.source is not None else None
            ),
            palette_order_since_load=document.palette_order_since_load,
            indices_renumbered_since_load=document.indices_renumbered_since_load,
            resolution=document.resolution,
            color_profile=document.color_profile,
        )

    def apply_to(self, document: Document) -> None:
        document.kind = self.kind
        document.palette = self.palette
        document.save_bit_depth = self.save_bit_depth
        document.size = self.size
        document.offsets = self.offsets
        document.selection = self.selection
        # Restored like any other scalar, which is the whole reason it is a
        # field here: undoing a reorder has to put the save path's hint back
        # too, or the next save remaps against a palette that has moved on.
        document.palette_order_since_load = self.palette_order_since_load
        document.indices_renumbered_since_load = self.indices_renumbered_since_load
        document.resolution = self.resolution
        document.color_profile = self.color_profile
        # Only when both sides are non-None: a document with no `source` at
        # all (blank, or loaded from a provenance-free format like BMP) has
        # nothing here to write back into, and `source_ancillary=None` from a
        # geometry op prepared against such a document must leave it that way.
        if self.source_ancillary is not None and document.source is not None:
            document.source.ancillary = self.source_ancillary

    @property
    def nbytes(self) -> int:
        """Whatever these values say they cost, asked rather than listed.

        The same correction the parametric and snapshot tiers already carry,
        for the same reason: the stack budgets *bytes* and evicts on them, so
        a term that reports a flat zero lets whatever it holds sit in the
        budget rent-free and quietly stops the cap meaning anything.

        Originally the answer was 1 KiB at most and often 0, since the only
        field that answered at all was the palette (1,024 bytes at 256
        entries). That was not the point: asking each field rather than
        naming the ones that happen to be large means a scalar that starts
        out cheap and later grows a buffer is charged without this method
        needing to change. `selection` is the case that arrived: a packed
        mask held by an undo item now answers its own `nbytes` here, the same
        way the palette always did.

        `palette_order_since_load` is the one field that declines and is meant
        to: a tuple of at most 256 small ints is under 2 KiB against a 512 MiB
        budget, and special-casing it would be more machinery than the number
        is worth.
        """
        return sum(
            getattr(getattr(self, field.name), "nbytes", 0) for field in fields(self)
        )


@dataclass
class StructuralItem(HistoryItem):
    """Layers leaving and arriving, with the active index on both sides."""

    removed: tuple[tuple[int, Layer], ...] = ()
    inserted: tuple[tuple[int, Layer], ...] = ()
    active_before: int = 0
    active_after: int = 0
    scalars_before: DocumentScalars | None = None
    scalars_after: DocumentScalars | None = None
    description: str = "Edit"
    # An earlier deletion can still hold the inserted object. Undo restores
    # its detached parent before that deletion puts it back in the stack.
    inserted_group_changes: tuple[tuple[Layer, int | None, int | None], ...] = ()
    # Which way the item last went. A recorded item starts applied forward:
    # every command records after making the change itself.
    _forward: bool = field(default=True, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        # Scalars alone are an edit (a palette that also moves the save depth),
        # but only with both sides: a missing `scalars_before` would undo to nothing.
        if not self.removed and not self.inserted and (
            self.scalars_before is None or self.scalars_after is None
        ):
            raise ValueError(
                "a structural item that neither removes nor inserts anything "
                "nor moves both sides of the document scalars describes no edit"
            )

    def apply(self, document: Document, *, forward: bool) -> None:
        if forward:
            self._transform(
                document,
                take=self.removed,
                give=self.inserted,
                active=self.active_after,
                scalars=self.scalars_after,
            )
        else:
            self._transform(
                document,
                take=self.inserted,
                give=self.removed,
                active=self.active_before,
                scalars=self.scalars_before,
            )
        for layer, detached_parent, inserted_parent in self.inserted_group_changes:
            layer.set_group(inserted_parent if forward else detached_parent)
        document.touch()
        self._forward = forward

    @staticmethod
    def _transform(
        document: Document,
        *,
        take: tuple[tuple[int, Layer], ...],
        give: tuple[tuple[int, Layer], ...],
        active: int,
        scalars: DocumentScalars | None,
    ) -> None:
        # Highest index first: removing a lower one would shift every index
        # above it and silently take out the wrong layer.
        for index, layer in sorted(take, key=lambda pair: -pair[0]):
            if not 0 <= index < len(document.layers):
                raise HistoryError(
                    f"cannot replay: index {index} is outside this document's "
                    f"0..{len(document.layers) - 1}"
                )
            if document.layers[index] is not layer:
                raise HistoryError(
                    f"cannot replay: the layer at index {index} is not the one "
                    f"this item recorded (uid {layer.uid}). The stack and the "
                    "document have diverged"
                )
            del document.layers[index]

        # Lowest index first, for the mirror-image reason.
        for index, layer in sorted(give, key=lambda pair: pair[0]):
            if not 0 <= index <= len(document.layers):
                raise HistoryError(
                    f"cannot replay: index {index} is outside this document's "
                    f"0..{len(document.layers)}"
                )
            document.layers.insert(index, layer)

        if scalars is not None:
            scalars.apply_to(document)
        document.active_index = max(0, min(active, len(document.layers) - 1))

    @property
    def damage(self) -> StructuralDamage | None:
        """The layers the last application brought in and took out, or None
        when the item also moves document scalars (a conversion, a geometry
        edit), which change the display in ways no layer list describes."""
        if self.scalars_before is not None or self.scalars_after is not None:
            return None
        arrived, left = (
            (self.inserted, self.removed) if self._forward
            else (self.removed, self.inserted)
        )
        return StructuralDamage(
            arrived=tuple(layer for _, layer in arrived),
            left=tuple(layer for _, layer in left),
        )

    @property
    def nbytes(self) -> int:
        """The pixel buffers this item is keeping alive that the document is
        not.

        Exactly one of the two sides is detached at any moment (the removed
        layers while the item sits on the undo stack, the inserted ones once it
        has been undone and moved to the redo stack), so the peak is the
        larger of the two, and using it means the figure never depends on which
        way the item currently points. Four of the five list operations still
        come out at zero or near it; only delete, merge and convert hold real
        buffers, and those are layers that already existed.

        **The scalars join the side they were recorded with, rather than
        being added on top.** `scalars_before` describes the document as it
        was before the edit, so it is detached at exactly the moments
        `removed` is, and `scalars_after` at exactly the moments `inserted`
        is. Pairing them keeps the "one side is live, one is held" argument
        above true of the whole figure instead of only of its pixel half; a
        flat sum would charge a palette the document is still using.
        """
        return max(
            sum(layer.pixels.nbytes for _, layer in self.removed)
            + (0 if self.scalars_before is None else self.scalars_before.nbytes),
            sum(layer.pixels.nbytes for _, layer in self.inserted)
            + (0 if self.scalars_after is None else self.scalars_after.nbytes),
        )


@dataclass(frozen=True)
class TreeState:
    """A stack side by reference, with mutable layer parent links captured separately."""

    members: tuple[tuple[Layer, int | None], ...]
    groups: tuple[LayerGroup, ...]
    active_index: int
    active_group: int | None = None

    @classmethod
    def of(cls, document: Document) -> TreeState:
        return cls(
            tuple((layer, layer.group_uid) for layer in document.layers),
            document.layer_groups, document.active_index, document.active_group,
        )

    def check(self, kind: PixelKind) -> None:
        # Shallow substitutes let the same tree validator inspect pending links.
        layers = [
            layer if layer.group_uid == parent else replace(layer, group_uid=parent)
            for layer, parent in self.members
        ]
        check_tree(layers, self.groups, kind)


@dataclass
class TreeItem(HistoryItem):
    """Both sides of a tree edit; no pixel copies and no narrow damage claim.

    A parent link can change without changing a layer's identity or revision.
    Check those links as well as the object order and frozen group tuple before
    applying. Active selection and collapse are not divergence checks: either
    can have changed without recording an edit.
    """

    before: TreeState
    after: TreeState
    description: str = "Edit Layer Groups"

    def apply(self, document: Document, *, forward: bool) -> None:
        source, target = (self.before, self.after) if forward else (self.after, self.before)
        if document.layer_groups is not source.groups or source.members != tuple(
            (layer, layer.group_uid) for layer in document.layers
        ):
            raise HistoryError("cannot replay: the layer tree and the history have diverged")
        target.check(document.kind)
        for layer, parent in target.members:
            layer.set_group(parent)
        document.layers[:] = [layer for layer, _ in target.members]
        document.layer_groups = target.groups
        document.active_index = target.active_index
        document.active_group = target.active_group
        document.touch()

    @property
    def nbytes(self) -> int:
        # Only layers missing from one side are held alive by the item. As with
        # StructuralItem, only one side can be detached at a time.
        before = {layer for layer, _ in self.before.members}
        after = {layer for layer, _ in self.after.members}
        return max(
            sum(layer.pixels.nbytes for layer in before - after),
            sum(layer.pixels.nbytes for layer in after - before),
        )
