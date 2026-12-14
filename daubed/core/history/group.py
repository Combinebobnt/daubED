"""Several history items undone and redone as one step.

What a macro run leaves behind: its steps are pushed one at a time, exactly
as if each had been run by hand, and then folded into one of these so a
single undo press backs out the whole run.

**No up-front resolution pass**, unlike `MultiSnapshotItem`. A later child
can target a layer an earlier child created, so whether a child can apply is
only knowable once the children before it have. A child raising
`HistoryError` is a programming error and propagates, as it would for the
child on its own.

**Damage is claimed for a single child, or for display fields only.** One
child's claim is exactly the group's, so it is passed through and a one-step
macro stays as cheap to undo as the bare step was. Two or more report None
(recomposite everything): merging claims across children, some of them
structural, is not worth it for an undo that happens once per macro run.

The exception is a group whose every child claims a `FieldDamage`, each on a
different layer, which answers a `FieldsDamage` naming them all. That is what
an Opacity drag over several selected layers records on every tick, and on a
5000x5000 truecolour image with three sparse layers a tick measured about
300 ms recompositing everything against about 35 ms redrawing each layer's
coverage. A layer named twice changed its revision twice, which no
one-step-per-layer acknowledgement can describe, so that stays None.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from daubed.core.history.item import (
    FieldDamage,
    FieldsDamage,
    HistoryItem,
    StructuralDamage,
)

if TYPE_CHECKING:  # pragma: no cover - import cycle, typing only
    from daubed.core.document import Document
    from daubed.core.geometry import Rect


@dataclass
class GroupItem(HistoryItem):
    """`items`, oldest first, applied forward in order and undone in reverse."""

    items: tuple[HistoryItem, ...]
    description: str = "Edit"

    def __post_init__(self) -> None:
        # An empty group would be an undo press that does nothing.
        self.items = tuple(self.items)
        if not self.items:
            raise ValueError("a history group needs at least one item")

    def apply(self, document: Document, *, forward: bool) -> None:
        for item in self.items if forward else reversed(self.items):
            item.apply(document, forward=forward)

    @property
    def nbytes(self) -> int:
        return sum(item.nbytes for item in self.items)

    @property
    def damage(
        self,
    ) -> tuple[int, Rect] | StructuralDamage | FieldDamage | FieldsDamage | None:
        if len(self.items) == 1:
            return self.items[0].damage
        claims = [item.damage for item in self.items]
        if all(isinstance(claim, FieldDamage) for claim in claims):
            uids = tuple(claim.uid for claim in claims)
            if len(set(uids)) == len(uids):
                return FieldsDamage(uids)
        return None
