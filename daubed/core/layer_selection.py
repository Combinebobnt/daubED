"""Which layer or group nodes the Layers panel has selected.

The same shape as the document strip's selection in `DocumentSet`, and `core/`
for the same reason: the click rules are testable without a `QApplication`.

**The active layer is always a member, read at query time.** The stored set is
extras; `member_nodes` decides what they mean against the document it is handed,
so an activation by any route (undo, Select Layer Above, a frame step) can
never produce a selection that leaves out the layer the user is looking at. An
activation outside the stored set reads as the active layer alone. The read
leaves the extras stored, but the Layers panel clears them on such an
activation, so they never come back there.

**Uids, not indices**, so a reorder or an undo that moves layers keeps the
same layers selected. **Never stored on `Document`**: the selection is panel
state, not part of the image, so it is not saved, not undoable and not a
mutator the history coverage test would have to know about.

**Stale extras do not clean themselves up.** An undo that restores an old
active layer brings its old multi-selection back if the extras still hold it,
so a caller that leaves a selection behind (Add, Delete, Duplicate) clears it
or sets the new one rather than relying on the read-time rule.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from daubed.core.layer_tree import active_group, display_rows

if TYPE_CHECKING:  # pragma: no cover - typing only
    from daubed.core.document import Document


class LayerSelection:
    """Selected layer uids, always answered together with the active layer."""

    def __init__(self) -> None:
        self._extras: set[int] = set()

    @staticmethod
    def active_node(document):
        group = active_group(document)
        return ("group", group.uid) if group is not None else ("layer", document.active_layer.uid)

    def member_nodes(self, document: Document):
        """Selected nodes in display order, not counting a group's anchor layer.

        Hidden rows cannot be newly selected. An active node can itself be out
        of sight after a disclosure click, which must not activate another row.
        """
        active = self.active_node(document)
        if active[1] not in self._extras or len(self._extras) < 2:
            return [active]
        rows = display_rows(document)
        if not any(row.uid == active[1] for row in rows):
            return [active]
        return [(row.kind, row.uid) for row in rows if row.uid in self._extras]

    def member_indices(self, document: Document) -> list[int]:
        """Explicitly selected pixel layers, bottom-first."""
        uids = {uid for kind, uid in self.member_nodes(document) if kind == "layer"}
        return [
            index
            for index, layer in enumerate(document.layers)
            if layer.uid in uids
        ]

    def member_uids(self, document: Document) -> list[int]:
        return [uid for _kind, uid in self.member_nodes(document)]

    def is_multi(self, document: Document) -> bool:
        return len(self.member_nodes(document)) > 1

    def select_only(self, uid: int) -> None:
        """Replace the selection with `uid` alone.

        Not the strip's form, which keeps the active entry too: the panel calls
        this around the activation it belongs to, so keeping the old active
        layer would leave a two-row selection after a plain click.
        """
        self._extras = {uid}

    def select_uids(self, uids: Iterable[int]) -> None:
        """Replace the selection with `uids`, as after a bulk duplicate.

        Stored as given: `members` still reads the active layer alone unless
        it is one of them.
        """
        self._extras = set(uids)

    def toggle(self, document: Document, uid: int) -> None:
        """Add or remove `uid` without changing the active layer.

        The active layer cannot be toggled out, and a uid not in the document
        is ignored. Starts from `members`, so stale extras never resurface.
        """
        selected = set(self.member_uids(document))
        active_uid = self.active_node(document)[1]
        if uid != active_uid:
            if uid in selected:
                selected.discard(uid)
            elif any(row.uid == uid for row in display_rows(document)):
                selected.add(uid)
        self._extras = selected

    def select_range(self, document: Document, uid: int, add: bool) -> None:
        """Select the visible range from the active node to `uid`, inclusive."""
        selected = set(self.member_uids(document)) if add else set()
        active = self.active_node(document)[1]
        rows = [row.uid for row in display_rows(document)]
        if active in rows and uid in rows:
            low, high = sorted((rows.index(active), rows.index(uid)))
            selected.update(rows[low : high + 1])
        selected.add(active)
        self._extras = selected

    def prune(self, document: Document) -> None:
        """Forget uids no longer in `document`, without touching the rest."""
        self._extras.intersection_update(
            node.uid for node in (*document.layers, *document.layer_groups)
        )

    def clear(self) -> None:
        self._extras = set()
