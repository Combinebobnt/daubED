"""A finished gesture, remembered so an options-strip edit can re-run it.

**The re-run replaces the gesture's own history item, so the record is about
that item's place in the stack**, not about the gesture's content: which item
was on top before the commit (`mark`), and which is on top now (`top`). A tool
adds whatever its own re-run needs by subclassing. The Wand adds its seed,
mode and the selection it combined into. The Fill, the second user, also keeps
pixels: the cells its last result changed and what they held before the fill,
since a re-run has to match on the pixels the press saw, not on its own
result.

**A record is current only while nothing else has been recorded since.** The
top must still be the record's top, by identity, and the redo list must be
empty. The redo condition is not implied by the first: after an edit and an
Undo of it the gesture's item is on top again, but `replace_top` leaves redo
alone, so a re-run there would leave the undone edit redoable on top of a
result it was never recorded against. Undo followed by Redo puts the item back
with redo empty again, which reopens the window, and that is consistent: the
document holds what the item recorded.

The document is held weakly, so a record outliving its document's tab does
not keep the document alive. Qt-free, like every tool.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass

from daubed.core.history.item import HistoryItem


def top_item(document) -> HistoryItem | None:
    """The top undo item of `document`, or None for an empty undo list."""
    items = document.history.undo_items()
    return items[-1] if items else None


@dataclass(eq=False)
class GestureRecord:
    """Where a finished gesture's history item sits, for re-running it."""

    #: The document the gesture landed on, held weakly.
    document_ref: weakref.ref
    #: The layer the gesture read, by uid: a re-run reads the same one.
    layer_uid: int | None
    #: The top undo item before the gesture committed.
    mark: HistoryItem | None
    #: The top undo item now: the gesture's own item, or `mark` if it
    #: recorded nothing.
    top: HistoryItem | None

    @classmethod
    def capture(cls, document, layer_uid, mark, **fields) -> GestureRecord:
        """A record of the gesture that has just committed on `document`.
        `mark` is the top undo item from before the commit; `fields` are a
        subclass's own."""
        return cls(weakref.ref(document), layer_uid, mark, top_item(document), **fields)

    def is_current(self, document) -> bool:
        """Whether a re-run on `document` would still rewrite this gesture:
        the same document, the same top item and nothing to redo."""
        return (
            self.document_ref() is document
            and top_item(document) is self.top
            and not document.history.can_redo
        )

    def is_open(self) -> bool:
        """`is_current` on the document the gesture landed on, for a caller
        holding no document (Enter's enabled state)."""
        document = self.document_ref()
        return document is not None and self.is_current(document)

    @property
    def own_item(self) -> HistoryItem | None:
        """The gesture's own history item, or None if it recorded nothing,
        for `merge_into`: a re-run that changes something then pushes."""
        return None if self.top is self.mark else self.top

    def advance(self, document) -> None:
        """After a re-run: its item (replaced, pushed or dropped) is the top."""
        self.top = top_item(document)


__all__ = ["GestureRecord", "top_item"]
