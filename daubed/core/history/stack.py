"""The capped history stack: 512 MiB budget, 500-item cap, evict oldest, never evict
the newest item.

**Why the cap is here from the start** rather than arriving with the pixel-diff
tier it was originally scheduled beside: eviction is entangled with the clean
pointer. "Mark the document permanently dirty if eviction passes the point it
was last saved at" is a rule about both, and getting it right once is cheaper
than retrofitting it around a shipped clean-pointer implementation.

**Once an ordinary edit is a diff rather than a whole-layer snapshot, the item
cap is what actually bounds undo depth, not the byte budget.** A diff-tier
stroke costs a small, roughly constant number of kilobytes regardless of
canvas size, so five hundred of them land nowhere near `MAX_BYTES`; the byte
budget still exists to catch the edits a diff tier declines (a near-total
repaint, a whole-canvas operation), where a handful of large snapshots can
still exhaust it well before the item count does.

**The clean pointer is an item reference, not a revision number.** Saving a
document can bump `Document.revision` all by itself (`sync_save_bit_depth`
promotes the depth and appends a warning during the save), so a clean baseline
captured from a counter is wrong the moment it is taken. What "clean" actually
means is "the same edits have been applied as when the file was written", and
the item on top of the undo stack is exactly that statement.

Three things make a document *permanently* dirty, unable to return to clean
however much the user undoes:

- eviction discarding the item the clean pointer names,
- eviction discarding anything at all while the clean pointer is "no items"
  (the document was saved before any edit, so the only clean state is the empty
  stack, and an evicted oldest item can never be undone back past),
- a new edit clearing a redo list that the clean pointer was sitting in,
  which is the save-then-undo-then-draw sequence, not an exotic one.

**Permanently dirty is not the same fact as "something was evicted"**, and
`evicted` answers the second separately. The third case above loses nothing
from the undo list, so every step is still undoable; and eviction short of a
clean pointer set later leaves the document able to return to clean while the
oldest steps, and so the state it was opened in, are gone. A view asking "can
this be rewound to where it was opened" wants `evicted`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from daubed.core.history.group import GroupItem
from daubed.core.history.item import HistoryItem

if TYPE_CHECKING:  # pragma: no cover - import cycle, typing only
    from daubed.core.document import Document

#: Total pixel bytes the undo and redo lists may hold between them.
MAX_BYTES = 512 * 1024 * 1024

#: Hard item count, independent of size. A UX and predictability bound, not a
#: memory one: what the History panel lists, and how far back a user can
#: meaningfully walk. An ordinary stroke's diff costs on the order of tens of
#: kilobytes, so 500 of them sit far under `MAX_BYTES` long before the byte
#: budget would ever bind on its own; raising the cap would buy no memory
#: headroom anyone could measure, only a longer list nobody asked for.
MAX_ITEMS = 500


class HistoryStack:
    """One document's undo and redo lists, capped, with a clean pointer."""

    def __init__(
        self, *, max_bytes: int = MAX_BYTES, max_items: int = MAX_ITEMS
    ) -> None:
        self._undo: list[HistoryItem] = []
        self._redo: list[HistoryItem] = []
        self._max_bytes = max_bytes
        self._max_items = max_items
        # None means "clean when the undo list is empty". A freshly loaded
        # document is by definition unmodified, so that is the honest starting
        # state rather than a sentinel for "never saved".
        self._clean_item: HistoryItem | None = None
        self._permanently_dirty = False
        self._evicted = False

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def undo_description(self) -> str | None:
        """What the next undo would reverse, for the Edit menu's label."""
        return self._undo[-1].description if self._undo else None

    @property
    def redo_description(self) -> str | None:
        return self._redo[-1].description if self._redo else None

    @property
    def nbytes(self) -> int:
        return sum(item.nbytes for item in self._undo) + sum(
            item.nbytes for item in self._redo
        )

    @property
    def is_clean(self) -> bool:
        """Whether the document matches what was last written to disk."""
        if self._permanently_dirty:
            return False
        top = self._undo[-1] if self._undo else None
        return top is self._clean_item

    @property
    def permanently_dirty(self) -> bool:
        """Whether returning to clean has become impossible. Exposed so a
        caller can tell "edited" from "cannot be proved unedited"."""
        return self._permanently_dirty

    @property
    def evicted(self) -> bool:
        """Whether the cap has dropped any item since the stack was last
        cleared, so undoing everything no longer reaches the state it began
        in. Saving does not reset it: the dropped steps stay gone."""
        return self._evicted

    def undo_items(self) -> tuple[HistoryItem, ...]:
        """The undo list oldest-first. For tests and, later, the History
        panel, which is a view over this, not a second model."""
        return tuple(self._undo)

    def redo_items(self) -> tuple[HistoryItem, ...]:
        return tuple(self._redo)

    # ------------------------------------------------------------------
    # Recording and replay
    # ------------------------------------------------------------------

    def push(self, item: HistoryItem) -> None:
        """Record an edit that has *already been applied* to the document.

        Push-after-apply, not push-and-apply: the caller has the document in
        front of it and knows the edit succeeded, and an item that applied
        itself on push would run every edit twice for the initial one.
        """
        if self._redo and self._clean_item is not None:
            # The save-undo-draw sequence: the clean state is somewhere in the
            # redo list about to be discarded.
            if any(entry is self._clean_item for entry in self._redo):
                self._go_permanently_dirty()
        self._redo.clear()
        self._undo.append(item)
        self._evict()

    def undo(self, document: Document) -> HistoryItem | None:
        if not self._undo:
            return None
        item = self._undo.pop()
        document.active_group = None
        item.apply(document, forward=False)
        self._redo.append(item)
        return item

    def redo(self, document: Document) -> HistoryItem | None:
        if not self._redo:
            return None
        item = self._redo.pop()
        document.active_group = None
        item.apply(document, forward=True)
        self._undo.append(item)
        return item

    def discard_redo(self) -> None:
        """Drop the redo list, as a new edit would, without pushing one.

        For a caller that undid its own items to back out of something and
        must not leave them where a redo could re-apply them. The clean
        pointer is treated exactly as `push` treats it.
        """
        if self._clean_item is not None and any(
            entry is self._clean_item for entry in self._redo
        ):
            self._go_permanently_dirty()
        self._redo.clear()

    def group_since(self, mark: HistoryItem | None, description: str) -> GroupItem | None:
        """Replace every undo item pushed after `mark` with one `GroupItem`
        described `description`, and return it, or None (stack untouched) when
        nothing was pushed after `mark`.

        `mark` is an item identity, not a count: on a full stack every push
        evicts the oldest item, so the length never rises and a count would
        fold nothing. A `mark` of None, or one no longer on the stack because
        eviction took it, folds the whole undo list.

        Nothing is evicted and redo is left alone: folding never adds bytes
        and only lowers the count, and redo is already empty after any push.

        The clean pointer: on the last folded item it moves to the group,
        since the same edits are applied either way. On an earlier folded
        item that state can no longer be reached by undo, so the document
        goes permanently dirty.

        **Accepted cost, since avoiding it needs push-time buffering:** each
        folded item counted against the item cap when it was pushed, so on a
        full stack N pushes evicted N old items before folding to one, leaving
        N-1 fewer than a single push would have. Likewise, if eviction took
        some of the folded run's own earliest items, the group holds only the
        survivors, and that eviction has already made the document
        permanently dirty.
        """
        start = 0
        for index in range(len(self._undo) - 1, -1, -1):
            if self._undo[index] is mark:
                start = index + 1
                break
        folded = self._undo[start:]
        if not folded:
            return None
        group = GroupItem(tuple(folded), description)
        if self._clean_item is folded[-1]:
            self._clean_item = group
        elif any(item is self._clean_item for item in folded[:-1]):
            self._go_permanently_dirty()
        del self._undo[start:]
        self._undo.append(group)
        return group

    @property
    def can_replace_top(self) -> bool:
        """Whether `replace_top` and `drop_top` would act: a non-empty undo
        list whose top is not the clean pointer's item. One place for the
        rule, so a caller that must decide before computing asks the same
        question the two methods answer."""
        return bool(self._undo) and self._undo[-1] is not self._clean_item

    def replace_top(self, item: HistoryItem) -> bool:
        """Swap the top undo item for `item`, which must describe the whole
        edit the old top did plus whatever has been applied since. For one
        continuous gesture (a slider drag) recording one undo step.

        Refused (False, stack untouched) on an empty undo list, and when the
        top is the clean pointer's item: a save landing mid-gesture recorded
        that item as what the file holds, so rewriting it would make
        `is_clean` lie. The caller pushes a new item instead. A `GroupItem`
        on top is replaced as one unit, like any other item. The redo list is
        left alone.
        """
        if not self.can_replace_top:
            return False
        # A replaced item used as a `group_since` mark is no longer findable.
        self._undo[-1] = item
        self._evict()
        return True

    def drop_top(self) -> bool:
        """Discard the top undo item without applying it, for a gesture that
        ended where it began: the document already holds the old value, so
        the item would be an undo step that changes nothing.

        Refused (False) on an empty undo list or when the top is the clean
        pointer's item, as `replace_top` is. Never touches the redo list.
        """
        if not self.can_replace_top:
            return False
        self._undo.pop()
        return True

    def clear(self) -> None:
        """Drop everything: for a document being replaced or still being
        opened, not for an edit."""
        self._undo.clear()
        self._redo.clear()
        self._clean_item = None
        self._permanently_dirty = False
        self._evicted = False

    # ------------------------------------------------------------------
    # The clean pointer
    # ------------------------------------------------------------------

    def mark_clean(self) -> None:
        """Called *after* a successful save, never before.

        The ordering matters: `sync_save_bit_depth` runs inside the save and
        can mutate the document, so a pointer captured beforehand names a state
        the file does not contain.
        """
        self._clean_item = self._undo[-1] if self._undo else None
        self._permanently_dirty = False

    # ------------------------------------------------------------------
    # Eviction
    # ------------------------------------------------------------------

    def _evict(self) -> None:
        # Called from push(), which has just cleared the redo list, and from
        # replace_top(), on a gesture's own item. The `> 1` guard is the
        # "never evict the newest item" rule: an edit that on its own exceeds
        # the budget is still undoable exactly once.
        while len(self._undo) > 1 and (
            len(self._undo) > self._max_items or self.nbytes > self._max_bytes
        ):
            dropped = self._undo.pop(0)
            self._evicted = True
            if self._clean_item is None or dropped is self._clean_item:
                self._go_permanently_dirty()

    def _go_permanently_dirty(self) -> None:
        self._clean_item = None
        self._permanently_dirty = True
