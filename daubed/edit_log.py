"""Which history items are new since the last look, for the session log.

`core/` never logs (`session_log.py` says why), so edits are found from the
UI side instead: the window calls `EditLogger.observe` for every open document
at the one refresh point every edit, undo, open, switch and close reaches,
and logs whatever it returns. Diffing the stack there sees a `group_since`
fold as the single group item it becomes, which is the gesture-level line a
bug report wants, rather than one line per push.

**Identity, not hashing.** Most history items are `@dataclass`es with the
default `eq=True`, so their `__hash__` is None and a `WeakSet` of them raises.
Each document keeps an `id(item) -> weakref` map instead; a lookup counts only
when the weakref still resolves to that very item, so a reused id is never
mistaken for a seen item, and a callback drops the entry when its item dies
only if the entry is still that same weakref.

**A continuous gesture replaces its top, it does not push.** The Layers
opacity slider, the Wand re-tune and the Fill re-run each call
`HistoryStack.replace_top` once per tick, so a naive diff would report the
same edit hundreds of times. One new item, where the previous top has left
the undo list and the new top carries the previous top's description, is
that replace and is not reported. The previous description is kept as a
plain string because the replaced item usually has no strong reference left
by the time the window looks.

Accepted misses of that rule: a same-named push whose byte-budget eviction
took the previous top, or an undo then a same-named push with no look in
between, reads as a replace and is not reported; and a gesture `drop_top`
removes keeps the line it was first reported with.

Undo, redo and rewind only expose items already seen, so they report nothing
here; the window logs those at their own call sites.
"""

from __future__ import annotations

import weakref
from typing import Any, Hashable


class _DocumentState:
    __slots__ = ("seen", "top", "top_description", "__weakref__")

    def __init__(self) -> None:
        self.seen: dict[int, weakref.ref] = {}
        self.top: weakref.ref | None = None
        self.top_description: str | None = None

    def is_seen(self, item: Any) -> bool:
        ref = self.seen.get(id(item))
        return ref is not None and ref() is item

    def mark(self, item: Any) -> None:
        key = id(item)
        state = weakref.ref(self)

        def forget(ref: weakref.ref) -> None:
            # Collection can run this mid-observe; it never walks `seen`.
            owner = state()
            if owner is not None and owner.seen.get(key) is ref:
                del owner.seen[key]

        self.seen[key] = weakref.ref(item, forget)

    def set_top(self, item: Any | None) -> None:
        self.top = None if item is None else weakref.ref(item)
        self.top_description = None if item is None else item.description


class EditLogger:
    """Per-document memory of which history items have been reported."""

    def __init__(self) -> None:
        self._documents: dict[Hashable, _DocumentState] = {}

    def observe(self, doc_key: Hashable, history) -> list[str]:
        """Descriptions of the items pushed since the last call, oldest first.

        The first call for a key reports nothing: a document arriving with a
        history (a reopened `.daub`) did those edits in an earlier session.
        """
        undo = history.undo_items()
        top = undo[-1] if undo else None
        state = self._documents.get(doc_key)
        if state is None:
            state = self._documents[doc_key] = _DocumentState()
            for item in (*undo, *history.redo_items()):
                state.mark(item)
            state.set_top(top)
            return []
        previous = state.top() if state.top is not None else None
        if previous is top and (top is not None or state.top is None):
            return []
        new = []
        for item in reversed(undo):
            if state.is_seen(item):
                break
            new.append(item)
        new.reverse()
        replaced = (
            len(new) == 1
            and state.top_description is not None
            and new[0].description == state.top_description
            and not any(item is previous for item in undo)
        )
        for item in new:
            state.mark(item)
        state.set_top(top)
        return [] if replaced else [item.description for item in new]

    def forget(self, doc_key: Hashable) -> None:
        """Drop a closed document's memory, so its key can be reused."""
        self._documents.pop(doc_key, None)
