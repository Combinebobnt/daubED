"""The set of open documents and which one is active.

`core/` is the right home: ordering, cycling and removal are testable without
a `QApplication`. Nothing here is undoable, and it cannot be: `history` is a
field *of* a `Document`, so there is no stack above the document tier that
could record "opened a file" without inventing a second history model.

Two rules live here rather than in the window, so a click and a keystroke
cannot disagree about an edge and both stay testable headless:

- `DocumentSet.cycle` wraps, and is a no-op below two documents.
- `DocumentSet.remove_at` decides the next active index: if the removed entry
  was active, `min(index, len - 1)` becomes active, the entry that slid into
  its place, or the new last one.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from daubed.core.document import Document
from daubed.core.geometry import CENTRED, ORIGIN, LatticeAnchor, MirrorAxes

_uid_counter = itertools.count(1)


def _next_uid() -> int:
    return next(_uid_counter)


@dataclass
class OpenDocument:
    """One open document plus the window-visible state that belongs to it
    alone (its undo history, selection and palette already live on
    `Document` itself and need no separate home here).

    `uid` is a stable identity for the thumbnail cache, not `id(document)`:
    CPython reuses addresses, so a closed-then-reopened document could
    otherwise inherit a dead thumbnail keyed by a reused address.
    """

    document: Document
    #: `None` means untitled: never saved, so there is nothing on disk yet.
    path: Path | None = None
    uid: int = field(default_factory=_next_uid)
    #: The zoom ladder index. `None` means "never shown, fit on first
    #: activation".
    zoom_index: int | None = None
    #: Scrollbar values, saved on switch-away.
    scroll: tuple[int, int] | None = None
    #: The pixel aspect `scroll` was taken under: the vertical value is in
    #: device pixels of that aspect, so a view toggled since needs it rescaled.
    scroll_aspect: Fraction | None = None
    #: Where this image's mirror lines sit: centred for every newly opened
    #: image, in memory only. Written on every move rather than saved on
    #: switch-away like the two above, because opening another file does not
    #: save the outgoing entry's view state at all.
    mirror_axes: MirrorAxes = CENTRED
    #: Where this image's tiling lattice is anchored: the origin for every
    #: newly opened image, in memory only, like the mirror lines. Written when
    #: Tiling Settings is accepted; the intervals stay a global habit.
    lattice_anchor: LatticeAnchor = ORIGIN
    #: Suggested stem for a generated image. It never gives the entry a path.
    name_hint: str | None = None

    @property
    def base_name(self) -> str:
        """Name before the set disambiguates copies."""
        return self.path.name if self.path is not None else self.name_hint or "Untitled"


class DocumentSet:
    """Ordered open documents, their strip selection and the active entry."""

    def __init__(self) -> None:
        self._entries: list[OpenDocument] = []
        self._active_index: int | None = None
        self._selected: set[int] = set()

    # -- queries ----------------------------------------------------------

    @property
    def active(self) -> OpenDocument | None:
        if self._active_index is None:
            return None
        return self._entries[self._active_index]

    @property
    def active_index(self) -> int | None:
        return self._active_index

    def selection(self) -> list[OpenDocument]:
        """Selected entries in strip order, always including the active entry.

        An activation outside the stored selection reads as the active entry
        alone. Temporary activations can therefore never target a selection
        that excludes the document on screen, without destroying its extras.
        """
        active = self.active
        if active is None:
            return []
        if active.uid not in self._selected or len(self._selected) < 2:
            return [active]
        return [entry for entry in self._entries if entry.uid in self._selected]

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self):
        return iter(self._entries)

    def __getitem__(self, index: int) -> OpenDocument:
        return self._entries[index]

    def index_of(self, entry: OpenDocument) -> int:
        return self._entries.index(entry)

    def find_by_path(self, path: Path) -> OpenDocument | None:
        """The first open entry backed by the file at `path`, or `None`.

        **Both sides are resolved before comparing.** Every other path lookup
        in the program resolves, so a relative command-line path and the
        absolute path a file dialog supplies name the same file; a raw
        `Path.__eq__` would call them different and miss the open entry.
        Untitled entries have no path and never match.

        **The first match wins, deliberately.** Opening one file several
        times is allowed, so more than one entry can hold `path`; the
        earliest in strip order is the one returned.
        """
        target = Path(path).resolve()
        for entry in self._entries:
            if entry.path is not None and Path(entry.path).resolve() == target:
                return entry
        return None

    def display_name(self, entry: OpenDocument) -> str:
        """What to call `entry` on screen, disambiguated only where it has to
        be.

        Opening one file twice is supported and gives two independent
        documents, so the program can tell them apart while nothing on screen
        can: two copies of `sprite.png` carry one filename between them, in
        the window title, the New Image source combo and anywhere else a name
        is shown. The parent directory cannot break the tie, since both copies
        came from the same one, so the only thing that can is the position in
        the strip: `sprite.png (1)` and `sprite.png (2)`, numbered in strip
        order.

        **The suffix appears only when a duplicate is actually open.** A name
        held by one document reads exactly as it always has, which matters
        beyond tidiness: a permanent `(1)` on every title would say a second
        copy exists when none does.

        Untitled documents with the same suggested name (or none) number the
        same way. Different suggested names do not number each other.

        Compared on `resolve()`, not on the stored path: the same file can
        arrive absolute from one route and relative from another, and two
        spellings of one path are still one file.
        """
        name = entry.base_name
        key = self._identity(entry)
        copies = [other for other in self._entries if self._identity(other) == key]
        if len(copies) < 2:
            return name
        # `is`, never `==`, to find this entry among its copies: `OpenDocument`
        # is an ordinary dataclass, so two entries can compare equal field by
        # field and the ordinal would then name the wrong one.
        ordinal = next(
            index for index, other in enumerate(copies, 1) if other is entry
        )
        return f"{name} ({ordinal})"

    def display_names(self) -> list[str]:
        """`display_name` of every entry in strip order, resolving each path
        once rather than once per pair, for a caller listing them all."""
        keys = [self._identity(entry) for entry in self._entries]
        totals: dict = {}
        for key in keys:
            totals[key] = totals.get(key, 0) + 1
        seen: dict = {}
        names = []
        for entry, key in zip(self._entries, keys):
            if totals[key] < 2:
                names.append(entry.base_name)
                continue
            seen[key] = seen.get(key, 0) + 1
            names.append(f"{entry.base_name} ({seen[key]})")
        return names

    @staticmethod
    def _identity(entry: OpenDocument):
        """A saved path or the hint shared by never-saved copies."""
        return (None, entry.name_hint) if entry.path is None else entry.path.resolve()

    # -- mutators -----------------------------------------------------------

    def select_only(self, uid: int) -> None:
        """Replace the selection with `uid`, keeping the active entry in it."""
        self.select_range((uid,), add=False)

    def toggle_selected(self, uid: int) -> None:
        """Toggle an open entry without activating it; the active one stays."""
        selected = {entry.uid for entry in self.selection()}
        if self.active is not None and uid != self.active.uid:
            if uid in selected:
                selected.remove(uid)
            elif any(entry.uid == uid for entry in self._entries):
                selected.add(uid)
        self._selected = selected

    def select_range(self, uids: Iterable[int], add: bool) -> None:
        """Replace or extend the selection with open `uids` and the active one.

        The caller supplies the visible range: this model knows document
        order, not which documents a collapsed group currently hides.
        """
        selected = {entry.uid for entry in self.selection()} if add else set()
        selected.update(set(uids).intersection(entry.uid for entry in self._entries))
        if self.active is not None:
            selected.add(self.active.uid)
        self._selected = selected

    def prune_selection(self, keep: Iterable[int]) -> None:
        """Forget selected uids outside `keep`, without changing activation."""
        self._selected.intersection_update(keep)

    def insert(self, entry: OpenDocument, index: int | None = None) -> None:
        """Insert `entry` at `index` (default: the end) and activate it.

        Opening a file always switches to it, whether it is the first
        document in the set or the fifth, so activation is not a separate
        step a caller can forget.
        """
        if index is None:
            index = len(self._entries)
        self._entries.insert(index, entry)
        self._active_index = index

    def remove_at(self, index: int) -> None:
        """Remove the entry at `index`.

        If it was active, the new active index is `min(index, len - 1)`
        after removal, the entry that slid into its place, or the new last
        one. If it was not active, the active entry stays the same *entry*,
        which means shifting the active index down by one when the removal
        happened before it.

        A successor outside the visible selection collapses it to itself,
        as an activation through the window would: otherwise extras stored
        for an earlier active entry come back when a later close lands on one.
        """
        was_active = index == self._active_index
        shown = {entry.uid for entry in self.selection()}
        self._selected.discard(self._entries[index].uid)
        del self._entries[index]
        if not self._entries:
            self._active_index = None
        elif was_active:
            self._active_index = min(index, len(self._entries) - 1)
            successor = self._entries[self._active_index].uid
            if successor not in shown:
                self._selected = {successor}
        elif self._active_index is not None and index < self._active_index:
            self._active_index -= 1

    def move(self, frm: int, to: int) -> None:
        """Move the entry at `frm` to `to`, keeping the active entry active."""
        active_entry = self.active
        entry = self._entries.pop(frm)
        self._entries.insert(to, entry)
        if active_entry is not None:
            self._active_index = self._entries.index(active_entry)

    def reorder(self, uids: Sequence[int], before_uid: int | None) -> None:
        """Move the entries named by `uids` so they sit immediately before the
        entry with `before_uid`, or at the end when it is `None`, keeping their
        current relative order and keeping the active entry active.

        Addressed by `uid` rather than by index on purpose: `move` shifts every
        index between its source and destination by one, so a caller holding
        indices captured before the operation is working from stale numbers by
        the second entry. Measured: moving `(A, B)` of `[A, B, C, D, E]` before
        `E` lands `[B, D, E, A, C]` through captured indices against the
        correct `[C, D, A, B, E]`. A uid outlives any amount of shuffling.
        Unknown uids are ignored, which is what lets a drag survive a document
        being closed while it is held.

        `before_uid` naming an entry that is also being moved raises: the
        partition would otherwise drop it from `kept`, take the same branch an
        unknown uid takes, and teleport the run to the end of the set on the
        most ordinary gesture there is, a short drag ending near where it
        started.
        """
        moving = set(uids)
        if before_uid is not None and before_uid in moving:
            raise ValueError(
                f"before_uid {before_uid} is also being moved: {sorted(moving)}"
            )
        active_entry = self.active
        moved = [entry for entry in self._entries if entry.uid in moving]
        kept = [entry for entry in self._entries if entry.uid not in moving]
        at = len(kept)
        if before_uid is not None:
            for position, entry in enumerate(kept):
                if entry.uid == before_uid:
                    at = position
                    break
        self._entries[:] = kept[:at] + moved + kept[at:]
        if active_entry is not None:
            self._active_index = self._entries.index(active_entry)

    def activate(self, index: int) -> None:
        if not 0 <= index < len(self._entries):
            raise IndexError(index)
        self._active_index = index

    def cycle(self, delta: int) -> None:
        """Move the active index by `delta`, wrapping.

        A no-op below two documents: there is nothing else to cycle to.
        """
        if len(self._entries) < 2 or self._active_index is None:
            return
        self._active_index = (self._active_index + delta) % len(self._entries)

    def clear(self) -> None:
        self._entries.clear()
        self._active_index = None
        self._selected.clear()
