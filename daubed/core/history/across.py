"""Undo and redo of one run over several images, as one command.

A run that touches several open images (an operation over the strip's
selection, a macro over a group, a script) leaves one undo item on each image
it changed, each on that image's own `HistoryStack`. This ledger remembers
which items one run left, so a single command can undo or redo all of them.

**A ledger beside the stacks, not a history item shared between them.** The
clean pointer, eviction and the History panel all assume one stack per
document, and an item living on several stacks at once would need all three
rethought. The ledger only reads the stacks; every undo still runs through
the member's own stack.

**Weak references only.** A stack evicts its oldest items to stay inside its
byte budget, and a ledger holding them strongly would keep their pixels alive
past it. An evicted item's reference dies, and the member simply drops out.

**Each member is judged by where its item sits right now**, never by what the
ledger last did, so per-image undo, a History panel jump and a closed image
all mix with the across commands without any bookkeeping:

- on top of the undo list (`UNDO_TOP`) or the redo list (`REDO_TOP`): the
  across command can act on it with one press;
- deeper in the undo list (`UNDO_BURIED`): edited since, so the run is still
  applied there under something newer;
- deeper in the redo list (`REDO_BURIED`): rewound past the run, so it is
  already undone there;
- in neither list, or its image closed (`GONE`): it drops out.

A member buried on the side being walked blocks the command rather than being
skipped, since skipping it would leave that image with the run still applied
and nothing saying so. Burial on the other side means the image is already
where the command is going, so it is left alone. The run walked is the
newest one whose item is on top of some image; when that run is blocked
there is no fallback to an older one, since undoing an older run while a
newer one stays applied is the surprise to avoid. A run buried on every image
it touched is not on top anywhere, so it is passed over, not a block.
"""

from __future__ import annotations

import enum
import itertools
import weakref
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from daubed.core.history.item import HistoryItem
    from daubed.core.history.stack import HistoryStack

#: How many runs the ledger remembers. The verdicts scan it on every refresh,
#: and nobody walks thirty-two multi-image runs back.
MAX_RECORDS = 32

StackFor = Callable[[Hashable], "HistoryStack | None"]


class MemberState(enum.Enum):
    UNDO_TOP = "undo-top"
    REDO_TOP = "redo-top"
    UNDO_BURIED = "undo-buried"
    REDO_BURIED = "redo-buried"
    GONE = "gone"


class AcrossRecord:
    """One run: its title, and per image the key and the item it left.

    `done` and `undone` are ledger stamps ordering the runs: the newest
    applied run is the one with the highest `done`, the most recently undone
    the one with the highest `undone` (0 for never)."""

    def __init__(self, description: str, members, done: int) -> None:
        self.description = description
        self.members: tuple[tuple[Hashable, weakref.ref], ...] = tuple(
            (key, weakref.ref(item)) for key, item in members
        )
        self.done = done
        self.undone = 0


def member_state(ref: weakref.ref, stack: HistoryStack | None) -> MemberState:
    """Where the item `ref` names sits on `stack` (None: its image is closed)."""
    item = ref()
    if stack is None or item is None:
        return MemberState.GONE
    undo = stack.undo_items()
    if undo and undo[-1] is item:
        return MemberState.UNDO_TOP
    redo = stack.redo_items()
    if redo and redo[-1] is item:
        return MemberState.REDO_TOP
    # Identity, never equality: dataclass items compare by value.
    if any(entry is item for entry in undo):
        return MemberState.UNDO_BURIED
    if any(entry is item for entry in redo):
        return MemberState.REDO_BURIED
    return MemberState.GONE


@dataclass(frozen=True)
class AcrossVerdict:
    """What an across command would do now.

    `record` is None when nothing recorded can be walked that way. Otherwise
    either `blocked_by` names the key of an image whose newer edit (or deeper
    rewind) stands in the way, or `keys` lists the images to act on, in run
    order."""

    record: AcrossRecord | None = None
    keys: tuple[Hashable, ...] = ()
    blocked_by: Hashable | None = None

    @property
    def can_act(self) -> bool:
        return self.record is not None and self.blocked_by is None and bool(self.keys)


class AcrossLedger:
    """The window's record of multi-image runs, newest last."""

    def __init__(self, *, max_records: int = MAX_RECORDS) -> None:
        self._records: list[AcrossRecord] = []
        self._max_records = max_records
        self._stamps = itertools.count(1)

    def records(self) -> tuple[AcrossRecord, ...]:
        return tuple(self._records)

    def record(
        self, description: str, members: Iterable[tuple[Hashable, HistoryItem]]
    ) -> AcrossRecord | None:
        """Remember one run's `(key, item)` members, or nothing (None) for a
        run that changed fewer than two images."""
        members = tuple(members)
        if len(members) < 2:
            return None
        record = AcrossRecord(description, members, next(self._stamps))
        self._records.append(record)
        if len(self._records) > self._max_records:
            self._records.remove(min(self._records, key=lambda r: r.done))
        return record

    def mark_undone(self, record: AcrossRecord) -> None:
        record.undone = next(self._stamps)

    def mark_redone(self, record: AcrossRecord) -> None:
        record.done = next(self._stamps)

    def undo_verdict(self, stack_for: StackFor) -> AcrossVerdict:
        """The newest run whose item tops some image's undo list: blocked if
        any image has edits on top of it, else the images it tops."""
        return self._verdict(
            stack_for,
            order=lambda r: (r.done,),
            act=MemberState.UNDO_TOP,
            block=MemberState.UNDO_BURIED,
        )

    def redo_verdict(self, stack_for: StackFor) -> AcrossVerdict:
        """The most recently undone run whose item tops some image's redo
        list, so runs come back in the reverse of the undo order: blocked if
        any image is rewound past it, else the images whose redo top is its
        item."""
        return self._verdict(
            stack_for,
            order=lambda r: (r.undone, r.done),
            act=MemberState.REDO_TOP,
            block=MemberState.REDO_BURIED,
        )

    def _verdict(self, stack_for, *, order, act, block) -> AcrossVerdict:
        for record in sorted(self._records, key=order, reverse=True):
            states = [
                (key, member_state(ref, stack_for(key))) for key, ref in record.members
            ]
            live = [(key, state) for key, state in states if state is not MemberState.GONE]
            if len(live) < 2:
                # Nothing brings a gone member back, so the run is over.
                self._records.remove(record)
                continue
            # Only a run on top somewhere is a candidate. The stamps move on
            # across presses only, so after plain undo or redo a stamp-newer run
            # can sit under a stamp-older one on every image they share.
            if not any(state is act for _key, state in live):
                continue
            blocked = next((key for key, state in live if state is block), None)
            if blocked is not None:
                return AcrossVerdict(record, (), blocked)
            return AcrossVerdict(record, tuple(key for key, state in live if state is act))
        return AcrossVerdict()
