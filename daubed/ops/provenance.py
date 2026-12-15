"""Which operation, with which values, produced each history item.

**Why history items cannot be replayed as they are.** An undo item is a pixel
diff, a snapshot, a field change or a structural change, resolved by layer
uid in *its own* document. None of it says what produced it, and its pixels
mean nothing on another image. Transferring steps already applied to one
image onto another therefore needs the operation step recorded at the moment
its items are pushed, which is what `apply_tagged` does. A raw undo item is
never sent to another document.

**One seam for every path that runs an operation**: the window's operation
path, a macro replay and a script's `run_operation` all apply through
`apply_tagged`, so a replayed macro's or a script run's folded entry expands
back into its operation steps, and every other edit in it reads as one that
cannot be transferred.

**The step is built before `apply`, and a value it cannot hold runs the
operation untagged.** A `MacroStep` refuses a non-finite float or a value
JSON cannot hold. Built after `apply`, that refusal would leave the document
changed and the caller raising; built first, the operation runs exactly as it
would without tagging and the step is merely not transferable.

**Items are marked by identity**, the way a replay rolls back: every item on
the undo list afterwards that was not on it before. A count would mislead on
a full stack, where each push evicts the oldest item and the length never
rises, and a mark item could itself be evicted by a large push.

Qt-free, like the rest of `ops/`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from daubed.core.history.group import GroupItem
from daubed.core.progress import NULL_PROGRESS, Progress
from daubed.ops.macro import MacroError, MacroStep


@dataclass(frozen=True, eq=False)
class StepProvenance:
    """What one operation run was: its step, and whether a selection limited it.

    Compared by identity (`eq=False`): one object is shared by every item one
    apply pushed, and two runs with equal values are still two steps.
    """

    step: MacroStep
    in_selection: bool


@dataclass(frozen=True)
class HistoryStep:
    """One row of an image's applied history, oldest first.

    `provenance` is None for an edit that cannot be transferred: painting, a
    selection, a layer command, an Image-menu change, or anything else no
    registered operation produced.
    """

    description: str
    provenance: StepProvenance | None

    @property
    def transferable(self) -> bool:
        return self.provenance is not None


def provenance_for(name: str, values: Mapping[str, Any], document) -> StepProvenance | None:
    """The tag one run of operation `name` with `values` on `document` would
    carry, or None when the values are not something a step can hold."""
    try:
        step = MacroStep(operation=name, values=dict(values))
    except MacroError:
        return None
    return StepProvenance(step=step, in_selection=document.selection is not None)


def tag_new_items(history, before, provenance: StepProvenance) -> int:
    """Tag every undo item not in `before` (a tuple of the items that were
    there, held so their identities stay unique) with `provenance`. How many
    were tagged."""
    old = {id(item) for item in before}
    count = 0
    for item in history.undo_items():
        if id(item) not in old:
            item.provenance = provenance
            count += 1
    return count


def apply_tagged(
    operation,
    document,
    values: Mapping[str, Any],
    progress: Progress | None = None,
    *,
    prepared=None,
) -> bool:
    """`operation.apply(document, values)`, then tag every item it pushed
    with one shared `StepProvenance`. Returns what `apply` returned.

    `values` is what is actually applied: the operation's stored options
    after `set_option` on the window's path, the resolved dict on a replay's
    or a script's. A no-op, a cancel, a refusal or an exception pushes
    nothing new, so nothing is tagged.

    `prepared`, a finished preview render the operation may commit instead
    of computing again, reaches a long-running operation's `apply` only when
    given, so an operation whose `apply` takes no such keyword is never
    handed one.
    """
    tag = provenance_for(type(operation).name, values, document)
    history = document.history
    before = history.undo_items()
    if type(operation).long_running:
        extra = {} if prepared is None else {"prepared": prepared}
        changed = operation.apply(
            document, values, progress if progress is not None else NULL_PROGRESS, **extra
        )
    else:
        changed = operation.apply(document, values)
    if tag is not None:
        tag_new_items(history, before, tag)
    return changed


def _has_tagged(item) -> bool:
    if item.provenance is not None:
        return True
    return isinstance(item, GroupItem) and any(_has_tagged(child) for child in item.items)


def _flatten(item, out: list) -> None:
    """`item` as the rows it reads as: itself if tagged or if nothing inside
    it is, otherwise each of its children in turn."""
    if item.provenance is None and isinstance(item, GroupItem) and _has_tagged(item):
        for child in item.items:
            _flatten(child, out)
        return
    out.append(item)


def extract(history) -> list[HistoryStep]:
    """The applied steps of `history`, oldest first.

    Only the undo list: the redo list is not what produced the current image.
    A folded entry (a macro run, a script run) with a tagged item inside it is
    expanded into its items; one with none stays a single untransferable row
    under its own description. Consecutive items sharing one provenance object
    are one operation run, so they collapse to one step.
    """
    items: list = []
    for item in history.undo_items():
        _flatten(item, items)
    steps: list[HistoryStep] = []
    for item in items:
        tag = item.provenance
        if tag is not None and steps and steps[-1].provenance is tag:
            continue
        steps.append(HistoryStep(description=item.description, provenance=tag))
    return steps


def truncated(history) -> bool:
    """Whether the history can no longer be walked back to where the image
    was opened, so `extract` may be missing its earliest steps."""
    return history.evicted


__all__ = [
    "HistoryStep",
    "StepProvenance",
    "apply_tagged",
    "extract",
    "provenance_for",
    "tag_new_items",
    "truncated",
]
