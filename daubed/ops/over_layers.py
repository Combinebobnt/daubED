"""One operation run over several selected layers, as one undo step.

**Which operations run per layer.** Only one whose write set *is* the active
layer: `Operation.per_layer` and a non-empty `written_layers`. A palette edit
on an indexed image writes no layer, and the palette is shared, so it already
reaches every layer; running it once per member would apply it N times
(Invert twice is the identity). The per-frame Effects write the frame
sequence, so they declare `per_layer` False. Either kind runs once, as it
would with one layer selected.

**Refused whole, never partly.** A locked or hidden member refuses the run
with that member's reason, top-first, before anything is written.

**All or nothing on cancel or error, for pixels.** A `Cancelled` or an
exception part-way through undoes every member already applied, through the
same identity-marked rollback a macro replay uses. What a rollback cannot give
back is the redo list, which the first push already cleared, so the rollback
runs only when something was pushed: a cancel before the first member must not
cost the user their redo stack.

**One undo step, one transferable step.** Every item the members push is
tagged with one shared `StepProvenance`, so Transfer Steps reads the run as a
single step, and two or more items are folded into one entry. A run that
changed exactly one layer keeps that operation's own item and label.

The live document's `active_index` moves during the run, as a macro replay
moves it, and is put back by layer uid on every exit. Qt-free.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from copy import copy
from dataclasses import dataclass
from typing import Any

from daubed.core.preview import runs_per_layer
from daubed.core.progress import NULL_PROGRESS, Progress, ProgressSpan
from daubed.ops.macro import roll_back
from daubed.ops.provenance import apply_tagged, provenance_for, tag_new_items


@dataclass(frozen=True)
class LayersOutcome:
    """How a run over the selected layers went: how many members it changed,
    and how many it ran on without changing anything."""

    changed: int
    no_ops: int


def _probe(document, index: int):
    """A shallow copy of `document` with layer `index` active, so asking about
    a member never moves the live document."""
    probe = copy(document)
    probe.active_index = index
    return probe


def layers_refusal(
    operation, document, indices: Iterable[int], values: Mapping[str, Any] | None = None,
    *, opening: bool = False,
) -> str:
    """Why `operation` cannot run over the layers at `indices`, from the first
    member that refuses, topmost first, or "" when every member accepts."""
    for index in sorted(set(indices), reverse=True):
        probe = _probe(document, index)
        availability = operation.can_open(probe) if opening else operation.can_run(probe, values)
        if not availability.enabled:
            return availability.reason
    return ""


def _top(history):
    items = history.undo_items()
    return items[-1] if items else None


def apply_over_layers(
    operation,
    document,
    indices: Iterable[int],
    values: Mapping[str, Any],
    *,
    progress: Progress = NULL_PROGRESS,
    describe: Callable[[int], str],
) -> LayersOutcome:
    """Run `operation` with `values` on each layer at `indices`, bottom first,
    each made active in turn, and record the run as one undo step.

    `describe(changed)` names the folded entry once the number of layers that
    changed is known. `progress` hears `(k, N)` before member k, which is
    where a Cancel takes effect; a long-running operation also reports inside
    each member through a `ProgressSpan`. A refusing member is a caller bug
    (ask `layers_refusal` first) and raises `ValueError` before anything runs.
    A `Cancelled` or any other exception rolls back what was applied and
    propagates. The active layer is restored by uid on every exit.
    """
    members = sorted(set(indices))
    count = len(members)
    reason = layers_refusal(operation, document, members, values)
    if reason:
        raise ValueError(reason)
    history = document.history
    before = history.undo_items()
    batch = getattr(operation, "apply_layer_batch", None)
    if batch is not None:
        tag = provenance_for(type(operation).name, values, document)
        changed = batch(document, members, values, progress, describe=describe)
        if tag is not None:
            tag_new_items(history, before, tag)
        return LayersOutcome(changed=changed, no_ops=count - changed)
    mark = before[-1] if before else None
    active_uid = document.active_layer.uid
    long_running = type(operation).long_running
    changed = no_ops = 0
    try:
        for position, index in enumerate(members):
            progress.report(position, count, f"Layer {position + 1} of {count}")
            document.active_index = index
            availability = operation.can_run(document, values)
            if not availability.enabled:
                raise ValueError(availability.reason)
            span = ProgressSpan(progress, position, count) if long_running else None
            if apply_tagged(operation, document, values, span):
                changed += 1
            else:
                no_ops += 1
        old = {id(item) for item in before}
        pushed = [item for item in history.undo_items() if id(item) not in old]
        if pushed and pushed[0].provenance is not None:
            tag_new_items(history, before, pushed[0].provenance)
        if len(pushed) >= 2:
            history.group_since(mark, describe(changed))
    except Exception:
        if _top(history) is not mark:
            roll_back(document, mark)
        raise
    finally:
        for index, layer in enumerate(document.layers):
            if layer.uid == active_uid:
                document.active_index = index
                break
    return LayersOutcome(changed=changed, no_ops=no_ops)


__all__ = ["LayersOutcome", "apply_over_layers", "layers_refusal", "runs_per_layer"]
