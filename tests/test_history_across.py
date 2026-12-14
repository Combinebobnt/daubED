"""The ledger behind Undo and Redo Across Images, with no window: member
states, which run each command picks, and that it never keeps an item alive."""

from __future__ import annotations

import gc

import pytest

from daubed.core.document import blank_document
from daubed.core.geometry import Size
from daubed.core.history.across import (
    MAX_RECORDS,
    AcrossLedger,
    MemberState,
    member_state,
)
from daubed.core.history.item import HistoryItem
from daubed.core.history.stack import HistoryStack


class _Edit(HistoryItem):
    """An item that applies to nothing: only its place on a stack matters."""

    def __init__(self, description: str = "Edit") -> None:
        self.description = description

    def apply(self, document, *, forward: bool) -> None:
        pass


class _Images:
    """Named documents; `close` drops one and its stack."""

    def __init__(self, *names: str, max_items: int = 500) -> None:
        self.documents = {name: blank_document(Size(1, 1)) for name in names}
        for document in self.documents.values():
            document.history = HistoryStack(max_items=max_items)

    @property
    def stacks(self):
        return {name: doc.history for name, doc in self.documents.items()}

    def stack_for(self, key):
        document = self.documents.get(key)
        return None if document is None else document.history

    def push(self, name: str, description: str = "Edit") -> _Edit:
        item = _Edit(description)
        self.stacks[name].push(item)
        return item

    def run(self, ledger: AcrossLedger, description: str, *names: str):
        """One run over `names`: an item on each, recorded together."""
        return ledger.record(
            description, [(name, self.push(name, description)) for name in names]
        )

    def undo(self, name: str) -> None:
        document = self.documents[name]
        document.history.undo(document)

    def redo(self, name: str) -> None:
        document = self.documents[name]
        document.history.redo(document)

    def close(self, name: str) -> None:
        del self.documents[name]


def _undo_across(ledger, images):
    """What the window's Undo Across Images does with a verdict."""
    verdict = ledger.undo_verdict(images.stack_for)
    assert verdict.can_act, verdict
    for key in verdict.keys:
        images.undo(key)
    ledger.mark_undone(verdict.record)
    return verdict


def _redo_across(ledger, images):
    verdict = ledger.redo_verdict(images.stack_for)
    assert verdict.can_act, verdict
    for key in verdict.keys:
        images.redo(key)
    ledger.mark_redone(verdict.record)
    return verdict


# ----------------------------------------------------------------------
# Member states
# ----------------------------------------------------------------------


def test_each_place_an_item_can_sit_has_its_own_state():
    import weakref

    document = blank_document(Size(1, 1))
    stack = document.history
    first, second = _Edit("first"), _Edit("second")
    stack.push(first)
    stack.push(second)
    assert member_state(weakref.ref(second), stack) is MemberState.UNDO_TOP
    assert member_state(weakref.ref(first), stack) is MemberState.UNDO_BURIED
    stack.undo(document)
    assert member_state(weakref.ref(second), stack) is MemberState.REDO_TOP
    stack.undo(document)
    assert member_state(weakref.ref(second), stack) is MemberState.REDO_BURIED
    assert member_state(weakref.ref(first), stack) is MemberState.REDO_TOP
    assert member_state(weakref.ref(first), None) is MemberState.GONE
    stack.discard_redo()
    assert member_state(weakref.ref(first), stack) is MemberState.GONE


def test_an_equal_but_different_item_is_not_the_member():
    """Identity, never equality: dataclass items compare by value."""
    import weakref

    from daubed.core.history.parametric import ParametricItem

    member = ParametricItem("opacity", 0.5, 1.0, layer_uid=1)
    stack = HistoryStack()
    stack.push(ParametricItem("opacity", 0.5, 1.0, layer_uid=1))
    assert stack.undo_items()[0] == member
    stack.push(_Edit())
    assert member_state(weakref.ref(member), stack) is MemberState.GONE


# ----------------------------------------------------------------------
# Recording and the two verdicts
# ----------------------------------------------------------------------


def test_a_run_over_one_image_records_nothing():
    ledger, images = AcrossLedger(), _Images("a", "b")
    assert images.run(ledger, "Invert", "a") is None
    assert ledger.records() == ()
    assert ledger.undo_verdict(images.stack_for).record is None


def test_undo_then_redo_walks_every_image_of_one_run():
    ledger, images = AcrossLedger(), _Images("a", "b", "c")
    record = images.run(ledger, "Invert", "a", "b", "c")
    verdict = ledger.undo_verdict(images.stack_for)
    assert verdict.record is record and verdict.keys == ("a", "b", "c")
    assert ledger.redo_verdict(images.stack_for).record is None
    _undo_across(ledger, images)
    assert all(not stack.can_undo for stack in images.stacks.values())
    assert ledger.undo_verdict(images.stack_for).record is None
    assert _redo_across(ledger, images).keys == ("a", "b", "c")
    assert all(not stack.can_redo for stack in images.stacks.values())


def test_two_runs_on_the_same_images_undo_newest_first_and_redo_in_reverse():
    ledger, images = AcrossLedger(), _Images("a", "b")
    older = images.run(ledger, "Invert", "a", "b")
    newer = images.run(ledger, "Blur", "a", "b")
    assert _undo_across(ledger, images).record is newer
    assert _undo_across(ledger, images).record is older
    assert _redo_across(ledger, images).record is older
    assert _redo_across(ledger, images).record is newer
    assert _undo_across(ledger, images).record is newer


def test_two_runs_on_disjoint_images_redo_in_the_reverse_of_the_undo_order():
    """Named control: picking the redo run by `done` rather than `undone`
    redoes the newer run first, though it was undone first."""
    ledger, images = AcrossLedger(), _Images("a", "b", "c", "d")
    older = images.run(ledger, "Invert", "a", "b")
    newer = images.run(ledger, "Blur", "c", "d")
    assert _undo_across(ledger, images).record is newer
    assert _undo_across(ledger, images).record is older
    assert _redo_across(ledger, images).record is older
    assert _redo_across(ledger, images).record is newer
    assert ledger.redo_verdict(images.stack_for).record is None


def test_an_image_undone_by_hand_is_left_alone_and_the_rest_follow():
    ledger, images = AcrossLedger(), _Images("a", "b", "c")
    images.run(ledger, "Invert", "a", "b", "c")
    images.undo("b")
    assert _undo_across(ledger, images).keys == ("a", "c")
    assert all(not stack.can_undo for stack in images.stacks.values())
    assert _redo_across(ledger, images).keys == ("a", "b", "c")


def test_an_edit_since_on_one_image_blocks_undo_but_not_redo():
    ledger, images = AcrossLedger(), _Images("a", "b", "c")
    record = images.run(ledger, "Invert", "a", "b", "c")
    images.push("a", "Pencil")
    verdict = ledger.undo_verdict(images.stack_for)
    assert verdict.record is record and verdict.blocked_by == "a"
    assert verdict.keys == () and not verdict.can_act
    images.undo("b")
    images.undo("c")
    # Still applied on "a", under the pencil: redo leaves it there.
    assert _redo_across(ledger, images).keys == ("b", "c")


def test_a_rewind_past_the_run_blocks_redo_but_not_undo():
    ledger, images = AcrossLedger(), _Images("a", "b", "c")
    images.push("a", "Before")
    record = images.run(ledger, "Invert", "a", "b", "c")
    images.undo("a")
    images.undo("a")
    # Already undone on "a", deeper still: undo leaves it there.
    assert _undo_across(ledger, images).keys == ("b", "c")
    verdict = ledger.redo_verdict(images.stack_for)
    assert verdict.record is record and verdict.blocked_by == "a"
    images.redo("a")
    assert _redo_across(ledger, images).keys == ("a", "b", "c")


def test_a_blocked_newest_run_never_falls_back_to_an_older_one():
    ledger, images = AcrossLedger(), _Images("a", "b", "c", "d")
    images.run(ledger, "Invert", "a", "b")
    newer = images.run(ledger, "Blur", "c", "d")
    images.push("c", "Pencil")
    verdict = ledger.undo_verdict(images.stack_for)
    assert verdict.record is newer and verdict.blocked_by == "c"


def test_a_run_buried_on_every_image_is_passed_over():
    ledger, images = AcrossLedger(), _Images("a", "b", "c", "d")
    older = images.run(ledger, "Invert", "a", "b")
    images.run(ledger, "Blur", "c", "d")
    images.push("c", "Pencil")
    images.push("d", "Pencil")
    verdict = _undo_across(ledger, images)
    assert verdict.record is older and verdict.keys == ("a", "b")


def test_plain_undo_past_two_runs_redoes_the_one_on_top():
    # The stamps never saw the plain undos, so the stamp order says the newer
    # run comes back first; the stacks say the older one is on top.
    ledger, images = AcrossLedger(), _Images("a", "b")
    older = images.run(ledger, "Invert", "a", "b")
    images.run(ledger, "Blur", "a", "b")
    for name in ("a", "b"):
        images.undo(name)
        images.undo(name)
    verdict = _redo_across(ledger, images)
    assert verdict.record is older and verdict.keys == ("a", "b")


def test_plain_redo_after_across_presses_undoes_the_one_on_top():
    ledger, images = AcrossLedger(), _Images("a", "b")
    images.run(ledger, "Invert", "a", "b")
    newer = images.run(ledger, "Blur", "a", "b")
    _undo_across(ledger, images)
    _undo_across(ledger, images)
    _redo_across(ledger, images)
    for name in ("a", "b"):
        images.redo(name)
    verdict = _undo_across(ledger, images)
    assert verdict.record is newer and verdict.keys == ("a", "b")


# ----------------------------------------------------------------------
# Members dropping out
# ----------------------------------------------------------------------


def test_a_closed_image_drops_out_and_the_rest_still_undo_together():
    ledger, images = AcrossLedger(), _Images("a", "b", "c")
    images.run(ledger, "Invert", "a", "b", "c")
    images.close("b")
    assert _undo_across(ledger, images).keys == ("a", "c")


def test_a_run_left_with_one_live_image_is_dropped():
    ledger, images = AcrossLedger(), _Images("a", "b")
    images.run(ledger, "Invert", "a", "b")
    images.close("b")
    assert ledger.undo_verdict(images.stack_for).record is None
    assert ledger.records() == ()


def test_an_evicted_member_is_gone():
    ledger, images = AcrossLedger(), _Images("a", "b", "c", max_items=2)
    images.run(ledger, "Invert", "a", "b", "c")
    images.push("a")
    images.push("a")
    assert len(images.stacks["a"].undo_items()) == 2
    images.undo("a")
    images.undo("a")
    assert _undo_across(ledger, images).keys == ("b", "c")


def test_a_redo_discarded_by_a_new_edit_drops_that_member():
    ledger, images = AcrossLedger(), _Images("a", "b")
    images.run(ledger, "Invert", "a", "b")
    images.undo("a")
    images.push("a", "Pencil")
    assert ledger.undo_verdict(images.stack_for).record is None
    assert ledger.records() == ()


def test_the_ledger_keeps_only_the_newest_runs():
    ledger, images = AcrossLedger(), _Images("a", "b")
    runs = [images.run(ledger, f"Run {n}", "a", "b") for n in range(MAX_RECORDS + 1)]
    assert len(ledger.records()) == MAX_RECORDS
    assert runs[0] not in ledger.records()
    assert runs[-1] in ledger.records()


def test_the_ledger_does_not_keep_an_item_alive():
    """Named control: a strong reference in the record keeps the evicted
    item's pixels alive past the stack's budget."""
    ledger, images = AcrossLedger(), _Images("a", "b")
    record = images.run(ledger, "Invert", "a", "b")
    images.stacks["a"].clear()
    images.stacks["b"].clear()
    gc.collect()
    assert [ref() for _key, ref in record.members] == [None, None]


@pytest.mark.parametrize("command", ["undo", "redo"])
def test_nothing_recorded_means_no_verdict(command):
    ledger, images = AcrossLedger(), _Images("a")
    verdict = getattr(ledger, f"{command}_verdict")(images.stack_for)
    assert verdict.record is None and not verdict.can_act
