"""`EditLogger`: which history items are new, over a real `HistoryStack`."""

from __future__ import annotations

import gc
from dataclasses import dataclass

from daubed.core.document import blank_document
from daubed.core.geometry import Size
from daubed.core.history.group import GroupItem
from daubed.core.history.item import HistoryItem
from daubed.core.history.stack import HistoryStack
from daubed.edit_log import EditLogger


@dataclass
class _Item(HistoryItem):
    """Unhashable, like the real dataclass items (`eq=True` sets `__hash__`
    to None), so an implementation reaching for a set fails here too."""

    description: str = "Edit"

    def apply(self, document, *, forward: bool) -> None:
        pass


def test_stub_items_are_unhashable_like_the_real_ones():
    assert _Item.__hash__ is None
    assert GroupItem.__hash__ is None


def _seeded():
    logger, stack = EditLogger(), HistoryStack()
    assert logger.observe("doc", stack) == []
    return logger, stack


def test_a_push_is_reported_once():
    logger, stack = _seeded()
    stack.push(_Item("Pencil"))
    assert logger.observe("doc", stack) == ["Pencil"]
    assert logger.observe("doc", stack) == []


def test_two_pushes_between_looks_are_both_reported_oldest_first():
    logger, stack = _seeded()
    stack.push(_Item("Pencil"))
    stack.push(_Item("Invert"))
    assert logger.observe("doc", stack) == ["Pencil", "Invert"]


def test_undo_then_redo_reports_nothing():
    logger, stack = _seeded()
    document = blank_document(Size(1, 1))
    document.history = stack
    stack.push(_Item("Pencil"))
    stack.push(_Item("Invert"))
    logger.observe("doc", stack)
    stack.undo(document)
    assert logger.observe("doc", stack) == []
    stack.redo(document)
    assert logger.observe("doc", stack) == []


def test_a_push_after_an_undo_is_reported():
    logger, stack = _seeded()
    document = blank_document(Size(1, 1))
    document.history = stack
    stack.push(_Item("Pencil"))
    logger.observe("doc", stack)
    stack.undo(document)
    logger.observe("doc", stack)
    stack.push(_Item("Pencil"))
    assert logger.observe("doc", stack) == ["Pencil"]


def test_a_same_named_replace_is_not_reported_even_once_the_old_item_is_gone():
    """As in the app: the opacity slider has already repointed its gesture
    at the new item, so the replaced one is dead when the window looks."""
    logger, stack = _seeded()
    stack.push(_Item("Layer Opacity"))
    assert logger.observe("doc", stack) == ["Layer Opacity"]
    for _ in range(5):
        stack.replace_top(_Item("Layer Opacity"))
        gc.collect()
        assert logger.observe("doc", stack) == []


def test_a_replace_under_a_new_name_is_reported():
    logger, stack = _seeded()
    stack.push(_Item("Fill"))
    logger.observe("doc", stack)
    stack.replace_top(_Item("Fill (re-run)"))
    assert logger.observe("doc", stack) == ["Fill (re-run)"]


def test_a_second_same_named_push_is_still_reported():
    """The replace clause needs the previous top gone: two strokes in a row
    are two edits even though they share a name."""
    logger, stack = _seeded()
    stack.push(_Item("Pencil"))
    logger.observe("doc", stack)
    stack.push(_Item("Pencil"))
    assert logger.observe("doc", stack) == ["Pencil"]


def test_a_fold_is_reported_as_its_group():
    logger, stack = _seeded()
    stack.push(_Item("Before"))
    logger.observe("doc", stack)
    mark = stack.undo_items()[-1]
    stack.push(_Item("step 1"))
    logger.observe("doc", stack)
    stack.push(_Item("step 2"))
    stack.group_since(mark, "Macro: tidy")
    assert logger.observe("doc", stack) == ["Macro: tidy"]


def test_drop_top_reports_nothing():
    logger, stack = _seeded()
    stack.push(_Item("Before"))
    stack.push(_Item("Layer Opacity"))
    logger.observe("doc", stack)
    stack.drop_top()
    gc.collect()
    assert logger.observe("doc", stack) == []


def test_the_first_look_at_a_document_with_history_reports_nothing():
    document = blank_document(Size(1, 1))
    logger, stack = EditLogger(), document.history
    stack.push(_Item("From an earlier session"))
    stack.push(_Item("Another"))
    stack.undo(document)
    assert logger.observe("doc", stack) == []
    stack.redo(document)
    assert logger.observe("doc", stack) == []


def test_forget_then_observe_seeds_again():
    logger, stack = _seeded()
    stack.push(_Item("Pencil"))
    logger.forget("doc")
    assert logger.observe("doc", stack) == []
    stack.push(_Item("Invert"))
    assert logger.observe("doc", stack) == ["Invert"]


def test_documents_are_tracked_apart():
    logger, one, two = EditLogger(), HistoryStack(), HistoryStack()
    logger.observe(1, one)
    logger.observe(2, two)
    one.push(_Item("Pencil"))
    two.push(_Item("Invert"))
    assert logger.observe(2, two) == ["Invert"]
    assert logger.observe(1, one) == ["Pencil"]
