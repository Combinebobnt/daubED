"""`DocumentSet`'s ordering, activation and removal rules.

Headless by construction: nothing here needs a `QApplication`, which is the
whole argument for keeping this model in `core/`. `OpenDocument.document` is
never inspected by `DocumentSet` itself, so plain sentinel objects stand in
for real `Document`s throughout; what is under test is identity and
ordering, not document content.

**The next-active rule after `remove_at` is the sharp edge.** If the removed
entry was active, `min(index, len - 1)` becomes active: the entry that slid
into its place, or the new last one if the removed entry was the last. Table-
driven below over removing before, at (mid-set and last-entry), and after the
active index, because a click and a keystroke reaching this code must not be
able to disagree about it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from daubed.core.document_set import DocumentSet, OpenDocument


def entry(name: str = "doc") -> OpenDocument:
    """An `OpenDocument` wrapping a bare sentinel, not a real `Document`.

    `DocumentSet` never reads inside `document`, so identity is all a test
    here needs, and building a real `Document` would only slow the suite
    down for no coverage gained.
    """
    return OpenDocument(document=object(), path=None)


def populated(count: int) -> tuple[DocumentSet, list[OpenDocument]]:
    docset = DocumentSet()
    entries = [entry(f"doc{i}") for i in range(count)]
    for e in entries:
        docset.insert(e)
    return docset, entries


# ---------------------------------------------------------------------------
# insert
# ---------------------------------------------------------------------------


def test_insert_appends_in_order_by_default():
    docset, entries = populated(3)
    assert list(docset) == entries
    assert len(docset) == 3


def test_insert_activates_the_new_entry():
    docset, entries = populated(3)
    assert docset.active is entries[-1]
    assert docset.active_index == 2


def test_insert_at_an_explicit_index_shifts_the_rest():
    docset, entries = populated(2)
    middle = entry("middle")
    docset.insert(middle, index=1)
    assert list(docset) == [entries[0], middle, entries[1]]
    assert docset.active is middle
    assert docset.active_index == 1


# ---------------------------------------------------------------------------
# remove_at: the next-active rule, table-driven
# ---------------------------------------------------------------------------


def test_removing_before_the_active_index_keeps_the_same_entry_active():
    docset, entries = populated(4)
    docset.activate(2)
    docset.remove_at(0)
    assert docset.active is entries[2]
    assert docset.active_index == 1


def test_removing_the_active_entry_activates_the_one_that_slides_into_place():
    docset, entries = populated(4)
    docset.activate(1)
    docset.remove_at(1)
    # entries[2] slides into index 1 once entries[1] is gone.
    assert docset.active is entries[2]
    assert docset.active_index == 1


def test_removing_the_active_last_entry_activates_the_new_last_entry():
    docset, entries = populated(4)
    docset.activate(3)
    docset.remove_at(3)
    assert docset.active is entries[2]
    assert docset.active_index == 2


def test_removing_after_the_active_index_leaves_it_untouched():
    docset, entries = populated(4)
    docset.activate(0)
    docset.remove_at(3)
    assert docset.active is entries[0]
    assert docset.active_index == 0


def test_removing_the_only_entry_leaves_the_set_empty_and_inactive():
    docset, entries = populated(1)
    docset.remove_at(0)
    assert len(docset) == 0
    assert docset.active is None
    assert docset.active_index is None


# ---------------------------------------------------------------------------
# cycle
# ---------------------------------------------------------------------------


def test_cycle_forward_wraps_past_the_last_entry():
    docset, entries = populated(3)
    docset.activate(0)
    docset.cycle(1)
    assert docset.active_index == 1
    docset.cycle(1)
    assert docset.active_index == 2
    docset.cycle(1)
    assert docset.active_index == 0


def test_cycle_backward_wraps_past_the_first_entry():
    docset, entries = populated(3)
    docset.activate(0)
    docset.cycle(-1)
    assert docset.active_index == 2


def test_cycle_is_a_no_op_with_zero_documents():
    docset = DocumentSet()
    docset.cycle(1)
    assert docset.active is None
    assert docset.active_index is None


def test_cycle_is_a_no_op_with_one_document():
    docset, entries = populated(1)
    docset.cycle(1)
    assert docset.active_index == 0
    assert docset.active is entries[0]


# ---------------------------------------------------------------------------
# move
# ---------------------------------------------------------------------------


def test_move_reorders_without_changing_which_entry_is_active():
    docset, entries = populated(3)
    docset.activate(0)
    docset.move(0, 2)
    assert list(docset) == [entries[1], entries[2], entries[0]]
    # The active *entry* is unchanged even though its index moved.
    assert docset.active is entries[0]
    assert docset.active_index == 2


def test_move_of_a_non_active_entry_leaves_the_active_index_pointing_at_it():
    docset, entries = populated(3)
    docset.activate(1)
    docset.move(2, 0)
    assert list(docset) == [entries[2], entries[0], entries[1]]
    assert docset.active is entries[1]
    assert docset.active_index == 2


# ---------------------------------------------------------------------------
# reorder
# ---------------------------------------------------------------------------


def test_reorder_moves_a_run_and_keeps_the_active_entry_active():
    """Four entries, not two: a two-entry reorder cannot tell "moved to the
    front" apart from "reversed" or "swapped the pair"."""
    docset, entries = populated(4)
    a, b, c, d = entries
    docset.activate(3)
    docset.reorder([c.uid, d.uid], b.uid)
    assert list(docset) == [a, c, d, b]
    assert docset.active is d
    assert docset.active_index == 2


def test_reorder_is_immune_to_index_shift():
    """The control that earns the uid addressing, and it only discriminates
    in the *forward* direction.

    Measured: reimplementing this as a loop of `move(index_of(uid), slot)`
    calls with the indices captured up front gives `[B, D, E, A, C]` here,
    against the correct `[C, D, A, B, E]`. The same broken loop moving a run
    *backward* (the end of the set to its front) returns the correct order,
    because a backward move shifts only entries the loop has already dealt
    with, so a backward case cannot discriminate at all.
    """
    docset, entries = populated(5)
    a, b, c, d, e = entries
    docset.reorder([a.uid, b.uid], e.uid)
    assert list(docset) == [c, d, a, b, e]


def test_reorder_rejects_an_anchor_that_is_itself_being_moved():
    """Absorbing it silently is the shape that teleports the dragged run to
    the end of the set on a short drag ending near where it started: the
    anchor is missing from `kept`, so it takes the unknown-uid branch."""
    docset, entries = populated(3)
    with pytest.raises(ValueError):
        docset.reorder([entries[0].uid, entries[1].uid], entries[1].uid)
    assert list(docset) == entries


def test_reorder_with_an_unknown_anchor_appends_at_the_end():
    """Reachable only by a document being closed mid-drag: the drop anchor is
    resolved over the cells left after the dragged one is taken out, so no
    completed drag can name an entry that is not there. Not an error, because
    a drag whose anchor closed under it should still land somewhere sensible
    rather than raise out of a mouse handler.
    """
    docset, entries = populated(4)
    a, b, c, d = entries
    docset.activate(0)
    closed = d.uid
    docset.remove_at(3)
    docset.reorder([a.uid], closed)
    assert list(docset) == [b, c, a]
    assert docset.active is a


# ---------------------------------------------------------------------------
# queries and the rest of the mutators
# ---------------------------------------------------------------------------


def test_getitem_and_index_of_agree_with_iteration_order():
    docset, entries = populated(3)
    for i, e in enumerate(entries):
        assert docset[i] is e
        assert docset.index_of(e) == i


def test_find_by_path_returns_the_matching_entry_or_none():
    docset = DocumentSet()
    named = OpenDocument(document=object(), path="a.png")
    docset.insert(named)
    docset.insert(entry())
    assert docset.find_by_path("a.png") is named
    assert docset.find_by_path("missing.png") is None


def test_find_by_path_resolves_and_returns_the_first_of_several_copies(
    tmp_path, monkeypatch
):
    docset = DocumentSet()
    docset.insert(entry())
    first = OpenDocument(document=object(), path=tmp_path / "a.png")
    docset.insert(first)
    docset.insert(OpenDocument(document=object(), path=tmp_path / "a.png"))
    monkeypatch.chdir(tmp_path)
    assert docset.find_by_path(Path("a.png")) is first


def test_activate_moves_the_active_pointer():
    docset, entries = populated(3)
    docset.activate(0)
    assert docset.active is entries[0]


def test_activate_rejects_an_out_of_range_index():
    docset, _entries = populated(2)
    with pytest.raises(IndexError):
        docset.activate(5)


def test_clear_empties_the_set_and_drops_the_active_entry():
    docset, _entries = populated(3)
    docset.clear()
    assert len(docset) == 0
    assert docset.active is None
    assert docset.active_index is None


def test_selection_is_empty_without_documents_and_active_only_after_insert():
    docset = DocumentSet()
    assert docset.selection() == []
    only = entry()
    docset.insert(only)
    assert docset.selection() == [only]


def test_toggle_selected_keeps_activation_and_cannot_remove_the_active_entry():
    docset, entries = populated(4)
    a, b, c, active = entries
    docset.toggle_selected(c.uid)
    docset.toggle_selected(a.uid)
    assert docset.selection() == [a, c, active]
    assert docset.active is active
    docset.toggle_selected(active.uid)
    assert docset.selection() == [a, c, active]
    docset.toggle_selected(c.uid)
    assert docset.selection() == [a, active]
    docset.toggle_selected(a.uid)
    assert docset.selection() == [active]


def test_select_only_clears_extras_including_when_the_active_entry_is_unchanged():
    docset, entries = populated(4)
    docset.select_range((item.uid for item in entries), add=False)
    docset.select_only(entries[-1].uid)
    assert docset.selection() == [entries[-1]]
    assert docset._selected == {entries[-1].uid}


def test_select_only_a_non_active_entry_keeps_the_active_uid():
    docset, entries = populated(3)
    docset.select_only(entries[0].uid)
    assert docset.selection() == [entries[0], entries[-1]]
    assert docset.active is entries[-1]


def test_select_range_replaces_or_adds_open_uids_in_document_order():
    docset, entries = populated(5)
    a, b, c, d, active = entries
    docset.toggle_selected(a.uid)
    docset.select_range([d.uid, c.uid, c.uid], add=False)
    assert docset.selection() == [c, d, active]
    docset.select_range([b.uid, a.uid], add=True)
    assert docset.selection() == entries
    assert docset.active is active


@pytest.mark.parametrize("method", ["select_only", "toggle_selected", "select_range"])
def test_selection_writers_ignore_unknown_uids(method):
    docset, entries = populated(2)
    unknown = entry().uid
    if method == "select_range":
        docset.select_range([unknown], add=False)
    else:
        getattr(docset, method)(unknown)
    assert docset.selection() == [entries[-1]]
    assert docset._selected == {entries[-1].uid}


def test_selection_writers_on_an_empty_set_do_not_store_unknown_uids():
    docset = DocumentSet()
    docset.select_only(1)
    docset.toggle_selected(2)
    docset.select_range([3], add=True)
    docset.prune_selection([])
    assert docset.selection() == []
    assert docset._selected == set()


def test_prune_selection_drops_hidden_entries_without_changing_activation():
    docset, entries = populated(5)
    docset.select_range([item.uid for item in entries], add=False)
    keep = [entries[0].uid, entries[-1].uid]
    docset.prune_selection(iter(keep))
    assert docset._selected == set(keep)
    assert docset.selection() == [entries[0], entries[-1]]
    assert docset.active is entries[-1]
    docset.prune_selection([])
    assert docset._selected == set()
    assert docset.selection() == [entries[-1]]


@pytest.mark.parametrize("method", ["activate", "cycle", "insert"])
def test_an_activation_outside_the_selection_reads_as_active_only(method):
    docset, entries = populated(4)
    docset.toggle_selected(entries[1].uid)
    stored = docset._selected.copy()
    if method == "activate":
        docset.activate(0)
    elif method == "cycle":
        docset.cycle(1)
    else:
        docset.insert(entry())
    assert docset.selection() == [docset.active]
    assert docset._selected == stored


def test_activating_a_selected_entry_keeps_the_selection_and_returns_a_copy():
    docset, entries = populated(4)
    docset.toggle_selected(entries[1].uid)
    docset.activate(1)
    selected = docset.selection()
    assert selected == [entries[1], entries[-1]]
    selected.clear()
    assert docset.selection() == [entries[1], entries[-1]]


@pytest.mark.parametrize("add", [False, True])
def test_a_selection_write_after_activation_uses_the_effective_selection(add):
    docset, entries = populated(4)
    docset.toggle_selected(entries[1].uid)
    docset.activate(0)
    docset.select_range([entries[2].uid], add=add)
    assert docset.selection() == [entries[0], entries[2]]
    assert docset._selected == {entries[0].uid, entries[2].uid}


@pytest.mark.parametrize("active_removed", [False, True])
def test_closing_a_selected_image_prunes_its_uid_and_reopening_is_not_selected(
    active_removed,
):
    """Named control: omitting remove_at's discard leaves a stale selected uid."""
    docset, entries = populated(4)
    docset.select_range([item.uid for item in entries], add=False)
    closed = entries[-1] if active_removed else entries[1]
    closed.path = Path("sprite.png")
    docset.remove_at(docset.index_of(closed))
    assert closed.uid not in docset._selected
    assert docset.selection() == [item for item in entries if item is not closed]
    active = docset.active
    reopened = OpenDocument(document=object(), path=closed.path)
    assert reopened.uid != closed.uid
    docset.insert(reopened)
    docset.activate(docset.index_of(active))
    assert reopened not in docset.selection()


def test_removing_an_active_entry_outside_the_selection_still_selects_its_successor():
    docset, entries = populated(4)
    docset.toggle_selected(entries[0].uid)
    docset.remove_at(3)
    assert docset.active is entries[2]
    assert docset.selection() == [entries[2]]


def test_closing_successive_active_images_never_revives_an_earlier_selection():
    """Named control: without remove_at's collapse onto an unselected
    successor, closing D brings back the A+B extras stored for closed C."""
    docset, (a, b, c, d) = populated(4)
    docset.activate(2)
    docset.toggle_selected(a.uid)
    docset.toggle_selected(b.uid)
    assert docset.selection() == [a, b, c]
    docset.remove_at(2)
    assert docset.active is d
    assert docset.selection() == [d]
    docset.remove_at(2)
    assert docset.active is b
    assert docset.selection() == [b]
    assert docset._selected == {b.uid}


def test_closing_the_active_image_onto_a_selected_successor_keeps_the_rest():
    docset, (a, b, c, d) = populated(4)
    docset.activate(2)
    docset.select_range([b.uid, c.uid, d.uid], add=False)
    docset.remove_at(2)
    assert docset.active is d
    assert docset.selection() == [b, d]


@pytest.mark.parametrize("method", ["move", "reorder"])
def test_selection_follows_uids_through_reordering(method):
    docset, entries = populated(4)
    a, b, c, active = entries
    docset.toggle_selected(a.uid)
    if method == "move":
        docset.move(0, 3)
    else:
        docset.reorder([a.uid], None)
    assert docset.selection() == [active, a]
    assert docset.active is active


def test_clear_drops_all_selected_uids_even_if_an_entry_is_reinserted():
    docset, entries = populated(3)
    docset.select_range([item.uid for item in entries], add=False)
    docset.clear()
    assert docset.selection() == []
    assert docset._selected == set()
    for item in entries:
        docset.insert(item)
    assert docset.selection() == [entries[-1]]


# ----------------------------------------------------------------------
# Telling two open copies of one file apart
# ----------------------------------------------------------------------


def test_display_name_is_the_bare_filename_when_nothing_duplicates_it():
    """The suffix is not decoration: a permanent `(1)` on every name would
    claim a second copy exists when none does."""
    docset = DocumentSet()
    only = OpenDocument(document=object(), path=Path("/tmp/sprite.png"))
    docset.insert(only)
    assert docset.display_name(only) == "sprite.png"


def test_display_name_numbers_two_open_copies_of_one_file_in_strip_order():
    docset = DocumentSet()
    first = OpenDocument(document=object(), path=Path("/tmp/sprite.png"))
    second = OpenDocument(document=object(), path=Path("/tmp/sprite.png"))
    docset.insert(first)
    docset.insert(second)
    assert docset.display_name(first) == "sprite.png (1)"
    assert docset.display_name(second) == "sprite.png (2)"


def test_display_name_leaves_a_different_file_of_the_same_name_alone():
    """Two files genuinely called `sprite.png` in different directories are
    two names the strip can already tell apart by their tooltips, and are not
    what this numbers."""
    docset = DocumentSet()
    here = OpenDocument(document=object(), path=Path("/tmp/a/sprite.png"))
    there = OpenDocument(document=object(), path=Path("/tmp/b/sprite.png"))
    docset.insert(here)
    docset.insert(there)
    assert docset.display_name(here) == "sprite.png"
    assert docset.display_name(there) == "sprite.png"


def test_display_name_numbers_several_untitled_documents():
    """Never-saved documents have no path to tell apart at all, so they are
    the same ambiguity with the same answer."""
    docset = DocumentSet()
    first = OpenDocument(document=object(), path=None)
    second = OpenDocument(document=object(), path=None)
    docset.insert(first)
    docset.insert(second)
    assert docset.display_name(first) == "Untitled (1)"
    assert docset.display_name(second) == "Untitled (2)"


def test_display_names_lists_every_display_name_in_strip_order():
    docset = DocumentSet()
    entries = (
        OpenDocument(object(), path=Path("/tmp/sprite.png")),
        OpenDocument(object(), name_hint="TROOA1"),
        OpenDocument(object(), path=Path("/tmp/a/sprite.png")),
        OpenDocument(object()),
        OpenDocument(object(), path=Path("/tmp/sprite.png")),
        OpenDocument(object(), name_hint="TROOA1"),
    )
    for item in entries:
        docset.insert(item)
    assert docset.display_names() == [docset.display_name(item) for item in docset]
    assert docset.display_names()[0] == "sprite.png (1)"


def test_display_name_groups_unsaved_entries_by_suggested_stem(tmp_path):
    docset = DocumentSet()
    first = OpenDocument(object(), name_hint="TROOA1")
    second = OpenDocument(object(), name_hint="TROOB1")
    plain = OpenDocument(object())
    copy = OpenDocument(object(), name_hint="TROOA1")
    for item in (first, second, plain, copy):
        docset.insert(item)

    assert [docset.display_name(item) for item in docset] == [
        "TROOA1 (1)", "TROOB1", "Untitled", "TROOA1 (2)",
    ]
    first.path = tmp_path / "renamed.png"
    assert docset.display_name(first) == "renamed.png"
    assert docset.display_name(copy) == "TROOA1"


def test_display_name_matches_two_spellings_of_one_path(tmp_path):
    """The same file can arrive absolute from the Open dialog and by another
    route from the command line, and two spellings of one path are one file.

    Spelled with `..` rather than `.`: `pathlib` folds a `.` away at parse
    time, so a `.` version of this test would pass with or without the
    `resolve()` it is meant to be checking.
    """
    (tmp_path / "sub").mkdir()
    plain = tmp_path / "sprite.png"
    plain.write_bytes(b"")
    indirect = tmp_path / "sub" / ".." / "sprite.png"
    assert indirect != plain, "the two spellings must not be equal as written"

    docset = DocumentSet()
    first = OpenDocument(document=object(), path=indirect)
    second = OpenDocument(document=object(), path=plain)
    docset.insert(first)
    docset.insert(second)
    assert docset.display_name(first) == "sprite.png (1)"
    assert docset.display_name(second) == "sprite.png (2)"
