"""`DocumentGroups`: naming, ordering, membership and its JSON seam.

Fully headless: nothing here needs a `QApplication`, the same argument
`test_document_set.py` makes for `DocumentSet`. Paths are plain strings or
`Path`s; nothing here touches a real file, since membership is by name alone.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from daubed.core.document_groups import DocumentGroup, DocumentGroups


def _p(name: str) -> Path:
    """A resolved path under the cwd, so equality with `.resolve()`'s own
    output does not depend on whether the literal passed in was already
    absolute."""
    return Path(name).resolve()


# ---------------------------------------------------------------------------
# add / names / __len__ / __iter__ / __getitem__
# ---------------------------------------------------------------------------


def test_add_creates_a_group_with_no_members_by_default():
    groups = DocumentGroups()
    group = groups.add("Imps")
    assert group.name == "Imps"
    assert group.paths == []
    assert group.collapsed is False
    assert len(groups) == 1


def test_add_resolves_the_paths_it_is_handed():
    groups = DocumentGroups()
    group = groups.add("Imps", paths=["a.png", "b.png"])
    assert group.paths == [_p("a.png"), _p("b.png")]


def test_add_raises_on_a_duplicate_name():
    groups = DocumentGroups()
    groups.add("Imps")
    with pytest.raises(ValueError):
        groups.add("Imps")


def test_names_returns_every_group_in_order():
    groups = DocumentGroups()
    groups.add("Imps")
    groups.add("Zombies")
    assert groups.names() == ["Imps", "Zombies"]


def test_getitem_returns_the_matching_group_or_none():
    groups = DocumentGroups()
    groups.add("Imps")
    assert groups["Imps"].name == "Imps"
    assert groups["Missing"] is None


def test_iter_walks_every_group_in_order():
    groups = DocumentGroups()
    groups.add("Imps")
    groups.add("Zombies")
    assert [g.name for g in groups] == ["Imps", "Zombies"]


# ---------------------------------------------------------------------------
# remove
# ---------------------------------------------------------------------------


def test_remove_deletes_the_grouping_only():
    """Removing a group never touches a file: it only drops the naming, so
    this is checked by asserting the group is gone from the collection with
    nothing else to assert against, since there is no file to check survived."""
    groups = DocumentGroups()
    groups.add("Imps", paths=["a.png"])
    groups.remove("Imps")
    assert groups.names() == []
    assert groups.group_for_path("a.png") is None


def test_removing_an_unknown_name_is_a_no_op():
    groups = DocumentGroups()
    groups.add("Imps")
    groups.remove("Missing")
    assert groups.names() == ["Imps"]


# ---------------------------------------------------------------------------
# rename
# ---------------------------------------------------------------------------


def test_rename_changes_the_name_and_keeps_position():
    groups = DocumentGroups()
    groups.add("Imps")
    groups.add("Zombies")
    groups.rename("Imps", "Demons")
    assert groups.names() == ["Demons", "Zombies"]


def test_rename_raises_on_a_clash():
    groups = DocumentGroups()
    groups.add("Imps")
    groups.add("Zombies")
    with pytest.raises(ValueError):
        groups.rename("Imps", "Zombies")


def test_rename_raises_on_an_unknown_name():
    groups = DocumentGroups()
    with pytest.raises(KeyError):
        groups.rename("Missing", "New")


def test_renaming_to_the_same_name_is_a_no_op():
    groups = DocumentGroups()
    groups.add("Imps")
    groups.rename("Imps", "Imps")
    assert groups.names() == ["Imps"]


# ---------------------------------------------------------------------------
# assign / unassign / group_for_path
# ---------------------------------------------------------------------------


def test_assign_adds_the_path_to_the_named_group():
    groups = DocumentGroups()
    groups.add("Imps")
    groups.assign("Imps", "a.png")
    assert groups["Imps"].paths == [_p("a.png")]


def test_assign_resolves_the_path():
    groups = DocumentGroups()
    groups.add("Imps")
    groups.assign("Imps", "./a.png")
    assert groups["Imps"].paths == [_p("a.png")]


def test_assign_raises_on_an_unknown_group():
    groups = DocumentGroups()
    with pytest.raises(KeyError):
        groups.assign("Missing", "a.png")


def test_assign_moves_a_path_out_of_its_previous_group():
    """**Positive control.** `assign` is what enforces "a document is in at
    most one group" in the model rather than at each call site: it removes
    the path from any other group before adding it to the new one.

    Verified red-then-green: with the `self.unassign(resolved)` call removed
    from `assign`, `a.png` is reported as belonging to *both* groups, and
    `group_for_path` (which returns the first match by iteration order)
    still finds it under "Imps" instead of "Zombies".
    """
    groups = DocumentGroups()
    groups.add("Imps", paths=["a.png"])
    groups.add("Zombies")
    groups.assign("Zombies", "a.png")
    assert groups["Imps"].paths == []
    assert groups["Zombies"].paths == [_p("a.png")]
    # A path reports exactly one group, never two.
    memberships = [g.name for g in groups if _p("a.png") in g.paths]
    assert memberships == ["Zombies"]


def test_unassign_removes_the_path_from_its_group():
    groups = DocumentGroups()
    groups.add("Imps", paths=["a.png"])
    groups.unassign("a.png")
    assert groups["Imps"].paths == []


def test_unassigning_a_path_in_no_group_is_a_no_op():
    groups = DocumentGroups()
    groups.add("Imps")
    groups.unassign("a.png")
    assert groups["Imps"].paths == []


def test_group_for_path_finds_the_owning_group():
    groups = DocumentGroups()
    groups.add("Imps", paths=["a.png"])
    groups.add("Zombies", paths=["b.png"])
    assert groups.group_for_path("a.png").name == "Imps"
    assert groups.group_for_path("b.png").name == "Zombies"


def test_group_for_path_resolves_before_comparing():
    groups = DocumentGroups()
    groups.add("Imps", paths=["a.png"])
    assert groups.group_for_path("./a.png").name == "Imps"


def test_group_for_path_returns_none_for_an_unmatched_path():
    groups = DocumentGroups()
    groups.add("Imps", paths=["a.png"])
    assert groups.group_for_path("z.png") is None


# ---------------------------------------------------------------------------
# replace_path (Save As membership rewrite)
# ---------------------------------------------------------------------------


def test_replace_path_rewrites_membership_in_place():
    groups = DocumentGroups()
    groups.add("Imps", paths=["a.png", "b.png"])
    groups.replace_path("a.png", "a-renamed.png")
    assert groups["Imps"].paths == [_p("a-renamed.png"), _p("b.png")]


def test_replace_path_on_a_path_in_no_group_is_a_no_op():
    groups = DocumentGroups()
    groups.add("Imps", paths=["a.png"])
    groups.replace_path("z.png", "z-renamed.png")
    assert groups["Imps"].paths == [_p("a.png")]


# ---------------------------------------------------------------------------
# set_collapsed
# ---------------------------------------------------------------------------


def test_set_collapsed_toggles_the_flag():
    groups = DocumentGroups()
    groups.add("Imps")
    groups.set_collapsed("Imps", True)
    assert groups["Imps"].collapsed is True
    groups.set_collapsed("Imps", False)
    assert groups["Imps"].collapsed is False


def test_set_collapsed_raises_on_an_unknown_group():
    groups = DocumentGroups()
    with pytest.raises(KeyError):
        groups.set_collapsed("Missing", True)


# ---------------------------------------------------------------------------
# JSON seam
# ---------------------------------------------------------------------------


def test_to_json_ready_round_trips_through_from_json_ready():
    groups = DocumentGroups()
    groups.add("Imps", paths=["a.png", "b.png"])
    groups.set_collapsed("Imps", True)
    groups.add("Zombies", paths=["c.png"])

    rebuilt = DocumentGroups.from_json_ready(groups.to_json_ready())
    assert rebuilt.names() == ["Imps", "Zombies"]
    assert rebuilt["Imps"].paths == [_p("a.png"), _p("b.png")]
    assert rebuilt["Imps"].collapsed is True
    assert rebuilt["Zombies"].paths == [_p("c.png")]
    assert rebuilt["Zombies"].collapsed is False


def test_to_json_ready_uses_plain_strings_for_paths():
    """`json.dumps` cannot encode a `Path` object, so this is checked
    directly rather than trusted from the round trip above."""
    groups = DocumentGroups()
    groups.add("Imps", paths=["a.png"])
    ready = groups.to_json_ready()
    assert ready == [{"name": "Imps", "paths": [str(_p("a.png"))], "collapsed": False}]


def test_from_json_ready_on_an_empty_list_is_an_empty_collection():
    groups = DocumentGroups.from_json_ready([])
    assert len(groups) == 0


# ---------------------------------------------------------------------------
# Unhashable OpenDocument: nothing here accepts one
# ---------------------------------------------------------------------------


def test_documentgroup_is_a_plain_dataclass_holding_paths_not_entries():
    """Named as a control on the model shape itself, not a behaviour: a group
    that held `OpenDocument`s could not survive its members being closed,
    since `uid` dies with the entry. `DocumentGroup.paths` is a list of
    `Path`, never anything document-shaped."""
    group = DocumentGroup(name="Imps", paths=[_p("a.png")])
    assert all(isinstance(p, Path) for p in group.paths)
