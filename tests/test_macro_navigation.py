"""Document-local macro commands, their file format, and replay transactions."""

import json
from copy import copy
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from daubed import macro_store
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.history.group import GroupItem
from daubed.core.layer import Layer, PixelKind
from daubed.core.layer_navigation import layer_target
from daubed.core.progress import Cancelled
from daubed.core.selection import Selection
from daubed.ops import OPERATIONS
from daubed.ops.macro import (
    READABLE_VERSIONS,
    VERSION,
    Macro,
    MacroCommandStep,
    MacroError,
    MacroOutcome,
    MacroStep,
    check,
    describe_step,
    describe_step_changes,
    describe_steps,
    outcome_text,
    prepare,
    replay,
    summarise_run,
)
from daubed.ops.macro_commands import MACRO_COMMANDS
from daubed.ops.provenance import extract
from tests.ops_fixtures import indexed_doc


def _document(active=1):
    colours = ((10, 20, 30, 255), (40, 50, 60, 255), (70, 80, 90, 255))
    return Document(
        size=Size(3, 2),
        kind=PixelKind.RGBA8,
        layers=[
            Layer(pixels=np.full((2, 3, 4), colour, dtype=np.uint8), name=name)
            for name, colour in zip(("Bottom", "Middle", "Top"), colours)
        ],
        active_index=active,
    )


def _macro(*steps):
    return Macro("navigate", "Navigate", steps)


def _data(steps, version=2):
    return {"format": "daubED macro", "version": version, "title": "Navigate", "steps": steps}


def _pixels(document):
    return tuple(layer.pixels.tobytes() for layer in document.layers)


def _assert_colour(document, index, colour):
    np.testing.assert_array_equal(
        document.layers[index].pixels, np.full((2, 3, 4), colour, dtype=np.uint8)
    )


@pytest.mark.parametrize(
    "which, active, expected",
    [
        ("above", 0, 1), ("above", 1, 2), ("above", 2, 2),
        ("below", 0, 0), ("below", 1, 0), ("below", 2, 1),
        ("top", 0, 2), ("top", 1, 2), ("top", 2, 2),
        ("bottom", 0, 0), ("bottom", 1, 0), ("bottom", 2, 0),
    ],
)
def test_layer_targets_are_bottom_first_clamped_and_do_not_mutate(which, active, expected):
    document = _document(active)
    assert layer_target(document, which) == expected
    assert document.active_index == active
    assert document.history.undo_items() == ()


@pytest.mark.parametrize("which", ["above", "below", "top", "bottom"])
def test_layer_targets_on_one_layer_are_always_zero(which):
    document = _document(0)
    document.layers = document.layers[:1]
    assert layer_target(document, which) == 0


def test_an_unknown_layer_destination_refuses_without_mutation():
    document = _document()
    with pytest.raises(ValueError, match="Unknown layer destination: next"):
        layer_target(document, "next")
    assert document.active_index == 1


def test_the_macro_command_vocabulary_is_closed_and_titles_are_explicit():
    assert {name: command.title for name, command in MACRO_COMMANDS.items()} == {
        "layer-select-above": "Select Layer Above",
        "layer-select-below": "Select Layer Below",
        "layer-select-top": "Select Top Layer",
        "layer-select-bottom": "Select Bottom Layer",
        "edit-select-all": "Select All",
        "edit-deselect": "Deselect",
        "edit-invert-selection": "Invert Selection",
        "edit-select-colour": "Select by Colour",
        "edit-select-palette-range": "Select Palette Range",
        "edit-feather-selection": "Feather Selection",
    }
    assert {name for name, command in MACRO_COMMANDS.items() if command.moves_layer} == {
        "layer-select-above", "layer-select-below", "layer-select-top", "layer-select-bottom",
    }


@pytest.mark.parametrize("command", [None, 2, True, "", " \t", [], {}])
def test_a_command_requires_a_nonempty_text_id(command):
    with pytest.raises(MacroError, match="command must be a non-empty name"):
        MacroCommandStep(command)


def test_command_steps_are_frozen():
    step = MacroCommandStep("edit-deselect")
    with pytest.raises(FrozenInstanceError):
        step.command = "edit-select-all"


def test_a_mixed_macro_writes_version_two_and_roundtrips_through_the_store(macro_dir):
    macro = _macro(
        MacroCommandStep("layer-select-top"), MacroStep("invert"), MacroCommandStep("edit-deselect")
    )
    assert VERSION == 4
    assert READABLE_VERSIONS == (1, 2, 3, 4)
    path = macro_store.save(macro, macro_dir)
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "format": "daubED macro",
        "version": 2,
        "title": "Navigate",
        "steps": [
            {"command": "layer-select-top"},
            {"operation": "invert", "values": {}},
            {"command": "edit-deselect"},
        ],
    }
    assert macro_store.load_all(macro_dir) == ([macro], [])


@pytest.mark.parametrize("version", [1, 2])
def test_operation_only_macros_read_both_versions_but_always_write_one(version):
    macro = Macro.from_json_ready(_data([{"operation": "invert"}], version), "navigate")
    assert macro.steps == (MacroStep("invert"),)
    assert macro.to_json_ready()["version"] == 1


def test_a_command_only_macro_is_version_two():
    macro = _macro(MacroCommandStep("edit-deselect"))
    data = macro.to_json_ready()
    assert data["version"] == 2
    assert data["steps"] == [{"command": "edit-deselect"}]
    assert Macro.from_json_ready(data, "navigate") == macro


@pytest.mark.parametrize(
    "entry, reason",
    [
        ({"operation": "invert", "command": "edit-deselect"}, "exactly one"),
        ({}, "exactly one"),
        ({"values": {}}, "exactly one"),
        ({"command": "edit-deselect", "values": {}}, "command values need version 3"),
        ({"command": "edit-deselect", "values": None}, "command values need version 3"),
        ({"command": None}, "non-empty name"),
        ({"command": ""}, "non-empty name"),
        ({"command": ["edit-deselect"]}, "non-empty name"),
    ],
)
def test_malformed_command_entries_refuse_at_load(entry, reason):
    with pytest.raises(MacroError, match=reason):
        Macro.from_json_ready(_data([entry]), "navigate")


def test_a_hand_edited_version_one_command_names_the_required_version():
    with pytest.raises(MacroError, match="step 1: command steps need version 2"):
        Macro.from_json_ready(_data([{"command": "layer-select-top"}], 1), "navigate")


@pytest.mark.parametrize("version", [None, True, False, "2", 1.5, 5.0, 0, 5, [], {}])
def test_unreadable_versions_list_every_supported_version(version):
    with pytest.raises(MacroError, match=r"it reads versions 1, 2, 3, 4"):
        Macro.from_json_ready(_data([{"command": "edit-deselect"}], version), "navigate")


@pytest.mark.parametrize("command", ["future-command", "file-first-document", "frame-first"])
def test_unknown_commands_load_but_prepare_refuses_before_any_step_runs(command):
    macro = Macro.from_json_ready(
        _data([{"command": "layer-select-top"}, {"command": command}]), "navigate"
    )
    reason = f"Step 2 ({command}) uses a command this program does not have"
    assert prepare(macro, OPERATIONS) == (None, 1, reason)
    document = _document(0)
    assert check(macro, document) == reason
    assert replay(macro, document) == MacroOutcome(0, 0, 1, reason)
    assert document.active_index == 0
    assert document.history.undo_items() == ()


def test_preparation_preserves_operation_pairs_and_gives_commands_empty_values():
    prepared, index, reason = prepare(
        _macro(MacroCommandStep("edit-deselect"), MacroStep("invert")), OPERATIONS
    )
    assert (index, reason) == (None, "")
    assert prepared[0] == (MACRO_COMMANDS["edit-deselect"], {})
    assert isinstance(prepared[1][0], OPERATIONS["invert"])
    assert prepared[1][1] == {}


@pytest.mark.parametrize(
    "command, active, expected, moved",
    [
        ("layer-select-above", 0, 1, 1), ("layer-select-above", 2, 2, 0),
        ("layer-select-below", 2, 1, 1), ("layer-select-below", 0, 0, 0),
        ("layer-select-top", 0, 2, 1), ("layer-select-top", 2, 2, 0),
        ("layer-select-bottom", 2, 0, 1), ("layer-select-bottom", 0, 0, 0),
    ],
)
def test_each_layer_command_moves_or_noops_without_an_undo_entry(command, active, expected, moved):
    document = _document(active)
    document.layers[expected].locked = True
    document.layers[expected].visible = False
    before = _pixels(document)

    outcome = replay(_macro(MacroCommandStep(command)), document)

    assert outcome == MacroOutcome(applied=0, no_ops=1 - moved, moved=moved)
    assert document.active_index == expected
    assert _pixels(document) == before
    assert document.history.undo_items() == ()
    assert document.history.is_clean


def test_navigation_only_preserves_existing_undo_redo_and_clean_state():
    document = _document(0)
    commands.set_selection(document, Selection.from_rect(Rect(0, 0, 1, 1)))
    commands.set_selection(document, None)
    document.history.undo(document)
    document.history.mark_clean()
    undo, redo = document.history.undo_items(), document.history.redo_items()
    selection = document.selection
    before = _pixels(document)

    outcome = replay(
        _macro(MacroCommandStep("layer-select-top"), MacroCommandStep("layer-select-below")),
        document,
    )

    assert outcome == MacroOutcome(0, 0, moved=2)
    assert document.active_index == 1
    assert document.selection is selection
    assert _pixels(document) == before
    assert document.history.undo_items() == undo
    assert document.history.redo_items() == redo
    assert document.history.is_clean


@pytest.mark.parametrize(
    "command, initial, expected, label",
    [
        ("edit-select-all", None, Selection.from_rect(Rect(0, 0, 3, 2)), "Select All"),
        ("edit-deselect", Selection.from_rect(Rect(1, 0, 1, 2)), None, "Deselect"),
    ],
)
def test_selection_commands_use_history_with_explicit_descriptions(
    command, initial, expected, label
):
    document = _document()
    document.selection = initial
    before = _pixels(document)

    assert replay(_macro(MacroCommandStep(command)), document) == MacroOutcome(1, 0)

    assert document.selection == expected
    assert document.active_index == 1
    assert _pixels(document) == before
    (group,) = document.history.undo_items()
    assert isinstance(group, GroupItem)
    assert group.description == 'Macro "Navigate"'
    assert len(group.items) == 1
    assert group.items[0].description == label
    assert group.items[0].provenance is None
    document.history.undo(document)
    assert document.selection is initial
    document.history.redo(document)
    assert document.selection == expected


@pytest.mark.parametrize(
    "command, selection",
    [("edit-select-all", Selection.from_rect(Rect(0, 0, 3, 2))), ("edit-deselect", None)],
)
def test_selection_command_noops_do_not_push_history(command, selection):
    document = _document()
    document.selection = selection
    assert replay(_macro(MacroCommandStep(command)), document) == MacroOutcome(0, 1)
    assert document.history.undo_items() == ()
    assert document.selection is selection


def test_navigation_operation_and_selection_edits_fold_but_undo_never_moves_the_layer():
    document = _document(0)
    original_selection = Selection.from_rect(Rect(1, 0, 1, 1))
    document.selection = original_selection
    before = _pixels(document)
    macro = _macro(
        MacroCommandStep("layer-select-top"),
        MacroCommandStep("edit-select-all"),
        MacroStep("invert"),
        MacroCommandStep("edit-deselect"),
    )

    assert replay(macro, document) == MacroOutcome(3, 0, moved=1)

    assert document.active_index == 2
    assert document.selection is None
    _assert_colour(document, 0, (10, 20, 30, 255))
    _assert_colour(document, 1, (40, 50, 60, 255))
    _assert_colour(document, 2, (185, 175, 165, 255))
    (group,) = document.history.undo_items()
    assert [item.description for item in group.items] == [
        "Select All", "Invert Colours", "Deselect",
    ]
    document.history.undo(document)
    assert _pixels(document) == before
    assert document.selection is original_selection
    assert document.active_index == 2
    document.history.redo(document)
    _assert_colour(document, 2, (185, 175, 165, 255))
    assert document.selection is None
    assert document.active_index == 2


# Control: remove replay's active-index restore on refusal; this must fail.
@pytest.mark.parametrize("fold", [True, False])
def test_a_refused_macro_restores_the_starting_active_layer_and_edits(fold):
    document = _document(0)
    commands.set_selection(document, Selection.from_rect(Rect(1, 0, 1, 1)))
    document.history.mark_clean()
    mark = document.history.undo_items()[-1]
    selection = document.selection
    before = _pixels(document)
    document.layers[2].locked = True

    outcome = replay(
        _macro(
            MacroCommandStep("edit-select-all"), MacroStep("invert"),
            MacroCommandStep("layer-select-top"), MacroStep("outline"),
        ),
        document,
        fold=fold,
    )

    assert outcome == MacroOutcome(0, 0, 3, "Step 4 (Outline): Top is locked.")
    assert document.active_index == 0
    assert document.selection is selection
    assert _pixels(document) == before
    assert document.history.undo_items() == (mark,)
    assert document.history.redo_items() == ()
    assert document.history.is_clean


@pytest.mark.parametrize("fold", [True, False])
def test_an_exception_rolls_back_items_pushed_inside_the_failing_step_and_layer_moves(fold):
    class Broken(OPERATIONS["invert"]):
        def apply(self, document, values):
            super().apply(document, values)
            raise RuntimeError("broken after push")

    document = _document(0)
    selection = Selection.from_rect(Rect(1, 0, 1, 1))
    document.selection = selection
    before = _pixels(document)
    outcome = replay(
        _macro(
            MacroCommandStep("layer-select-top"),
            MacroCommandStep("edit-select-all"), MacroStep("broken"),
        ),
        document, operations={"broken": Broken}, fold=fold,
    )

    assert outcome == MacroOutcome(0, 0, 2, "Step 3 (Invert Colours) failed: broken after push")
    assert document.active_index == 0
    assert document.selection is selection
    assert _pixels(document) == before
    assert document.history.undo_items() == ()
    assert document.history.redo_items() == ()


# Control: stop simulating the earlier navigation in check; this must fail.
def test_check_judges_the_landed_locked_layer_without_moving_the_live_document():
    document = _document(0)
    document.layers[2].locked = True
    macro = _macro(MacroCommandStep("layer-select-top"), MacroStep("outline"))

    assert check(macro, document) == "Step 2 (Outline): Top is locked."
    assert document.active_index == 0
    assert document.history.undo_items() == ()


def test_check_can_leave_a_locked_layer_and_observes_only_a_shallow_probe():
    document = _document(0)
    document.layers[0].locked = True
    selection = Selection.from_rect(Rect(0, 0, 1, 1))
    document.selection = selection
    observed = []

    class Observe(OPERATIONS["outline"]):
        def availability(self, probe):
            observed.append((probe is document, probe.active_index, document.active_index))
            assert probe.layers is document.layers
            assert probe.history is document.history
            assert probe.selection is selection
            return super().availability(probe)

    probe = copy(document)
    assert probe is not document and probe.layers is document.layers
    assert check(
        _macro(MacroCommandStep("layer-select-top"), MacroStep("outline")),
        document, {"outline": Observe},
    ) == ""
    assert observed == [(False, 2, 0)]
    assert document.active_index == 0
    assert document.selection is selection


def test_check_simulates_relative_moves_in_order_without_applying_selection_commands():
    document = _document(0)
    document.layers[1].locked = True
    before = _pixels(document)
    assert check(
        _macro(
            MacroCommandStep("edit-select-all"), MacroCommandStep("layer-select-top"),
            MacroCommandStep("layer-select-below"), MacroStep("invert"),
        ), document,
    ) == "Step 4 (Invert Colours): Middle is locked."
    assert document.active_index == 0
    assert document.selection is None
    assert _pixels(document) == before
    assert document.history.undo_items() == ()


def test_selection_availability_is_rechecked_after_a_command_at_replay():
    document = indexed_doc()
    before = document.palette.entries.tobytes()
    outcome = replay(_macro(MacroCommandStep("edit-select-all"), MacroStep("invert")), document)
    assert outcome.refused_at == 1
    assert "Step 2 (Invert Colours)" in outcome.reason
    assert document.selection is None
    assert document.palette.entries.tobytes() == before
    assert document.history.undo_items() == ()


@pytest.mark.parametrize("fold", [True, False])
def test_cancel_keeps_finished_edits_and_navigation_but_does_not_run_later_steps(fold):
    class Cancel(OPERATIONS["invert"]):
        def apply(self, document, values):
            raise Cancelled()

    document = _document(0)
    before = _pixels(document)
    outcome = replay(
        _macro(
            MacroCommandStep("layer-select-top"), MacroCommandStep("edit-select-all"),
            MacroStep("invert"), MacroStep("cancel"), MacroCommandStep("layer-select-bottom"),
            MacroCommandStep("edit-deselect"),
        ), document, {**OPERATIONS, "cancel": Cancel}, fold=fold,
    )

    assert outcome == MacroOutcome(2, 0, 3, "Step 4 (Invert Colours) was cancelled", True, 1)
    assert document.active_index == 2
    assert document.selection == Selection.from_rect(Rect(0, 0, 3, 2))
    _assert_colour(document, 0, (10, 20, 30, 255))
    _assert_colour(document, 2, (185, 175, 165, 255))
    items = document.history.undo_items()
    assert len(items) == (1 if fold else 2)
    if fold:
        assert isinstance(items[0], GroupItem)
    else:
        assert not any(isinstance(item, GroupItem) for item in items)
        assert [item.description for item in items] == ["Select All", "Invert Colours"]
        assert items[1].provenance.step == MacroStep("invert")
    while document.history.can_undo:
        document.history.undo(document)
    assert _pixels(document) == before
    assert document.selection is None
    assert document.active_index == 2


def test_cancel_after_only_navigation_keeps_the_move_without_an_undo_entry():
    class Cancel(OPERATIONS["invert"]):
        def apply(self, document, values):
            raise Cancelled()

    document = _document(0)
    outcome = replay(
        _macro(MacroCommandStep("layer-select-top"), MacroStep("cancel")),
        document, {"cancel": Cancel},
    )
    assert (outcome.applied, outcome.moved, outcome.cancelled) == (0, 1, True)
    assert document.active_index == 2
    assert document.history.undo_items() == ()


def test_fold_false_keeps_individual_items_tags_and_a_callers_group_description():
    document = _document(0)
    commands.set_selection(document, Selection.from_rect(Rect(1, 0, 1, 1)))
    mark = document.history.undo_items()[-1]
    outcome = replay(
        _macro(
            MacroCommandStep("edit-deselect"), MacroStep("invert"),
            MacroCommandStep("layer-select-top"), MacroStep("invert"),
        ), document, description="Must not replace child labels", fold=False,
    )

    assert outcome == MacroOutcome(3, 0, moved=1)
    items = document.history.undo_items()
    assert items[0] is mark
    assert len(items) == 4
    assert not any(isinstance(item, GroupItem) for item in items)
    assert [item.description for item in items[1:]] == [
        "Deselect", "Invert Colours", "Invert Colours",
    ]
    assert items[1].provenance is None
    assert items[2].provenance.step == items[3].provenance.step == MacroStep("invert")
    assert items[2].provenance is not items[3].provenance
    assert not items[2].provenance.in_selection
    _assert_colour(document, 0, (245, 235, 225, 255))
    _assert_colour(document, 1, (40, 50, 60, 255))
    _assert_colour(document, 2, (185, 175, 165, 255))
    document.history.undo(document)
    _assert_colour(document, 0, (245, 235, 225, 255))
    _assert_colour(document, 2, (70, 80, 90, 255))
    document.history.redo(document)
    document.history.group_since(mark, "Batch operations")
    assert document.history.undo_description == "Batch operations"
    rows = extract(document.history)
    assert [row.provenance.step if row.provenance else None for row in rows] == [
        None, None, MacroStep("invert"), MacroStep("invert"),
    ]


def test_descriptions_use_command_titles_and_name_unknown_commands():
    macro = _macro(
        MacroCommandStep("layer-select-top"), MacroCommandStep("edit-select-all"),
        MacroStep("invert"), MacroCommandStep("edit-deselect"), MacroCommandStep("future"),
    )
    assert describe_steps(macro) == [
        "Step 1 (Select Top Layer)", "Step 2 (Select All)", "Step 3 (Invert Colours)",
        "Step 4 (Deselect)", "Step 5 (future): not a command this program has",
    ]
    assert [describe_step(step) for step in macro.steps] == [
        "Select Top Layer", "Select All", "Invert Colours", "Deselect",
        "future: not a command this program has",
    ]


def test_step_changes_leave_out_defaults_and_describe_step_still_lists_all():
    step = MacroStep("brightness_contrast", {"brightness": 30, "contrast": 0})
    assert describe_step_changes(step) == ("Brightness / Contrast", (("Brightness", "30"),), 2)
    assert describe_step(step) == (
        "Brightness / Contrast: Method Per channel (default), Brightness 30, Contrast 0"
    )
    assert describe_step_changes(MacroStep("invert")) == ("Invert Colours", (), 0)
    assert describe_step_changes(MacroCommandStep("future")) == (
        "future: not a command this program has", (), 0,
    )


def test_navigation_and_selection_transfer_rows_preserve_only_operation_provenance():
    document = _document(0)
    assert replay(
        _macro(MacroCommandStep("layer-select-top"), MacroStep("invert")),
        document, description='Transfer from "source.png"',
    ) == MacroOutcome(1, 0, moved=1)
    assert document.history.undo_description == 'Transfer from "source.png"'
    (row,) = extract(document.history)
    assert row.description == "Invert Colours"
    assert row.provenance.step == MacroStep("invert")
    assert not row.provenance.in_selection
    assert row.transferable
    assert Macro("saved", "Saved", (row.provenance.step,)).to_json_ready()["version"] == 1

    target = _document(0)
    assert replay(_macro(row.provenance.step), target) == MacroOutcome(1, 0)
    assert target.active_index == 0
    _assert_colour(target, 0, (245, 235, 225, 255))
    _assert_colour(target, 2, (70, 80, 90, 255))

    document = _document(0)
    replay(
        _macro(
            MacroCommandStep("edit-select-all"), MacroStep("invert"),
            MacroCommandStep("edit-deselect"),
        ),
        document,
    )
    rows = extract(document.history)
    assert [row.description for row in rows] == ["Select All", "Invert Colours", "Deselect"]
    assert [row.transferable for row in rows] == [False, True, False]
    assert rows[1].provenance.in_selection


def test_move_only_summary_never_promises_an_edit_or_a_changed_image():
    moved = MacroOutcome(0, 0, moved=2)
    assert outcome_text(moved) == "moved the active layer only"
    assert outcome_text(MacroOutcome(0, 2)) == "ran, but changed nothing"
    assert outcome_text(MacroOutcome(1, 1, moved=1)) == "1 step applied (1 changed nothing)"
    assert summarise_run("Navigate", [("a.png", moved)]) == (
        'Macro "Navigate": moved the active layer only',
        ["a.png: moved the active layer only"],
    )
    assert summarise_run(
        "Navigate", [("a.png", moved), ("b.png", MacroOutcome(1, 0, moved=1))]
    ) == (
        'Macro "Navigate" ran on 2 images: 1 changed',
        ["a.png: moved the active layer only", "b.png: 1 step applied"],
    )
    assert summarise_run("Navigate", [("a.png", moved)], members=2, not_open=1)[0] == (
        'Macro "Navigate" ran on 1 of 2 group members, 1 not open: 0 changed'
    )
