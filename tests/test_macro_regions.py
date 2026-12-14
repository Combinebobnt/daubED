"""Macro steps that select a region, and the steps after them acting in it."""

from __future__ import annotations

import json

import numpy as np
import pytest

from daubed import macro_store
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.progress import CancelAfter
from daubed.core.selection import Selection
from daubed.ops import OPERATIONS
from daubed.ops.macro import (
    Macro,
    MacroCommandStep,
    MacroError,
    MacroStep,
    check,
    describe_step,
    prepare,
    replay,
)
from daubed.ops.macro_commands import MACRO_COMMANDS, RegionEmpty
from tests.ops_fixtures import indexed_doc

RED = (200, 10, 10, 255)
BLUE = (10, 10, 200, 255)


def _document(red: Rect, size=Size(8, 6)) -> Document:
    pixels = np.empty((size.h, size.w, 4), dtype=np.uint8)
    pixels[:] = BLUE
    pixels[red.slices()] = RED
    return Document(size=size, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


def _macro(*steps) -> Macro:
    return Macro("regions", "Regions", steps)


def _select_red(**extra) -> MacroCommandStep:
    return MacroCommandStep("edit-select-colour", {"colour": RED, **extra})


# The file format


def test_a_command_step_with_values_writes_version_three_and_roundtrips(tmp_path):
    macro = _macro(
        _select_red(tolerance=10), MacroStep("invert"), MacroCommandStep("edit-deselect")
    )
    assert macro.version == 3
    path = macro_store.save(macro, tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["version"] == 3
    assert data["steps"][0] == {
        "command": "edit-select-colour",
        "values": {"colour": list(RED), "tolerance": 10},
    }
    assert data["steps"][2] == {"command": "edit-deselect"}
    assert macro_store.load_all(tmp_path) == ([macro], [])


def test_macros_without_command_values_keep_their_older_versions():
    assert _macro(MacroStep("invert")).version == 1
    assert _macro(MacroCommandStep("edit-invert-selection"), MacroStep("invert")).version == 2


def test_command_values_in_a_version_two_file_are_refused():
    data = {
        "format": "daubED macro",
        "version": 2,
        "title": "Regions",
        "steps": [{"command": "edit-select-colour", "values": {"colour": list(RED)}}],
    }
    with pytest.raises(MacroError, match="command values need version 3"):
        Macro.from_json_ready(data, "regions")


@pytest.mark.parametrize("values", [None, [], "red", 3])
def test_command_values_of_the_wrong_shape_are_refused(values):
    data = {
        "format": "daubED macro",
        "version": 3,
        "title": "Regions",
        "steps": [{"command": "edit-select-colour", "values": values}],
    }
    with pytest.raises(MacroError, match="not an object"):
        Macro.from_json_ready(data, "regions")


@pytest.mark.parametrize(
    "values, reason",
    [
        ({"colour": "red"}, "'Colour' cannot be 'red'"),
        ({"combine": "xor"}, "'Mode' cannot be 'xor'"),
        ({"per_channel": "yes"}, "it must be true or false"),
    ],
)
def test_a_bad_command_value_refuses_at_prepare_with_the_step_label(values, reason):
    macro = _macro(MacroStep("invert"), MacroCommandStep("edit-select-colour", values))
    prepared, index, message = prepare(macro, OPERATIONS)
    assert prepared is None and index == 1
    assert message.startswith("Step 2 (Select by Colour)")
    assert reason in message


def test_command_values_resolve_like_an_operation_s():
    """Unknown keys dropped, missing ones defaulted, numbers clamped."""
    macro = _macro(_select_red(tolerance=900, nonsense=1))
    prepared, _index, _reason = prepare(macro, operations={})
    command, values = prepared[0]
    assert command is MACRO_COMMANDS["edit-select-colour"]
    assert values["tolerance"] == 100
    assert "nonsense" not in values
    assert values["combine"] == "replace"


def test_describe_lists_a_command_s_values():
    line = describe_step(_select_red())
    assert line.startswith("Select by Colour: Colour ")
    assert "Mode Replace (default)" in line
    assert describe_step(MacroCommandStep("edit-invert-selection")) == "Invert Selection"


# Replay


def test_select_by_colour_then_invert_acts_only_on_the_matching_pixels():
    """Recorded on one image, run on another whose red sits elsewhere."""
    document = _document(Rect(5, 3, 2, 2))
    before = document.layers[0].pixels.copy()
    outcome = replay(
        _macro(_select_red(), MacroStep("invert"), MacroCommandStep("edit-deselect")), document
    )
    assert outcome.completed, outcome.reason
    after = document.layers[0].pixels
    red = np.zeros((6, 8), dtype=bool)
    red[3:5, 5:7] = True
    np.testing.assert_array_equal(after[~red], before[~red])
    assert (after[red][:, :3] == 255 - np.array(RED[:3])).all()
    assert document.selection is None


def test_an_empty_region_refuses_the_image_and_names_the_step():
    document = _document(Rect(0, 0, 0, 0))
    before = document.layers[0].pixels.copy()
    outcome = replay(_macro(MacroStep("invert"), _select_red(), MacroStep("invert")), document)
    assert not outcome.completed and outcome.refused_at == 1
    assert outcome.reason == (
        "Step 2 (Select by Colour): Select by Colour left nothing selected, so the "
        "steps after it would have applied to the whole layer"
    )
    np.testing.assert_array_equal(document.layers[0].pixels, before)
    assert document.selection is None
    assert not document.history.can_undo


def test_adding_an_empty_match_to_a_selection_is_a_no_op_step():
    document = _document(Rect(0, 0, 0, 0))
    commands.set_selection(document, Selection.from_rect(Rect(0, 0, 2, 2)))
    outcome = replay(_macro(_select_red(combine="union"), MacroStep("invert")), document)
    assert outcome.completed and outcome.no_ops == 1 and outcome.applied == 1
    assert document.selection == Selection.from_rect(Rect(0, 0, 2, 2))


def test_palette_range_refuses_a_truecolour_image():
    document = _document(Rect(0, 0, 2, 2))
    step = MacroCommandStep("edit-select-palette-range", {"first": 1, "last": 3})
    outcome = replay(_macro(step), document)
    assert (
        outcome.reason
        == "Step 1 (Select Palette Range): Select Palette Range needs an indexed image."
    )


def test_palette_range_selects_exactly_its_indices_given_in_either_order():
    document = indexed_doc()
    pixels = document.layers[0].pixels
    inside = (pixels >= 2) & (pixels <= 4)
    assert inside.any() and (~inside).any()
    commands.set_selection(document, None)
    region = MACRO_COMMANDS["edit-select-palette-range"]
    assert region.run(document, {"first": 4, "last": 2, "combine": "replace"})
    np.testing.assert_array_equal(document.selection.to_mask(document.size), inside)


def test_invert_selection_of_nothing_selects_everything():
    document = _document(Rect(0, 0, 1, 1))
    assert MACRO_COMMANDS["edit-invert-selection"].run(document, {})
    assert document.selection == Selection.all_of(document.size)
    with pytest.raises(RegionEmpty):
        MACRO_COMMANDS["edit-invert-selection"].run(document, {})


def test_a_cancelled_feather_step_keeps_the_steps_before_it():
    document = _document(Rect(2, 2, 3, 3))

    outcome = replay(
        _macro(_select_red(), MacroCommandStep("edit-feather-selection", {"radius": 3})),
        document,
        progress=CancelAfter(1),
    )
    assert outcome.cancelled and outcome.refused_at == 1
    np.testing.assert_array_equal(
        document.selection.to_mask(document.size)[2:5, 2:5], np.ones((3, 3), bool)
    )


def test_a_feather_with_no_edge_to_soften_is_a_no_op_step():
    document = _document(Rect(0, 0, 1, 1))
    outcome = replay(
        _macro(MacroCommandStep("edit-select-all"), MacroCommandStep("edit-feather-selection")),
        document,
    )
    assert outcome.completed and outcome.applied == 1 and outcome.no_ops == 1


def test_a_feather_step_with_nothing_selected_refuses():
    outcome = replay(
        _macro(MacroCommandStep("edit-feather-selection")), _document(Rect(0, 0, 1, 1))
    )
    assert outcome.reason == (
        "Step 1 (Feather Selection): Feather Selection needs a selection to soften."
    )


# Menu greying


def test_check_sees_an_indexed_palette_adjustment_refused_after_a_region_step():
    document = indexed_doc()
    # The precondition the control depends on: with a selection already in
    # place the refusal would show without any stand-in.
    assert document.selection is None
    macro = _macro(_select_red(), MacroStep("hue_saturation"))
    assert check(macro, document).startswith("Step 2 (")
    assert check(_macro(MacroStep("hue_saturation")), document) == ""


def test_check_does_not_grey_smart_fill_after_a_region_step():
    document = _document(Rect(2, 2, 2, 2))
    assert check(_macro(_select_red(), MacroStep("smart_fill")), document) == ""


def test_check_leaves_the_live_document_s_selection_alone():
    document = _document(Rect(2, 2, 2, 2))
    check(_macro(_select_red(), MacroCommandStep("edit-invert-selection")), document)
    assert document.selection is None


@pytest.mark.parametrize("mode", ["subtract", "intersect"])
def test_check_greys_a_subtract_or_intersect_with_nothing_selected(mode):
    document = _document(Rect(2, 2, 2, 2))
    assert document.selection is None
    reason = check(_macro(_select_red(combine=mode)), document)
    assert reason.startswith("Step 1 (Select by Colour): Select by Colour left nothing selected")
    assert check(_macro(_select_red(combine="union")), document) == ""
    # Matches what replay says.
    assert replay(_macro(_select_red(combine=mode)), document).reason == reason


def test_values_on_a_command_with_no_options_are_dropped_and_stay_version_two():
    step = MacroCommandStep("edit-deselect", {"x": 1})
    assert step.values == {}
    assert _macro(step).version == 2
