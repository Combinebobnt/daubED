"""The Levels operation: its twenty-one-option schema, what it rewrites on an
indexed and a truecolour document, and that its preview is its commit.

`tests/test_levels.py` owns the LUT arithmetic. What is checked here is the
shell: which space an edit runs in, what is recorded, and what is refused.
"""

from __future__ import annotations

import numpy as np
import pytest
from ops_fixtures import indexed_doc, multi_layer_rgba_doc, rgba_doc

from daubed.core.flatten import flatten_rgba
from daubed.core.geometry import Rect
from daubed.core.options import BoolOption, FloatOption, IntOption
from daubed.core.preview import preview_for, previewed_window
from daubed.core.selection import Selection
from daubed.ops.levels import (
    GAMMA_NUMBERINGS,
    LevelsOperation,
    shown_gamma,
    shown_gamma_decimals,
    stored_gamma,
)
from daubed.ops.palette_space import SELECTION_ON_INDEXED_REASON

#: The two ways the master can apply; structural tests hold for both.
MODES = pytest.mark.parametrize(
    "mode", [{}, {"brightness_only": True}], ids=["per_channel", "brightness"]
)

# ----------------------------------------------------------------------
# Registration and schema
# ----------------------------------------------------------------------


def test_levels_is_registered_under_adjustments():
    from daubed.ops import MENU_ADJUSTMENTS, OPERATIONS

    assert OPERATIONS["levels"] is LevelsOperation
    assert LevelsOperation.menu == MENU_ADJUSTMENTS


def test_the_schema_is_five_knobs_across_four_channels_in_layout_order():
    names = [option.name for option in LevelsOperation().options_schema()]
    assert names[:5] == [
        "rgb_in_black",
        "rgb_in_white",
        "rgb_gamma",
        "rgb_out_black",
        "rgb_out_white",
    ]
    assert len(names) == 21
    assert len(set(names)) == 21
    assert names[5] == "red_in_black"
    assert names[-2] == "blue_out_white"


def test_brightness_only_is_the_last_option_and_defaults_off():
    """Off by default so every stored preset, macro and script keeps its meaning."""
    last = LevelsOperation().options_schema()[-1]
    assert isinstance(last, BoolOption)
    assert (last.name, last.default) == ("brightness_only", False)


def test_gamma_is_a_float_option_and_the_points_are_whole_levels():
    schema = {option.name: option for option in LevelsOperation().options_schema()}
    gamma = schema["green_gamma"]
    assert isinstance(gamma, FloatOption)
    assert (gamma.minimum, gamma.maximum, gamma.default, gamma.decimals) == (
        0.1,
        10.0,
        1.0,
        4,
    )
    assert gamma.single_step == 0.1
    black = schema["green_in_black"]
    assert isinstance(black, IntOption)
    assert (black.minimum, black.maximum, black.default) == (0, 255, 0)
    assert schema["green_out_white"].default == 255


def test_set_option_clamps_gamma_onto_its_four_decimal_grid():
    operation = LevelsOperation()
    operation.set_option("rgb_gamma", 2.34567)
    assert operation.option("rgb_gamma") == 2.3457
    operation.set_option("rgb_gamma", 50)
    assert operation.option("rgb_gamma") == 10.0


# ----------------------------------------------------------------------
# Gamma numbering
# ----------------------------------------------------------------------

#: Every value on the 0.01 grid a Gamma box is typed on.
SHOWN_GRID = [step / 100 for step in range(10, 1001)]


@pytest.mark.parametrize("numbering", GAMMA_NUMBERINGS)
def test_every_typed_gamma_reads_back_unchanged_through_the_option(numbering):
    """Through `set_option`, so the stored grid is what is tested: at two
    stored decimals most Photoshop-numbered values come back one off."""
    operation = LevelsOperation()
    wrong = []
    for shown in SHOWN_GRID:
        operation.set_option("rgb_gamma", stored_gamma(shown, numbering))
        if round(shown_gamma(operation.option("rgb_gamma"), numbering), 2) != shown:
            wrong.append(shown)
    assert len(SHOWN_GRID) == 991
    assert wrong == []


def test_the_photoshop_numbering_stores_the_reciprocal_and_clamps():
    assert stored_gamma(2.0, "photoshop") == 0.5
    assert stored_gamma(0.1, "photoshop") == 10.0
    assert stored_gamma(10.0, "photoshop") == 0.1
    assert stored_gamma(0.01, "photoshop") == 10.0
    assert stored_gamma(0.001, "photoshop") == 10.0  # rounds to 0 unless clamped first
    assert stored_gamma(50, "photoshop") == 0.1
    assert stored_gamma(2.0, "paintnet") == 2.0
    assert stored_gamma(1.234, "paintnet") == 1.23
    assert stored_gamma(50, "paintnet") == 10.0
    assert shown_gamma(0.5, "photoshop") == 2.0
    assert shown_gamma(0.5, "paintnet") == 0.5


def test_a_value_off_the_showing_grid_is_shown_to_three_decimals():
    assert shown_gamma_decimals(0.81, "photoshop") == 3
    assert shown_gamma_decimals(0.5, "photoshop") == 2
    assert shown_gamma_decimals(0.11, "photoshop") == 2
    assert shown_gamma_decimals(0.73, "photoshop") == 3
    assert shown_gamma_decimals(0.9091, "photoshop") == 2
    assert shown_gamma_decimals(0.9091, "paintnet") == 3
    assert shown_gamma_decimals(1.25, "paintnet") == 2


def test_the_photoshop_help_says_above_one_brightens_on_the_typed_grid():
    from daubed.ui.dialog_help import describe_value

    (entry,) = [
        e for e in LevelsOperation().help_entries(gamma_numbering="photoshop")
        if e.label == "Gamma"
    ]
    assert entry.text == "Above 1 brightens the midtones, below 1 darkens them."
    assert describe_value(entry.option) == "0.10 to 10.00, default 1.00"
    (default_entry,) = [e for e in LevelsOperation().help_entries() if e.label == "Gamma"]
    assert default_entry.text == "Above 1 darkens the midtones, below 1 brightens them."
    assert describe_value(default_entry.option) == "0.10 to 10.00, default 1.00"


# ----------------------------------------------------------------------
# Availability
# ----------------------------------------------------------------------


def test_a_selection_on_an_indexed_document_is_refused_with_a_reason():
    document = indexed_doc()
    document.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    availability = LevelsOperation().availability(document)
    assert not availability.enabled
    assert availability.reason == SELECTION_ON_INDEXED_REASON


def test_a_selection_on_a_truecolour_document_is_allowed():
    document = rgba_doc()
    document.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    assert LevelsOperation().availability(document).enabled


# ----------------------------------------------------------------------
# Indexed: palette space
# ----------------------------------------------------------------------


@MODES
def test_an_indexed_apply_in_either_mode_keeps_alpha_and_trns(mode):
    document = indexed_doc()
    before = np.array(document.palette.entries, copy=True)
    assert LevelsOperation().apply(document, {**mode, "rgb_gamma": 0.5}) is True
    entries = np.asarray(document.palette.entries)
    assert np.array_equal(entries[:, 3], before[:, 3])
    assert not np.array_equal(entries[:, :3], before[:, :3])
    assert document.palette.trns_length == 6
    assert len(document.history.undo_items()) == 1


def test_an_indexed_apply_rewrites_only_the_rgb_columns_with_one_history_item():
    """The positive control for an indexed apply.

    The fixture's transparent index is 4, not 0, and its `trns_length` (6)
    is neither the palette length nor what deriving it would give, so "wrote
    to column 0", "wrote to the transparent index" and "rederived tRNS" all
    fail differently here.
    """
    document = indexed_doc()
    before = np.array(document.palette.entries, copy=True)
    pixels_before = document.layers[0].pixels.copy()

    assert LevelsOperation().apply(document, {"rgb_in_black": 30}) is True

    entries = np.asarray(document.palette.entries)
    assert entries.tolist() == [
        [0, 0, 0, 255],
        [11, 23, 34, 64],
        [45, 57, 68, 128],
        [79, 91, 102, 192],
        [0, 0, 0, 0],
        [113, 125, 136, 255],
        [147, 159, 170, 255],
        [181, 193, 204, 255],
    ]
    assert np.array_equal(entries[:, 3], before[:, 3])
    assert document.palette.trns_length == 6
    assert len(document.palette) == 8
    assert np.array_equal(document.layers[0].pixels, pixels_before)
    assert len(document.history.undo_items()) == 1


def test_the_channel_table_runs_before_the_master():
    """Red output white 128, then master gamma 0.5: red 10 becomes 5 first and
    only then brightens to 36. The other order would give 25."""
    document = indexed_doc()
    LevelsOperation().apply(document, {"red_out_white": 128, "rgb_gamma": 0.5})
    assert np.asarray(document.palette.entries)[0].tolist() == [36, 71, 87, 255]


def test_the_defaults_record_nothing():
    document = indexed_doc()
    operation = LevelsOperation()
    assert operation.apply(document, operation.options) is False
    assert not document.history.can_undo


def test_a_non_identity_table_that_moves_no_colour_here_records_nothing():
    """The fallback behind the identity early-out: this table differs from
    the identity only at level 255, which no entry of this palette holds, so
    the palette comes out byte-identical and nothing is recorded."""
    document = indexed_doc()
    values = {"rgb_in_white": 254, "rgb_out_white": 254}
    assert LevelsOperation().apply(document, values) is False
    assert not document.history.can_undo


def test_an_indexed_apply_undoes_to_the_original_palette():
    document = indexed_doc()
    before = np.array(document.palette.entries, copy=True)
    LevelsOperation().apply(document, {"rgb_out_black": 40})
    document.history.undo(document)
    assert np.array_equal(document.palette.entries, before)


# ----------------------------------------------------------------------
# Truecolour: pixel space
# ----------------------------------------------------------------------


@MODES
def test_a_truecolour_apply_leaves_alpha_alone_and_records_one_step(mode):
    """An inverted output inverts in both modes: its stage stays per channel."""
    document = rgba_doc()
    before = document.layers[0].pixels.copy()
    assert LevelsOperation().apply(
        document, {**mode, "rgb_out_black": 255, "rgb_out_white": 0}
    )
    after = document.layers[0].pixels
    assert np.array_equal(after[:, :, 3], before[:, :, 3])
    assert np.array_equal(after[:, :, :3], 255 - before[:, :, :3])
    assert len(document.history.undo_items()) == 1


@MODES
def test_a_truecolour_apply_honours_the_selection(mode):
    document = rgba_doc()
    before = document.layers[0].pixels.copy()
    document.selection = Selection.from_rect(Rect(1, 1, 2, 2))
    LevelsOperation().apply(document, {**mode, "rgb_out_black": 255, "rgb_out_white": 0})
    after = document.layers[0].pixels
    inside = (slice(1, 3), slice(1, 3))
    assert np.array_equal(after[inside][:, :, :3], 255 - before[inside][:, :, :3])
    outside = after.copy()
    outside[inside] = before[inside]
    assert np.array_equal(outside, before)


# ----------------------------------------------------------------------
# Preview equals apply
# ----------------------------------------------------------------------

VALUES = {"rgb_in_black": 20, "rgb_gamma": 1.7, "green_out_white": 200, "blue_in_white": 180}


@MODES
def test_the_preview_equals_the_committed_composite(mode):
    values = {**VALUES, **mode}
    rect = Rect(0, 0, 6, 4)
    document = multi_layer_rgba_doc()
    spec = preview_for(LevelsOperation(), values, document)
    previewed = previewed_window(document, spec, rect)

    applied = multi_layer_rgba_doc()
    LevelsOperation().apply(applied, values)
    assert np.array_equal(previewed, flatten_rgba(applied.layers, applied.size, rect))


@MODES
def test_the_preview_equals_the_committed_composite_through_a_selection(mode):
    values = {**VALUES, **mode}
    rect = Rect(0, 0, 6, 4)
    selection = Selection.from_rect(Rect(1, 0, 3, 3))
    document = multi_layer_rgba_doc()
    document.selection = selection
    previewed = previewed_window(document, preview_for(LevelsOperation(), values, document), rect)

    applied = multi_layer_rgba_doc()
    applied.selection = selection
    LevelsOperation().apply(applied, values)
    assert np.array_equal(previewed, flatten_rgba(applied.layers, applied.size, rect))
