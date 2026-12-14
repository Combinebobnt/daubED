"""Metallize: the band curve, the Levels knobs, Band shift live at Bands 0,
Material and Gradient following each other, the Mix 0 no-op, palette-space
editing, and the dialog's undo through a material reseed."""

from __future__ import annotations

import numpy as np

from daubed.core.gradient_map import drawn_ramp
from daubed.core.levels import levels_lut
from daubed.core.metallize import MATERIALS, band_table, metallize_table
from daubed.ops.metallize import CUSTOM, MetallizeOperation
from daubed.ops.palette_space import unchanged
from tests.ops_fixtures import indexed_doc


def test_one_unshifted_band_is_light_at_both_ends_and_dark_in_the_middle():
    table = band_table(1, 0.0)
    assert table[0] == 255
    assert table[255] == 255
    assert table[128] <= 1


def test_zero_bands_is_the_identity_whatever_the_shift():
    identity = np.arange(256, dtype=np.uint8)
    assert np.array_equal(band_table(0, 0.0), identity)
    assert np.array_equal(band_table(0, 0.37), identity)


def test_a_grey_ramp_at_neutral_levels_and_no_bands_is_the_identity():
    grey = ((0, (0, 0, 0)), (255, (255, 255, 255)))
    table = metallize_table(grey, 0, 255, 1.0, 0, 0.0)
    assert np.array_equal(table, np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1))


# Control: reverted by having the Levels step ignore its knobs (a fixed
# `levels_lut(0, 255, 1.0, 0, 255)`); red.
def test_the_black_and_white_points_and_midtones_reach_the_table():
    grey = ((0, (0, 0, 0)), (255, (255, 255, 255)))
    table = metallize_table(grey, 40, 200, 2.0, 0, 0.0)
    assert np.array_equal(table[:, 0], levels_lut(40, 200, 0.5, 0, 255))
    assert table[40, 0] == 0
    assert table[200, 0] == 255
    # Midtones 2 applies as t ** 0.5: halfway between the points lands at 180.
    assert table[120, 0] == 180


# Control: reverted by having `preview_transform` pass a fixed 0, 255, 1.0
# for black, white and midtones; red.
def test_the_operation_hands_every_knob_to_the_transform():
    grey = ((0, (0, 0, 0)), (255, (255, 255, 255)))
    ramp = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    operation = MetallizeOperation()
    levelled = operation.preview_transform(
        {"gradient": grey, "black": 40, "white": 200, "midtones": 2.0}, indexed_doc()
    )
    assert np.array_equal(levelled(ramp)[:, 0], levels_lut(40, 200, 0.5, 0, 255))
    banded = operation.preview_transform(
        {"gradient": grey, "black": 10, "white": 230, "midtones": 0.8, "bands": 2, "shift": 25},
        indexed_doc(),
    )
    assert np.array_equal(banded(ramp), metallize_table(grey, 10, 230, 0.8, 2, 0.25))


def test_band_shift_stays_live_showing_its_stored_value_at_zero_bands():
    operation = MetallizeOperation()
    assert operation.option("bands") == 0
    state = operation.option_state_at("shift", {"bands": 0, "shift": 37})
    assert (state.enabled, state.value, state.reason) == (True, 37, "")
    assert operation.option_state_at("shift", {"bands": 2}).enabled


def test_a_recorded_run_carrying_the_old_contrast_and_highlight_keys_still_replays():
    from daubed.ops.macro import Macro, MacroStep, replay

    old, new = indexed_doc(), indexed_doc()
    replay(Macro("m", "M", (MacroStep("metallize", {"contrast": 40, "highlight": 30}),)), old)
    replay(Macro("m", "M", (MacroStep("metallize", {}),)), new)
    assert np.array_equal(old.palette.entries, new.palette.entries)


# Control: reverted by returning `values` unchanged from `follow_edit`; red.
def test_a_material_moves_the_stops_and_a_stop_edit_moves_material_to_custom():
    operation = MetallizeOperation()
    values = dict(operation.options)
    picked = operation.follow_edit({**values, "material": "gold"}, "material")
    assert picked["gradient"] == MATERIALS["gold"]

    edited = ((0, (1, 2, 3)), (255, (4, 5, 6)))
    followed = operation.follow_edit({**picked, "gradient": edited}, "gradient")
    assert followed["material"] == CUSTOM
    assert followed["gradient"] == edited


def test_a_stop_edit_landing_on_the_material_s_own_preset_keeps_the_material():
    operation = MetallizeOperation()
    values = {**operation.options, "material": "gold", "gradient": MATERIALS["gold"]}
    assert operation.follow_edit(values, "gradient")["material"] == "gold"


def test_a_macro_naming_only_a_material_runs_that_material():
    """A step giving Material but no Gradient follows it, as the dialog
    would, rather than running the default chrome stops."""
    from daubed.ops.macro import Macro, MacroStep, replay

    named, explicit = indexed_doc(), indexed_doc()
    replay(Macro("m", "M", (MacroStep("metallize", {"material": "gold"}),)), named)
    replay(
        Macro("m", "M", (MacroStep("metallize", {"gradient": MATERIALS["gold"]}),)), explicit
    )
    assert np.array_equal(named.palette.entries, explicit.palette.entries)


def test_custom_leaves_the_stops_alone():
    operation = MetallizeOperation()
    values = {**operation.options, "gradient": ((0, (9, 9, 9)), (255, (1, 1, 1)))}
    assert operation.follow_edit({**values, "material": CUSTOM}, "material")["gradient"] == (
        values["gradient"]
    )


# Control: reverted by dropping the Mix 0 guard so a lerp-at-0 transform is
# returned; the identity assertion goes red.
def test_mix_zero_previews_unchanged_itself_and_records_nothing():
    operation = MetallizeOperation()
    document = indexed_doc()
    assert operation.preview_transform({"mix": 0}, document) is unchanged
    entries = document.palette.entries.copy()
    assert operation.apply(document, {"mix": 0}) is False
    assert np.array_equal(document.palette.entries, entries)


def test_indexed_edits_the_palette_and_leaves_indices_and_trns_alone():
    document = indexed_doc()
    pixels = document.layers[0].pixels.copy()
    alpha = document.palette.entries[:, 3].copy()
    trns_length = document.palette.trns_length
    assert MetallizeOperation().apply(document, {})
    assert np.array_equal(document.layers[0].pixels, pixels)
    assert np.array_equal(document.palette.entries[:, 3], alpha)
    assert document.palette.trns_length == trns_length


def test_a_preview_builds_from_no_values_at_all():
    transform = MetallizeOperation().preview_transform({}, indexed_doc())
    assert transform(np.zeros((2, 3), dtype=np.uint8)).shape == (2, 3)


def test_the_dialog_undoes_a_material_reseed_back_to_chrome_as_custom(qapp):
    from daubed.ui.gradient_stops_field import OptionGradientField
    from daubed.ui.operation_dialog import OperationDialog

    dialog = OperationDialog(MetallizeOperation(), indexed_doc())
    stops = dialog.findChild(OptionGradientField)
    material = dialog._resettable["material"][1]
    material.setCurrentIndex(material.findData("gold"))
    assert dialog.values()["gradient"] == MATERIALS["gold"]
    assert stops.value() == MATERIALS["gold"]

    stops.undo()

    assert dialog.values()["gradient"] == MATERIALS["chrome"]
    assert stops.value() == MATERIALS["chrome"]
    assert dialog.values()["material"] == CUSTOM
    assert material.currentData() == CUSTOM
    dialog.deleteLater()


def test_a_preset_swatch_is_its_stops_else_its_material():
    operation = MetallizeOperation()
    stops = ((0, (10, 20, 30)), (255, (200, 100, 0)))
    assert np.array_equal(operation.preset_swatch({"gradient": stops}), drawn_ramp(stops))
    # Stops win: a saved preset holds both, and its stops are what it runs.
    held = {"material": "gold", "gradient": stops}
    assert np.array_equal(operation.preset_swatch(held), drawn_ramp(stops))
    assert np.array_equal(
        operation.preset_swatch({"material": "gold"}), drawn_ramp(MATERIALS["gold"])
    )
    assert operation.preset_swatch({"material": CUSTOM}) is None
    assert operation.preset_swatch({"mix": 50}) is None
