"""The parameter dialog's preset row: choosing, saving, deleting and importing
presets, and the combo following the values.

Every prompt the row raises is replaced by `conftest.py`'s `preset_prompts`.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from PyQt5.QtGui import QColor

from daubed import preset_store
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.gradient_map import RampDrawing, drawn_ramp
from daubed.core.layer import Layer, PixelKind
from daubed.core.metallize import MATERIALS
from daubed.core.options import (
    BoolOption,
    ChoiceOption,
    ColourOption,
    GradientOption,
    IndexOption,
    PoolOption,
)
from daubed.core.tone_curve import default_curves
from daubed.ops import OPERATIONS
from daubed.ops.gradient_map import GradientMapOperation
from daubed.ops.macro import resolve_value
from daubed.ui import preset_row
from daubed.ui.custom_dialogs import dialog_for
from daubed.ui.operation_dialog import OperationDialog
from tests.ops_fixtures import indexed_doc, rgba_doc
from tests.test_operation_dialog import (
    MAX_SANE_DIALOG_HEIGHT,
    MAX_SANE_DIALOG_WIDTH,
    leftover_font_allowance,
)

OP = "gradient_map"
FIRE = ((0, (0, 0, 0)), (41.35, (128, 0, 0)), (255, (255, 255, 0)))
WATER = ((0, (0, 0, 40)), (255, (90, 160, 255)))
BENT = {**default_curves(), "red": ((0, 0), (128, 90), (255, 255))}

PDN_GOOD = """<?xml version="1.0"?>
<Gradient>
  <Colors>
    <ColorBgra B="0" G="0" R="0" A="255" />
    <ColorBgra B="0" G="128" R="255" A="255" />
  </Colors>
</Gradient>
"""


def _dialog(document=None, preview=None, operation=None):
    return OperationDialog(operation or GradientMapOperation(), document, preview=preview)


def _choose(dialog, name):
    combo = dialog.preset_row.combo
    index = combo.findText(name)
    assert index >= 0, [combo.itemText(i) for i in range(combo.count())]
    combo.setCurrentIndex(index)
    combo.activated.emit(index)


def _field(dialog, name):
    return dialog._resettable[name][1]


def _save(name, values, preset_dir):
    return preset_store.save(name, OP, values, preset_dir)


def _frames() -> Document:
    layers = [Layer(pixels=rgba_doc().layers[0].pixels.copy(), name=f"F{i}") for i in range(3)]
    size = Size(layers[0].pixels.shape[1], layers[0].pixels.shape[0])
    return Document(size=size, kind=PixelKind.RGBA8, layers=layers)


def test_only_an_operation_that_opts_in_gets_a_row(qapp):
    for name, cls in OPERATIONS.items():
        operation = cls()
        if not operation.options_schema() or operation.dialog:
            continue
        dialog = OperationDialog(operation)
        assert (dialog.preset_row is not None) == bool(cls.presets), name
        dialog.deleteLater()
    offered = {name for name, cls in OPERATIONS.items() if cls.presets}
    assert offered == {
        "apply_colormap",
        "apply_translation",
        "channel_mixer",
        "curves",
        "dither",
        "frame_gradient_map",
        "gradient_map",
        "hue_saturation",
        "levels",
        "match_colours",
        "metallize",
        "shift_to_target",
        "threshold",
        "white_balance",
        *GENERATED_WITH_PRESETS,
    }


#: The generated dialogs of two or more built options that gained a preset row
#: beside Gradient Map, Metallize and their kin: written out, so a change to
#: the rule shows here as well as in the contract test below.
GENERATED_WITH_PRESETS = (
    "luma_alpha",
    "antialias",
    "black_and_white_mix",
    "box_blur",
    "brightness_contrast",
    "checkerboard",
    "clouds",
    "color_balance",
    "colorize",
    "colour_key",
    "colour_to_alpha",
    "crystallize",
    "dents",
    "despeckle",
    "simplify_regions",
    "drop_shadow",
    "edge_detection",
    "exposure",
    "emboss",
    "bevel",
    "extremes_gradient",
    "frame_hue_shift",
    "frame_jitter",
    "frosted_glass",
    "glow",
    "grid",
    "local_contrast",
    "maze",
    "median",
    "morphology",
    "motion_blur",
    "noise",
    "normal_map",
    "oil_paint",
    "outline",
    "pastel",
    "pixelate",
    "polar_coordinates",
    "posterize",
    "radial_blur",
    "reduce_noise",
    "relight",
    "remove_background",
    "scatter",
    "seamless",
    "sepia",
    "shadows_highlights",
    "sharpen",
    "panel_shift",
    "rgb_split",
    "jitter",
    "kaleidoscope",
    "perspective_3d",
    "sine_wave",
    "skew",
    "smart_fill",
    "stripes",
    "surface_blur",
    "swirl",
    "tint",
    "twist",
    "vanishing_point",
    "vibrance",
    "vignette",
    "wobble",
    "zoom_blur",
)

#: Curves stores a whole curve per channel; Box and the photo tools share
#: preset support with their multi-control siblings.
ONE_OPTION_WITH_PRESETS = {"curves", "box_blur", "exposure", "vibrance"}


def test_a_generated_dialog_has_presets_exactly_when_it_has_two_built_options():
    """A one-value dialog gains nothing from a named preset, so the rule is
    two or more built options, kept from drifting as an operation gains or
    loses options. A hand-built dialog builds its own row and is not judged."""
    for name, cls in OPERATIONS.items():
        operation = cls()
        if operation.dialog:
            continue
        built = [option for option in operation.options_schema() if option.is_built]
        has_presets = bool(cls.presets or cls.presets_from)
        if name in ONE_OPTION_WITH_PRESETS:
            assert len(built) == 1 and has_presets, name
            continue
        assert has_presets == (len(built) >= 2), (name, len(built))


def _open(name, preview=None):
    """`name`'s own dialog, generated or hand-built."""
    operation = OPERATIONS[name]()
    build = dialog_for(operation.dialog) if operation.dialog else OperationDialog
    return build(operation, rgba_doc(), preview=preview)


@pytest.mark.parametrize(
    "name, key, value",
    [
        ("curves", "curve", {"mode": "hsv", "style": "line", "channels": BENT}),
        ("metallize", "black", 77),
        ("levels", "green_gamma", 1.37),
        ("threshold", "cutoff", 129),
        ("hue_saturation", "blues_saturation", -40),
    ],
)
def test_a_saved_preset_restores_every_value_with_one_preview(
    qapp, preset_dir, preset_prompts, name, key, value
):
    pushed = []
    dialog = _open(name, preview=pushed.append)
    assert dialog.preset_row is not None
    dialog._apply_preset({key: value})
    saved = dialog.values()
    preset_prompts.name.answer = "Mine"
    assert dialog.preset_row.save_current()
    (preset,) = preset_store.load_all(preset_dir, name)[0]
    assert set(preset.values) == set(saved)
    dialog._restore_defaults()
    assert dialog.preset_row.combo.currentText() == preset_row.CUSTOM
    pushed.clear()
    _choose(dialog, "Mine")
    assert dialog.values() == saved
    assert dialog.preset_row.combo.currentText() == "Mine"
    assert len(pushed) == 1 and pushed[0] is not None
    dialog.deleteLater()


def _other_value(option, field, current):
    """A value for `option` that differs from `current` and its field offers."""
    if isinstance(option, BoolOption):
        return not current
    if isinstance(option, ChoiceOption):
        model = field.model()
        for index in range(field.count()):
            if field.itemData(index) != current and model.item(index).isEnabled():
                return field.itemData(index)
        raise AssertionError(f"{option.name} offers no other choice")
    if isinstance(option, ColourOption):
        return (17, 34, 51, 200) if tuple(current) != (17, 34, 51, 200) else (1, 2, 3, 4)
    if isinstance(option, IndexOption):
        return 1 if current != 1 else 2
    if isinstance(option, PoolOption):
        return {**current, "indices": ((1, 3),), "colours": (((17, 34, 51), 7),)}
    if isinstance(option, GradientOption):
        return ((0, (31, 0, 5), 0.25), (255, (110, 200, 220)))
    return current + 1 if current + 1 <= option.maximum else current - 1


def _edit(option, field, value) -> None:
    """Change `field` the way a user would, through the signal it reports with."""
    if isinstance(option, ChoiceOption):
        field.setCurrentIndex(field.findData(value))
    elif isinstance(option, BoolOption):
        field.setChecked(value)
    elif isinstance(option, ColourOption):
        field.show_value(value)
        field.colour_changed.emit(tuple(value))
    elif isinstance(option, PoolOption):
        field.show_value(value)
        field.pool_changed.emit(value)
    elif isinstance(option, GradientOption):
        field._bar.replace_stops(value)
    else:
        field.setValue(value)


def _round_trip_cases():
    cases = [(name, "rgba") for name in GENERATED_WITH_PRESETS]
    for name in GENERATED_WITH_PRESETS:
        schema = OPERATIONS[name]().options_schema()
        if any(isinstance(option, (IndexOption, PoolOption)) for option in schema):
            cases.append((name, "indexed"))
    return cases


@pytest.mark.parametrize("name, kind", _round_trip_cases())
def test_every_setting_a_preset_saves_comes_back_and_passes_as_a_macro_value(
    qapp, preset_dir, preset_prompts, name, kind
):
    """Every live field, including unused settings, is edited, saved and restored.
    The file's raw values then resolve unchanged through `resolve_value`, the
    call a macro step's values go through, so a preset and a macro agree."""
    pushed = []
    document = rgba_doc() if kind == "rgba" else indexed_doc()
    operation = OPERATIONS[name]()
    factory = dialog_for(operation.dialog) if operation.dialog else OperationDialog
    dialog = factory(operation, document, preview=pushed.append)
    opened = dialog.values()
    edited = set()
    for option in operation.options_schema():
        if not option.is_built:
            continue
        field = dialog._resettable[option.name][1]
        if field.isEnabled():
            _edit(option, field, _other_value(option, field, dialog.values()[option.name]))
            edited.add(option.name)
    formerly_value_greyed = {
        "edge_detection": {"angle"},
        "posterize": {"red", "green", "blue", "linked", "luminance_levels"},
        "outline": {"thickness", "threshold", "darken", "fill_interior"},
        "frame_hue_shift": {"step"},
        "extremes_gradient": {"radial_source"} | ({"gradient"} if kind == "rgba" else set()),
    }
    assert formerly_value_greyed.get(name, set()) <= edited
    saved = dialog.values()
    assert saved != opened
    preset_prompts.name.answer = "House style"
    assert dialog.preset_row.save_current()
    (preset,) = preset_store.load_all(preset_dir, name)[0]
    # A preset holds built options only; an unbuilt one keeps its default in the dialog.
    built = {option.name for option in operation.options_schema() if option.is_built}
    assert preset.values == {key: value for key, value in saved.items() if key in built}
    dialog._restore_defaults()
    assert dialog.values() != saved
    default_look = "Film grain (factory)" if name == "noise" else preset_row.CUSTOM
    assert dialog.preset_row.combo.currentText() == default_look
    pushed.clear()
    _choose(dialog, "House style")
    assert dialog.values() == saved
    assert dialog.preset_row.combo.currentText() == "House style"
    assert len(pushed) == 1
    dialog.deleteLater()

    raw = json.loads(preset.path.read_text(encoding="utf-8"))["values"]
    schema = {option.name: option for option in operation.options_schema()}
    for key, value in raw.items():
        assert resolve_value(schema[key], value, "Step 1") == (saved[key], ""), key


@pytest.mark.parametrize("name", sorted(n for n, cls in OPERATIONS.items() if cls.dialog))
def test_a_hand_built_dialog_stays_within_the_caps_with_a_long_preset_name(
    qapp, preset_dir, name
):
    preset_store.save("A" * 60, name, {}, preset_dir)
    dialog = _open(name)
    hint = dialog.sizeHint()
    allowance = leftover_font_allowance()
    assert hint.width() <= MAX_SANE_DIALOG_WIDTH * allowance, hint
    assert hint.height() <= MAX_SANE_DIALOG_HEIGHT * allowance, hint
    dialog.deleteLater()


def test_a_curves_preset_goes_back_through_the_fields_undo(qapp, preset_dir):
    held = {"mode": "rgb", "style": "spline", "channels": BENT}
    preset_store.save("Bent", "curves", {"curve": held}, preset_dir)
    dialog = _open("curves")
    before = dialog.values()["curve"]
    _choose(dialog, "Bent")
    assert dialog.values()["curve"]["channels"]["red"] == BENT["red"]
    _field(dialog, "curve").undo()
    assert dialog.values()["curve"] == before
    assert dialog.preset_row.combo.currentText() == preset_row.CUSTOM
    dialog.deleteLater()


def test_a_material_only_metallize_preset_moves_the_gradient(qapp, preset_dir):
    preset_store.save("Gold", "metallize", {"material": "gold"}, preset_dir)
    dialog = _open("metallize")
    _choose(dialog, "Gold")
    assert dialog.values()["gradient"] == MATERIALS["gold"]
    assert _field(dialog, "gradient").value() == MATERIALS["gold"]
    dialog._set_value("gradient", FIRE)
    assert dialog.values()["material"] == "custom"
    assert dialog.preset_row.combo.currentText() == preset_row.CUSTOM
    dialog.deleteLater()


def test_a_gradient_only_metallize_preset_leaves_the_material_custom(qapp, preset_dir):
    preset_store.save("Fire", "metallize", {"gradient": FIRE}, preset_dir)
    dialog = _open("metallize")
    _choose(dialog, "Fire")
    assert dialog.values()["gradient"] == FIRE
    assert dialog.values()["material"] == "custom"
    dialog.deleteLater()


def test_choosing_a_preset_sets_its_values_and_pushes_one_preview(qapp, preset_dir):
    _save("Fire", {"gradient": FIRE, "interpolation": "linear"}, preset_dir)
    pushed = []
    dialog = _dialog(rgba_doc(), preview=pushed.append)
    pushed.clear()
    _choose(dialog, "Fire")
    assert dialog.values()["gradient"] == FIRE
    assert dialog.values()["interpolation"] == "linear"
    assert _field(dialog, "gradient").value() == FIRE
    assert len(pushed) == 1 and pushed[0] is not None
    dialog.deleteLater()


def test_the_gradient_fields_undo_after_a_preset_restores_the_old_stops(qapp, preset_dir):
    _save("Fire", {"gradient": FIRE}, preset_dir)
    dialog = _dialog(rgba_doc())
    before = dialog.values()["gradient"]
    _choose(dialog, "Fire")
    _field(dialog, "gradient").undo()
    assert dialog.values()["gradient"] == before
    assert dialog.preset_row.combo.currentText() == preset_row.CUSTOM
    dialog.deleteLater()


def test_on_an_indexed_image_a_gradient_alpha_preset_shows_keep(qapp, preset_dir):
    _save("Ghost", {"gradient": FIRE, "alpha": "gradient"}, preset_dir)
    dialog = _dialog(indexed_doc())
    _choose(dialog, "Ghost")
    assert _field(dialog, "alpha").currentData() == "keep"
    # The stored preference is the preset's; only what the image takes is Keep.
    assert dialog.values()["alpha"] == "gradient"
    dialog.deleteLater()


def test_a_partial_preset_leaves_the_keys_it_does_not_hold(qapp, preset_dir):
    _save("Fire", {"gradient": FIRE}, preset_dir)
    operation = GradientMapOperation()
    operation.set_option("offset", 17)
    operation.set_option("channel", "hue")
    dialog = _dialog(rgba_doc(), operation=operation)
    _choose(dialog, "Fire")
    assert dialog.values()["offset"] == 17 and dialog.values()["channel"] == "hue"
    dialog.deleteLater()


def test_an_old_clouds_preset_keeps_the_current_noise_and_fractal(qapp, preset_dir):
    preset_store.save("Old", "clouds", {"scale": 40}, preset_dir)
    dialog = _open("clouds")
    try:
        basis = _field(dialog, "basis")
        fractal = _field(dialog, "fractal")
        basis.setCurrentIndex(basis.findData("perlin"))
        fractal.setCurrentIndex(fractal.findData("ridged"))
        _choose(dialog, "Old")
        assert _field(dialog, "scale").value() == 40
        assert basis.currentData() == dialog.values()["basis"] == "perlin"
        assert fractal.currentData() == dialog.values()["fractal"] == "ridged"
        assert dialog.preset_row.combo.currentText() == "Old"
    finally:
        dialog.deleteLater()


@pytest.mark.parametrize(
    "name, held",
    [
        ("posterize", {"linked": True, "red": 4, "green": 6, "blue": 8}),
        ("morphology", {"linked": True, "width": 3, "height": 7}),
    ],
)
def test_a_linked_preset_with_unequal_values_restores_each_one(qapp, preset_dir, name, held):
    """Written by hand: a preset saved from the dialog while Linked already
    holds equal values, and one unlinked lets `follow_edit` move nothing, so
    only this shape shows a held key being overridden by a coupled one."""
    preset_store.save("Uneven", name, held, preset_dir)
    dialog = _open(name)
    _choose(dialog, "Uneven")
    assert {key: dialog.values()[key] for key in held} == held
    assert dialog.preset_row.combo.currentText() == "Uneven"
    dialog.deleteLater()


def test_a_one_key_outline_preset_changes_only_that_key(qapp, preset_dir):
    preset_store.save("Thick", "outline", {"thickness": 5}, preset_dir)
    operation = OPERATIONS["outline"]()
    dialog = OperationDialog(operation, rgba_doc())
    _edit(
        operation.find_option("darken"),
        _field(dialog, "darken"),
        _other_value(operation.find_option("darken"), None, dialog.values()["darken"]),
    )
    before = dialog.values()
    assert before["thickness"] != 5
    _choose(dialog, "Thick")
    assert dialog.values() == {**before, "thickness": 5}
    dialog.deleteLater()


def test_an_edit_flips_the_combo_to_custom_and_back(qapp, preset_dir):
    _save("Fire", {"gradient": FIRE, "offset": 5}, preset_dir)
    dialog = _dialog(rgba_doc())
    _choose(dialog, "Fire")
    combo = dialog.preset_row.combo
    assert combo.currentText() == "Fire"
    dialog._set_value("offset", 6)
    assert combo.currentText() == preset_row.CUSTOM
    dialog._set_value("offset", 5)
    assert combo.currentText() == "Fire"
    dialog.deleteLater()


def test_reopening_on_a_presets_values_shows_its_name(qapp, preset_dir):
    _save("Fire", {"gradient": FIRE}, preset_dir)
    operation = GradientMapOperation()
    operation.set_option("gradient", FIRE)
    dialog = _dialog(rgba_doc(), operation=operation)
    assert dialog.preset_row.combo.currentText() == "Fire"
    assert dialog.preset_row.delete_action.isEnabled()
    dialog.deleteLater()


def test_restore_defaults_syncs_the_row(qapp, preset_dir):
    _save("Fire", {"gradient": FIRE}, preset_dir)
    dialog = _dialog(rgba_doc())
    _choose(dialog, "Fire")
    dialog._restore_defaults()
    assert dialog.preset_row.combo.currentText() == preset_row.CUSTOM
    assert not dialog.preset_row.delete_action.isEnabled()
    dialog.deleteLater()


@pytest.mark.parametrize(
    "name, settings",
    [
        ("Film grain", (16, 0, 100, "off", 100, 6, 12, 50, 30, 100)),
        ("Sensor noise", (24, 120, 100, "off", 100, 6, 12, 50, 30, 100)),
        ("Blotchy grain", (45, 0, 100, "organic", 85, 10, 32, 20, 45, 100)),
        ("TV grain", (52, 25, 85, "stretched", 80, 3, 10, 30, 20, 25)),
    ],
)
def test_noise_factory_look_applies_all_its_values_except_seed_and_run(
    qapp, preset_dir, name, settings
):
    previews = []
    dialog = OperationDialog(OPERATIONS["noise"](), indexed_doc(), preview=previews.append)
    keep = {"seed": 42017, "index_a": 2, "index_b": 6}
    dialog._apply_preset({**keep, "cell_mode": "blocks", "cell_stretch": 95, "cell_amount": 50})
    previews.clear()
    _choose(dialog, name + " (factory)")
    keys = (
        "intensity", "saturation", "coverage", "cell_mode", "cell_amount", "cell_min",
        "cell_max", "cell_variation", "cell_softness", "cell_stretch",
    )
    assert dialog.values() == {**dict(zip(keys, settings)), **keep}
    assert len(previews) == 1 and previews[0] is not None
    dialog._apply_preset({"seed": 41, "index_a": 3, "index_b": 7})
    assert dialog.preset_row.combo.currentText() == name + " (factory)"
    assert not preset_dir.exists()
    dialog.deleteLater()


@pytest.mark.parametrize("kind", ["indexed", "rgba"])
def test_factory_matching_ignores_document_inapplicability_but_not_hidden_cell_values(qapp, kind):
    operation = OPERATIONS["noise"]()
    operation.set_option("saturation", 99)
    document = indexed_doc() if kind == "indexed" else rgba_doc()
    dialog = OperationDialog(operation, document)
    combo = dialog.preset_row.combo
    assert combo.currentText() == ("Film grain (factory)" if kind == "indexed" else "Custom")
    _choose(dialog, "Film grain (factory)")
    assert dialog.values()["saturation"] == 0
    dialog._apply_preset({"cell_stretch": 150})  # Still Off, so this field is not shown.
    assert combo.currentText() == "Custom"
    dialog.deleteLater()


def test_matching_noise_user_files_outrank_factory_until_explicitly_chosen(qapp, preset_dir):
    preset_store.save("A partial look", "noise", {"intensity": 16}, preset_dir)
    preset_store.save("Film grain", "noise", {"intensity": 16, "coverage": 100}, preset_dir)
    dialog = _open("noise")
    row = dialog.preset_row
    combo = row.combo
    assert combo.currentText() == "Film grain"
    user_id = combo.currentData()
    assert row.delete_action.isEnabled()
    _choose(dialog, "Film grain (factory)")
    factory_id = combo.currentData()
    assert factory_id != user_id and not row.delete_action.isEnabled()
    dialog._set_value("seed", 91234)
    assert combo.currentData() == factory_id
    dialog._set_value("intensity", 99)
    assert combo.currentText() == "Custom"
    dialog._set_value("intensity", 16)
    assert combo.currentData() == user_id
    _choose(dialog, "A partial look")
    assert combo.currentText() == "A partial look"
    dialog.deleteLater()


def test_old_noise_preset_turns_off_organic_and_preserves_unheld_values(qapp, preset_dir):
    operation = OPERATIONS["noise"]()
    grain = {"intensity": 45, "seed": 42}
    saved = preset_store.save("Old Grain", "noise", grain, preset_dir)
    before = saved.path.read_bytes()
    assert json.loads(before)["values"] == grain

    previews = []
    document = rgba_doc(w=24, h=24)
    bounds = Rect(0, 0, 24, 24)
    dialog = OperationDialog(operation, document, preview=previews.append)
    dialog._apply_preset({**grain, "cell_mode": "organic", "cell_variation": 20})
    active = dialog.values()
    active_name = dialog.preset_row.combo.currentText()
    off = {**active, "cell_mode": "off"}
    off_pixels = operation.preview_window(off, document)(bounds)
    assert not np.array_equal(previews[-1].render(bounds), off_pixels)

    dialog.tabs.setCurrentIndex(1)
    previews.clear()
    _choose(dialog, "Old Grain")
    assert dialog.values() == off
    assert active_name == "Custom"  # The old file cannot match an active structure.
    assert dialog.tabs.currentIndex() == 0 and not dialog.tabs.isTabEnabled(1)
    assert dialog.preset_row.combo.currentText() == "Old Grain"
    assert len(previews) == 1
    np.testing.assert_array_equal(previews[0].render(bounds), off_pixels)
    assert saved.path.read_bytes() == before
    dialog.deleteLater()


def test_factory_copies_only_replace_and_delete_the_user_file(qapp, preset_dir, preset_prompts):
    dialog = _open("noise")
    row = dialog.preset_row
    combo = row.combo
    film = combo.findText("Film grain (factory)")
    assert film > 0 and combo.currentIndex() == film
    assert combo.model().item(film).toolTip() == (
        "Film grain (factory). Use Save Current As to make an editable copy."
    )
    assert row.save_action.isEnabled() and not row.delete_action.isEnabled()
    preset_prompts.delete.answer = True
    assert not row.delete_current()
    assert not preset_prompts.delete.asked and not preset_dir.exists()

    preset_prompts.name.answer = "Film grain"
    assert row.save_current()
    assert not preset_prompts.replace.asked
    assert combo.currentText() == "Film grain" and row.delete_action.isEnabled()
    (saved,), failures = preset_store.load_all(preset_dir, "noise")
    assert not failures and saved.values == dialog.values()

    _choose(dialog, "Film grain (factory)")
    dialog._set_value("seed", (saved.values["seed"] + 1) % 100000)
    preset_prompts.replace.answer = True
    assert row.save_current()
    assert preset_prompts.replace.asked == [("Film grain",)]
    (updated,), failures = preset_store.load_all(preset_dir, "noise")
    assert not failures and updated.path == saved.path and updated.values == dialog.values()
    assert updated.values["seed"] != saved.values["seed"]

    assert row.delete_current()
    assert preset_store.load_all(preset_dir, "noise") == ([], [])
    assert combo.currentText() == "Film grain (factory)"
    assert combo.findText("Film grain") == -1 and not row.delete_action.isEnabled()
    dialog.deleteLater()


def test_save_lists_the_new_preset_and_delete_removes_it(qapp, preset_dir, preset_prompts):
    dialog = _dialog(rgba_doc())
    dialog._set_value("offset", 9)
    preset_prompts.name.answer = "My Ramp"
    assert dialog.preset_row.save_current()
    row = dialog.preset_row
    assert row.combo.currentText() == "My Ramp"
    (saved,) = preset_store.load_all(preset_dir, OP)[0]
    assert saved.values["offset"] == 9
    # Every built option is saved, so the preset restores the whole dialog.
    assert set(saved.values) == {o.name for o in GradientMapOperation().options_schema()}

    preset_prompts.delete.answer = False
    assert not row.delete_current()
    preset_prompts.delete.answer = True
    assert row.delete_current()
    assert preset_store.load_all(preset_dir, OP) == ([], [])
    assert row.combo.currentText() == preset_row.CUSTOM
    assert row.combo.findText("My Ramp") < 0
    dialog.deleteLater()


def test_save_refuses_an_empty_name_and_custom(qapp, preset_dir, preset_prompts):
    dialog = _dialog(rgba_doc())
    for name in ("   ", "custom"):
        preset_prompts.name.answer = name
        assert not dialog.preset_row.save_current()
    assert len(preset_prompts.error.asked) == 2
    assert not preset_dir.exists()
    dialog.deleteLater()


def test_saving_a_taken_name_asks_before_replacing(qapp, preset_dir, preset_prompts):
    _save("Fire", {"gradient": FIRE}, preset_dir)
    dialog = _dialog(rgba_doc())
    preset_prompts.name.answer = "fire"
    assert not dialog.preset_row.save_current()
    assert preset_prompts.replace.asked == [("Fire",)]
    assert preset_store.load_all(preset_dir, OP)[0][0].values == {"gradient": FIRE}
    preset_prompts.replace.answer = True
    assert dialog.preset_row.save_current()
    (preset,) = preset_store.load_all(preset_dir, OP)[0]
    assert preset.values["gradient"] != FIRE
    dialog.deleteLater()


def test_a_save_that_raises_shows_the_reason_and_keeps_the_dialog(
    qapp, preset_dir, preset_prompts, monkeypatch
):
    dialog = _dialog(rgba_doc())

    def fails(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(preset_store, "save", fails)
    dialog.show()
    preset_prompts.name.answer = "Fire"
    assert not dialog.preset_row.save_current()
    assert "disk full" in preset_prompts.error.asked[0][0]
    assert dialog.isVisible() and dialog.preset_row.combo.count() == 1
    dialog.close()
    dialog.deleteLater()


def _pdn_files(tmp_path, *texts):
    paths = []
    for name, text in texts:
        path = tmp_path / f"{name}.xml"
        path.write_text(text, encoding="utf-8")
        paths.append(str(path))
    return paths


def test_importing_two_files_one_bad_gives_one_preset_and_names_the_bad(
    qapp, tmp_path, preset_dir, preset_prompts
):
    dialog = _dialog(rgba_doc())
    preset_prompts.files.answer = _pdn_files(
        tmp_path, ("Sunset", PDN_GOOD), ("Broken", "<Gradient><Colors>")
    )
    assert dialog.preset_row.import_files() == 1
    (preset,) = preset_store.load_all(preset_dir, OP)[0]
    assert preset.name == "Sunset" and preset.values["interpolation"] == "linear"
    ((imported, failures),) = preset_prompts.summary.asked
    assert imported == 1 and [name for name, _why in failures] == ["Broken.xml"]
    assert dialog.preset_row.combo.findText("Sunset") >= 0
    dialog.deleteLater()


def test_an_import_refuses_a_name_twice_in_one_batch_and_custom(
    qapp, tmp_path, preset_dir, preset_prompts
):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    preset_prompts.files.answer = [
        *_pdn_files(tmp_path / "a", ("Sun", PDN_GOOD)),
        *_pdn_files(tmp_path / "b", ("sun", PDN_GOOD), ("Custom", PDN_GOOD)),
    ]
    dialog = _dialog(rgba_doc())
    assert dialog.preset_row.import_files() == 1
    ((imported, failures),) = preset_prompts.summary.asked
    assert [name for name, _why in failures] == ["sun.xml", "Custom.xml"]
    assert [p.name for p in preset_store.load_all(preset_dir, OP)[0]] == ["Sun"]
    dialog.deleteLater()


GGR = """GIMP Gradient
Name: Sunrise
1
0 0.25 1 0 0 0 1 1 1 0 1 0 0 0 0
"""

SVG = """<svg xmlns="http://www.w3.org/2000/svg">
<linearGradient id="a"><stop offset="0" stop-color="red"/><stop offset="1"/></linearGradient>
<linearGradient id="b"><stop offset="0" stop-color="#00f"/><stop offset="1"/></linearGradient>
<linearGradient id="c"><stop offset="0" stop-color="currentColor"/></linearGradient>
</svg>
"""


def test_one_import_takes_a_mixed_batch_with_one_summary(
    qapp, tmp_path, preset_dir, preset_prompts
):
    files = {
        "plugin.xml": PDN_GOOD,
        "gimp.GGR": GGR,
        "pair.svg": SVG,
        "broken.ggr": "GIMP Gradient\nnope",
        "encoded.svg": '<?xml version="1.0" encoding="no-such-enc"?><svg/>',
        "notes.txt": "hello",
    }
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    preset_prompts.files.answer = [str(tmp_path / name) for name in files]
    dialog = _dialog(rgba_doc())
    assert dialog.preset_row.import_files() == 4
    presets = {p.name: p for p in preset_store.load_all(preset_dir, OP)[0]}
    assert set(presets) == {"plugin", "Sunrise", "pair - a", "pair - b"}
    assert presets["Sunrise"].values["gradient"][0][2] == 0.25
    assert presets["plugin"].values["smooth"] is False
    ((imported, failures),) = preset_prompts.summary.asked
    assert imported == 4
    assert [name for name, _why in failures] == [
        "pair - c",
        "broken.ggr",
        "encoded.svg",
        "notes.txt",
    ]
    dialog.deleteLater()


def test_a_large_import_reads_the_preset_folder_once(
    qapp, tmp_path, preset_dir, preset_prompts, monkeypatch
):
    paths = _pdn_files(tmp_path, *((f"p{n}", PDN_GOOD) for n in range(6)))
    preset_prompts.files.answer = paths
    dialog = _dialog(rgba_doc())
    calls = []
    real = preset_store.load_all
    monkeypatch.setattr(
        preset_store, "load_all", lambda *args: calls.append(args) or real(*args)
    )
    assert dialog.preset_row.import_files() == 6
    # The row's own reload at the end, and none per preset.
    assert len(calls) == 1
    assert len(real(preset_dir, OP)[0]) == 6
    dialog.deleteLater()


def test_saving_names_the_new_preset_over_a_partial_one_chosen_before(
    qapp, preset_dir, preset_prompts
):
    _save("Fire", {"gradient": FIRE}, preset_dir)
    dialog = _dialog(rgba_doc())
    _choose(dialog, "Fire")
    dialog._set_value("offset", 40)
    assert dialog.preset_row.combo.currentText() == "Fire"
    preset_prompts.name.answer = "Fire shifted"
    assert dialog.preset_row.save_current()
    assert dialog.preset_row.combo.currentText() == "Fire shifted"
    dialog.deleteLater()


def test_the_import_action_and_filter_name_every_format(qapp):
    dialog = _dialog(rgba_doc())
    assert dialog.preset_row.import_action.text() == "Import Presets..."
    text = preset_row.import_filter(preset_row.PRESET_IMPORTERS[OP])
    assert text.startswith("Preset files (*.xml *.ggr *.svg);;")
    assert text.count(";;") == 3
    dialog.deleteLater()


def test_a_file_giving_a_name_custom_is_refused_by_its_preset_name(
    qapp, tmp_path, preset_dir, preset_prompts
):
    path = tmp_path / "x.ggr"
    path.write_text(GGR.replace("Sunrise", "Custom"), encoding="utf-8")
    preset_prompts.files.answer = [str(path)]
    dialog = _dialog(rgba_doc())
    assert dialog.preset_row.import_files() == 0
    assert [name for name, _why in preset_prompts.summary.asked[0][1]] == ["x.ggr"]
    dialog.deleteLater()


def test_choosing_a_fuller_preset_keeps_its_name_over_a_partial_one(qapp, preset_dir):
    _save("Fire", {"gradient": FIRE}, preset_dir)
    _save("Fire hued", {"gradient": FIRE, "channel": "hue"}, preset_dir)
    _save("Fire offset", {"gradient": FIRE, "offset": 20}, preset_dir)
    dialog = _dialog(rgba_doc())
    dialog._set_value("channel", "hue")
    _choose(dialog, "Fire offset")
    # The values now match all three; the one chosen is the one shown.
    assert dialog.preset_row.combo.currentText() == "Fire offset"
    assert dialog.preset_row.current().name == "Fire offset"
    dialog.deleteLater()


def _import_over_existing(tmp_path, preset_dir, preset_prompts, answer):
    _save("Sunset", {"gradient": WATER}, preset_dir)
    dialog = _dialog(rgba_doc())
    preset_prompts.conflict.answer = answer
    preset_prompts.files.answer = _pdn_files(tmp_path, ("sunset", PDN_GOOD), ("Dawn", PDN_GOOD))
    count = dialog.preset_row.import_files()
    dialog.deleteLater()
    presets = {p.name.casefold(): p for p in preset_store.load_all(preset_dir, OP)[0]}
    assert preset_prompts.conflict.asked == [(["sunset"],)]
    return count, presets


def test_an_import_over_an_existing_name_replaces_on_replace(
    qapp, tmp_path, preset_dir, preset_prompts
):
    count, presets = _import_over_existing(
        tmp_path, preset_dir, preset_prompts, preset_row.REPLACE
    )
    assert count == 2 and set(presets) == {"sunset", "dawn"}
    assert presets["sunset"].values["gradient"] != WATER


def test_an_import_over_an_existing_name_skips_it_on_skip(
    qapp, tmp_path, preset_dir, preset_prompts
):
    count, presets = _import_over_existing(tmp_path, preset_dir, preset_prompts, preset_row.SKIP)
    assert count == 1 and set(presets) == {"sunset", "dawn"}
    assert presets["sunset"].values["gradient"] == WATER


def test_an_import_over_an_existing_name_does_nothing_on_cancel(
    qapp, tmp_path, preset_dir, preset_prompts
):
    count, presets = _import_over_existing(
        tmp_path, preset_dir, preset_prompts, preset_row.CANCEL
    )
    assert count == 0 and set(presets) == {"sunset"}
    assert preset_prompts.summary.asked == []


def test_open_preset_folder_creates_it_first(qapp, preset_dir, preset_prompts):
    dialog = _dialog(rgba_doc())
    assert dialog.preset_row.open_folder()
    assert preset_prompts.opened == [preset_dir / OP] and (preset_dir / OP).is_dir()
    dialog.deleteLater()


def test_a_broken_file_is_listed_greyed_with_its_reason(qapp, preset_dir):
    (preset_dir / OP).mkdir(parents=True)
    (preset_dir / OP / "broken.json").write_text("{nope", encoding="utf-8")
    dialog = _dialog(rgba_doc())
    combo = dialog.preset_row.combo
    index = combo.findText(preset_row.FAILED_PREFIX + "broken")
    item = combo.model().item(index)
    assert index > 0 and not item.isEnabled() and "JSON" in item.toolTip()
    dialog.deleteLater()


@pytest.mark.parametrize(
    "name, key, bad, good",
    [
        ("drop_shadow", "only_draw_shadow", "yes", {"distance": 9}),
        # Control: routing the colour through `clamp` alone loaded it as the
        # default colour; red.
        ("drop_shadow", "shadow_colour", "red", {"distance": 9}),
        ("posterize", "mode", "sepia", {"red": 3}),
    ],
)
def test_a_value_its_option_refuses_greys_that_preset_and_keeps_the_rest(
    qapp, preset_dir, name, key, bad, good
):
    preset_store.save("Fine", name, good, preset_dir)
    data = {
        "format": preset_store.FORMAT,
        "version": preset_store.VERSION,
        "operation": name,
        "name": "Wrong",
        "values": {key: bad},
    }
    (preset_dir / name / "wrong.json").write_text(json.dumps(data), encoding="utf-8")
    option = OPERATIONS[name]().find_option(key)
    _value, reason = resolve_value(option, bad, "Preset 'Wrong'")
    assert reason
    dialog = _open(name)
    combo = dialog.preset_row.combo
    index = combo.findText(preset_row.FAILED_PREFIX + "Wrong")
    item = combo.model().item(index)
    assert index > 0 and not item.isEnabled() and item.toolTip() == reason
    assert [preset.name for preset in dialog.preset_row.presets] == ["Fine"]
    _choose(dialog, "Fine")
    assert {k: dialog.values()[k] for k in good} == good
    dialog.deleteLater()


def test_the_dialog_stays_narrow_with_a_long_preset_name(qapp, preset_dir):
    _save("A" * 60, {"gradient": FIRE}, preset_dir)
    dialog = _dialog(rgba_doc())
    assert _swatch(dialog, "A" * 60) is not None
    width = dialog.sizeHint().width()
    assert width <= MAX_SANE_DIALOG_WIDTH * leftover_font_allowance(), width
    dialog.deleteLater()


def _swatch(dialog, name):
    """The `(height, width, 3)` picture beside `name` in the combo, or None."""
    combo = dialog.preset_row.combo
    icon = combo.itemIcon(combo.findText(name))
    if icon.isNull():
        return None
    image = icon.pixmap(preset_row.SWATCH_SIZE).toImage()
    return np.array(
        [
            [QColor(image.pixel(x, y)).getRgb()[:3] for x in range(image.width())]
            for y in range(image.height())
        ]
    )


def _column(x):
    """The ramp index the swatch's column `x` shows."""
    return (x * 2 + 1) * 256 // (2 * preset_row.SWATCH_SIZE.width())


def test_a_swatch_shows_the_preset_through_the_core_ramp(qapp, preset_dir):
    _save("Fire", {"gradient": FIRE, "interpolation": "oklab", "steps": "flat"}, preset_dir)
    dialog = _dialog(rgba_doc())
    picture = _swatch(dialog, "Fire")
    width = preset_row.SWATCH_SIZE.width()
    assert picture.shape == (preset_row.SWATCH_SIZE.height(), width, 3)
    ramp = drawn_ramp(FIRE, RampDrawing(interpolation="oklab", steps=4))
    expected = np.array([ramp[_column(x), :3] for x in range(width)])
    assert np.abs(picture - expected[None]).max() == 0
    dialog.deleteLater()


def test_a_swatch_shows_alpha_only_where_the_preset_takes_it(qapp, preset_dir):
    clear = ((0, (255, 0, 0, 0)), (255, (255, 0, 0, 0)))
    _save("Kept", {"gradient": clear}, preset_dir)
    _save("Taken", {"gradient": clear, "alpha": "gradient"}, preset_dir)
    dialog = _dialog(rgba_doc())
    assert (_swatch(dialog, "Kept") == (255, 0, 0)).all()
    assert {tuple(pixel) for pixel in _swatch(dialog, "Taken").reshape(-1, 3)} == {
        (255, 255, 255),
        (204, 204, 204),
    }
    dialog.deleteLater()


def test_a_preset_without_a_gradient_of_its_own_has_no_swatch(qapp, preset_dir):
    _save("Offset", {"offset": 3}, preset_dir)
    _save("Palette", {"gradient": FIRE, "source": "palette"}, preset_dir)
    (preset_dir / OP / "broken.json").write_text("{nope", encoding="utf-8")
    dialog = _dialog(rgba_doc())
    assert _swatch(dialog, "Offset") is None
    assert _swatch(dialog, "Palette") is None
    assert _swatch(dialog, preset_row.CUSTOM) is None
    assert _swatch(dialog, preset_row.FAILED_PREFIX + "broken") is None
    dialog.deleteLater()


def test_gradient_map_per_frame_lists_and_matches_gradient_maps_presets(qapp, preset_dir):
    """A full preset holds every built key, so a filtered schema would sit
    on Custom. Control: remove `presets_from`, so the row reads its own
    empty folder."""
    per_frame = OPERATIONS["frame_gradient_map"]()
    source = OPERATIONS[OP]()
    source.set_option("gradient", FIRE)
    built = {o.name: source.option(o.name) for o in source.options_schema() if o.is_built}
    _save("Fire", built, preset_dir)

    dialog = _dialog(_frames(), operation=per_frame)
    assert [preset.name for preset in dialog.preset_row.presets] == ["Fire"]
    _choose(dialog, "Fire")
    assert dialog.preset_row.combo.currentText() == "Fire"
    dialog.preset_row.sync(dialog.values())
    assert dialog.preset_row.combo.currentText() == "Fire"
    dialog.deleteLater()


def test_saving_from_gradient_map_per_frame_keeps_the_look_not_the_timing(
    qapp, preset_dir, preset_prompts
):
    preset_prompts.name.answer = "Lava"
    operation = OPERATIONS["frame_gradient_map"]()
    operation.set_option("frame_step", 40)
    dialog = _dialog(_frames(), operation=operation)
    assert dialog.preset_row.save_current() is True
    dialog.deleteLater()

    path = preset_dir / OP / "lava.json"
    assert not (preset_dir / "frame_gradient_map").exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["operation"] == OP
    assert not {"cycle", "frame_step"} & set(data["values"])
    assert [p.name for p in preset_store.load_all(preset_dir, OP)[0]] == ["Lava"]


def test_gradient_map_per_frame_imports_into_gradient_maps_folder(
    qapp, tmp_path, preset_dir, preset_prompts
):
    path = tmp_path / "sunrise.ggr"
    path.write_text(GGR, encoding="utf-8")
    preset_prompts.files.answer = [str(path)]
    dialog = _dialog(_frames(), operation=OPERATIONS["frame_gradient_map"]())
    assert dialog.preset_row.import_action.text() == "Import Presets..."
    assert dialog.preset_row.import_files() == 1
    dialog.deleteLater()
    assert [p.name for p in preset_store.load_all(preset_dir, OP)[0]] == ["Sunrise"]
