"""A random seed opens on a fresh value each time its dialog opens.

`IntOption.randomize_on_open` marks a seed; `OperationDialog` draws it once
per construction through `core/options.py`'s `fresh_value`, excluding the
value it opened with. Every draw goes through the dialog module's `_seed_rng`,
replaced here by a scripted fake so each test knows the draw and counts it.
Scripts, macros, presets and the stored options never draw.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialog

from daubed import preset_store
from daubed.core.geometry import Rect
from daubed.core.options import IntOption, fresh_value
from daubed.core.progress import RecordingProgress
from daubed.ops import OPERATIONS, Operation
from daubed.ops.macro import Macro, MacroStep, prepare, replay
from daubed.ops.noise import DEFAULT_INTENSITY
from daubed.scripting import ScriptContext, ScriptEntry, run_script
from daubed.ui import operation_dialog
from daubed.ui.operation_dialog import OperationDialog
from daubed.ui.preset_row import CUSTOM
from tests.ops_fixtures import rgba_doc

#: Written out rather than read from the registry, so a seed gaining or
#: losing the flag turns this red instead of agreeing with itself.
SEEDED = {
    ("smart_fill", "seed"),
    ("noise", "seed"),
    ("clouds", "seed"),
    ("crystallize", "seed"),
    ("pastel", "seed"),
    ("scatter", "seed"),
    ("panel_shift", "seed"),
    ("jitter", "seed"),
    ("dents", "seed"),
    ("frosted_glass", "seed"),
    ("maze", "seed"),
}

#: Each seeded op's stored seed is set here before opening, so a scripted
#: draw below it is shown unshifted by the exclusion.
STORED = 50000


class _ScriptedRng:
    """`randrange` answering queued values in order, recording its arguments."""

    def __init__(self, *values: int) -> None:
        self.queue = list(values)
        self.calls: list = []

    def randrange(self, start: int, stop: int) -> int:
        self.calls.append((start, stop))
        return self.queue.pop(0)


@pytest.fixture
def scripted(monkeypatch):
    def install(*values: int) -> _ScriptedRng:
        rng = _ScriptedRng(*values)
        monkeypatch.setattr(operation_dialog, "_seed_rng", rng)
        return rng

    return install


def _seed_option(operation):
    return next(o for o in operation.options_schema() if o.name == "seed")


def _shown(field) -> int:
    return field.value()


# ----------------------------------------------------------------------
# Which options draw
# ----------------------------------------------------------------------


def test_the_flagged_options_are_exactly_the_eleven_random_seeds():
    """Positive control: drop one op's flag, and the set comparison goes red."""
    flagged = {
        (name, option.name)
        for name, cls in OPERATIONS.items()
        for option in cls().options_schema()
        if getattr(option, "randomize_on_open", False)
    }
    assert flagged == SEEDED
    seedlike = {
        (name, option.name)
        for name, cls in OPERATIONS.items()
        for option in cls().options_schema()
        if isinstance(option, IntOption)
        and "seed" in (option.name.casefold(), option.label.casefold())
    }
    assert seedlike <= flagged
    # A hand-built dialog would bypass the draw, so a future one must be deliberate.
    assert all(not OPERATIONS[name].dialog for name, _option in flagged)


def test_each_seed_tip_says_a_new_one_is_picked_each_opening():
    for name, _option in SEEDED:
        tip = _seed_option(OPERATIONS[name]()).tip
        assert tip.endswith("A new one is picked each time this dialog opens."), name


# ----------------------------------------------------------------------
# fresh_value
# ----------------------------------------------------------------------


class _Fixed:
    """`randrange` answering `value`, recording its arguments."""

    def __init__(self, value: int) -> None:
        self.value = value
        self.calls: list = []

    def randrange(self, start: int, stop: int) -> int:
        self.calls.append((start, stop))
        return self.value


DIGIT = IntOption("seed", "Seed", 0, 9, 1, randomize_on_open=True)


def _outcomes(option, current) -> set:
    """Every result `fresh_value` can give, by answering each draw in turn."""
    probe = _Fixed(option.minimum)
    fresh_value(option, current, probe)
    start, stop = probe.calls[0]
    return {fresh_value(option, current, _Fixed(draw)) for draw in range(start, stop)}


@pytest.mark.parametrize("current", [0, 5, 9], ids=["minimum", "middle", "maximum"])
def test_fresh_value_excludes_the_current_value_and_reaches_every_other(current):
    """Positive control: draw over the whole range with no exclusion branch."""
    assert _outcomes(DIGIT, current) == set(range(10)) - {current}


@pytest.mark.parametrize("current", [-1, 10, 50000, None])
def test_fresh_value_draws_the_whole_range_for_a_current_outside_it(current):
    probe = _Fixed(0)
    fresh_value(DIGIT, current, probe)
    assert probe.calls == [(0, 10)]
    assert _outcomes(DIGIT, current) == set(range(10))


def test_fresh_value_on_a_one_value_range_returns_that_value():
    only = IntOption("seed", "Seed", 7, 7, 7, randomize_on_open=True)
    assert fresh_value(only, 7, _Fixed(7)) == 7


def test_fresh_value_with_a_real_rng_stays_in_bounds_and_off_current():
    rng = random.Random(2026)
    draws = [fresh_value(DIGIT, 4, rng) for _ in range(500)]
    assert set(draws) == set(range(10)) - {4}


# ----------------------------------------------------------------------
# The dialog draws once per opening
# ----------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(name for name, _o in SEEDED))
def test_each_opening_draws_once_and_shows_the_draw(qapp, scripted, name):
    """Positive control: remove the draw in `OperationDialog.__init__`."""
    rng = scripted(1234, 777)
    operation = OPERATIONS[name]()
    operation.set_option("seed", STORED)
    option = _seed_option(operation)

    first = OperationDialog(operation)
    assert rng.calls == [(option.minimum, option.maximum)]
    assert first.values()["seed"] == 1234
    assert _shown(first._resettable["seed"][1]) == 1234

    second = OperationDialog(operation)
    assert len(rng.calls) == 2
    assert second.values()["seed"] == 777
    assert operation.options["seed"] == STORED
    first.deleteLater()
    second.deleteLater()


def test_the_remembered_seed_is_never_the_one_drawn(qapp, scripted):
    """A draw landing on the remembered seed is shifted past it."""
    scripted(STORED)
    operation = OPERATIONS["noise"]()
    operation.set_option("seed", STORED)
    dialog = OperationDialog(operation)
    assert dialog.values()["seed"] == STORED + 1
    dialog.deleteLater()


def test_an_operation_with_no_flagged_option_never_draws(qapp, scripted, preset_dir):
    rng = scripted()
    for name, cls in OPERATIONS.items():
        operation = cls()
        if not operation.options_schema() or operation.dialog or (name, "seed") in SEEDED:
            continue
        OperationDialog(operation).deleteLater()
    assert rng.calls == []


@pytest.mark.parametrize(
    "name, edits",
    [
        ("noise", {"intensity": 80, "saturation": 40}),
        ("crystallize", {"cell_size": 6, "irregularity": 100}),
        ("pastel", {"radius": 6, "grain": 100}),
        ("jitter", {"spacing": 1, "angle": 17}),
        ("dents", {"scale": 15, "strength": 31.7, "roughness": 60}),
        ("frosted_glass", {"radius": 6, "softness": 100}),
        ("maze", {"cell_size": 4, "wall_width": 2}),
    ],
)
def test_previews_and_edits_never_redraw(qapp, scripted, monkeypatch, name, edits):
    """Every preview is built from the drawn seed, through edits and a
    Preview toggle, and the fake is called once."""
    from daubed.core import preview

    built_with: list = []
    real = preview.preview_for

    def spy(operation, values, document, layers=None):
        built_with.append(values["seed"])
        return real(operation, values, document, layers=layers)

    monkeypatch.setattr(preview, "preview_for", spy)
    rng = scripted(1234)
    operation = OPERATIONS[name]()
    operation.set_option("seed", STORED)
    document = rgba_doc(w=16, h=12)
    window = Rect(0, 0, document.size.w, document.size.h)
    specs = []
    dialog = OperationDialog(operation, document, None, preview=specs.append)
    assert dialog.preview_box is not None and dialog.preview_box.isChecked()
    assert len(specs) == 1 and specs[0] is not None
    opening = specs[0].render(window)
    assert not np.array_equal(opening, document.active_layer.pixels)

    for key, value in edits.items():
        dialog._resettable[key][1].setValue(value)
        dialog.preview_box.setChecked(False)
        dialog.preview_box.setChecked(True)

    assert len(rng.calls) == 1
    assert dialog.values()["seed"] == 1234
    # The checkbox's probe, the opening push, two edits and the re-ticks.
    assert len(built_with) >= 5 and set(built_with) == {1234}
    expected = real(operation, dialog.values(), document)
    np.testing.assert_array_equal(specs[-1].render(window), expected.render(window))
    dialog.deleteLater()


def test_a_typed_seed_wins_over_the_draw(qapp, scripted):
    scripted(1234)
    operation = OPERATIONS["clouds"]()
    dialog = OperationDialog(operation)
    dialog._resettable["seed"][1].setValue(31337)
    assert dialog.values()["seed"] == 31337
    dialog.deleteLater()


# ----------------------------------------------------------------------
# Restore Defaults and the reset button return to the draw
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, key, default",
    [("noise", "intensity", DEFAULT_INTENSITY), ("crystallize", "cell_size", 8),
     ("pastel", "radius", 4), ("jitter", "spacing", 4), ("maze", "cell_size", 16),
     ("dents", "scale", 32), ("dents", "strength", 16), ("dents", "roughness", 35),
     ("frosted_glass", "radius", 3), ("frosted_glass", "softness", 35)],
)
def test_restore_defaults_returns_the_seed_to_its_draw_and_the_rest_to_schema(
    qapp, scripted, name, key, default
):
    """Positive control: make `_default_for` return `option.default`."""
    rng = scripted(1234)
    operation = OPERATIONS[name]()
    operation.set_option("seed", STORED)
    dialog = OperationDialog(operation)
    dialog._resettable["seed"][1].setValue(999)
    dialog._resettable[key][1].setValue(default + 7)

    dialog._restore_defaults()

    assert dialog.values()["seed"] == 1234
    assert _shown(dialog._resettable["seed"][1]) == 1234
    assert dialog.values()[key] == default
    assert len(rng.calls) == 1
    dialog.deleteLater()


@pytest.mark.parametrize("name", ["clouds", "jitter", "maze", "dents", "frosted_glass"])
def test_the_seeds_reset_button_returns_to_the_draw_and_names_it(qapp, scripted, name):
    """Positive control: make `_default_for` return `option.default`."""
    scripted(1234)
    operation = OPERATIONS[name]()
    operation.set_option("seed", STORED)
    dialog = OperationDialog(operation)
    button = dialog.reset_buttons["seed"]
    assert button.accessibleName() == "Reset Seed to default (1234)"

    dialog._resettable["seed"][1].setValue(999)
    button.click()

    assert dialog.values()["seed"] == 1234
    assert _shown(dialog._resettable["seed"][1]) == 1234
    dialog.deleteLater()


class _Sectioned(Operation):
    """A flagged seed on a tab of its own, to watch the tab's mark."""

    name = "sectioned_seed_stub"
    title = "Sectioned Seed Stub"
    menu = "effects"
    status_tip = "A stub with a seed on a tab."
    dialog_sections = (("Random", ("seed",)),)

    def options_schema(self):
        return (
            IntOption("amount", "Amount", 0, 10, 5),
            IntOption("seed", "Seed", 0, 99, 1, randomize_on_open=True),
        )

    def apply(self, document, values) -> bool:
        return False


def test_a_drawn_seed_does_not_mark_its_tab(qapp, scripted):
    """Positive control: make `_default_for` return `option.default`."""
    scripted(40)
    dialog = OperationDialog(_Sectioned())
    assert dialog.values()["seed"] == 41
    assert dialog.tabs.tabText(0) == "Random"
    dialog._resettable["seed"][1].setValue(7)
    assert dialog.tabs.tabText(0) == "Random" + operation_dialog.SECTION_MARK
    dialog.deleteLater()


# ----------------------------------------------------------------------
# Presets
# ----------------------------------------------------------------------


def _seeded_stub(register_addon_operation):
    return register_addon_operation(
        name="seeded_stub",
        presets=True,
        options_schema=lambda self: (
            IntOption("amount", "Amount", 0, 10, 5),
            IntOption("seed", "Seed", 0, 99, 1, randomize_on_open=True),
        ),
    )


def _choose(dialog, name):
    combo = dialog.preset_row.combo
    index = combo.findText(name)
    assert index >= 0, [combo.itemText(i) for i in range(combo.count())]
    combo.setCurrentIndex(index)
    combo.activated.emit(index)


def test_a_preset_holding_the_seed_replaces_the_draw_and_one_without_keeps_it(
    qapp, scripted, preset_dir, register_addon_operation
):
    cls = _seeded_stub(register_addon_operation)
    preset_store.save("Fixed", "seeded_stub", {"seed": 42, "amount": 3}, preset_dir)
    preset_store.save("Amount only", "seeded_stub", {"amount": 7}, preset_dir)
    preset_store.save("Remembered", "seeded_stub", {"seed": 50, "amount": 5}, preset_dir)
    rng = scripted(20, 30)
    operation = cls()
    operation.set_option("seed", 50)

    dialog = OperationDialog(operation)
    # The stored values match "Remembered"; the drawn seed does not.
    assert dialog.preset_row.combo.currentText() == CUSTOM
    _choose(dialog, "Fixed")
    assert dialog.values() == {"amount": 3, "seed": 42}
    dialog.deleteLater()

    again = OperationDialog(operation)
    _choose(again, "Amount only")
    assert again.values() == {"amount": 7, "seed": 30}
    assert len(rng.calls) == 2
    again.deleteLater()


@pytest.mark.parametrize("name, edits", [
    ("crystallize", {"cell_size": 5, "irregularity": 100}),
    ("pastel", {"radius": 7, "strength": 80, "grain": 100}),
    ("dents", {"scale": 17, "strength": 19.5, "roughness": 70}),
    ("frosted_glass", {"radius": 6, "softness": 80}),
])
def test_a_seeded_effect_preset_replays_the_saved_preview_after_a_new_opening(
    qapp, scripted, preset_dir, preset_prompts, name, edits,
):
    rng = scripted(1234, 4321)
    specs = []
    rect = Rect(0, 0, 16, 12)
    operation = OPERATIONS[name]()
    values = {**operation.options, **edits, "seed": 1234}
    operation.set_option("seed", STORED)
    original = OperationDialog(
        operation, rgba_doc(w=16, h=12), preview=specs.append
    )
    for key in edits:
        original._resettable[key][1].setValue(values[key])
    assert original.values() == values
    expected = specs[-1].render(rect)
    preset_prompts.name.answer = "Mosaic"
    assert original.preset_row.save_current()
    original.deleteLater()

    reopened = OperationDialog(
        operation, rgba_doc(w=16, h=12), preview=specs.append
    )
    for key in edits:
        reopened._resettable[key][1].setValue(values[key])
    assert reopened.values() == {**values, "seed": 4321}
    assert not np.array_equal(specs[-1].render(rect), expected)
    specs.clear()
    _choose(reopened, "Mosaic")
    assert reopened.values() == values
    assert len(rng.calls) == 2
    (spec,) = specs
    np.testing.assert_array_equal(spec.render(rect), expected)
    reopened.deleteLater()


# ----------------------------------------------------------------------
# Accepting stores and records the seed; cancelling keeps the remembered one
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["noise", "crystallize", "pastel", "maze", "dents", "frosted_glass"]
)
@pytest.mark.parametrize("answer", ["ok", "cancel"])
def test_the_window_stores_and_records_an_accepted_seed_and_cancel_keeps_it(
    window, monkeypatch, scripted, progress_dialog, name, answer
):
    rng = scripted(1234)
    monkeypatch.setattr(
        OperationDialog,
        "exec_",
        lambda self: QDialog.Accepted if answer == "ok" else QDialog.Rejected,
    )
    w, h = (29, 23) if name == "maze" else (16, 12)
    document = rgba_doc(w=w, h=h)
    original = document.layers[0].pixels.copy()
    window._document = document
    operation = window._operation(name)
    operation.set_option("seed", STORED)
    if name == "maze":
        operation.set_option("cell_size", 6)
    window.start_macro_recording()

    window.run_operation(name)

    steps = window.macro_recorder.steps
    if answer == "cancel":
        assert progress_dialog.opened == []
        assert operation.options["seed"] == STORED
        assert steps == ()
        assert not document.history.can_undo
        np.testing.assert_array_equal(document.layers[0].pixels, original)
        return
    assert operation.options["seed"] == 1234
    assert [step.values["seed"] for step in steps] == [1234]
    applied = document.layers[0].pixels.copy()
    assert not np.array_equal(applied, original)
    (item,) = document.history.undo_items()
    assert item.provenance.step == steps[0]
    if name == "crystallize":
        assert progress_dialog.opened == [(window, "Crystallize...")]
        assert steps[0].values == {"cell_size": 8, "irregularity": 75, "seed": 1234}
    elif name == "pastel":
        assert progress_dialog.opened == [(window, "Pastel...")]
        assert steps[0].values == {"radius": 4, "strength": 75, "grain": 50, "seed": 1234}

    # Replayed onto a fresh copy, the recorded macro gives the same pixels.
    assert document.history.undo(document)
    np.testing.assert_array_equal(document.layers[0].pixels, original)
    assert document.history.redo(document)
    np.testing.assert_array_equal(document.layers[0].pixels, applied)
    assert document.history.undo_items()[0].provenance.step == steps[0]

    fresh = rgba_doc(w=w, h=h)
    outcome = replay(Macro(name="m", title="M", steps=steps), fresh)
    assert outcome.applied == 1
    np.testing.assert_array_equal(fresh.layers[0].pixels, applied)
    assert len(rng.calls) == 1


def test_jitter_dialog_keeps_angle_and_replays_captured_melt(window, scripted, monkeypatch,
                                                          preset_dir, progress_dialog):
    values = {"mode": "melt", "angle": 180, "amount": 8, "spacing": 3, "seed": 17}
    preset_store.save("Flow", "jitter", values, preset_dir)
    rng = scripted(1234)
    document = window._document = rgba_doc(w=29, h=23)
    operation = window._operation("jitter")
    operation.set_option("seed", STORED)
    omitted = Macro("default", "Default", (MacroStep("jitter", {"mode": "melt"}),))
    default_result = rgba_doc(w=29, h=23)
    assert replay(omitted, default_result).applied == 1

    def accept(dialog):
        angle = dialog._resettable["angle"][1]
        assert angle.isEnabled() and "Only affects Melt" in angle.toolTip()
        angle.setValue(31)
        mode = dialog._resettable["mode"][1]
        mode.setCurrentIndex(mode.findData("melt"))
        assert dialog.values()["mode"] == "melt"
        assert angle.value() == 31 and dialog.values()["seed"] == 1234
        _choose(dialog, "Flow")
        assert all(dialog.values()[key] == value for key, value in values.items())
        return QDialog.Accepted

    monkeypatch.setattr(OperationDialog, "exec_", accept)
    window.start_macro_recording()
    window.run_operation("jitter")
    (step,) = window.macro_recorder.steps
    assert all(step.values[key] == value for key, value in values.items())
    assert operation.options["seed"] == 17
    fresh = rgba_doc(w=29, h=23)
    assert replay(Macro("recorded", "Recorded", (step,)), fresh).applied == 1
    np.testing.assert_array_equal(fresh.active_layer.pixels, document.active_layer.pixels)
    assert not np.array_equal(fresh.active_layer.pixels, default_result.active_layer.pixels)

    fresh = rgba_doc(w=29, h=23)
    assert replay(omitted, fresh).applied == 1
    np.testing.assert_array_equal(fresh.active_layer.pixels, default_result.active_layer.pixels)
    assert len(rng.calls) == 1


# ----------------------------------------------------------------------
# Scripts and macros never draw
# ----------------------------------------------------------------------


def test_a_script_seed_is_deterministic_and_never_draws(scripted):
    rng = scripted()
    results = []
    for _ in range(2):
        document = rgba_doc(w=16, h=12)
        ctx = ScriptContext([document], document)
        outcome = run_script(
            ScriptEntry("t", "T", Path("t.py")), b'daub.run_operation("noise", seed=7)\n', ctx
        )
        assert outcome.ok, outcome.detail
        results.append(document.layers[0].pixels.copy())
    np.testing.assert_array_equal(results[0], results[1])
    assert rng.calls == []


@pytest.mark.parametrize("name", sorted(name for name, _o in SEEDED))
def test_a_macro_step_with_no_seed_resolves_to_the_schema_default(scripted, name):
    rng = scripted()
    prepared, _index, reason = prepare(
        Macro(name="m", title="M", steps=(MacroStep(operation=name, values={}),)), OPERATIONS
    )
    assert prepared is not None, reason
    operation, values = prepared[0]
    assert values["seed"] == _seed_option(operation).default == 1
    assert operation.options["seed"] == 1
    assert rng.calls == []


@pytest.mark.parametrize("name, defaults", [
    ("dents", {"edge": "clamp", "sampling": "nearest", "scale": 32,
               "strength": 16, "roughness": 35, "seed": 1}),
    ("frosted_glass", {"edge": "clamp", "radius": 3, "softness": 35, "seed": 1}),
])
def test_headless_distort_uses_defaults_not_the_remembered_seed(scripted, name, defaults):
    rng = scripted()
    operation = OPERATIONS[name]()
    assert operation.options == defaults
    operation.set_option("seed", STORED)
    omitted, explicit, remembered = (rgba_doc(w=29, h=23) for _ in range(3))

    assert operation.apply(omitted, {}, progress=RecordingProgress())
    assert operation.apply(explicit, defaults, progress=RecordingProgress())
    assert operation.apply(remembered, operation.options, progress=RecordingProgress())

    np.testing.assert_array_equal(omitted.active_layer.pixels, explicit.active_layer.pixels)
    assert not np.array_equal(omitted.active_layer.pixels, remembered.active_layer.pixels)
    assert operation.options["seed"] == STORED
    assert rng.calls == []
