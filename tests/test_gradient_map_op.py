"""The Gradient Map operation: palette-space editing on indexed documents,
the palette-range source and its refusal on truecolour, and the values the
dialog shows."""

from __future__ import annotations

import json

import numpy as np
import pytest

from daubed.core.geometry import Rect
from daubed.core.gradient_map import (
    INTERP_LINEAR,
    INTERP_OKLAB,
    Placement,
    RampDrawing,
    build_ramp,
    build_ramp_rgba,
    gradient_lookup,
    luma_index,
    ramp_transform,
)
from daubed.core.preview import WindowPreview, preview_for
from daubed.core.selection import Selection
from daubed.ops.gradient_map import (
    ALPHA_CHANNEL_ON_INDEXED_REASON,
    DITHER_ON_INDEXED_REASON,
    GRADIENT_ALPHA_ON_INDEXED_REASON,
    PALETTE_ON_TRUECOLOUR_REASON,
    GradientMapOperation,
)
from daubed.ops.macro import FORMAT, Macro, replay
from daubed.ops.palette_space import apply_rgb_transform, unchanged
from daubed.ops.rgba_space import apply_rgba_transform
from tests.ops_fixtures import half_feathered_selection, indexed_doc, rgba_doc
from tests.test_gradient_map import (
    legacy_build_ramp,
    v1_build_ramp_rgba,
    v1_gradient_rgb_transform,
    v1_gradient_rgba_transform,
)

WARM = ((0, (40, 0, 0)), (255, (255, 220, 120)))


def test_table_and_ramp_are_the_ramp_these_values_describe():
    stops = ((0, (40, 0, 0, 30)), (200.5, (255, 220, 120)), (255, (0, 0, 90, 200)))
    values = {"gradient": stops, "reverse": True, "interpolation": INTERP_LINEAR}
    operation = GradientMapOperation()
    table = operation.table(values, rgba_doc())
    expected = build_ramp_rgba(stops, reverse=True, interpolation=INTERP_LINEAR)
    assert np.array_equal(table, expected)
    assert np.array_equal(operation.ramp(values, rgba_doc()), expected[:, :3])


def test_lookup_is_the_position_chain_these_values_describe():
    stops = ((0, (40, 0, 0)), (200.5, (255, 220, 120)), (255, (0, 0, 90)))
    values = {"gradient": stops, "black": 20, "repeat": 3, "steps": "dither", "step_count": 5}
    expected = gradient_lookup(
        stops, placement=Placement(black=20, repeat=3), steps="dither", step_count=5
    )
    lookup = GradientMapOperation().lookup(values, rgba_doc())
    for part in ("lower", "upper", "level"):
        assert np.array_equal(getattr(lookup, part), getattr(expected, part)), part


def test_indexed_edits_the_palette_and_leaves_indices_and_trns_alone():
    document = indexed_doc()
    pixels = document.layers[0].pixels.copy()
    entries = document.palette.entries.copy()
    trns_length = document.palette.trns_length

    assert GradientMapOperation().apply(document, {"gradient": WARM})

    assert np.array_equal(document.layers[0].pixels, pixels)
    assert document.palette.trns_length == trns_length
    assert np.array_equal(document.palette.entries[:, 3], entries[:, 3])
    expected = build_ramp(WARM)[luma_index(entries[:, :3])]
    assert np.array_equal(document.palette.entries[:, :3], expected)


def test_truecolour_edits_pixels_and_keeps_alpha():
    document = rgba_doc()
    before = document.layers[0].pixels.copy()
    assert GradientMapOperation().apply(document, {"gradient": WARM})
    after = document.layers[0].pixels
    assert np.array_equal(after[:, :, 3], before[:, :, 3])
    assert np.array_equal(after[:, :, :3], build_ramp(WARM)[luma_index(before[:, :, :3])])


def test_indexed_with_a_selection_is_greyed():
    document = indexed_doc()
    document.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    assert not GradientMapOperation().availability(document).enabled


def test_the_palette_source_is_refused_on_truecolour_with_a_reason():
    operation = GradientMapOperation()
    state = operation.option_state("source", rgba_doc())
    assert state.enabled
    assert dict(state.disabled_choices) == {"palette": PALETTE_ON_TRUECOLOUR_REASON}
    assert operation.option_state("source", indexed_doc()).disabled_choices == ()


def test_a_stored_palette_source_is_coerced_on_truecolour():
    operation = GradientMapOperation()
    operation.set_option("source", "palette")
    document = rgba_doc()
    assert operation.option_state("source", document).value == "stops"
    gradient = operation.option_state("gradient", document)
    assert gradient.enabled
    assert not operation.option_state("first", document).enabled

    stored, plain = rgba_doc(), rgba_doc()
    operation.apply(stored, {"source": "palette", "gradient": WARM})
    operation.apply(plain, {"source": "stops", "gradient": WARM})
    assert np.array_equal(stored.layers[0].pixels, plain.layers[0].pixels)


def test_the_gradient_stays_live_while_the_palette_source_is_used():
    operation = GradientMapOperation()
    document = indexed_doc()
    state = operation.option_state_at("gradient", {"source": "palette", "gradient": WARM}, document)
    assert (state.enabled, state.value, state.reason) == (True, WARM, "")
    assert operation.option_state_at("first", {"source": "palette"}, document).enabled


def test_the_range_stays_live_with_the_stops_source_on_indexed_only():
    operation = GradientMapOperation()
    state = operation.option_state("last", indexed_doc())
    assert (state.enabled, state.value, state.reason) == (True, 7, "")
    for name in ("first", "last"):
        state = operation.option_state_at(name, {name: 3}, rgba_doc())
        assert (state.enabled, state.value, state.reason) == (
            False, 3, PALETTE_ON_TRUECOLOUR_REASON
        )


def test_the_default_range_is_clamped_to_a_short_palette():
    """The default last entry is 255; the fixture palette has eight."""
    operation = GradientMapOperation()
    document = indexed_doc()
    values = {"source": "palette"}
    assert operation.option_state_at("first", values, document).value == 0
    assert operation.option_state_at("last", values, document).value == 7
    assert operation.option_state("last", document).value == 7
    assert operation.apply(document, values)


def test_the_palette_range_maps_onto_its_own_entries():
    document = indexed_doc()
    entries = document.palette.entries.copy()
    operation = GradientMapOperation()
    operation.apply(document, {"source": "palette", "first": 5, "last": 7})
    # The darkest entry (index 4, black) maps to entry 5's colour.
    assert tuple(document.palette.entries[4, :3]) == tuple(entries[5, :3])


def test_the_dialog_shows_the_live_clamped_range_under_both_sources(qapp):
    from daubed.ui.operation_dialog import OperationDialog
    from daubed.ui.option_fields import OptionComboBox, OptionSpinBox

    dialog = OperationDialog(GradientMapOperation(), indexed_doc())
    source = dialog._resettable["source"][1]
    assert isinstance(source, OptionComboBox)
    last = dialog._resettable["last"][1]
    assert isinstance(last, OptionSpinBox)
    assert last.isEnabled()
    assert last.value() == 7
    source.setCurrentIndex(source.findData("palette"))
    assert last.isEnabled()
    assert last.value() == 7
    dialog.deleteLater()


@pytest.mark.parametrize("values", [{}, {"source": "palette", "first": 3, "last": 4}])
def test_restore_defaults_keeps_the_displayed_palette_range_clamped(qapp, values):
    from PyQt5.QtWidgets import QDialogButtonBox

    from daubed.ui.operation_dialog import OperationDialog

    operation = GradientMapOperation()
    for name, value in values.items():
        operation.set_option(name, value)
    dialog = OperationDialog(operation, indexed_doc())
    try:
        buttons = dialog.findChild(QDialogButtonBox)
        buttons.button(QDialogButtonBox.RestoreDefaults).click()
        assert dialog.values()["last"] == 255
        source = dialog._resettable["source"][1]
        for mode in ("stops", "palette", "stops"):
            source.setCurrentIndex(source.findData(mode))
            assert dialog._resettable["first"][1].value() == 0
            last = dialog._resettable["last"][1]
            assert last.isEnabled()
            assert last.value() == 7
    finally:
        dialog.deleteLater()


OLD_STOPS = [[0, [40, 0, 0]], [90, [200, 40, 0]], [90, [10, 80, 200]], [255, [255, 220, 120]]]


def _old_macro():
    """A macro as one recorded before Map by, Offset, Wrap, Blend stops in
    and Alpha existed: its step names only the original five keys."""
    values = {"source": "stops", "gradient": OLD_STOPS, "first": 0, "last": 255, "reverse": True}
    data = {
        "format": FORMAT,
        "version": 1,
        "title": "Old",
        "steps": [{"operation": "gradient_map", "values": values}],
    }
    return Macro.from_json_ready(json.loads(json.dumps(data)), "old")


@pytest.mark.parametrize("make", [rgba_doc, indexed_doc], ids=["truecolour", "indexed"])
def test_an_old_macro_replays_exactly_as_it_did(make):
    """The positive control for every new option's default: the old step
    replays to the legacy ramp applied the old way, byte for byte. Reddens if
    any new default moves, e.g. Blend stops in defaulting to Linear light."""
    document, expected = make(), make()
    outcome = replay(_old_macro(), document)
    assert outcome.applied == 1, outcome
    ramp = legacy_build_ramp(OLD_STOPS, reverse=True)
    apply_rgb_transform(expected, ramp_transform(ramp), description="old")
    assert np.array_equal(document.layers[0].pixels, expected.layers[0].pixels)
    if make is indexed_doc:
        assert np.array_equal(document.palette.entries, expected.palette.entries)


#: The schema as it stood before Smooth, Steps, the input range, Repeat,
#: Mirror and Mix; every later option is appended after these.
TEN_KEYS = (
    "channel",
    "source",
    "gradient",
    "first",
    "last",
    "reverse",
    "interpolation",
    "offset",
    "wrap",
    "alpha",
)
TEN_KEY_STEPS = {
    "colour_path": {
        "channel": "hue",
        "source": "stops",
        "gradient": [
            [0, [40, 0, 0]],
            [90.5, [200, 40, 0]],
            [90.5, [10, 80, 200]],
            [255, [9, 9, 9]],
        ],
        "first": 0,
        "last": 255,
        "reverse": True,
        "interpolation": "linear",
        "offset": -40,
        "wrap": True,
        "alpha": "keep",
    },
    "alpha_path": {
        "channel": "value",
        "source": "stops",
        "gradient": [[0, [255, 0, 0, 0]], [100.5, [0, 200, 40, 128]], [255, [0, 0, 255]]],
        "first": 0,
        "last": 255,
        "reverse": False,
        "interpolation": "srgb",
        "offset": 9,
        "wrap": False,
        "alpha": "gradient",
    },
}


def _v1_apply(document, values) -> None:
    """The step as it ran before the later options: v1's ramp and transforms,
    with alpha taken only on truecolour (indexed coerced it to Keep)."""
    table = v1_build_ramp_rgba(values["gradient"], values["reverse"], values["interpolation"])
    place = (values["channel"], values["offset"], values["wrap"])
    if document.palette is None and values["alpha"] != "keep":
        transform = v1_gradient_rgba_transform(table, *place, keep_alpha=False)
        apply_rgba_transform(document, transform, description="v1")
    else:
        apply_rgb_transform(document, v1_gradient_rgb_transform(table, *place), description="v1")


@pytest.mark.parametrize("step", list(TEN_KEY_STEPS))
@pytest.mark.parametrize("make", [rgba_doc, indexed_doc], ids=["truecolour", "indexed"])
def test_a_ten_key_macro_replays_as_the_v1_transforms_did(make, step):
    """Positive control for every option appended after the first ten:
    reddens if any of their defaults moves, e.g. Repeat defaulting to 2."""
    names = [option.name for option in GradientMapOperation().options_schema()]
    assert tuple(names[: len(TEN_KEYS)]) == TEN_KEYS
    values = TEN_KEY_STEPS[step]
    assert tuple(values) == TEN_KEYS
    data = {
        "format": FORMAT,
        "version": 1,
        "title": "Ten",
        "steps": [{"operation": "gradient_map", "values": values}],
    }
    document, expected = make(), make()
    outcome = replay(Macro.from_json_ready(json.loads(json.dumps(data)), "ten"), document)
    assert outcome.applied == 1, outcome
    _v1_apply(expected, values)
    assert np.array_equal(document.layers[0].pixels, expected.layers[0].pixels)
    if make is indexed_doc:
        assert np.array_equal(document.palette.entries, expected.palette.entries)


def test_indexed_refuses_alpha_choices_and_runs_them_as_keep_and_luma():
    """The fixture's transparent index is 4, so index 0 is not silently right."""
    operation = GradientMapOperation()
    document = indexed_doc()
    assert document.palette.transparent_index == 4
    channel = operation.option_state_at("channel", {"channel": "alpha"}, document)
    assert channel.value == "luma"
    assert dict(channel.disabled_choices) == {"alpha": ALPHA_CHANNEL_ON_INDEXED_REASON}
    alpha = operation.option_state_at("alpha", {"alpha": "gradient"}, document)
    assert alpha.value == "keep"
    assert dict(alpha.disabled_choices) == {
        "gradient": GRADIENT_ALPHA_ON_INDEXED_REASON,
        "multiply": GRADIENT_ALPHA_ON_INDEXED_REASON,
    }
    assert operation.option_state_at("alpha", {}, rgba_doc()).disabled_choices == ()

    by_alpha, by_luma = indexed_doc(), indexed_doc()
    operation.apply(by_alpha, {"channel": "alpha", "gradient": WARM})
    operation.apply(by_luma, {"channel": "luma", "gradient": WARM})
    assert np.array_equal(by_alpha.palette.entries, by_luma.palette.entries)


def test_indexed_hue_offset_with_gradient_alpha_keeps_indices_and_palette_alpha():
    document = indexed_doc()
    pixels = document.layers[0].pixels.copy()
    entries = document.palette.entries.copy()
    trns_length = document.palette.trns_length
    values = {
        "channel": "hue",
        "offset": 40,
        "alpha": "gradient",
        "gradient": ((0, (255, 0, 0, 0)), (255, (0, 0, 255, 100))),
    }
    assert GradientMapOperation().apply(document, values)
    assert np.array_equal(document.layers[0].pixels, pixels)
    assert document.palette.trns_length == trns_length
    assert np.array_equal(document.palette.entries[:, 3], entries[:, 3])
    assert not np.array_equal(document.palette.entries[:, :3], entries[:, :3])


def test_wrap_stays_live_showing_its_stored_value_at_offset_zero():
    operation = GradientMapOperation()
    state = operation.option_state_at("wrap", {"wrap": False}, rgba_doc())
    assert (state.enabled, state.value, state.reason) == (True, False, "")
    assert operation.option_state_at("wrap", {"offset": -3}, rgba_doc()).enabled


def test_gradient_alpha_replaces_alpha_and_keep_leaves_it():
    stops = ((0, (0, 0, 0, 200)), (255, (255, 255, 255, 200)))
    document = rgba_doc()
    document.layers[0].pixels[0, 0, 3] = 0
    assert GradientMapOperation().apply(document, {"alpha": "gradient", "gradient": stops})
    assert np.all(document.layers[0].pixels[:, :, 3] == 200)

    document = rgba_doc()
    before = document.layers[0].pixels.copy()
    assert GradientMapOperation().apply(document, {"alpha": "keep", "gradient": stops})
    assert np.array_equal(document.layers[0].pixels[:, :, 3], before[:, :, 3])


def test_map_by_alpha_follows_alpha():
    document = rgba_doc()
    before = document.layers[0].pixels.copy()
    assert GradientMapOperation().apply(document, {"channel": "alpha"})
    after = document.layers[0].pixels
    assert np.array_equal(after[:, :, 0], before[:, :, 3])
    assert np.array_equal(after[:, :, 3], before[:, :, 3])


@pytest.mark.parametrize(
    "values, window",
    [
        ({}, False),
        ({"channel": "hue", "offset": 9, "interpolation": "linear"}, False),
        ({"alpha": "gradient"}, True),
        ({"channel": "alpha"}, True),
        ({"steps": "dither"}, True),
        ({"alpha": "multiply"}, True),
        ({"mix": 0}, False),
        ({"mix": 0, "steps": "dither", "alpha": "multiply"}, False),
    ],
)
def test_exactly_one_preview_hook_answers(values, window):
    operation = GradientMapOperation()
    for document, on_window in ((rgba_doc(), window), (indexed_doc(), False)):
        has_window = operation.preview_window(values, document) is not None
        transform = operation.preview_transform(values, document)
        assert (has_window, transform is not None) == (on_window, not on_window), (
            values,
            document.kind,
        )
        assert (transform is unchanged) == (values.get("mix") == 0)


@pytest.mark.parametrize(
    "operation, values",
    [
        ("gradient_map", {"channel": "chroma"}),
        ("gradient_map", {"interpolation": "cielab"}),
        ("gradient_map", {"alpha": "screen"}),
        ("gradient_map", {"steps": "diffusion"}),
        ("gradient_map", {"gradient": [[0, [0, 0, 0], 0.99], [255, [255, 255, 255]]]}),
        ("metallize", {"gradient": [[0, [0, 0, 0, 10]], [255, [255, 255, 255]]]}),
        ("metallize", {"gradient": [[0, [0, 0, 0], 0.3], [255, [255, 255, 255]]]}),
    ],
)
def test_a_malformed_new_value_is_refused_before_any_step_runs(operation, values):
    data = {
        "format": FORMAT,
        "version": 1,
        "title": "Bad",
        "steps": [
            {"operation": "invert", "values": {}},
            {"operation": operation, "values": values},
        ],
    }
    document = rgba_doc()
    before = document.layers[0].pixels.copy()
    outcome = replay(Macro.from_json_ready(data, "bad"), document)
    assert outcome.refused_at == 1, outcome
    assert np.array_equal(document.layers[0].pixels, before)


@pytest.mark.parametrize(
    "values",
    [
        {
            "alpha": "gradient",
            "channel": "hue",
            "offset": -40,
            "gradient": ((0, (255, 0, 0, 0)), (100.5, (0, 200, 40, 128)), (255, (0, 0, 255))),
        },
        {"channel": "alpha", "gradient": ((0, (20, 0, 60)), (255, (255, 230, 90)))},
        {
            "steps": "dither",
            "step_count": 4,
            "mix": 60,
            "gradient": ((0, (20, 0, 60)), (255, (255, 230, 90))),
        },
        {
            "alpha": "multiply",
            "channel": "value",
            "repeat": 2,
            "gradient": ((0, (255, 0, 0, 0)), (100.5, (0, 200, 40, 128)), (255, (0, 0, 255))),
        },
    ],
    ids=["gradient_alpha", "by_alpha", "dithered", "multiply"],
)
def test_a_feathered_window_preview_equals_the_commit(values):
    """The hand-rolled preview harness has no feathered selection."""
    selection = half_feathered_selection(Rect(1, 1, 8, 6))
    previewed, applied = rgba_doc(w=12, h=9), rgba_doc(w=12, h=9)
    previewed.selection = selection
    applied.selection = selection
    spec = preview_for(GradientMapOperation(), values, previewed)
    assert isinstance(spec, WindowPreview)
    rendered = spec.render(previewed.rect)
    assert GradientMapOperation().apply(applied, values)
    assert np.array_equal(rendered, applied.layers[0].pixels)


def test_a_preview_builds_from_no_values_at_all():
    operation = GradientMapOperation()
    for document in (indexed_doc(), rgba_doc()):
        transform = operation.preview_transform({}, document)
        # Black to white by default, so a colour becomes its own grey.
        sample = np.array([[255, 0, 0], [0, 0, 255]], dtype=np.uint8)
        assert transform(sample).tolist() == [[76, 76, 76], [29, 29, 29]]


TRANSLUCENT = ((0, (255, 0, 0, 0)), (128, (0, 200, 40, 128)), (255, (0, 0, 255)))


def test_indexed_refuses_multiply_and_dither_and_runs_them_as_keep_and_flat():
    operation = GradientMapOperation()
    document = indexed_doc()
    steps = operation.option_state_at("steps", {"steps": "dither"}, document)
    assert steps.value == "flat"
    assert dict(steps.disabled_choices) == {"dither": DITHER_ON_INDEXED_REASON}
    assert operation.option_state_at("steps", {}, rgba_doc()).disabled_choices == ()
    alpha = operation.option_state_at("alpha", {"alpha": "multiply"}, document)
    assert alpha.value == "keep"

    stored, plain = indexed_doc(), indexed_doc()
    base = {"gradient": WARM, "step_count": 5}
    assert operation.apply(stored, {**base, "steps": "dither", "alpha": "multiply"})
    assert operation.apply(plain, {**base, "steps": "flat", "alpha": "keep"})
    assert np.array_equal(stored.palette.entries, plain.palette.entries)


def test_indexed_new_options_keep_indices_trns_and_palette_alpha():
    """The fixture's transparent index is 4, so index 0 is not silently right."""
    document = indexed_doc()
    pixels = document.layers[0].pixels.copy()
    entries = document.palette.entries.copy()
    trns_length = document.palette.trns_length
    values = {
        "interpolation": INTERP_OKLAB,
        "steps": "flat",
        "step_count": 5,
        "repeat": 3,
        "mix": 40,
        "gradient": TRANSLUCENT,
    }
    assert GradientMapOperation().apply(document, values)
    assert np.array_equal(document.layers[0].pixels, pixels)
    assert document.palette.trns_length == trns_length
    assert np.array_equal(document.palette.entries[:, 3], entries[:, 3])
    assert not np.array_equal(document.palette.entries[:, :3], entries[:, :3])


@pytest.mark.parametrize(
    "name, unused, used, stored",
    [
        ("step_count", {}, {"steps": "flat"}, 9),
        ("mirror", {"repeat": 1}, {"repeat": 2}, True),
        (
            "smooth",
            {"smooth": True, "interpolation": "hsv_short"},
            {"smooth": True, "interpolation": INTERP_OKLAB},
            True,
        ),
        (
            "smooth",
            {"smooth": True, "gradient": TRANSLUCENT},
            {"smooth": True},
            True,
        ),
    ],
    ids=["step_count", "mirror", "smooth_hue", "smooth_alpha"],
)
def test_an_unused_option_stays_live_showing_its_stored_value(name, unused, used, stored):
    operation = GradientMapOperation()
    for document in (rgba_doc(), indexed_doc()):
        for values in (unused, used):
            state = operation.option_state_at(name, {**values, name: stored}, document)
            assert (state.enabled, state.value, state.reason) == (True, stored, "")


def test_step_count_follows_the_effective_steps_and_smooth_a_palette_range():
    """An indexed image's dither runs as flat bands, which use a count; a
    palette range's stops are opaque whatever the stored gradient holds."""
    operation = GradientMapOperation()
    document = indexed_doc()
    assert operation.option_state_at("step_count", {"steps": "dither"}, document).enabled
    values = {"smooth": True, "source": "palette", "gradient": TRANSLUCENT}
    assert operation.option_state_at("smooth", values, document).enabled


@pytest.mark.parametrize(
    "values",
    [{"interpolation": "hsv_long"}, {"gradient": TRANSLUCENT}],
    ids=["hue", "translucent"],
)
def test_a_stored_smooth_runs_as_off_where_it_cannot_run(values):
    smoothed, plain = rgba_doc(), rgba_doc()
    assert GradientMapOperation().apply(smoothed, {**values, "smooth": True})
    assert GradientMapOperation().apply(plain, {**values, "smooth": False})
    assert np.array_equal(smoothed.layers[0].pixels, plain.layers[0].pixels)


def test_smooth_stays_live_in_the_dialog_showing_its_stored_tick(qapp):
    from daubed.ui.operation_dialog import OperationDialog

    operation = GradientMapOperation()
    operation.set_option("smooth", True)
    dialog = OperationDialog(operation, rgba_doc())
    smooth = dialog._resettable["smooth"][1]
    blending = dialog._resettable["interpolation"][1]
    assert smooth.isEnabled() and smooth.isChecked()
    blending.setCurrentIndex(blending.findData("hsv_short"))
    assert smooth.isEnabled() and smooth.isChecked()
    # Its own tip from open, the same two ways a greyed field carries its reason.
    from daubed.ui.dialog_help import option_tooltip

    smooth_tip = dialog._resettable["smooth"][0].tip
    assert smooth.toolTip() == option_tooltip(smooth_tip) and smooth.statusTip() == smooth_tip
    assert dialog.values()["smooth"] is True
    blending.setCurrentIndex(blending.findData("srgb"))
    stops = dialog._resettable["gradient"][1]
    stops.show_value(TRANSLUCENT)
    stops.gradient_changed.emit(TRANSLUCENT)
    assert smooth.isEnabled() and smooth.isChecked()
    assert dialog.tabs.tabText(0) == "Blend *"
    smooth.setChecked(False)
    assert dialog.values()["smooth"] is False
    assert dialog.tabs.tabText(0) == "Blend"
    smooth.setChecked(True)
    blending.setCurrentIndex(blending.findData(INTERP_OKLAB))
    assert smooth.isEnabled() and smooth.isChecked()
    dialog.deleteLater()


@pytest.mark.parametrize("make", [rgba_doc, indexed_doc], ids=["truecolour", "indexed"])
def test_mix_zero_changes_nothing_and_records_nothing(make):
    for values in (
        {"mix": 0, "gradient": WARM},
        {"mix": 0, "steps": "dither", "alpha": "multiply"},
    ):
        document = make()
        pixels = document.layers[0].pixels.copy()
        entries = None if document.palette is None else document.palette.entries.copy()
        assert not GradientMapOperation().apply(document, values)
        assert np.array_equal(document.layers[0].pixels, pixels)
        if entries is not None:
            assert np.array_equal(document.palette.entries, entries)
        assert document.history.undo_items() == ()


def test_a_midpoint_reaches_the_ramp():
    operation = GradientMapOperation()
    moved = ((0, (0, 0, 0), 0.25), (255, (255, 255, 255)))
    table = operation.table({"gradient": moved}, rgba_doc())
    assert np.array_equal(table, build_ramp_rgba(moved))
    assert not np.array_equal(table, build_ramp_rgba(((0, (0, 0, 0)), (255, (255, 255, 255)))))


def test_the_stops_drawing_follows_the_effective_values():
    """Dithered draws flat; Multiply shows alpha, except on indexed, where it
    runs as Keep; a coerced Smooth draws straight."""
    operation = GradientMapOperation()
    values = {
        "interpolation": INTERP_OKLAB,
        "steps": "dither",
        "step_count": 6,
        "alpha": "multiply",
        "smooth": True,
        "gradient": TRANSLUCENT,
    }
    assert operation.stops_drawing("gradient", values, rgba_doc()) == RampDrawing(
        interpolation=INTERP_OKLAB, smooth=False, steps=6, show_alpha=True
    )
    on_indexed = operation.stops_drawing("gradient", values, indexed_doc())
    assert (on_indexed.steps, on_indexed.show_alpha) == (6, False)
    assert operation.stops_drawing("gradient", {}, rgba_doc()) == RampDrawing()
    assert operation.stops_drawing("gradient", {"smooth": True}, None).smooth
    assert operation.stops_drawing("first", values, rgba_doc()) is None


# ----------------------------------------------------------------------
# The stops editor's palette source and landing histogram
# ----------------------------------------------------------------------


def test_the_palette_source_is_the_effective_range_and_greyed_on_truecolour():
    """Named by the range it copies, held to the palette's last entry as the
    operation runs it; on truecolour no stops and the source's own reason."""
    from daubed.core.gradient_map import palette_ramp_stops
    from daubed.ops.gradient_map import PALETTE_SOURCE_LABEL

    operation = GradientMapOperation()
    document = indexed_doc()
    (source,) = operation.stops_sources("gradient", {"first": 1, "last": 6}, document)
    assert source.label == "Stops from Palette Entries 1 to 6"
    assert source.stops == palette_ramp_stops(document.palette, 1, 6)
    top = len(document.palette) - 1
    (held,) = operation.stops_sources("gradient", {"first": 6, "last": 255}, document)
    assert held.label == f"Stops from Palette Entries 6 to {top}"
    assert held.stops == palette_ramp_stops(document.palette, 6, top)
    (refused,) = operation.stops_sources("gradient", {}, rgba_doc())
    assert (refused.label, refused.stops) == (PALETTE_SOURCE_LABEL, None)
    assert refused.reason == PALETTE_ON_TRUECOLOUR_REASON
    assert operation.stops_sources("first", {}, document) == ()
    assert operation.stops_sources("gradient", {}, None) == ()


def _landing_by_hand(pixels, channel, mask=None) -> np.ndarray:
    """Each visible pixel's position through `channel_position` one at a
    time, inside `mask` when given."""
    from daubed.core.gradient_map import channel_position

    out = np.zeros(256, dtype=np.int64)
    for (y, x), alpha in np.ndenumerate(pixels[..., 3]):
        if alpha and (mask is None or mask[y, x]):
            out[int(channel_position(pixels[y, x][None], channel)[0])] += 1
    return out


def _luma_rounding_fixture() -> np.ndarray:
    """Random pixels, plus colours whose luma lands on an exact half, where
    `tone_histograms`' `floor(x + 0.5)` and Greyscale's `np.round`
    disagree. A few are transparent, which the count leaves out."""
    rng = np.random.default_rng(41)
    pixels = rng.integers(0, 256, size=(7, 9, 4), dtype=np.uint8)
    pixels[..., 3] = rng.choice([0, 255], size=(7, 9), p=[0.2, 0.8])
    ties = np.array([(0, 22, 49), (0, 84, 28), (0, 132, 44), (1, 13, 5)], dtype=np.uint8)
    pixels[0, : len(ties), :3] = ties
    pixels[0, : len(ties), 3] = 255
    return pixels


def test_the_luma_landing_counts_through_channel_position_not_the_tone_rounding():
    """Positive control: reddens if the count rounds luma as the tone
    histogram's luma row does, since the fixture holds colours where that
    rounding puts them one level up."""
    from daubed.core.palette_ops import luma_values

    pixels = _luma_rounding_fixture()
    ties = pixels[0, :4, :3]
    tone_rounding = np.floor(luma_values(ties) + 0.5)
    assert (tone_rounding != luma_index(ties)).all(), "the fixture must discriminate"
    document = _rgba_document(pixels)
    landed = GradientMapOperation().stops_histogram("gradient", {}, document, {})
    assert np.array_equal(landed, _landing_by_hand(pixels, "luma"))


def _rgba_document(pixels):
    from daubed.core.document import Document
    from daubed.core.geometry import Size
    from daubed.core.layer import Layer, PixelKind

    h, w = pixels.shape[:2]
    return Document(
        size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def test_the_landing_counts_only_the_selection_on_truecolour():
    """The pixels the operation rewrites, the channel histograms' rule."""
    pixels = _luma_rounding_fixture()
    mask = np.random.default_rng(42).random(pixels.shape[:2]) < 0.5
    document = _rgba_document(pixels)
    document.selection = Selection.from_mask(Rect(0, 0, 9, 7), mask)
    landed = GradientMapOperation().stops_histogram("gradient", {"channel": "hue"}, document, {})
    assert np.array_equal(landed, _landing_by_hand(pixels, "hue", mask))
    assert not np.array_equal(landed, _landing_by_hand(pixels, "hue"))


def test_the_landing_is_the_count_placed_by_the_effective_values():
    """Input range, Offset, Repeat and Reverse place it; Steps do not, and an
    indexed image's stored Alpha channel counts as the luma it runs as."""
    from daubed.core.gradient_map import channel_position, landing_histogram
    from daubed.core.histogram import position_histogram

    operation = GradientMapOperation()
    document = rgba_doc(w=11, h=7)
    values = {
        "channel": "red",
        "black": 20,
        "white": 200,
        "offset": 30,
        "repeat": 2,
        "mirror": True,
        "reverse": True,
        "steps": "flat",
    }
    counts = position_histogram(document, lambda samples: channel_position(samples, "red"))
    placement = Placement(black=20, white=200, offset=30, repeat=2, mirror=True)
    expected = landing_histogram(counts, placement, True)
    assert np.array_equal(operation.stops_histogram("gradient", values, document, {}), expected)
    alpha = position_histogram(document, lambda samples: channel_position(samples, "alpha"))
    assert alpha.sum() > 0
    assert np.array_equal(
        operation.stops_histogram("gradient", {"channel": "alpha"}, document, {}), alpha
    )
    indexed = indexed_doc()
    assert np.array_equal(
        operation.stops_histogram("gradient", {"channel": "alpha"}, indexed, {}),
        operation.stops_histogram("gradient", {"channel": "luma"}, indexed, {}),
    )
    assert operation.stops_histogram("gradient", {}, None, {}) is None
    assert operation.stops_histogram("first", {}, document, {}) is None


def test_the_landing_counts_each_channel_once_per_cache(monkeypatch):
    import daubed.core.histogram as histogram

    calls: list = []
    real = histogram.position_histogram

    def counting(document, positions_of, **kwargs):
        calls.append(positions_of)
        return real(document, positions_of, **kwargs)

    monkeypatch.setattr(histogram, "position_histogram", counting)
    operation, document, cache = GradientMapOperation(), rgba_doc(), {}
    edits = ({}, {"offset": 9}, {"reverse": True}, {"channel": "red"}, {}, {"channel": "red"})
    for values in edits:
        operation.stops_histogram("gradient", values, document, cache)
    assert len(calls) == 2
    operation.stops_histogram("gradient", {}, document, {})
    assert len(calls) == 3


def test_the_landing_asks_for_a_plots_sample(monkeypatch):
    import daubed.core.histogram as histogram

    seen: list = []
    real = histogram.position_histogram

    def spying(document, positions_of, **kwargs):
        seen.append(kwargs)
        return real(document, positions_of, **kwargs)

    monkeypatch.setattr(histogram, "position_histogram", spying)
    GradientMapOperation().stops_histogram("gradient", {}, rgba_doc(), {})
    assert [kwargs.get("limit") for kwargs in seen] == [histogram.PLOT_SAMPLES]
