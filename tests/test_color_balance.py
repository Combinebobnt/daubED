"""Color Balance: the Qt-free core in `core/color_balance.py`, then the
Adjustments operation over it in `ops/color_balance.py`, then its Simple
method (`core/color_balance_simple.py`) against recorded reference output."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ops_fixtures import indexed_doc

from daubed.core import color_balance
from daubed.core.color_balance import color_balance_rgb
from daubed.core.color_balance_simple import color_balance_simple_rgb
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.options import BoolOption, ChoiceOption
from daubed.core.selection import Selection
from daubed.ops import color_balance as color_balance_op
from daubed.ops.color_balance import ColorBalanceOperation
from daubed.ops.palette_space import unchanged

AXES = ("cyan_red", "magenta_green", "yellow_blue")


def _sample_pixels() -> np.ndarray:
    """Every grey plus a spread of random colours, as one `(N, 3)` uint8
    array, so every lightness band is populated."""
    greys = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    rng = np.random.default_rng(11)
    colours = rng.integers(0, 256, size=(4000, 3), dtype=np.uint8)
    return np.concatenate([greys, colours])


def _hsl_lightness(rgb: np.ndarray) -> np.ndarray:
    as_float = rgb.astype(np.float64)
    return (as_float.max(axis=-1) + as_float.min(axis=-1)) / 2.0


def test_midtone_cyan_red_on_mid_grey_is_scaled_by_seven_tenths():
    # 128/255 + 0.25 * 0.7 = 0.67696, times 255 is 172.6. Unscaled it is 192.
    grey = np.array([[128, 128, 128]], dtype=np.uint8)
    out = color_balance_rgb(grey, cyan_red=(0.0, 0.25, 0.0), preserve_luminosity=False)
    assert out.tolist() == [[173, 128, 128]]


def test_the_masks_sum_to_one_across_the_whole_lightness_range():
    lightness = np.linspace(0.0, 1.0, 100_001)
    shadows, midtones, highlights = color_balance.tone_masks(lightness)
    np.testing.assert_allclose(shadows + midtones + highlights, 1.0, atol=1e-12)
    # Each mask must actually take over somewhere, or a sum of 1 is trivial.
    assert shadows[0] == 1.0 and midtones[50_000] == 1.0 and highlights[-1] == 1.0


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("value", [-0.6, 0.2])
def test_one_value_in_all_three_ranges_is_a_uniform_shift(axis, value):
    pixels = _sample_pixels()
    kwargs = {AXES[axis]: (value, value, value)}
    out = color_balance_rgb(pixels, preserve_luminosity=False, **kwargs)

    expected = pixels.copy()
    shifted = pixels[:, axis].astype(np.float64) / 255.0 + 0.7 * value
    expected[:, axis] = np.clip(np.floor(np.clip(shifted, 0, 1) * 255.0 + 0.5), 0, 255)
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("axis", range(3))
def test_without_preserve_luminosity_only_the_named_channel_moves(axis):
    pixels = _sample_pixels()
    kwargs = {AXES[axis]: (0.5, -0.4, 0.8)}
    out = color_balance_rgb(pixels, preserve_luminosity=False, **kwargs)

    others = [c for c in range(3) if c != axis]
    np.testing.assert_array_equal(out[:, others], pixels[:, others])
    assert (out[:, axis] != pixels[:, axis]).any()


def test_preserve_luminosity_keeps_the_input_hsl_lightness():
    pixels = _sample_pixels()
    settings = {
        "cyan_red": (0.9, -0.7, 0.5),
        "magenta_green": (-0.4, 0.8, -1.0),
        "yellow_blue": (0.3, 0.6, 0.9),
    }
    loose = color_balance_rgb(pixels, preserve_luminosity=False, **settings)
    kept = color_balance_rgb(pixels, preserve_luminosity=True, **settings)

    before = _hsl_lightness(pixels)
    # Without the copy-back these settings do move lightness, so this can fail.
    assert np.abs(_hsl_lightness(loose) - before).max() > 10
    assert np.abs(_hsl_lightness(kept) - before).max() <= 1.0


@pytest.mark.parametrize("preserve_luminosity", [True, False])
def test_all_zero_values_return_the_input_exactly(preserve_luminosity):
    pixels = _sample_pixels().reshape(-1, 4, 3)
    out = color_balance_rgb(pixels, preserve_luminosity=preserve_luminosity)
    assert out.dtype == np.uint8 and out.shape == pixels.shape
    np.testing.assert_array_equal(out, pixels)


# ----------------------------------------------------------------------
# The operation
# ----------------------------------------------------------------------

#: One grey per band: 30 sits wholly in the shadows mask, 128 wholly in the
#: midtones one and 230 wholly in the highlights one.
BAND_GREYS = (30, 128, 230)
RANGES = ("shadows", "midtones", "highlights")
ZERO_SLIDERS = {"cyan_red": 0, "magenta_green": 0, "yellow_blue": 0}


def _band_doc() -> Document:
    pixels = np.full((1, len(BAND_GREYS), 4), 255, dtype=np.uint8)
    pixels[0, :, :3] = np.array(BAND_GREYS, dtype=np.uint8)[:, None]
    pixels[0, :, 3] = (255, 128, 64)
    return Document(
        size=Size(len(BAND_GREYS), 1),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="L0")],
    )


def test_the_decided_defaults_are_midtones_with_preserve_luminosity_on():
    schema = {option.name: option for option in ColorBalanceOperation().options_schema()}
    assert [value for value, _label in schema["method"].choices] == ["tonal", "simple"]
    assert schema["method"].default == "tonal"
    assert isinstance(schema["range"], ChoiceOption)
    assert [value for value, _label in schema["range"].choices] == list(RANGES)
    assert schema["range"].default == "midtones"
    assert isinstance(schema["preserve_luminosity"], BoolOption)
    assert schema["preserve_luminosity"].default is True
    for axis in AXES:
        assert (schema[axis].minimum, schema[axis].maximum, schema[axis].default) == (-100, 100, 0)


def test_a_slider_value_reaches_the_core_divided_by_a_hundred():
    """The core's own control, driven through the operation: 25 must arrive as
    0.25, so mid-grey's red lands on 173 with Preserve Luminosity off."""
    doc = _band_doc()
    values = {**ZERO_SLIDERS, "range": "midtones", "cyan_red": 25, "preserve_luminosity": False}
    assert ColorBalanceOperation().apply(doc, values) is True
    assert doc.layers[0].pixels[0, 1, :3].tolist() == [173, 128, 128]


@pytest.mark.parametrize("preserve_luminosity", [True, False], ids=["pl_on", "pl_off"])
@pytest.mark.parametrize("slot", range(3), ids=RANGES)
def test_the_range_choice_routes_to_its_own_mask(slot, preserve_luminosity):
    """Each band grey moves only under its own range, and the result is the
    core's with exactly that slot filled."""
    doc = _band_doc()
    before = doc.layers[0].pixels.copy()
    values = {
        "range": RANGES[slot],
        "cyan_red": 50,
        "magenta_green": -30,
        "yellow_blue": 20,
        "preserve_luminosity": preserve_luminosity,
    }
    assert ColorBalanceOperation().apply(doc, values) is True
    after = doc.layers[0].pixels

    def filled(amount):
        triple = [0.0, 0.0, 0.0]
        triple[slot] = amount
        return tuple(triple)

    expected = color_balance_rgb(
        before[..., :3],
        cyan_red=filled(0.5),
        magenta_green=filled(-0.3),
        yellow_blue=filled(0.2),
        preserve_luminosity=preserve_luminosity,
    )
    np.testing.assert_array_equal(after[..., :3], expected)
    moved = [bool((after[0, i, :3] != before[0, i, :3]).any()) for i in range(3)]
    assert moved == [i == slot for i in range(3)]
    np.testing.assert_array_equal(after[..., 3], before[..., 3])


@pytest.mark.parametrize("preserve_luminosity", [True, False], ids=["pl_on", "pl_off"])
def test_every_slider_at_zero_previews_the_unchanged_sentinel(preserve_luminosity):
    """The guard's own control. `apply_rgb_transform` already declines an
    identical result, so only the sentinel itself tells the guard is there."""
    operation = ColorBalanceOperation()
    values = {**ZERO_SLIDERS, "preserve_luminosity": preserve_luminosity}
    assert operation.preview_transform(values, _band_doc()) is unchanged
    assert operation.preview_transform({**values, "yellow_blue": 1}, _band_doc()) is not unchanged


def test_preserve_luminosity_alone_records_nothing_even_if_its_round_trip_moved(monkeypatch):
    """The reason for the guard, made observable: stand in a core whose HSL
    round trip is off by one, and zero sliders must still record nothing."""

    def lossy(rgb, **_kwargs):
        return np.where(rgb < 255, rgb + 1, rgb).astype(np.uint8)

    monkeypatch.setattr(color_balance_op, "color_balance_rgb", lossy)
    doc = _band_doc()
    before = doc.layers[0].pixels.copy()
    values = {**ZERO_SLIDERS, "preserve_luminosity": True}
    assert ColorBalanceOperation().apply(doc, values) is False
    assert doc.history.undo_items() == ()
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


@pytest.mark.parametrize("method", ["tonal", "simple"])
@pytest.mark.parametrize("preserve_luminosity", [True, False], ids=["pl_on", "pl_off"])
def test_every_slider_at_zero_applies_nothing(preserve_luminosity, method):
    """Holds with or without the guard, since the real round trip is exact
    and `apply_rgb_transform` declines an identical result."""
    doc = _band_doc()
    values = {**ZERO_SLIDERS, "preserve_luminosity": preserve_luminosity, "method": method}
    assert ColorBalanceOperation().preview_transform(values, doc) is unchanged
    assert ColorBalanceOperation().apply(doc, values) is False
    assert doc.history.undo_items() == ()


def test_a_nonzero_run_records_exactly_one_history_item():
    doc = _band_doc()
    assert ColorBalanceOperation().apply(doc, {"cyan_red": 40}) is True
    assert len(doc.history.undo_items()) == 1


def test_one_undo_restores_a_window_run_exactly_and_one_redo_reapplies_it(
    window, tmp_path, monkeypatch
):
    from PyQt5.QtWidgets import QDialog

    from daubed.io import png_doc
    from daubed.ui.operation_dialog import OperationDialog

    def accept(self):
        self._set_value("cyan_red", 40)
        return QDialog.Accepted

    monkeypatch.setattr(OperationDialog, "exec_", accept)
    path = tmp_path / "bands.png"
    png_doc.save(_band_doc(), path)
    window.load_path(path)
    document = window.document
    before = document.layers[0].pixels.copy()

    window.run_operation("color_balance")
    after = document.layers[0].pixels.copy()
    assert not np.array_equal(after, before)
    assert len(document.history.undo_items()) == 1

    window._actions["edit-undo"].trigger()
    np.testing.assert_array_equal(document.layers[0].pixels, before)
    assert document.history.undo_items() == ()

    window._actions["edit-redo"].trigger()
    np.testing.assert_array_equal(document.layers[0].pixels, after)
    assert len(document.history.undo_items()) == 1


def test_an_indexed_run_recolours_the_palette_and_nothing_else():
    """Indices are authoritative, and the palette's length, `trns_length` and
    alpha column all survive. This fixture's transparent index is 4, not 0."""
    doc = indexed_doc()
    pixels_before = doc.layers[0].pixels.copy()
    palette_before = doc.palette

    values = {"range": "midtones", "cyan_red": 60, "yellow_blue": -40}
    assert ColorBalanceOperation().apply(doc, values) is True

    assert doc.kind is PixelKind.INDEX8
    np.testing.assert_array_equal(doc.layers[0].pixels, pixels_before)
    assert len(doc.palette) == len(palette_before)
    assert doc.palette.trns_length == palette_before.trns_length
    np.testing.assert_array_equal(doc.palette.entries[:, 3], palette_before.entries[:, 3])
    expected = color_balance_rgb(
        palette_before.entries[:, :3],
        cyan_red=(0.0, 0.6, 0.0),
        yellow_blue=(0.0, -0.4, 0.0),
    )
    np.testing.assert_array_equal(doc.palette.entries[:, :3], expected)
    assert not np.array_equal(expected, palette_before.entries[:, :3])


def test_an_indexed_document_with_a_selection_is_greyed_with_a_reason():
    doc = indexed_doc()
    assert ColorBalanceOperation().availability(doc).enabled is True
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    availability = ColorBalanceOperation().availability(doc)
    assert availability.enabled is False
    assert availability.reason, "a greyed item must say why"


def test_a_truecolour_document_with_a_selection_stays_available():
    doc = _band_doc()
    doc.selection = Selection.from_rect(Rect(0, 0, 1, 1))
    assert ColorBalanceOperation().availability(doc).enabled is True


# ----------------------------------------------------------------------
# Gradient bars in the dialog
# ----------------------------------------------------------------------

GRADIENTS = {
    "cyan_red": "color-balance-cyan-red",
    "magenta_green": "color-balance-magenta-green",
    "yellow_blue": "color-balance-yellow-blue",
}


def _balance_dialog(**stored):
    from daubed.ui.operation_dialog import OperationDialog

    operation = ColorBalanceOperation()
    for name, value in stored.items():
        operation.set_option(name, value)
    return OperationDialog(operation)


def _grooves(dialog) -> dict:
    return {axis: dialog._resettable[axis][1].slider.styleSheet() for axis in AXES}


def _expected_grooves(values) -> dict:
    from daubed.ui.gradient_bars import ramp_stops, slider_gradient_css

    return {
        axis: slider_gradient_css(ramp_stops(GRADIENTS[axis], -100, 100, values))
        for axis in AXES
    }


def test_each_balance_slider_declares_its_own_gradient():
    schema = {option.name: option for option in ColorBalanceOperation().options_schema()}
    for axis in AXES:
        assert schema[axis].gradient == GRADIENTS[axis]


def test_switching_the_range_restyles_all_three_balance_bars(qapp):
    dialog = _balance_dialog()
    before = _grooves(dialog)
    combo = dialog._resettable["range"][1]
    combo.setCurrentIndex(combo.findData("shadows"))
    after = _grooves(dialog)
    for axis in AXES:
        assert after[axis] != before[axis], axis
    assert after == _expected_grooves({"range": "shadows", "preserve_luminosity": True})
    dialog.deleteLater()


def test_unticking_preserve_luminosity_restyles_the_balance_bars(qapp):
    dialog = _balance_dialog()
    before = _grooves(dialog)
    dialog._resettable["preserve_luminosity"][1].setChecked(False)
    after = _grooves(dialog)
    assert all(after[axis] != before[axis] for axis in AXES)
    assert after == _expected_grooves({"range": "midtones", "preserve_luminosity": False})
    dialog.deleteLater()


def test_dragging_a_balance_slider_moves_no_bar(qapp):
    """A bar never reads its own or a sibling slider, so the groove under
    the handle being dragged stays put."""
    dialog = _balance_dialog(range="shadows")
    before = _grooves(dialog)
    for axis, value in zip(AXES, (60, -45, 30)):
        dialog._resettable[axis][1].slider.setValue(value)
    assert dialog.values()["cyan_red"] == 60
    assert _grooves(dialog) == before
    dialog.deleteLater()


def test_a_dialog_opened_on_stored_highlights_shows_the_highlights_bars(qapp):
    """The fields are built with the defaults' bars; the stored Range must
    be what the grooves show from the first paint."""
    dialog = _balance_dialog(range="highlights", preserve_luminosity=False)
    expected = _expected_grooves({"range": "highlights", "preserve_luminosity": False})
    assert _grooves(dialog) == expected
    dialog.deleteLater()


def test_restore_defaults_puts_the_default_bars_back(qapp):
    dialog = _balance_dialog(range="shadows", method="simple")
    dialog._restore_defaults()
    assert dialog.values()["method"] == "tonal"
    assert _grooves(dialog) == _expected_grooves({})
    dialog.deleteLater()


def test_switching_to_simple_restyles_the_bars_and_keeps_range_live(qapp):
    """Simple ignores Range and Preserve luminosity, but they stay editable,
    as every builtin field another option's value leaves unused does."""
    dialog = _balance_dialog(range="shadows")
    before = _grooves(dialog)
    combo = dialog._resettable["method"][1]
    combo.setCurrentIndex(combo.findData("simple"))
    after = _grooves(dialog)
    assert all(after[axis] != before[axis] for axis in AXES)
    assert after == _expected_grooves({"method": "simple", "range": "shadows"})
    for name in ("range", "preserve_luminosity"):
        assert dialog._resettable[name][1].isEnabled(), name
    dialog.deleteLater()


# ----------------------------------------------------------------------
# The Simple method
# ----------------------------------------------------------------------

GOLDENS = Path(__file__).parent / "fixtures" / "color_balance_simple_goldens.npz"


def _goldens():
    data = np.load(GOLDENS)
    return data["inputs"], data["settings"], data["outputs"]


def test_simple_matches_every_recorded_output_exactly():
    """The fixture is the reference plugin's recorded output over cube,
    grey, single-channel, random and translucent inputs at 78 settings."""
    inputs, settings, outputs = _goldens()
    failures = []
    for setting, expected in zip(settings, outputs):
        got = color_balance_simple_rgb(inputs[:, :3], *(int(v) for v in setting))
        wrong = np.flatnonzero((got != expected[:, :3]).any(axis=1))
        if wrong.size:
            i = wrong[0]
            failures.append(
                f"{setting.tolist()}: {wrong.size} pixels, first {inputs[i].tolist()} "
                f"-> {got[i].tolist()}, expected {expected[i, :3].tolist()}"
            )
    assert not failures, "\n".join(failures)


def test_simple_through_the_operation_matches_rgb_and_keeps_alpha():
    """A truecolour layer of the fixture's inputs, translucent pixels among
    them: the operation's result is the recorded output, alpha included."""
    inputs, settings, outputs = _goldens()
    picks = [i for i, s in enumerate(settings.tolist()) if s in ([37, -51, 99], [100, -100, 100])]
    assert len(picks) == 2
    for index in picks:
        doc = Document(
            size=Size(len(inputs), 1),
            kind=PixelKind.RGBA8,
            layers=[Layer(pixels=inputs.reshape(1, -1, 4).copy(), name="L0")],
        )
        values = {"method": "simple", **dict(zip(AXES, map(int, settings[index])))}
        assert ColorBalanceOperation().apply(doc, values) is True
        np.testing.assert_array_equal(doc.layers[0].pixels[0], outputs[index])


@pytest.mark.parametrize("amount", [2, -4, 100])
def test_simple_with_equal_even_sliders_previews_unchanged_and_records_nothing(amount):
    """Each slider's own level and the halves from the other two cancel
    exactly, as the recorded (100, 100, 100) output shows."""
    doc = _band_doc()
    values = {"method": "simple", **{axis: amount for axis in AXES}}
    assert ColorBalanceOperation().preview_transform(values, doc) is unchanged
    assert ColorBalanceOperation().apply(doc, values) is False
    assert doc.history.undo_items() == ()
    odd = {**values, "cyan_red": amount + 1}
    assert ColorBalanceOperation().preview_transform(odd, doc) is not unchanged


@pytest.mark.parametrize("tone_range", RANGES)
@pytest.mark.parametrize("preserve_luminosity", [True, False], ids=["pl_on", "pl_off"])
def test_simple_ignores_range_and_preserve_luminosity(tone_range, preserve_luminosity):
    doc = _band_doc()
    before = doc.layers[0].pixels.copy()
    values = {
        "method": "simple",
        "range": tone_range,
        "preserve_luminosity": preserve_luminosity,
        "cyan_red": 50,
        "magenta_green": -30,
        "yellow_blue": 20,
    }
    assert ColorBalanceOperation().apply(doc, values) is True
    expected = color_balance_simple_rgb(before[..., :3], 50, -30, 20)
    np.testing.assert_array_equal(doc.layers[0].pixels[..., :3], expected)


def test_simple_on_an_indexed_document_recolours_the_palette_only():
    doc = indexed_doc()
    pixels_before = doc.layers[0].pixels.copy()
    palette_before = doc.palette
    values = {"method": "simple", "cyan_red": 60, "yellow_blue": -40}
    assert ColorBalanceOperation().apply(doc, values) is True

    np.testing.assert_array_equal(doc.layers[0].pixels, pixels_before)
    assert doc.palette.trns_length == palette_before.trns_length
    np.testing.assert_array_equal(doc.palette.entries[:, 3], palette_before.entries[:, 3])
    expected = color_balance_simple_rgb(palette_before.entries[:, :3], 60, 0, -40)
    np.testing.assert_array_equal(doc.palette.entries[:, :3], expected)
    assert not np.array_equal(expected, palette_before.entries[:, :3])


def test_a_preset_without_a_method_applies_as_tonal_ranges(qapp):
    """Presets saved before Method existed hold no `method` key; on a dialog
    at its defaults they keep meaning Tonal ranges."""
    dialog = _balance_dialog()
    dialog._apply_preset({"range": "shadows", "cyan_red": 40, "preserve_luminosity": False})
    assert dialog.values()["method"] == "tonal"
    assert dialog.values()["cyan_red"] == 40
    dialog.deleteLater()
