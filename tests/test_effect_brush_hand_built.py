"""Effect Brush Settings for the hand-built dialogs that open as its live
window. Each edit made through the dialog's own controls is stored at once
and painted by the next stroke; what the dialog counted from the image is
renewed once the image moved; the snapshots it was built with are taken
afresh; what was showing survives a rebuild."""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QCheckBox, QComboBox, QDialog, QFileDialog

from daubed.core import preview as previews
from daubed.core import threshold as core_threshold
from daubed.core.document import Document
from daubed.core.histogram import channel_histograms
from daubed.core.history import commands
from daubed.core.layer import Layer
from daubed.core.levels import BRIGHTNESS_ONLY, auto_values
from daubed.core.progress import NULL_PROGRESS
from daubed.core.stamp import TIP_SQUARE
from daubed.ops import OPERATIONS
from daubed.ops.dither import FORMER_REASON
from daubed.ops.match_colours import NO_REFERENCE_REASON
from daubed.tools.stroke import MAX_SIZE
from daubed.ui import levels_dialog
from daubed.ui.effect_brush_settings import (
    ApplyColormapBrushWindow,
    ApplyTranslationBrushWindow,
    ChannelMixerBrushWindow,
    DitherBrushWindow,
    EdgeDetectionBrushWindow,
    HueSaturationBrushWindow,
    LevelsBrushWindow,
    MatchColoursBrushWindow,
    ShiftToTargetBrushWindow,
    ThresholdBrushWindow,
    WhiteBalanceBrushWindow,
)
from daubed.ui.match_colours_dialog import STORED_REFERENCE
from daubed.ui.source_combo import PROMPT
from tests.test_dither_dialog import _playpal
from tests.test_effect_brush_window import (
    SIDE,
    _activate,
    _deactivate,
    _indexed_document,
    _noise_document,
    _open_on,
    _settings,
)
from tests.test_levels_dialog import _drag
from tests.test_white_balance import grabs  # noqa: F401, a fixture


@pytest.fixture(autouse=True)
def _no_modal(monkeypatch):
    """Settings must open the window: no modal dialog runs anywhere. Recorded
    and rejected rather than raised, since a raise inside a guarded handler
    reaches an error box."""
    opened = []

    def record(self):
        opened.append(type(self).__name__)
        return QDialog.Rejected

    monkeypatch.setattr(QDialog, "exec_", record)
    yield
    assert opened == []


def _cover(window, effect: str) -> None:
    """One full-strength Square dab over the whole image, as a recorded stroke."""
    window.select_tool("effect_brush")
    tool = window.canvas.tool
    for name, value in (
        ("effect", effect), ("size", MAX_SIZE), ("tip", TIP_SQUARE), ("hardness", 100),
    ):
        tool.set_option(name, value)
    ctx = window.canvas.tool_context()
    tool.on_press(ctx, SIDE // 2, SIDE // 2)
    tool.on_release(ctx, SIDE // 2, SIDE // 2)


def _applied(effect: str, values: dict, document: Document | None = None) -> np.ndarray:
    """The operation run over a fresh copy of the noise image at `values`."""
    document = document if document is not None else _noise_document()
    operation = OPERATIONS[effect]()
    for name, value in values.items():
        operation.set_option(name, value)
    assert operation.apply(document, operation.options)
    return document.layers[0].pixels


def _rgba_two_layers() -> Document:
    document = _noise_document()
    document.layers.append(Layer(pixels=document.layers[0].pixels[::-1].copy(), name="L1"))
    return document


def _laid_out(brush_window):
    brush_window.adjustSize()
    brush_window.layout().activate()
    return brush_window


# ----------------------------------------------------------------------
# Both dialogs
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("effect", "window_class"),
    [("levels", LevelsBrushWindow), ("hue_saturation", HueSaturationBrushWindow)],
)
def test_opening_stores_nothing_and_pushes_no_preview(window, monkeypatch, effect, window_class):
    window._adopt_document(_noise_document(), None)
    window.select_tool("effect_brush")
    window.options_strip.set_option("effect", effect)
    stored, shown = [], []
    monkeypatch.setattr(window, "_store_effect_brush_values", lambda *a: stored.append(a) or "")
    monkeypatch.setattr(window, "_set_operation_preview", shown.append)
    operation = window._operation(effect)
    before = dict(operation.options)
    window._open_effect_brush_window(operation, None)
    brush_window = window._effect_brush_window
    assert type(brush_window) is window_class
    assert brush_window.windowTitle().endswith("(Effect Brush)")
    assert stored == [] and shown == []
    assert operation.options == before
    assert window._document.history.undo_items() == ()
    window._close_effect_brush_window()


@pytest.mark.parametrize(
    "effect",
    [
        "levels", "hue_saturation", "channel_mixer", "match_colours", "dither", "edge_detection",
        "white_balance", "shift_to_target", "threshold",
    ],
)
def test_the_settings_tip_is_the_windows_and_a_sync_keeps_the_window(window, effect):
    from daubed.ui import main_window

    brush_window = _open_on(window, effect)
    assert _settings(window).statusTip() == main_window.EFFECT_BRUSH_SETTINGS_TIP
    window._sync_effect_brush_settings()
    assert window._effect_brush_window is brush_window


def _move_levels(brush_window) -> None:
    _drag(_laid_out(brush_window).input_view, 0, 40)


def _move_hue_saturation(brush_window) -> None:
    brush_window.fields["saturation"].slider.setValue(-60)


@pytest.mark.parametrize(
    ("effect", "move", "name"),
    [
        ("levels", _move_levels, "rgb_in_black"),
        ("hue_saturation", _move_hue_saturation, "saturation"),
    ],
)
def test_an_edit_through_a_real_control_is_stored_and_painted(window, effect, move, name):
    brush_window = _open_on(window, effect)
    operation = window._operation(effect)
    before = operation.option(name)
    move(brush_window)
    assert operation.option(name) != before
    assert operation.options == {**operation.options, **brush_window.values()}
    document = window._document
    assert document.history.undo_items() == ()

    _cover(window, effect)
    np.testing.assert_array_equal(
        document.layers[0].pixels, _applied(effect, dict(operation.options))
    )
    assert window._effect_brush_window is brush_window


@pytest.mark.parametrize(
    ("effect", "move", "name"),
    [
        ("levels", _move_levels, "rgb_in_black"),
        ("hue_saturation", _move_hue_saturation, "saturation"),
    ],
)
def test_revert_and_restore_defaults_store(window, effect, move, name):
    brush_window = _open_on(window, effect)
    operation = window._operation(effect)
    opened = operation.option(name)
    move(brush_window)
    assert operation.option(name) != opened
    brush_window.revert()
    assert operation.option(name) == opened
    move(brush_window)
    brush_window._restore_defaults()
    default = operation.find_option(name).default
    assert operation.option(name) == default


def _levels_return_field(brush_window):
    return brush_window.fields["gamma"]


def _hue_saturation_return_field(brush_window):
    return brush_window.fields["hue"].spin


@pytest.mark.parametrize(
    ("effect", "field_of", "typed", "name"),
    [
        ("levels", _levels_return_field, "1.5", "rgb_gamma"),
        ("hue_saturation", _hue_saturation_return_field, "25", "hue"),
    ],
)
def test_return_in_a_field_commits_it_and_closes_nothing(
    window, qapp, effect, field_of, typed, name,
):
    window.show()
    brush_window = _open_on(window, effect)
    brush_window.show()
    brush_window.activateWindow()
    qapp.processEvents()
    assert qapp.activeWindow() is brush_window
    before = window._operation(effect).option(name)
    spin = field_of(brush_window)
    spin.setFocus()
    spin.lineEdit().selectAll()
    spin.lineEdit().insert(typed)
    QTest.keyClick(spin, Qt.Key_Return)
    assert window._effect_brush_window is brush_window and brush_window.isVisible()
    assert window._operation(effect).option(name) != before


# ----------------------------------------------------------------------
# Levels
# ----------------------------------------------------------------------


def test_levels_counts_again_on_activate_only_after_the_image_moved(window, monkeypatch):
    brush_window = _open_on(window, "levels")
    counts = []
    real = levels_dialog.channel_histograms
    monkeypatch.setattr(
        levels_dialog, "channel_histograms", lambda doc: counts.append(doc) or real(doc)
    )
    _activate(brush_window)
    assert counts == []
    window._document.active_layer.touch()
    _activate(brush_window)
    assert len(counts) == 1
    _activate(brush_window)
    assert len(counts) == 1


def test_the_brightness_mode_plot_follows_a_stroke(window):
    """RGB showing with brightness-only ticked plots luma samples, taken once.
    A stroke then an activate must take them afresh."""
    brush_window = _open_on(window, "levels")
    assert brush_window.channel_combo.currentData() == "rgb"
    _move_levels(brush_window)
    brush_window.mode_box.setChecked(True)
    assert window._operation("levels").option(BRIGHTNESS_ONLY) is True
    before = brush_window.input_view.counts.copy()
    _cover(window, "levels")
    _activate(brush_window)
    assert not np.array_equal(brush_window.input_view.counts, before)


def test_auto_after_a_stroke_reads_the_painted_image(window):
    brush_window = _open_on(window, "levels")
    _move_levels(brush_window)
    _cover(window, "levels")
    _activate(brush_window)
    brush_window.auto_actions["auto_level"].trigger()
    painted = auto_values(channel_histograms(window._document))
    operation = window._operation("levels")
    assert {name: operation.option(name) for name in painted} == painted


def test_a_resync_of_one_moved_value_keeps_brightness_only_ticked(window):
    brush_window = _open_on(window, "levels")
    brush_window.mode_box.setChecked(True)
    operation = window._operation("levels")
    assert operation.option(BRIGHTNESS_ONLY) is True
    assert window._store_operation_values("levels", {"red_in_black": 20})
    _activate(brush_window)
    assert brush_window.values()["red_in_black"] == 20
    assert brush_window.mode_box.isChecked()
    assert operation.option(BRIGHTNESS_ONLY) is True


def test_a_gamma_numbering_change_reaches_the_open_window_on_activate(window, monkeypatch):
    """Preferences can change the numbering with the window open."""
    numbering = ["paintnet"]
    monkeypatch.setattr(
        type(window), "levels_gamma_numbering", property(lambda self: numbering[0])
    )
    brush_window = _open_on(window, "levels")
    assert window._store_operation_values("levels", {"rgb_gamma": 2.0})
    _activate(brush_window)
    assert brush_window.fields["gamma"].value() == pytest.approx(2.0)
    numbering[0] = "photoshop"
    _activate(brush_window)
    assert brush_window.gamma_numbering == "photoshop"
    assert brush_window.fields["gamma"].value() == pytest.approx(0.5)
    # Display only: nothing stored.
    assert window._operation("levels").option("rgb_gamma") == pytest.approx(2.0)


def test_the_levels_channel_survives_a_layer_switch_and_settings_presses(window):
    brush_window = _open_on(window, "levels", _rgba_two_layers())
    brush_window.channel_combo.setCurrentIndex(brush_window.channel_combo.findData("green"))
    document = window._document
    window.layers_panel.select_layer(0 if document.active_index == 1 else 1)
    replacement = window._effect_brush_window
    assert replacement is not brush_window
    assert replacement.channel_combo.currentData() == "green"

    _settings(window).trigger()
    assert window._effect_brush_window is replacement
    assert replacement.channel_combo.currentData() == "green"

    # Moved behind the window's back, so the press itself rebuilds it.
    document.active_index = 0 if document.active_index == 1 else 1
    _settings(window).trigger()
    rebuilt = window._effect_brush_window
    assert rebuilt is not replacement
    assert rebuilt.channel_combo.currentData() == "green"


# ----------------------------------------------------------------------
# Hue / Saturation
# ----------------------------------------------------------------------


def test_hue_saturation_has_no_aim_row(window):
    assert _open_on(window, "hue_saturation").aim_row is None


def test_the_hue_saturation_range_survives_a_layer_switch(window):
    brush_window = _open_on(window, "hue_saturation", _rgba_two_layers())
    combo = brush_window.range_combo
    combo.setCurrentIndex(3)
    section = combo.currentData()
    document = window._document
    window.layers_panel.select_layer(0 if document.active_index == 1 else 1)
    replacement = window._effect_brush_window
    assert replacement is not brush_window
    assert replacement.range_combo.currentData() == section
    assert replacement.range_bar.isVisibleTo(replacement)


# ----------------------------------------------------------------------
# Channel Mixer, Match Colours, Dither, Edge Detection, White Balance,
# Shift to Target, Threshold
# ----------------------------------------------------------------------


def _set(field, value) -> None:
    """Move a field the way a user would, so its own signal reports it."""
    if isinstance(field, QComboBox):
        index = field.findData(value)
        assert index >= 0, value
        field.setCurrentIndex(index)
    elif isinstance(field, QCheckBox):
        field.setChecked(value)
    else:
        field.setValue(value)


def _generated_field(brush_window, name):
    return brush_window._resettable[name][1]


def _move_channel_mixer(brush_window) -> None:
    _set(brush_window.fields["red_green"], 40)


def _pick_source(brush_window, row: int = 1) -> None:
    combo = brush_window.source
    combo.setCurrentIndex(row)
    combo.activated.emit(row)


def _warm_second_layer() -> Document:
    """Noise with a warm second layer, a source whose statistics differ."""
    document = _noise_document()
    warm = np.empty_like(document.layers[0].pixels)
    warm[...] = (200, 120, 40, 255)
    warm[::2, ::3] = (90, 60, 20, 255)
    document.layers.append(Layer(pixels=warm, name="Warm"))
    return document


def _move_dither(brush_window) -> None:
    _set(brush_window._fields["method"], "bayer8")


def _move_edge_detection(brush_window) -> None:
    _set(_generated_field(brush_window, "operator"), "prewitt")


def _move_white_balance(brush_window) -> None:
    _set(_generated_field(brush_window, "temperature"), 30)


def _move_shift_to_target(brush_window) -> None:
    _set(_generated_field(brush_window, "lightness"), 85)
    _set(_generated_field(brush_window, "match_lightness"), True)


def _move_threshold(brush_window) -> None:
    brush_window.histogram.marker_dragged.emit("cutoff", 60.0)


SEVEN_DIALOGS = [
    ("channel_mixer", ChannelMixerBrushWindow, _noise_document, _move_channel_mixer, "red_green"),
    ("match_colours", MatchColoursBrushWindow, _warm_second_layer, _pick_source, "reference"),
    ("dither", DitherBrushWindow, _noise_document, _move_dither, "method"),
    ("edge_detection", EdgeDetectionBrushWindow, _noise_document, _move_edge_detection, "operator"),
    ("white_balance", WhiteBalanceBrushWindow, _noise_document, _move_white_balance, "temperature"),
    ("shift_to_target", ShiftToTargetBrushWindow, _noise_document, _move_shift_to_target,
     "match_lightness"),
    ("threshold", ThresholdBrushWindow, _noise_document, _move_threshold, "cutoff"),
]


def _applied_on(effect: str, values: dict, make) -> np.ndarray:
    """The operation run over a fresh `make()` at `values`: its active layer."""
    document = make()
    operation = OPERATIONS[effect]()
    for name, value in values.items():
        operation.set_option(name, value)
    extra = {"progress": NULL_PROGRESS} if operation.long_running else {}
    assert operation.apply(document, operation.options, **extra)
    return document.active_layer.pixels


@pytest.mark.parametrize(("effect", "window_class", "make", "move", "name"), SEVEN_DIALOGS)
def test_an_edit_in_the_seven_dialogs_is_stored_and_painted(
    window, effect, window_class, make, move, name,
):
    brush_window = _open_on(window, effect, make())
    assert type(brush_window) is window_class
    assert brush_window.windowTitle().endswith("(Effect Brush)")
    operation = window._operation(effect)
    before = operation.option(name)
    move(brush_window)
    assert operation.option(name) != before
    assert brush_window.values()[name] == operation.option(name)
    document = window._document
    assert document.history.undo_items() == ()

    _cover(window, effect)
    np.testing.assert_array_equal(
        document.active_layer.pixels, _applied_on(effect, dict(operation.options), make)
    )
    assert window._effect_brush_window is brush_window


@pytest.mark.parametrize(
    ("effect", "make"),
    [(effect, make) for effect, _cls, make, _move, _name in SEVEN_DIALOGS if effect != "dither"],
)
def test_building_the_seven_dialogs_stores_nothing_and_pushes_no_preview(
    window, monkeypatch, effect, make,
):
    window._adopt_document(make(), None)
    window.select_tool("effect_brush")
    window.options_strip.set_option("effect", effect)
    stored, shown = [], []
    monkeypatch.setattr(window, "_store_effect_brush_values", lambda *a: stored.append(a) or "")
    monkeypatch.setattr(window, "_set_operation_preview", shown.append)
    operation = window._operation(effect)
    before = dict(operation.options)
    window._open_effect_brush_window(operation, None)
    assert window._effect_brush_window is not None
    assert stored == [] and shown == []
    assert operation.options == before
    window._close_effect_brush_window()


# Dither


def test_dither_opened_on_a_stale_former_target_stores_the_default_and_reverts_to_it(window):
    operation = window._operation("dither")
    operation.set_option("target", "former")
    assert operation.option("target") == "former"
    default = operation.find_option("target").default
    brush_window = _open_on(window, "dither")
    assert operation.option("target") == default
    assert brush_window.values()["target"] == default
    _set(brush_window._fields["target"], "luma")
    assert operation.option("target") == "luma"
    brush_window.revert()
    assert operation.option("target") == default


@pytest.mark.parametrize("effect", ["dither", "threshold"])
def test_a_refused_draft_is_not_stored_shows_once_and_the_last_value_paints(window, effect):
    if effect == "dither":
        make = _noise_document
        brush_window = _open_on(window, effect, make())
        name = "target"
        _set(brush_window._fields[name], "former")
        own = brush_window._refusal
        expected = FORMER_REASON
    else:
        make = _indexed_document
        brush_window = _open_on(window, effect, make())
        name = "low_index"
        brush_window._set_value(name, 200)
        own = brush_window.refusal
        expected = "Below cutoff index 200"
    operation = window._operation(effect)
    assert brush_window.values()[name] != operation.option(name)
    assert own.isVisibleTo(brush_window) and expected in own.text()
    assert not brush_window._store_refusal_label.isVisibleTo(brush_window)
    assert brush_window._store_refusal_label.text() == ""

    _cover(window, effect)
    np.testing.assert_array_equal(
        window._document.active_layer.pixels, _applied_on(effect, dict(operation.options), make)
    )


def test_a_dither_activate_builds_only_the_windows_own_preview(window, monkeypatch):
    """Once, even when a value stored elsewhere lands on the same activate."""
    brush_window = _open_on(window, "dither")
    _activate(brush_window)
    _deactivate(brush_window)
    assert window._store_operation_values("dither", {"levels": 5})
    stored = []
    real_store = brush_window._store
    brush_window._store = lambda values: stored.append(values) or real_store(values)
    built = []
    real = previews.preview_for
    monkeypatch.setattr(previews, "preview_for", lambda *a, **k: built.append(a) or real(*a, **k))
    _activate(brush_window)
    assert brush_window.values()["levels"] == 5
    assert len(built) == 1
    assert stored == []


def test_a_deselect_with_the_dither_window_open_asks_for_preview_again(window, monkeypatch):
    """A selection small enough to preview at open, gone by the activate:
    the full error diffusion would run, so Preview waits to be turned on."""
    from daubed.core.geometry import Rect, Size
    from daubed.core.layer import PixelKind
    from daubed.core.selection import Selection

    side = 2048
    pixels = np.zeros((side, side, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    document = Document(
        size=Size(side, side), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")],
    )
    document.selection = Selection.from_rect(Rect(0, 0, 64, 64))
    window._operation("dither").set_option("method", "floyd-steinberg")
    brush_window = _open_on(window, "dither", document)
    assert brush_window.preview_box.isChecked()
    commands.set_selection(window._document, None, description="Deselect")
    built = []
    monkeypatch.setattr(previews, "preview_for", lambda *a, **k: built.append(a))
    _activate(brush_window)
    assert not brush_window.preview_box.isChecked()
    assert "Turn Preview on" in brush_window.preview_box.toolTip()
    assert built == []


def test_a_deselect_under_the_active_dither_window_builds_no_full_preview(window, monkeypatch):
    """The window stays active, so no activate re-asks: the refresh that
    follows the Deselect command must, before it builds."""
    from daubed.core.geometry import Rect, Size
    from daubed.core.layer import PixelKind
    from daubed.core.selection import Selection

    side = 2048
    pixels = np.zeros((side, side, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    document = Document(
        size=Size(side, side), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")],
    )
    document.selection = Selection.from_rect(Rect(0, 0, 64, 64))
    window._operation("dither").set_option("method", "floyd-steinberg")
    brush_window = _open_on(window, "dither", document)
    _activate(brush_window)
    assert brush_window.preview_box.isChecked() and brush_window.is_showing_preview
    refreshed = []
    real_refresh = brush_window.refresh_preview
    brush_window.refresh_preview = lambda: refreshed.append(1) or real_refresh()
    built = []
    monkeypatch.setattr(previews, "preview_for", lambda *a, **k: built.append(a))
    window.deselect()
    assert window._document.selection is None
    assert refreshed
    assert not brush_window.preview_box.isChecked()
    assert "Turn Preview on" in brush_window.preview_box.toolTip()
    assert built == []


def test_a_loaded_dither_palette_keeps_its_blocks_across_a_layer_switch(
    window, tmp_path, monkeypatch,
):
    first = ((10, 20, 30),) * 256
    second = ((200, 100, 50),) * 256
    path = _playpal(tmp_path / "two.playpal", first, second)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(path), ""))
    brush_window = _open_on(window, "dither", _rgba_two_layers())
    _set(brush_window._fields["target"], "loaded")
    brush_window.browse_button.click()
    assert brush_window.block_combo.count() == 2
    brush_window.block_combo.setCurrentIndex(1)
    stored = window._operation("dither").option("palette")
    assert stored and tuple(stored[0]) == (200, 100, 50)
    document = window._document
    window.layers_panel.select_layer(0 if document.active_index == 1 else 1)
    replacement = window._effect_brush_window
    assert replacement is not brush_window
    assert replacement.block_combo.count() == 2
    assert replacement.block_combo.currentIndex() == 1
    assert replacement.block_combo.isVisibleTo(replacement)
    replacement.block_combo.setCurrentIndex(0)
    assert tuple(window._operation("dither").option("palette")[0]) == (10, 20, 30)


def test_dither_revert_keeps_the_loaded_blocks_when_the_palette_is_unchanged(
    window, tmp_path, monkeypatch,
):
    path = _playpal(tmp_path / "two.playpal", ((10, 20, 30),) * 256, ((200, 100, 50),) * 256)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(path), ""))
    brush_window = _open_on(window, "dither", _rgba_two_layers())
    _set(brush_window._fields["target"], "loaded")
    brush_window.browse_button.click()
    brush_window.block_combo.setCurrentIndex(1)
    _switch_layer(window)
    replacement = window._effect_brush_window
    assert replacement is not brush_window
    # Revert's palette is the one this window opened on, block 1's.
    _set(replacement._fields["target"], "luma")
    replacement.revert()
    operation = window._operation("dither")
    assert operation.option("target") == "loaded"
    assert tuple(operation.option("palette")[0]) == (200, 100, 50)
    assert replacement.block_combo.count() == 2
    assert replacement.block_combo.currentIndex() == 1
    assert replacement.block_combo.isVisibleTo(replacement)

    # Another block picked: Revert lands a different palette and drops the file.
    replacement.block_combo.setCurrentIndex(0)
    replacement.revert()
    assert tuple(operation.option("palette")[0]) == (200, 100, 50)
    assert replacement.block_combo.count() == 0
    assert not replacement.block_combo.isVisibleTo(replacement)


# Drawing colours


@pytest.mark.parametrize("effect", ["dither", "threshold", "edge_detection"])
def test_use_drawing_colours_takes_the_colours_as_they_are_now(window, effect):
    brush_window = _open_on(window, effect)
    if effect == "dither":
        _set(brush_window._fields["target"], "two")
    panel = window.colours_panel
    primary, secondary = (12, 34, 56, 255), (210, 190, 170, 255)
    panel.set_primary(primary)
    panel.set_secondary(secondary)
    operation = window._operation(effect)
    if effect == "edge_detection":
        brush_window.use_primary_button.click()
        assert operation.option("ink_colour") == primary
        return
    brush_window.use_drawing_button.click()
    names = ("colour_a", "colour_b") if effect == "dither" else ("low_colour", "high_colour")
    assert (operation.option(names[0]), operation.option(names[1])) == (primary, secondary)


# Match Colours


def test_match_colours_restore_defaults_stores_nothing_and_says_why(window):
    brush_window = _open_on(window, "match_colours", _rgba_two_layers())
    _pick_source(brush_window)
    operation = window._operation("match_colours")
    reference = operation.option("reference")
    assert reference
    brush_window._restore_defaults()
    assert operation.option("reference") == reference
    label = brush_window._store_refusal_label
    assert label.isVisibleTo(brush_window) and label.text() == NO_REFERENCE_REASON


def test_a_strength_resync_leaves_the_match_colours_source_on_its_row(window):
    brush_window = _open_on(window, "match_colours", _rgba_two_layers())
    _pick_source(brush_window)
    chosen = brush_window.source.currentText()
    assert chosen not in (PROMPT, STORED_REFERENCE)
    assert window._store_operation_values("match_colours", {"strength": 40})
    _activate(brush_window)
    assert brush_window.fields["strength"].value() == 40
    assert brush_window.source.currentText() == chosen


def test_the_match_colours_list_follows_images_and_layers_that_leave_the_window_open(window):
    from tests.test_match_colours import _adopt

    background = _adopt(window, _noise_document())
    three = _rgba_two_layers()
    three.layers.append(Layer(pixels=three.layers[0].pixels.copy(), name="L2"))
    _adopt(window, three)
    window.select_tool("effect_brush")
    window.options_strip.set_option("effect", "match_colours")
    _settings(window).trigger()
    brush_window = window._effect_brush_window
    document = window._document
    assert document is three
    labels = [brush_window.source.itemText(i) for i in range(brush_window.source.count())]
    assert len(labels) == 4 and labels[0] == PROMPT
    _pick_source(brush_window, 3)
    operation = window._operation("match_colours")
    reference = operation.option("reference")
    assert reference

    window.close_document(window._docset.index_of(
        next(e for e in window._docset if e.document is background)
    ))
    renamed = next(
        index for index, layer in enumerate(document.layers)
        if layer is not document.active_layer and labels[3].endswith(layer.name)
    )
    assert commands.set_layer_field(document, renamed, "name", "Renamed")
    assert window._effect_brush_window is brush_window
    _activate(brush_window)
    now = [brush_window.source.itemText(i) for i in range(brush_window.source.count())]
    assert len(now) == 3 and now[1] == labels[2] and now[2].endswith("Renamed")
    assert brush_window.source.currentText() == now[2]
    assert operation.option("reference") == reference


# White Balance, Shift to Target, Threshold


def test_a_white_balance_pick_left_armed_ends_with_the_window(window, grabs):  # noqa: F811
    brush_window = _open_on(window, "white_balance")
    brush_window.show()
    assert brush_window.pick_button.isEnabled()
    brush_window.pick_button.click()
    assert brush_window._pick_grab.active and grabs["held"]
    brush_window.shut()
    assert not brush_window._pick_grab.active and not grabs["held"]
    assert window._effect_brush_window is None


def test_shift_to_target_measures_again_after_a_stroke(window):
    brush_window = _open_on(window, "shift_to_target")
    _move_shift_to_target(brush_window)
    _set(_generated_field(brush_window, "lightness"), 90)
    before = brush_window.readout.text()
    _cover(window, "shift_to_target")
    _activate(brush_window)
    assert brush_window.readout.text().splitlines()[0] != before.splitlines()[0]


def test_the_threshold_plot_counts_again_after_a_stroke(window, monkeypatch):
    brush_window = _open_on(window, "threshold")
    built = []
    real = core_threshold.ThresholdHistogramCache
    monkeypatch.setattr(
        core_threshold, "ThresholdHistogramCache",
        lambda *a, **k: built.append(a) or real(*a, **k),
    )
    before = brush_window.histogram.counts.copy()
    _activate(brush_window)
    assert built == []
    _cover(window, "threshold")
    _activate(brush_window)
    assert len(built) == 1
    assert not np.array_equal(brush_window.histogram.counts, before)


def test_a_palette_edit_rebuilds_the_threshold_window_over_the_new_palette(window, monkeypatch):
    """A palette is replaced, never edited in place, so the window's context
    moves and the Auto readouts are taken from the new palette."""
    brush_window = _open_on(window, "threshold", _indexed_document())
    document = window._document
    old_palette = document.palette
    index = window.palette_panel.selected_index
    monkeypatch.setattr(window, "_ask_for_colour", lambda *_a: (1, 2, 3, 255))
    window.recolour_palette_entry()
    assert document.palette is not old_palette
    replacement = window._effect_brush_window
    assert replacement is not None and replacement is not brush_window
    assert replacement._palette is document.palette
    assert tuple(replacement._palette.entries[index]) == (1, 2, 3, 255)


# ----------------------------------------------------------------------
# Apply Colormap, Apply Translation
# ----------------------------------------------------------------------


def _colormap_document(layers: int = 1) -> Document:
    """An indexed SIDE x SIDE image over a 256-entry grey palette, so the
    Palette Preview dock's modes apply to it."""
    from tests.test_apply_colormap import doc

    rng = np.random.default_rng(9)
    return doc(*(rng.integers(0, 256, (SIDE, SIDE), dtype=np.uint8) for _ in range(layers)))


def _two_table_wad(folder):
    from tests.test_apply_colormap_dialog import shifted_rows
    from tests.test_palette_io import _build_wad

    path = folder / "two.wad"
    fog = np.roll(shifted_rows(), 5, axis=0)
    path.write_bytes(_build_wad({"COLORMAP": shifted_rows().tobytes(), "FOGMAP": fog.tobytes()}))
    return path, fog


def _open_holding(window, effect: str, document: Document, *, light=True, cycle=False):
    """Open Settings on `effect` with the dock's Light (and Cycle) set first."""
    window._adopt_document(document, None)
    dock = window.palette_preview_dock
    dock.light_action.setChecked(light)
    dock.cycle_action.setChecked(cycle)
    window.select_tool("effect_brush")
    window.options_strip.set_option("effect", effect)
    _settings(window).trigger()
    brush_window = window._effect_brush_window
    assert brush_window is not None
    return brush_window


def _switch_layer(window) -> None:
    document = window._document
    window.layers_panel.select_layer(0 if document.active_index == 1 else 1)


@pytest.mark.parametrize(
    ("effect", "window_class", "note"),
    [
        ("apply_colormap", ApplyColormapBrushWindow, "light_note"),
        ("apply_translation", ApplyTranslationBrushWindow, "modes_note"),
    ],
)
def test_the_docks_modes_are_off_while_the_window_is_open_and_back_after_close(
    window, effect, window_class, note,
):
    cycle = effect == "apply_translation"
    brush_window = _open_holding(window, effect, _colormap_document(), cycle=cycle)
    dock = window.palette_preview_dock
    assert type(brush_window) is window_class
    assert not dock.light_action.isChecked() and not dock.cycle_action.isChecked()
    assert getattr(brush_window, note).isVisibleTo(brush_window)
    assert "while this window is open" in getattr(brush_window, note).text()
    brush_window.shut()
    assert dock.light_action.isChecked()
    assert dock.cycle_action.isChecked() is cycle


def test_a_layer_switch_hands_the_hold_over_without_a_toggle(window):
    brush_window = _open_holding(window, "apply_colormap", _colormap_document(2))
    light = window.palette_preview_dock.light_action
    fired = []
    light.toggled.connect(fired.append)
    try:
        _switch_layer(window)
        replacement = window._effect_brush_window
        assert replacement is not None and replacement is not brush_window
        assert not light.isChecked()
        assert fired == []
        replacement.shut()
        assert light.isChecked()
    finally:
        light.toggled.disconnect(fired.append)


def test_a_light_turned_on_while_the_window_holds_is_left_on(window):
    brush_window = _open_holding(window, "apply_translation", _colormap_document(), light=False)
    light = window.palette_preview_dock.light_action
    light.setChecked(True)
    brush_window.shut()
    assert light.isChecked()


def test_a_dock_hidden_while_the_window_holds_is_not_shown_again(window):
    brush_window = _open_holding(window, "apply_colormap", _colormap_document(2))
    dock = window.palette_preview_dock
    assert not dock.isHidden()
    # Its title bar's close button.
    dock.close()
    assert dock.isHidden()
    _switch_layer(window)
    replacement = window._effect_brush_window
    assert replacement is not brush_window
    assert dock.isHidden()
    replacement.shut()
    assert dock.isHidden() and not dock.light_action.isChecked()


def test_a_menu_bake_while_the_window_holds_leaves_light_off_after_close(window, monkeypatch):
    from daubed.ui.apply_colormap_dialog import ApplyColormapDialog

    brush_window = _open_holding(window, "apply_colormap", _colormap_document())
    dock = window.palette_preview_dock
    dock.set_light_row(16)
    seen = []

    def bake(dialog):
        seen.append(dialog)
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(ApplyColormapDialog, "exec_", bake)
    window.run_operation("apply_colormap")
    assert len(seen) == 1 and window._document.history.undo_items()
    assert not dock.light_action.isChecked()
    brush_window.shut()
    assert not dock.light_action.isChecked()


def test_a_replacement_that_fails_to_build_gives_the_handed_hold_back(window, monkeypatch):
    from daubed.ui import effect_brush_settings

    brush_window = _open_holding(window, "apply_colormap", _colormap_document())
    light = window.palette_preview_dock.light_action
    modes = brush_window.take_hold()
    window._close_effect_brush_window()
    assert not light.isChecked()

    def broken(*_args, **_kwargs):
        raise RuntimeError("no window")

    monkeypatch.setitem(effect_brush_settings.BRUSH_WINDOWS, "apply_colormap", broken)
    with pytest.raises(RuntimeError):
        window._open_effect_brush_window(window._operation("apply_colormap"), None, None, modes)
    assert window._effect_brush_window is None
    assert light.isChecked()


def test_a_hold_dropped_without_a_release_is_not_kept_alive(qapp):
    import gc
    import weakref

    from PyQt5.QtWidgets import QAction

    from daubed.ui.palette_preview_dock import ModesHeldOff

    action = QAction("Light", None, checkable=True)
    action.setChecked(True)
    holder = ModesHeldOff((action,))
    assert not action.isChecked() and holder in ModesHeldOff._live
    gone = weakref.ref(holder)
    del holder
    gc.collect()
    assert gone() is None


def test_a_row_edit_on_a_loaded_file_is_stored_painted_and_remembered(window, tmp_path):
    from tests.test_apply_colormap_dialog import row_of, write_lump

    path = write_lump(tmp_path)
    brush_window = _open_holding(window, "apply_colormap", _colormap_document(), light=False)
    brush_window.load_path(str(path))
    brush_window._resettable["row"][1].setValue(5)
    operation = window._operation("apply_colormap")
    assert operation.option("source") == "loaded"
    assert operation.option("row") == 5 and tuple(operation.option("remap")) == row_of(5)
    assert window._colormap_recent and window._colormap_recent[0] == str(path)
    _cover(window, "apply_colormap")
    np.testing.assert_array_equal(
        window._document.active_layer.pixels,
        _applied("apply_colormap", dict(operation.options), _colormap_document()),
    )


def test_the_loaded_file_and_table_survive_a_layer_switch(window, tmp_path):
    path, fog = _two_table_wad(tmp_path)
    brush_window = _open_holding(window, "apply_colormap", _colormap_document(2), light=False)
    brush_window.load_path(str(path))
    brush_window.table_combo.setCurrentIndex(1)
    brush_window._resettable["row"][1].setValue(4)
    operation = window._operation("apply_colormap")
    assert tuple(operation.option("remap")) == tuple(int(i) for i in fog[4])
    _switch_layer(window)
    replacement = window._effect_brush_window
    assert replacement is not brush_window
    assert replacement.table_combo.currentIndex() == 1
    assert replacement.file_name.text() == "two.wad"
    assert replacement._follows
    replacement._resettable["row"][1].setValue(7)
    assert tuple(operation.option("remap")) == tuple(int(i) for i in fog[7])


def test_a_menu_run_at_another_row_lands_held_and_stores_nothing_back(
    window, tmp_path, monkeypatch,
):
    from daubed.ui.apply_colormap_dialog import ApplyColormapDialog
    from tests.test_apply_colormap_dialog import row_of, write_lump

    path = write_lump(tmp_path)
    brush_window = _open_holding(window, "apply_colormap", _colormap_document(), light=False)
    brush_window.load_path(str(path))
    brush_window._resettable["row"][1].setValue(3)

    def run_at_row_seven(dialog):
        dialog.load_path(str(path))
        dialog._resettable["row"][1].setValue(7)
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(ApplyColormapDialog, "exec_", run_at_row_seven)
    window.run_operation("apply_colormap")
    operation = window._operation("apply_colormap")
    assert operation.option("row") == 7 and tuple(operation.option("remap")) == row_of(7)
    stored = []
    real_store = brush_window._store
    brush_window._store = lambda values: stored.append(values) or real_store(values)
    _activate(brush_window)
    assert brush_window._resettable["row"][1].spin.value() == 7
    assert stored == []
    assert tuple(operation.option("remap")) == row_of(7)


def test_a_row_stored_without_its_remap_lands_held_and_stores_nothing_back(window, tmp_path):
    """A resync lands only the keys that moved: a `row` with no `remap` must
    not re-derive `remap` from the window's loaded file."""
    from tests.test_apply_colormap_dialog import row_of, write_lump

    path = write_lump(tmp_path)
    brush_window = _open_holding(window, "apply_colormap", _colormap_document(), light=False)
    brush_window.load_path(str(path))
    brush_window._resettable["row"][1].setValue(3)
    assert window._store_operation_values("apply_colormap", {"row": 7})
    stored = []
    real_store = brush_window._store
    brush_window._store = lambda values: stored.append(values) or real_store(values)
    _activate(brush_window)
    assert brush_window._resettable["row"][1].spin.value() == 7
    assert not brush_window._follows
    assert brush_window._resettable["remap"][1].text().startswith("Held row 7")
    assert stored == []
    assert tuple(window._operation("apply_colormap").option("remap")) == row_of(3)


def test_a_fade_stored_elsewhere_keeps_the_window_following_its_file(window, tmp_path):
    from tests.test_apply_colormap_dialog import row_of, write_lump

    path = write_lump(tmp_path)
    brush_window = _open_holding(window, "apply_colormap", _colormap_document(), light=False)
    brush_window.load_path(str(path))
    brush_window._resettable["row"][1].setValue(3)
    assert window._store_operation_values("apply_colormap", {"fade": (10, 20, 30, 255)})
    stored = []
    real_store = brush_window._store
    brush_window._store = lambda values: stored.append(values) or real_store(values)
    _activate(brush_window)
    assert tuple(brush_window.values()["fade"][:3]) == (10, 20, 30)
    assert brush_window._follows
    assert not brush_window._resettable["remap"][1].text().startswith("Held row")
    assert stored == []
    assert tuple(window._operation("apply_colormap").option("remap")) == row_of(3)


def test_recent_colormaps_reach_the_open_window_on_activate(window, tmp_path):
    from tests.test_apply_colormap_dialog import write_lump

    brush_window = _open_holding(window, "apply_colormap", _colormap_document(), light=False)
    assert not brush_window.recent.isEnabled()
    window._remember_colormap(str(write_lump(tmp_path)))
    _activate(brush_window)
    assert brush_window.recent.isEnabled()
    assert [a.data() for a in brush_window.recent_menu.actions()] == window._colormap_recent


def test_the_colormap_landings_are_counted_again_after_a_stroke(window, monkeypatch):
    from daubed.ui import apply_colormap_dialog

    brush_window = _open_holding(window, "apply_colormap", _colormap_document(), light=False)
    _set(brush_window._resettable["row"][1], 16)
    counted = []
    real = apply_colormap_dialog.count_landings
    monkeypatch.setattr(
        apply_colormap_dialog, "count_landings", lambda *a, **k: counted.append(a) or real(*a, **k),
    )
    _activate(brush_window)
    assert counted == []
    _cover(window, "apply_colormap")
    _activate(brush_window)
    assert len(counted) == 1


def test_a_translation_that_does_not_parse_is_not_stored_shows_once_and_the_last_paints(window):
    brush_window = _open_holding(
        window, "apply_translation", _colormap_document(), light=False,
    )
    box = brush_window._resettable["translation"][1]
    box.setPlainText('"0:255=255:0"')
    operation = window._operation("apply_translation")
    good = operation.option("translation")
    assert good == '"0:255=255:0"'
    box.setPlainText('"0:255="')
    assert operation.option("translation") == good
    assert brush_window.error.isVisibleTo(brush_window) and brush_window.error.text()
    assert not brush_window._store_refusal_label.isVisibleTo(brush_window)
    assert brush_window._store_refusal_label.text() == ""
    _cover(window, "apply_translation")
    np.testing.assert_array_equal(
        window._document.active_layer.pixels,
        _applied("apply_translation", dict(operation.options), _colormap_document()),
    )


@pytest.mark.parametrize("effect", ["apply_colormap", "apply_translation"])
def test_the_remap_settings_tip_is_the_windows_and_a_sync_keeps_the_window(window, effect):
    from daubed.ui import main_window

    brush_window = _open_holding(window, effect, _colormap_document(), light=False)
    assert _settings(window).statusTip() == main_window.EFFECT_BRUSH_SETTINGS_TIP
    assert brush_window.windowTitle().endswith("(Effect Brush)")
    window._sync_effect_brush_settings()
    assert window._effect_brush_window is brush_window


TUNED_WINDOWS = [
    ("blur", _noise_document, None),
    ("levels", _noise_document, _move_levels),
    ("hue_saturation", _noise_document, _move_hue_saturation),
    ("match_colours", _warm_second_layer, _pick_source),
    ("shift_to_target", _noise_document, _move_shift_to_target),
]


def _painted_and_showing(window, effect: str, make, move):
    """The window open over `make()`, tuned off its defaults (where they paint
    nothing, the stroke records nothing to undo), one stroke painted, active."""
    brush_window = _open_on(window, effect, make())
    if move is not None:
        move(brush_window)
    _cover(window, effect)
    assert window._document.history.can_undo
    _activate(brush_window)
    assert window.canvas.preview is not None
    return brush_window


@pytest.mark.parametrize("change", ["undo", "deselect"])
@pytest.mark.parametrize(("effect", "make", "move"), TUNED_WINDOWS)
def test_one_undo_or_deselect_under_the_active_window_shows_one_new_preview(
    window, monkeypatch, effect, make, move, change,
):
    """The action sweep after either reaches the window's sync twice; a
    second build of the same preview doubles the wait on a large image."""
    _painted_and_showing(window, effect, make, move)
    if change == "deselect":
        window.select_all()
    canvas = window.canvas
    shown = []
    real = canvas.set_preview
    monkeypatch.setattr(canvas, "set_preview", lambda spec: shown.append(spec) or real(spec))
    getattr(window, change)()
    assert len([spec for spec in shown if spec is not None]) == 1
    assert canvas.preview is shown[-1]


@pytest.mark.parametrize(("effect", "make", "move"), TUNED_WINDOWS[1:])
def test_the_preview_after_an_undo_is_the_effect_over_the_image_put_back(
    window, effect, make, move,
):
    from daubed.core.flatten import flatten_rgba
    from daubed.core.geometry import Rect
    from daubed.core.preview import previewed_window

    _painted_and_showing(window, effect, make, move)
    window.undo()
    document = window._document
    np.testing.assert_array_equal(document.active_layer.pixels, make().active_layer.pixels)
    expected = make()
    operation = OPERATIONS[effect]()
    for name, value in window._operation(effect).options.items():
        operation.set_option(name, value)
    assert operation.apply(expected, operation.options)
    np.testing.assert_array_equal(
        previewed_window(document, window.canvas.preview, Rect(0, 0, SIDE, SIDE)),
        flatten_rgba(expected.layers, expected.size),
    )
