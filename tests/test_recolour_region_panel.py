"""The region panel loads silently and reports edits without writing the document."""

from dataclasses import replace

import numpy as np
import pytest
from PyQt5.QtCore import QEvent, QPointF, Qt
from PyQt5.QtGui import QColor, QMouseEvent, QWindow
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QDialog, QLabel, QVBoxLayout

from daubed.core import colour_words
from daubed.core.palette import Palette
from daubed.core.palette_ops import BandBounds, HueRangeBounds
from daubed.core.recolour_regions import (
    KIND_COLOUR,
    KIND_INDICES,
    KIND_REST,
    KIND_WHOLE,
    Quick,
    Recipe,
    Region,
)
from daubed.core.target_solve import Samples
from daubed.ops.macro import MacroStep
from daubed.ops.recolour_chain import recipe_from_json
from daubed.ui import modal_pick
from daubed.ui.recolour_region_panel import RegionPanel
from tests.ops_fixtures import indexed_doc, rgba_doc


def test_loading_rows_does_not_emit_and_bar_edits_follow_the_selected_row(qapp):
    panel = RegionPanel(rgba_doc(), None)
    edits = []
    panel.regionChanged.connect(edits.append)
    region = Region(KIND_COLOUR, name="Steel", enabled=False,
                    hue=HueRangeBounds(232.5, 257, 10, 12),
                    quick=Quick(contrast=35), steps=(MacroStep("invert", {}),))
    for kind, note in ((KIND_WHOLE, "transparent ones included"),
                       (KIND_REST, "this region takes the rest")):
        panel.set_region(Region(kind))
        assert note in panel.pages.currentWidget().findChild(QLabel).text()
    panel.set_region(region)
    assert panel.hue_bar.isVisibleTo(panel)
    assert panel.hue_bar.isEnabled() and not panel.any_hue.isChecked()
    assert panel.hue_bar.label == "Steel"
    assert edits == []
    # With no wizard behind it there is nothing to aim through.
    assert panel.aim_button is None
    for key, ends in (("saturation", (20, 80, 5, 8)), ("lightness", (10, 60, 3, 7))):
        panel.band_bars[key].bounds_dragged.emit(*ends)
        region = replace(region, **{key: BandBounds(*ends)})
        assert edits[-1] == region
        assert panel.band_bars[key].bounds() == ends
        assert f"{key.capitalize()} {ends[0]} to {ends[1]} %" in panel.readout.text()
    panel.hue_bar.bounds_dragged.emit(340, 20, 15, 20)
    region = replace(region, hue=HueRangeBounds(340, 20, 15, 20))
    assert edits[-1] == region and panel.hue_bar.bounds() == (340, 20, 15, 20)
    panel.any_hue.click()
    assert not panel.hue_bar.isEnabled() and edits[-1] == replace(region, hue=None)
    assert panel.readout.text().startswith("Any hue.")
    panel.any_hue.click()
    assert edits[-1] == region
    other = Region(KIND_COLOUR, name="Laces")
    panel.set_region(other)
    assert len(edits) == 5
    panel.fields["lightness"].spin.setValue(-12)
    assert edits[-1] == replace(other, quick=Quick(lightness=-12))


def test_five_quick_fields_load_edit_persist_and_reset_individually(qapp):
    doc = indexed_doc()
    pixels, palette = doc.active_layer.pixels.copy(), doc.palette.entries.copy()
    before = list(doc.history.undo_items())
    panel = RegionPanel(doc, None)
    edits = []
    panel.regionChanged.connect(edits.append)
    region = Region(KIND_INDICES, name="Ramp", enabled=False, first_index=1, last_index=6,
                    quick=Quick(-16, 12, 8, 40, -30), steps=(MacroStep("invert", {}),))
    panel.set_region(region)
    keys = ("hue", "saturation", "lightness", "brightness", "contrast")
    assert tuple(panel.fields) == keys
    assert not edits
    for key, limits in zip(keys, ((-180, 180), (-100, 100), (-100, 100), (-255, 255), (-100, 400))):
        field = panel.fields[key]
        assert field.isEnabled() and field.value() == getattr(region.quick, key)
        assert (field.slider.minimum(), field.slider.maximum()) == limits
        assert f"Reset {key.capitalize()} to default (0" in panel.reset_buttons[key].toolTip()
        field.slider.setValue(limits[1])
        region = replace(region, quick=replace(region.quick, **{key: limits[1]}))
        assert edits[-1] == region and field.spin.value() == limits[1]
    persisted = recipe_from_json(Recipe("ramp", "Ramp", (edits[-1],)).to_json_ready(), "ramp")
    panel.set_region(persisted.regions[0])
    assert len(edits) == 5
    for key in keys:
        panel.reset_buttons[key].click()
        region = replace(region, quick=replace(region.quick, **{key: 0}))
        assert edits[-1] == region
        assert panel.fields[key].spin.value() == panel.fields[key].slider.value() == 0
    panel.reset_buttons["brightness"].click()
    assert len(edits) == 10
    assert list(doc.history.undo_items()) == before
    np.testing.assert_array_equal(doc.active_layer.pixels, pixels)
    np.testing.assert_array_equal(doc.palette.entries, palette)


def test_palette_strip_wraps_and_outlines_only_real_entries(qapp):
    entries = np.tile(np.array([23, 75, 149, 255], dtype=np.uint8), (36, 1))
    entries[5, 3] = 0
    doc = indexed_doc(Palette(entries=entries))
    panel = RegionPanel(doc, None)
    edits = []
    panel.regionChanged.connect(edits.append)
    region = Region(KIND_INDICES, name="Wrap", first_index=30, last_index=255)
    panel.set_region(region)
    strip = panel.strip
    ink = strip.palette().color(strip.foregroundRole()).rgb()
    cell = strip.cell
    image = strip.grab().toImage()
    assert image.pixelColor(1 + 5*cell + cell//2, 1 + cell//2).rgb() == QColor(200, 200, 200).rgb()
    assert image.pixelColor(1 + 30*cell, 1 + cell//2).rgb() == ink
    assert image.pixelColor(1 + 4*cell, 1 + cell + cell//2).rgb() == ink
    assert "6 palette entries" in panel.index_readout.text()
    panel.last_index.setValue(31)
    assert edits == [replace(region, last_index=31)]
    assert "2 palette entries" in panel.index_readout.text()
    image = strip.grab().toImage()
    assert image.pixelColor(1, 1 + cell + cell//2).rgb() == QColor(23, 75, 149).rgb()
    panel.first_index.setValue(39)
    assert edits[-1] == replace(region, first_index=39, last_index=39)
    assert panel.last_index.value() == 39 and "0 palette entries" in panel.index_readout.text()


@pytest.mark.parametrize("pick,reason", [(None, "live image"), (lambda _: None, "X11")])
def test_unavailable_picker_explains_why(qapp, pick, reason):
    panel = RegionPanel(rgba_doc(), pick)
    panel.set_region(Region(KIND_COLOUR))
    assert not panel.pick_button.isEnabled()
    assert reason in panel.pick_button.toolTip()


@pytest.fixture
def picker(qapp, monkeypatch, request):
    """A panel whose canvas pick answers from `answers`. Parametrised
    indirectly with "one colour", the image holds only the colour picked;
    with a `Samples`, those; by default the panel has no samples at all."""
    monkeypatch.setattr(modal_pick, "picking_supported", lambda: True)
    monkeypatch.setattr(QWindow, "setMouseGrabEnabled", lambda self, on: True)
    monkeypatch.setattr(QWindow, "setKeyboardGrabEnabled", lambda self, on: True)
    dialog = QDialog()
    dialog.setModal(True)
    answers, points, edits, given = [], [], [], []
    image = getattr(request, "param", None)

    def sample(point):
        points.append(point)
        given.append(answers.pop())
        return given[-1]

    def samples():
        if image == "one colour":
            return Samples(np.array([given[-1][:3]], dtype=np.uint8), np.ones(1))
        return image

    panel = RegionPanel(rgba_doc(), sample, dialog, samples=None if image is None else samples)
    QVBoxLayout(dialog).addWidget(panel)
    region = Region(KIND_COLOUR, name="Hat", hue=HueRangeBounds(120, 145, 5, 3),
                    quick=Quick(lightness=8))
    panel.set_region(region)
    panel.regionChanged.connect(edits.append)
    dialog.show()
    QApplication.processEvents()
    try:
        yield dialog, panel, region, answers, points, edits
    finally:
        dialog.close()


@pytest.mark.parametrize("rgba,hue,sat,light", [
    ((204, 51, 51, 255), HueRangeBounds(345, 15, 15, 15), BandBounds(40, 80, 10, 10),
     BandBounds(30, 70, 10, 10)),
    ((25, 0, 0, 255), None, BandBounds(0, 10, 0, 10), BandBounds(0, 25, 10, 10)),
    ((0, 255, 0, 255), HueRangeBounds(105, 135, 15, 15), BandBounds(80, 100, 10, 10),
     BandBounds(30, 70, 10, 10)),
], ids=("wrapped-red", "low-chroma", "green"))
@pytest.mark.parametrize("picker", [None, "one colour"], indirect=True,
                         ids=("no-samples", "nothing-to-fit"))
def test_canvas_pick_sets_a_fixed_band_with_nothing_to_fit(picker, rgba, hue, sat, light):
    dialog, panel, region, answers, points, edits = picker
    answers.append(rgba)
    assert panel.pick_button.isEnabled() and "Esc cancels" in panel.pick_button.toolTip()
    picked = []
    panel.picked.connect(picked.append)
    global_pos = _click_canvas(dialog, panel)
    assert points == [global_pos]
    assert edits == [replace(region, hue=hue, saturation=sat, lightness=light)]
    assert picked == [rgba[:3]]
    assert panel.any_hue.isChecked() == (hue is None)
    assert panel.hue_bar.isEnabled() == (hue is not None)


def _click_canvas(dialog, panel):
    panel.pick_button.click()
    pos = QPointF(-20, -20)
    global_pos = dialog.mapToGlobal(pos.toPoint())
    press = QMouseEvent(QEvent.MouseButtonPress, pos, QPointF(global_pos),
                        Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
    QApplication.sendEvent(dialog.windowHandle(), press)
    return global_pos


_DARK_REDS = [(110, 20, 20), (90, 10, 15), (130, 30, 25)]
_PLAIN_REDS = [(200, 60, 60), (190, 50, 45)]


@pytest.mark.parametrize(
    "picker", [Samples(np.array(_DARK_REDS + _PLAIN_REDS, dtype=np.uint8), np.ones(5))],
    indirect=True, ids=("two-tiers",))
def test_canvas_pick_fits_the_picked_colours_group_in_the_image(picker):
    dialog, panel, region, answers, _points, edits = picker
    answers.append((*_DARK_REDS[0], 255))
    assert "group" in panel.pick_button.toolTip()
    _click_canvas(dialog, panel)
    fit = colour_words.fitted(_DARK_REDS[0], panel._samples()).region
    assert edits == [replace(region, hue=fit.hue, saturation=fit.saturation,
                             lightness=fit.lightness)]
    weights = colour_words.reach(edits[-1], np.array(_DARK_REDS + _PLAIN_REDS, np.uint8))
    assert np.all(weights[:3] == 1) and np.all(weights[3:] == 0)


def test_escape_during_pick_cancels_only_the_pick(picker):
    dialog, panel, _, _, points, edits = picker
    panel.pick_button.click()
    assert QApplication.overrideCursor().shape() == Qt.CrossCursor
    QTest.keyClick(dialog, Qt.Key_Escape)
    assert QApplication.overrideCursor() is None
    assert dialog.isVisible() and not points and not edits
    QTest.keyClick(dialog, Qt.Key_Escape)
    assert not dialog.isVisible()
