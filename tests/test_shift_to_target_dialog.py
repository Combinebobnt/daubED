"""Shift to Target's dialog: readout, Use Current and the target picker."""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import QPoint

from daubed.core import target_solve as ts
from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.preview import previewed_window
from daubed.ops.shift_to_target import NOTHING_TO_MEASURE_REASON, ShiftToTargetOperation
from daubed.ui import modal_pick
from daubed.ui.custom_dialogs import dialog_for
from daubed.ui.shift_to_target_dialog import TRANSPARENT_PICK, ShiftToTargetDialog

ENTRIES = np.array([
    [200, 40, 40, 255], [160, 60, 50, 255], [0, 0, 0, 0], [90, 30, 20, 255],
], dtype=np.uint8)


def _indexed_doc():
    pixels = np.array([[0, 0, 1], [3, 2, 1]], dtype=np.uint8)
    return Document(size=Size(3, 2), kind=PixelKind.INDEX8, palette=Palette(ENTRIES.copy()),
                    layers=[Layer(pixels=pixels, name="L")])


def _rgba_doc():
    rng = np.random.default_rng(2)
    pixels = np.zeros((6, 8, 4), dtype=np.uint8)
    pixels[..., :3] = np.clip(np.array((60, 120, 170)) + rng.integers(-30, 31, (6, 8, 3)), 0, 255)
    pixels[..., 3] = 255
    return Document(size=Size(8, 6), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L")])


@pytest.fixture
def make(qapp):
    dialogs = []

    def build(document, **kwargs):
        dialog = ShiftToTargetDialog(ShiftToTargetOperation(), document, **kwargs)
        dialogs.append(dialog)
        return dialog

    yield build
    for dialog in dialogs:
        dialog.close()
        dialog.deleteLater()
    qapp.processEvents()


def test_the_key_is_registered():
    assert dialog_for("shift_to_target") is ShiftToTargetDialog


def test_readout_shows_now_then_after_for_the_ticked_figures(make):
    doc = _indexed_doc()
    dialog = make(doc)
    now = ts.statistics(ts.gather(doc))
    expected_now = (f"Now: hue {round(now.hue) % 360} deg, saturation {round(now.saturation)} %, "
                    f"lightness {round(now.lightness)} %")
    assert dialog.readout.text() == expected_now
    dialog._apply_preset({"match_hue": True, "hue": 120})
    lines = dialog.readout.text().split("\n")
    assert lines[0] == expected_now
    assert lines[1].startswith("After: hue ") and "saturation" not in lines[1]
    after = int(lines[1].split()[2])
    assert abs(ts._wrap(after - 120)) <= ts.HUE_OFF_TARGET


def test_readout_names_why_there_is_nothing_to_measure(make):
    doc = Document(size=Size(2, 2), kind=PixelKind.RGBA8,
                   layers=[Layer(pixels=np.zeros((2, 2, 4), dtype=np.uint8), name="L")])
    assert make(doc).readout.text() == NOTHING_TO_MEASURE_REASON


def test_use_current_with_every_box_ticked_leaves_the_preview_unchanged(make):
    pushed = []
    doc = _rgba_doc()
    dialog = make(doc, preview=pushed.append)
    dialog._apply_preset({"match_hue": True, "match_saturation": True, "match_lightness": True})
    dialog.use_current()
    values = dialog.values()
    assert values["match_hue"] and values["match_saturation"] and values["match_lightness"]
    spec = pushed[-1]
    if spec is not None:
        shown = previewed_window(doc, spec, doc.rect)
        np.testing.assert_array_equal(shown, doc.active_layer.pixels)
    assert dialog._operation.solution(values, doc).is_identity


def test_use_current_with_no_box_ticked_leaves_them_unticked(make):
    doc = _rgba_doc()
    dialog = make(doc)
    dialog.use_current()
    values = dialog.values()
    assert not (values["match_hue"] or values["match_saturation"] or values["match_lightness"])
    now = ts.statistics(ts.gather(doc))
    assert values["saturation"] == round(now.saturation)
    assert values["lightness"] == round(now.lightness)


@pytest.fixture
def picking(monkeypatch):
    monkeypatch.setattr(modal_pick, "picking_supported", lambda: True)


def test_a_picked_colour_fills_and_ticks_all_three(make, picking):
    dialog = make(_rgba_doc(), pick=lambda _point: (40, 200, 90, 255))
    assert dialog.pick_button.isEnabled()
    dialog._finish_pick(QPoint(1, 1))
    values = dialog.values()
    colour = np.array([[40, 200, 90]], dtype=np.uint8)
    hue, chroma, lightness = (float(v[0]) for v in ts.measure(colour))
    assert values["match_hue"] and values["match_saturation"] and values["match_lightness"]
    assert (values["hue"], values["saturation"], values["lightness"]) == (
        round(hue), round(chroma), round(lightness))


def test_a_picked_grey_leaves_hue_unticked(make, picking):
    dialog = make(_rgba_doc(), pick=lambda _point: (128, 130, 128, 255))
    dialog._apply_preset({"match_hue": True, "hue": 30})
    dialog._finish_pick(QPoint(1, 1))
    values = dialog.values()
    assert not values["match_hue"]
    assert values["match_saturation"] and values["match_lightness"]


def test_a_transparent_pick_is_refused(make, picking):
    dialog = make(_rgba_doc(), pick=lambda _point: (128, 30, 30, 0))
    before = dialog.values()
    dialog._finish_pick(QPoint(1, 1))
    assert dialog.pick_status.text() == TRANSPARENT_PICK
    assert dialog.values() == before


def test_the_pick_button_explains_itself_without_the_live_image(make):
    dialog = make(_rgba_doc())
    assert not dialog.pick_button.isEnabled()
    reason = "Picking needs the live image."
    assert dialog.pick_button.toolTip() == dialog.pick_status.text() == reason


def test_a_preset_round_trips_the_values(make):
    dialog = make(_rgba_doc())
    held = {"measure": "median", "match_hue": False, "hue": 300, "match_saturation": True,
            "saturation": 20, "lightness_by": "midtones", "strength": 40}
    dialog._apply_preset(held)
    values = dialog.values()
    assert {name: values[name] for name in held} == held
