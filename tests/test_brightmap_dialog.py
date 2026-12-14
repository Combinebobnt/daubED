"""Make Brightmap's editor, source eligibility, preview and persisted answer."""

import json
from pathlib import Path

import numpy as np
import pytest
from PyQt5.QtCore import QPoint, QSettings, Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QDialog, QSlider

from daubed.core.brightmap import BrightmapAnswer
from daubed.core.document import Document
from daubed.core.document_set import OpenDocument
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.selection import Selection
from daubed.ui import brightmap_dialog
from daubed.ui.brightmap_dialog import BrightmapDialog
from daubed.ui.settings import KEY_BRIGHTMAP_ANSWER, WindowSettings
from tests.qt_teardown import dispose


def entry(
    name="Sprite", *, indexed=True, selected=False, animated=False, size=(4, 2), colours=None,
):
    w, h = size
    if indexed:
        rgb = colours or bytes((0, 0, 0, 255, 0, 0, 0, 255, 0, 255, 160, 0))
        palette = Palette.from_rgb_bytes(rgb)
        pixels = np.ones((h, w), dtype=np.uint8)
    else:
        palette = None
        pixels = np.full((h, w, 4), 255, dtype=np.uint8)
    doc = Document(
        size=Size(w, h), kind=PixelKind.INDEX8 if indexed else PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="Image")], palette=palette,
        selection=Selection(Rect(0, 0, 1, 1)) if selected else None,
        loop_count=0 if animated else None,
    )
    doc.validate()
    return OpenDocument(doc, path=Path(f"{name}.png"))


@pytest.fixture
def dialog_for(qapp):
    made = []

    def build(active, sources=None, *, remembered=None, marked_indices=lambda: ()):
        dialog = BrightmapDialog(
            active, [active] if sources is None else sources,
            remembered=remembered, display_name=lambda source: source.path.stem,
            marked_indices=marked_indices,
        )
        made.append(dialog)
        return dialog

    yield build
    for dialog in made:
        dispose(qapp, dialog)


def _mode(dialog, mode):
    dialog.mode.setCurrentIndex(dialog.mode.findData(mode))


def _choice(dialog, mode):
    return dialog.mode.model().item(dialog.mode.findData(mode))


def test_typed_ranges_update_the_grid_and_answer(dialog_for):
    """Control: leave the grid unchanged in the text handler."""
    dialog = dialog_for(entry(), remembered=BrightmapAnswer(mode="indices"))
    dialog.ranges.setText("1 - 2, 255")
    assert dialog.grid.indices() == dialog.answer().indices == (1, 2, 255)
    assert dialog.ok_button.isEnabled()
    assert "Absent indices in Sprite: 255." in dialog.readout.text()
    assert dialog.ranges.text() == "1 - 2, 255"


def test_grid_click_canonically_updates_text_and_keeps_absent_indices(dialog_for):
    """Control: don't connect grid edits back to the ranges text."""
    dialog = dialog_for(entry(), remembered=BrightmapAnswer(mode="indices", indices=(1, 3, 255)))
    cell = dialog.grid.width() // 16
    QTest.mouseClick(dialog.grid, Qt.LeftButton, pos=QPoint(2 * cell + cell // 2, cell // 2))
    assert dialog.ranges.text() == "1-3, 255"
    assert dialog.answer().indices == (1, 2, 3, 255)


def test_hot_colours_comes_from_the_palette_and_clear_empties_both_editors(dialog_for):
    """Control: replace the palette-derived preset with a fixed or empty set."""
    dialog = dialog_for(entry(), remembered=BrightmapAnswer(mode="indices", indices=(2,)))
    assert "starting set" in dialog.hot_button.toolTip() and "blood" in dialog.hot_button.toolTip()
    dialog.hot_button.click()
    assert dialog.ranges.text() == "1, 3"
    assert dialog.answer().indices == (1, 3)
    dialog.clear_button.click()
    assert dialog.ranges.text() == ""
    assert dialog.answer().indices == ()


def test_marked_swatches_copies_the_callable_at_click_time(dialog_for):
    """Control: clear the set rather than read the callback when clicked."""
    marked = [2]
    dialog = dialog_for(
        entry(), remembered=BrightmapAnswer(mode="indices"), marked_indices=lambda: tuple(marked),
    )
    marked[:] = [0, 3]
    assert dialog.marked_button.isEnabled()
    assert "active image" in dialog.marked_button.toolTip()
    dialog.marked_button.click()
    assert dialog.ranges.text() == "0, 3"
    assert dialog.answer().indices == (0, 3)


@pytest.mark.parametrize("indexed, selected", [(True, False), (False, True), (False, False)])
def test_modes_and_unavailable_choice_tooltips_follow_source(dialog_for, indexed, selected):
    """Control: omit disabled_choices from the mode field."""
    dialog = dialog_for(entry(indexed=indexed, selected=selected))
    assert _choice(dialog, "brightness").isEnabled()
    assert _choice(dialog, "indices").isEnabled() is indexed
    assert _choice(dialog, "selection").isEnabled() is selected
    if not indexed:
        assert _choice(dialog, "indices").toolTip() == "Palette indices require an indexed image."
    if not selected:
        assert _choice(dialog, "selection").toolTip() == "Make a selection first."


def test_remembered_mode_falls_back_when_unavailable_but_other_fields_survive(dialog_for):
    value = BrightmapAnswer(mode="indices", indices=(1, 255), cutoff=111, softness=10, level=143)
    dialog = dialog_for(entry(indexed=False), remembered=value)
    assert dialog.answer() == BrightmapAnswer(indices=(1, 255), cutoff=111, softness=10, level=143)
    assert dialog.ok_button.isEnabled()


def test_each_numeric_field_has_a_slider_and_only_brightness_shows_cutoff_and_softness(dialog_for):
    """Control: remove allow_slider from field_for_option."""
    dialog = dialog_for(entry(selected=True))
    for name, tip in (("cutoff", "brightness"), ("softness", "ramp"), ("level", "brightest")):
        slider = dialog.fields[name].findChild(QSlider)
        assert slider is not None and tip in slider.toolTip()
    assert not dialog.brightness_page.isHidden() and dialog.index_page.isHidden()
    _mode(dialog, "indices")
    assert dialog.brightness_page.isHidden() and not dialog.index_page.isHidden()
    _mode(dialog, "selection")
    assert dialog.brightness_page.isHidden() and dialog.index_page.isHidden()
    assert not dialog.fields["level"].isHidden()


def test_bad_empty_and_absent_ranges_grey_ok_with_the_refusal(dialog_for):
    """Control: ignore eligibility when enabling OK."""
    dialog = dialog_for(entry(), remembered=BrightmapAnswer(mode="indices"))
    assert not dialog.ok_button.isEnabled()
    assert dialog.readout.text() == "Choose at least one palette index."
    dialog.ranges.setText("1")
    assert dialog.ok_button.isEnabled()
    dialog.ranges.setText("4-2")
    assert not dialog.ok_button.isEnabled()
    assert dialog.readout.text() == "Range 4-2 is reversed. Put the lower index first."
    assert dialog.preview.image.isNull()
    dialog.ranges.setText("255")
    assert not dialog.ok_button.isEnabled()
    assert "None of the chosen indices are in this palette." in dialog.readout.text()
    assert "Absent indices in Sprite: 255." in dialog.readout.text()
    assert dialog.answer().indices == (255,)


def test_exact_preview_count_has_no_sample_qualifier_and_does_not_edit_source(dialog_for):
    source = entry(indexed=False, selected=True)
    doc = source.document
    before = doc.layers[0].pixels.copy()
    dialog = dialog_for(source, remembered=BrightmapAnswer(mode="selection", level=120))
    assert dialog.readout.text() == "1 of 8 pixels bright (12.5%)."
    assert dialog.preview.image.pixelColor(0, 0).getRgb() == (120, 120, 120, 255)
    assert dialog.preview.image.pixelColor(3, 1).value() == 0
    dialog.ok_button.click()
    assert dialog.result() == QDialog.Accepted
    assert dialog._flat is None
    np.testing.assert_array_equal(doc.layers[0].pixels, before)
    assert doc.selection.bounds == Rect(0, 0, 1, 1)
    assert not doc.history.can_undo and not doc.history.can_redo


def test_preview_prefers_active_then_falls_back_and_caches_the_flatten(dialog_for, monkeypatch):
    """Control: flatten on every preview update rather than use the cache."""
    active = entry("Active", indexed=False, size=(1025, 3))
    fallback = entry("Fallback", indexed=False, selected=True, size=(1025, 3))
    flattens = []
    flatten = brightmap_dialog.save_flatten

    def count(doc):
        flattens.append("active" if doc is active.document else "fallback")
        return flatten(doc)

    monkeypatch.setattr(brightmap_dialog, "save_flatten", count)
    dialog = dialog_for(active, [fallback, active])
    assert dialog.readout.text().startswith("1026 of 1026 sampled pixels bright (100.0%).")
    assert dialog.preview.image.width() == 513 and dialog.preview.image.height() == 2
    dialog.fields["cutoff"].setValue(100)
    dialog.fields["softness"].setValue(12)
    assert flattens == ["active"]

    _mode(dialog, "selection")
    assert dialog.ok_button.isEnabled()
    assert "Preview: Fallback. 1 of 1026 sampled pixels bright (0.1%)." in dialog.readout.text()
    assert "1 of 2 will be made; 1 skipped." in dialog.readout.text()
    assert "Skipped: Active: Make a selection first." in dialog.batch_details.toPlainText()
    dialog.fields["level"].setValue(89)
    assert dialog.preview.image.pixelColor(0, 0).value() == 89
    assert flattens == ["active", "fallback"]


def test_batch_uses_first_eligible_palette_without_copying_active_marks(dialog_for):
    active = entry("Truecolour", indexed=False)
    animated = entry("Animation", animated=True)
    fallback = entry("First still", colours=bytes((0, 0, 0, 0, 255, 0, 255, 0, 0)))
    second = entry("Second still")
    dialog = dialog_for(
        active, [animated, active, fallback, second], remembered=BrightmapAnswer(mode="indices"),
        marked_indices=lambda: pytest.fail("must not consult marks for a different palette"),
    )
    assert _choice(dialog, "indices").isEnabled()
    assert not dialog.marked_button.isEnabled()
    assert "another image's palette" in dialog.marked_button.toolTip()
    dialog.marked_button.click()
    dialog.hot_button.click()
    assert dialog.answer().indices == (2,)
    assert "Preview: First still." in dialog.readout.text()
    assert "2 of 4 will be made; 2 skipped." in dialog.readout.text()
    text = dialog.batch_details.toPlainText()
    assert "2 selected images have a different palette from the grid's palette." in text
    assert "Indices are applied by number." in text
    assert "Skipped: Animation: Make Brightmap works on a still image" in text
    assert "Truecolour: Palette indices require an indexed image." in text


def test_batch_preserves_active_palette_even_when_preview_switches(dialog_for):
    active = entry("Active", animated=True)
    fallback = entry("Other", colours=bytes((0, 0, 0, 0, 255, 0, 255, 0, 0)))
    dialog = dialog_for(active, [fallback, active], remembered=BrightmapAnswer(mode="indices"))
    assert not dialog.ok_button.isEnabled()
    assert "0 of 2 will be made" in dialog.readout.text()
    dialog.hot_button.click()
    assert dialog.answer().indices == (1, 3)
    assert dialog.ok_button.isEnabled()
    assert "Preview: Other." in dialog.readout.text()
    text = dialog.batch_details.toPlainText()
    assert "1 selected image has a different palette from the active palette." in text
    assert "Absent indices in Other: 3." in text


def test_an_all_animated_batch_cannot_generate(dialog_for):
    active = entry("Active", animated=True)
    dialog = dialog_for(active, [active, entry("Other", animated=True)])
    assert not dialog.ok_button.isEnabled()
    assert dialog.preview.image.isNull()
    for mode in ("brightness", "selection", "indices"):
        assert not _choice(dialog, mode).isEnabled()
    reason = "Make Brightmap works on a still image"
    assert _choice(dialog, "brightness").toolTip() == reason
    assert "0 of 2 will be made; 2 skipped." in dialog.readout.text()
    assert f"Skipped: Active, Other: {reason}" in dialog.batch_details.toPlainText()


def test_many_distinct_short_palettes_do_not_push_ok_off_screen(dialog_for, qapp):
    """Without a bounded diagnostics area the distinct lines exceed the display height."""
    sources = [entry(f"Sprite {i}", colours=bytes(3 * i)) for i in range(2, 66)]
    dialog = dialog_for(
        sources[0], sources, remembered=BrightmapAnswer(mode="indices", indices=tuple(range(256))),
    )
    dialog.show()
    qapp.processEvents()
    assert dialog.minimumSizeHint().height() < 700
    assert dialog.height() < 700
    bottom_right = dialog.ok_button.mapTo(dialog, dialog.ok_button.rect().bottomRight())
    assert dialog.rect().contains(bottom_right)
    assert dialog.batch_details.verticalScrollBar().maximum() > 0
    assert "Absent indices in Sprite 65: 65-255." in dialog.batch_details.toPlainText()


def test_return_does_not_accept_invalid_range_and_escape_rejects(dialog_for):
    dialog = dialog_for(entry(), remembered=BrightmapAnswer(mode="indices", indices=(1,)))
    dialog.show()
    dialog.ranges.setFocus()
    dialog.ranges.setText("4-2")
    QTest.keyClick(dialog.ranges, Qt.Key_Return)
    assert dialog.isVisible() and dialog.result() != QDialog.Accepted
    QTest.keyClick(dialog.ranges, Qt.Key_Escape)
    assert dialog.isHidden() and dialog.result() == QDialog.Rejected


def test_last_accepted_answer_round_trips_and_is_diff_only(tmp_path, dialog_for):
    """Control: write only defaults (no round trip), or write every field (not a diff)."""
    ini = str(tmp_path / "settings.ini")
    store = WindowSettings(QSettings(ini, QSettings.IniFormat))
    answer = BrightmapAnswer(mode="indices", indices=(1, 2, 255), softness=13, level=80)
    store.brightmap_answer = answer
    store.backend.sync()
    reopened = WindowSettings(QSettings(ini, QSettings.IniFormat))
    assert reopened.brightmap_answer == answer
    assert json.loads(reopened.backend.value(KEY_BRIGHTMAP_ANSWER)) == {
        "mode": "indices", "indices": "1-2, 255", "softness": 13, "level": 80,
    }
    assert dialog_for(entry(), remembered=reopened.brightmap_answer).answer() == answer
    store.brightmap_answer = BrightmapAnswer()
    assert not store.backend.contains(KEY_BRIGHTMAP_ANSWER)


def test_corrupt_stored_answer_falls_back_to_defaults(tmp_path):
    """Control: remove the decode-error fallback."""
    store = WindowSettings(QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat))
    store.backend.setValue(KEY_BRIGHTMAP_ANSWER, "{not valid JSON")
    assert store.brightmap_answer == BrightmapAnswer()


def test_stored_fields_clamp_and_corrupt_fields_degrade_independently(tmp_path):
    store = WindowSettings(QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat))
    store.backend.setValue(KEY_BRIGHTMAP_ANSWER, json.dumps({
        "mode": ["unknown"], "cutoff": -20, "softness": 400, "level": True, "indices": "1, 300",
    }))
    assert store.brightmap_answer == BrightmapAnswer(cutoff=0, softness=128)
