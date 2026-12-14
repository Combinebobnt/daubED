"""Regions from This Image, the Recolour Wizard's picker of an image's colour
groups, and the wizard's side of it: adding the groups as regions, and the
Undo that takes such an add back."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QDialog, QDialogButtonBox

from daubed.core import colour_words, target_solve
from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.recolour_regions import KIND_COLOUR, KIND_INDICES, KIND_REST, Region
from daubed.core.selection import Selection
from daubed.ui import prompts
from daubed.ui.recolour_region_picker import (
    DETAIL_FAMILIES,
    RAMPS_GROUP,
    REST_HAS_ONE,
    USE_GROUP,
    RegionPicker,
)
from daubed.ui.recolour_wizard_dialog import RecolourWizardDialog

#: Two tiers of reds, one of blues, two of greys, and a sliver of green.
GROUPS = {
    (120, 20, 20): 6, (90, 15, 15): 4,          # dark reds
    (200, 60, 60): 8, (210, 70, 65): 6,         # reds
    (40, 60, 200): 10, (50, 70, 210): 5,        # blues
    (128, 128, 128): 5, (60, 60, 60): 3,        # greys, dark greys
}


def _groups_doc(extra=()) -> Document:
    colours = [c for c, n in GROUPS.items() for _ in range(n)] + list(extra)
    pixels = np.full((1, len(colours), 4), 255, dtype=np.uint8)
    pixels[0, :, :3] = colours
    layer = Layer(pixels=pixels, name="L0")
    return Document(Size(len(colours), 1), PixelKind.RGBA8, layers=[layer])


def _item(picker, text):
    return next(i for i in picker._items() if i.text(0) == text)


def _labels(picker):
    return [i.text(0) for i in picker._items()]


def _tick(picker, *texts):
    for text in texts:
        _item(picker, text).setCheckState(0, Qt.Checked)


def _ok(picker):
    return picker.buttons.button(QDialogButtonBox.Ok)


@pytest.fixture
def run_picker(monkeypatch):
    """Run `script(picker)` inside the picker's `exec_`, then answer."""
    seen = []

    def drive(script, answer=QDialog.Accepted):
        def exec_(self):
            seen.append(self)
            script(self)
            return answer

        monkeypatch.setattr(RegionPicker, "exec_", exec_)
        return seen

    return drive


@pytest.fixture
def undo_answers(monkeypatch):
    """Answers the Undo-over-edits prompt from a list, recording each ask."""
    asked = []

    def answer(answers):
        replies = iter(answers)

        def confirm(_parent, action):
            asked.append(action)
            return next(replies)

        monkeypatch.setattr(prompts, "confirm_undo_over_edits", confirm)
        return asked

    return answer


# The picker alone


def test_the_list_is_the_census_with_slivers_left_out(qapp):
    # One green pixel in 48 is about 2 %; three greys in 1,000 would be under 1 %.
    samples = target_solve.gather(_groups_doc(extra=[(40, 200, 60)]))
    picker = RegionPicker(None, samples)
    assert _labels(picker) == [
        "Reds", "Dark reds", "Reds", "Blues", "Greys", "Dark greys", "Greys", "Greens"]
    assert _item(picker, "Blues").text(1) == "31%"
    picker.detail.setCurrentText(DETAIL_FAMILIES)
    assert _labels(picker) == ["Reds", "Blues", "Greys", "Greens"]

    tiny = target_solve.Samples(
        np.array([(200, 60, 60), (40, 200, 60)], dtype=np.uint8), np.array([999.0, 1.0]))
    assert _labels(RegionPicker(None, tiny)) == ["Reds"]


def test_ticking_a_family_unticks_its_tiers_and_a_tier_its_family(qapp):
    picker = RegionPicker(None, target_solve.gather(_groups_doc()))
    reds = picker.tree.topLevelItem(0)
    dark, plain = reds.child(0), reds.child(1)
    _tick(picker, "Dark reds")
    plain.setCheckState(0, Qt.Checked)
    assert _ok(picker).text() == "Add 2 Regions"
    def ticks():
        return [i.checkState(0) == Qt.Checked for i in (reds, dark, plain)]

    reds.setCheckState(0, Qt.Checked)
    assert ticks() == [True, False, False]
    dark.setCheckState(0, Qt.Checked)
    assert ticks() == [False, True, False]
    assert _ok(picker).text() == "Add 1 Region" and _ok(picker).isEnabled()
    dark.setCheckState(0, Qt.Unchecked)
    assert not _ok(picker).isEnabled()


def test_switching_detail_never_leaves_a_family_and_its_tier_both_ticked(qapp):
    picker = RegionPicker(None, target_solve.gather(_groups_doc()))
    _tick(picker, "Dark reds", "Blues")
    picker.detail.setCurrentText(DETAIL_FAMILIES)
    assert [c.key for c in picker.ticked()] == [("blues", None)]
    picker.tree.topLevelItem(0).setCheckState(0, Qt.Checked)
    picker.detail.setCurrentIndex(1)
    assert [c.key for c in picker.ticked()] == [("reds", None), ("blues", None)]


def test_each_ticked_group_becomes_a_named_fitted_region(qapp):
    samples = target_solve.gather(_groups_doc())
    picker = RegionPicker(None, samples)
    _tick(picker, "Dark reds", "Blues", "Dark greys")
    regions = picker.regions()
    assert [r.name for r in regions] == ["Dark reds", "Blues", "Dark greys"]
    nodes = {(n.family, n.tier): n for top in colour_words.census(samples)
             for n in (top, *top.children)}
    assert regions[0] == replace(
        colour_words.fitted(nodes[("reds", "dark")], samples).region, name="Dark reds")
    # One colour has no extent to fit: Pick from Image's band round it.
    assert regions[2] == replace(colour_words.picked_band((60, 60, 60)), name="Dark greys")
    # The ticked rows say what they reach.
    assert _item(picker, "Dark reds").text(2).startswith("hue ")
    assert "lightness" in _item(picker, "Dark reds").text(2)
    assert _item(picker, "Reds").text(2) == ""


def test_the_choose_one_form_returns_the_selected_group(qapp):
    picker = RegionPicker(None, target_solve.gather(_groups_doc()), choose_one=True)
    assert picker.rest_box.isHidden()
    assert all(i.data(0, Qt.CheckStateRole) is None for i in picker._items())
    assert _ok(picker).text() == USE_GROUP and not _ok(picker).isEnabled()
    picker.tree.setCurrentItem(_item(picker, "Dark greys"))
    assert _ok(picker).isEnabled()
    assert picker.chosen().label == "Dark greys"
    assert picker.region_of(picker.chosen()).name == "Dark greys"


def _ramp_doc() -> Document:
    # The transparent index is 5, not 0, and three pixels use it.
    entries = [(255 - 30 * i, 40 - 4 * i, 40 - 4 * i, 255) for i in range(5)]    # 0..4 reds
    entries += [(0, 0, 0, 0)]                                                     # 5
    entries += [(40 + 20 * i, 40 + 20 * i, 200, 255) for i in range(3)]           # 6..8 blues
    palette = Palette(entries=np.array(entries, dtype=np.uint8))
    pixels = np.array([[0, 1, 2, 3, 4, 6, 7, 8, 5, 5, 5]], dtype=np.uint8)
    return Document(Size(11, 1), PixelKind.INDEX8, layers=[Layer(pixels=pixels, name="L0")],
                    palette=palette)


def test_an_indexed_image_also_lists_its_palette_ramps(qapp):
    from daubed.core.palette_ops import index_counts

    doc = _ramp_doc()
    picker = RegionPicker(None, target_solve.gather(doc), palette=doc.palette,
                          counts=index_counts(doc))
    group = picker.tree.topLevelItem(picker.tree.topLevelItemCount() - 1)
    assert group.text(0) == RAMPS_GROUP
    assert [group.child(i).text(0) for i in range(group.childCount())] == ["Reds 0 to 4"]
    # 5 of the 8 visible pixels: the transparent ones are no one's share.
    assert group.child(0).text(1) == "62%"
    _tick(picker, "Reds 0 to 4")
    assert picker.regions() == [
        Region(KIND_INDICES, first_index=0, last_index=4, name="Reds 0 to 4")]
    assert _item(picker, "Reds 0 to 4").text(2) == "5 palette entries"
    # The choose-one form returns a colour group, which a ramp is not.
    chooser = RegionPicker(None, target_solve.gather(doc), palette=doc.palette,
                           counts=index_counts(doc), choose_one=True)
    assert RAMPS_GROUP not in [chooser.tree.topLevelItem(i).text(0)
                               for i in range(chooser.tree.topLevelItemCount())]


def test_switching_detail_keeps_the_selected_row_or_drops_its_outline(qapp):
    shown = []
    picker = RegionPicker(None, target_solve.gather(_groups_doc()),
                          reach=lambda region: region.name, outline=shown.append)
    picker.tree.setCurrentItem(_item(picker, "Blues"))
    picker.detail.setCurrentText(DETAIL_FAMILIES)
    assert picker.chosen().label == "Blues" and shown[-1] == "Blues"
    picker.detail.setCurrentIndex(1)
    picker.tree.setCurrentItem(_item(picker, "Dark reds"))
    assert shown[-1] == "Dark reds"
    picker.detail.setCurrentText(DETAIL_FAMILIES)
    assert picker.chosen() is None and shown[-1] is None


# The wizard's side


def _wizard(window, doc=None, *regions):
    from daubed.core.recolour_regions import Recipe

    recipe = Recipe("t", "T", regions) if regions else None
    return RecolourWizardDialog(window, doc or _groups_doc(), recipe)


def test_from_this_image_adds_the_ticked_groups_above_everything_else(window, run_picker):
    d = _wizard(window, None, Region(KIND_COLOUR, name="Mine"), Region(KIND_REST))
    seen = run_picker(lambda p: _tick(p, "Dark reds", "Blues"))
    assert d.open_region_picker()
    assert not seen[0].rest_box.isEnabled() and seen[0].rest_box.toolTip() == REST_HAS_ONE
    regions = d.recipe().regions
    assert [r.label for r in regions] == ["Mine", "Dark reds", "Blues", "Everything else"]
    assert regions[1] == seen[0].regions()[0]
    assert [r.auto_named for r in d._regions] == [False, True, True, False]
    assert d._selected == 1
    assert d.region_list.item(1).text().startswith("Dark reds")
    assert not d.undo_button.isHidden() and d.undo_button.text() == "Undo Add 2 Regions"
    d.reject()


def test_the_undo_buttons_row_has_its_height_before_it_appears(window):
    # Under xcb the button is 2 px taller than the row's checkboxes, and the
    # window grew when it appeared; offscreen sizes them alike, so check the room.
    d = _wizard(window)
    assert d.undo_button.isHidden()
    assert d.status.minimumHeight() >= d.undo_button.sizeHint().height()
    d.reject()


def test_also_add_everything_else_appends_it(window, run_picker):
    d = _wizard(window)

    def script(picker):
        picker.rest_box.setChecked(True)
        assert _ok(picker).text() == "Add 1 Region" and _ok(picker).isEnabled()
        _tick(picker, "Blues")
        assert _ok(picker).text() == "Add 2 Regions"

    run_picker(script)
    assert d.open_region_picker()
    assert [r.kind for r in d.recipe().regions][-2:] == [KIND_COLOUR, KIND_REST]
    assert d.undo_button.text() == "Undo Add 2 Regions"
    d.reject()


def test_a_cancelled_picker_adds_nothing(window, run_picker):
    d = _wizard(window)
    before = d.draft()
    run_picker(lambda p: _tick(p, "Blues"), answer=QDialog.Rejected)
    assert not d.open_region_picker()
    assert d.draft() == before and d.undo_button.isHidden()
    d.reject()


def _with_an_unticked_step(window):
    d = _wizard(window)
    d.add_step("invert", edit=False)
    d.add_step("posterize", edit=False)
    d.set_enabled(1, False)
    return d


def test_undo_restores_the_draft_unticked_steps_included(window, run_picker, undo_answers):
    asked = undo_answers([])
    d = _with_an_unticked_step(window)
    before = d.draft()
    run_picker(lambda p: _tick(p, "Dark reds", "Blues", "Greys"))
    d.open_region_picker()
    # Selecting another region is not an edit, so Undo does not ask.
    d.select_region(0)
    d.select_region(2)
    assert d.undo_fill()
    assert asked == []
    assert replace(d.draft(), selected=0) == replace(before, selected=0)
    assert d.rows()[1] == (d.rows()[1][0], False)
    assert d.undo_button.isHidden()
    assert not d.undo_fill()
    d.reject()


def test_each_add_undoes_separately(window, run_picker):
    d = _wizard(window)
    first = d.draft()
    run_picker(lambda p: _tick(p, "Blues"))
    d.open_region_picker()
    d.select_region(0)
    second = d.draft()
    run_picker(lambda p: _tick(p, "Dark reds", "Greys"))
    d.open_region_picker()
    assert d.undo_button.text() == "Undo Add 2 Regions"
    d.undo_fill()
    # The selection comes back too.
    assert d.draft() == second and d._selected == 0
    assert d.undo_button.text() == "Undo Add 1 Region"
    d.undo_fill()
    assert d.draft() == first
    d.reject()


def test_undo_over_a_hand_edit_asks_and_declining_keeps_it(window, run_picker, undo_answers):
    asked = undo_answers([False, True])
    d = _wizard(window)
    before = d.draft()
    run_picker(lambda p: _tick(p, "Blues"))
    d.open_region_picker()
    d.add_step("invert", edit=False)
    edited = d.draft()
    assert not d.undo_fill()
    assert asked == ["Add 1 Region"]
    assert d.draft() == edited and d.undo_button.text() == "Undo Add 1 Region"
    assert d.undo_fill()
    assert len(asked) == 2
    assert replace(d.draft(), selected=0) == replace(before, selected=0)
    d.reject()


def test_loading_a_recipe_empties_the_undo_stack(window, run_picker):
    d = _wizard(window)
    run_picker(lambda p: _tick(p, "Blues"))
    d.open_region_picker()
    d.load_recipe(d.recipe())
    assert d.undo_button.isHidden() and not d.undo_fill()
    d.reject()


def test_the_selected_row_is_outlined_and_closing_puts_back_the_wizards(window, run_picker,
                                                                        monkeypatch):
    shown = []
    real = window.canvas.set_selection_preview

    def capture(selection, **kwargs):
        shown.append(selection)
        real(selection, **kwargs)

    doc = _groups_doc()
    d = _wizard(window, doc)
    assert not d.show_box.isChecked()
    monkeypatch.setattr(window.canvas, "set_selection_preview", capture)
    outlined = []

    def script(picker):
        picker.tree.setCurrentItem(_item(picker, "Dark reds"))
        outlined.append(shown[-1])
        region = picker.region_of(_item(picker, "Dark reds").data(0, Qt.UserRole))
        outlined.append(Selection.from_coverage(doc.rect, d.runner.reach_of(region)))

    run_picker(script, answer=QDialog.Rejected)
    d.open_region_picker()
    assert outlined[0] is not None and outlined[0] == outlined[1]
    assert shown[-1] is None
    d.reject()
