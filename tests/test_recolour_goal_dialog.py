"""The Recolour Goal dialog and the wizard's side of it: a goal fills the
wizard's ordinary controls, Undo Goal takes the fill back, and a goal-made
region keeps its goal to reopen and change, never stacking a second."""

from __future__ import annotations

import json
from dataclasses import fields, replace

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialog

from daubed.core import colour_words, target_solve
from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.recolour_goals import (
    CHANGE_COLOUR,
    COLOUR,
    MIDTONES_DARKER,
    SHADE,
    TINT,
    GoalTarget,
)
from daubed.core.recolour_regions import KIND_COLOUR, KIND_REST, Region
from daubed.ops.recolour_chain import as_recipe
from daubed.ui import prompts
from daubed.ui.recolour_goal_dialog import (
    EDITED_WARNING,
    NewRegion,
    RecolourGoalDialog,
)
from daubed.ui.recolour_wizard_dialog import EDITED_SINCE, RecolourWizardDialog

#: Dark reds, mid greys and light greys: opaque truecolour.
COLOURS = {
    (110, 20, 20): 4, (90, 10, 15): 4, (120, 30, 25): 2,
    (128, 128, 128): 5, (200, 200, 200): 3,
}


def _doc() -> Document:
    colours = [c for c, n in COLOURS.items() for _ in range(n)]
    pixels = np.full((1, len(colours), 4), 255, dtype=np.uint8)
    pixels[0, :, :3] = colours
    return Document(Size(len(colours), 1), PixelKind.RGBA8, layers=[Layer(pixels=pixels)])


def _group(doc, family) -> NewRegion:
    """The census group `family` as Make's From This Image would return it."""
    samples = target_solve.gather(doc)
    node = next(n for n in colour_words.census(samples) if n.family == family)
    region = replace(colour_words.fitted(node, samples).region, name=node.label)
    return NewRegion(region, node.share, node.colour)


def _wizard(window, *regions):
    d = RecolourWizardDialog(window, _doc())
    if regions:
        d.load_recipe(replace(as_recipe(()), regions=tuple(regions)))
    return d


@pytest.fixture
def goal(monkeypatch):
    """`goal(d, script, answer)`: open the wizard's goal dialog, run
    `script(dialog)` inside its `exec_`, then answer. Returns what
    `open_goal` did and keeps each dialog in `.seen`."""
    seen = []

    def run(d, script, answer=QDialog.Accepted):
        def exec_(self):
            seen.append(self)
            script(self)
            return answer

        monkeypatch.setattr(RecolourGoalDialog, "exec_", exec_)
        return d.open_goal()

    run.seen = seen
    return run


def _to(dialog, family=None, tier=None, *, rgb=None):
    target = GoalTarget.colour(rgb) if rgb else GoalTarget.word(family, tier)
    if rgb:
        dialog._set_colour_target(rgb)
        dialog._target_changed()
    else:
        dialog.target.setCurrentIndex(dialog._index_of(target))


def _change(make=None, family="blues", tier=None, *, keep_light=None, rgb=None, verb=None):
    def script(dialog):
        if make is not None:
            dialog.set_make(make)
        dialog.verb.setCurrentText(verb or CHANGE_COLOUR)
        _to(dialog, family, tier, rgb=rgb)
        if keep_light is not None:
            dialog.keep_light.setChecked(keep_light)
    return script


def _names(d):
    return [r.criterion.label for r in d._regions]


def test_ok_fills_the_wizard_and_cancel_leaves_the_draft(window, goal):
    d = _wizard(window)
    before = d.draft()
    reds = _group(d._document, "reds")
    assert not goal(d, _change(reds), QDialog.Rejected)
    # The dialog solved and previewed on trial copies, never on the wizard's rows.
    assert d.draft() == before
    assert d.undo_button.isHidden()

    assert goal(d, _change(reds))
    assert len(d._regions) == 2 and d._selected == 1
    row = d._regions[1]
    assert row.criterion.quick.hue != 0
    assert d.region_panel.fields["hue"].value() == row.criterion.quick.hue
    assert row.goal is not None and row.goal.base == row.criterion.quick.__class__()
    assert "Goal: change colour to blue, keep light, dark and vividness" in (
        d.region_list.item(1).text())
    # Changing that goal and cancelling: the trial took the goal back on a copy.
    d.add_step("invert", edit=False)
    filled = d.draft()
    assert not goal(d, _change(verb=SHADE), QDialog.Rejected)
    assert d.draft() == filled
    d.reject()


def test_the_region_is_named_by_what_its_colours_become(window, goal, monkeypatch):
    from PyQt5.QtWidgets import QInputDialog

    d = _wizard(window)
    reds = _group(d._document, "reds")
    goal(d, _change(reds))
    assert _names(d)[1] == "Dark reds to dark blue"
    # Changed in place: measured from the colours, never from the name it has.
    goal(d, _change(keep_light=False))
    assert _names(d)[1] == "Dark reds to blue"
    goal(d, _change(family="blues", tier="light"))
    assert _names(d)[1] == "Dark reds to light blue"
    assert len(d._regions) == 2

    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Cape", True))
    d.rename_region()
    goal(d, _change())
    assert _names(d)[1] == "Cape"
    assert d._regions[1].goal is not None
    d.reject()


def test_the_goals_step_goes_first_and_a_users_step_survives_a_change(window, goal):
    d = _wizard(window)
    goal(d, _change(_group(d._document, "reds"), verb=SHADE))
    row = d._regions[1]
    assert [s.operation for s, _ in row.rows] == ["tint"]
    d.add_step("invert", edit=False)
    goal(d, _change(verb=TINT))
    steps = [s for s, _ in d._regions[1].rows]
    assert [s.operation for s in steps] == ["tint", "invert"]
    # Tint toward white now, not a second Tint on top of the shade.
    assert tuple(steps[0].values["colour"][:3]) == (255, 255, 255)
    d.reject()


def test_undo_goal_restores_the_draft_exactly_and_each_goal_undoes_alone(window, goal):
    d = _wizard(window)
    d.add_step("invert", edit=False)
    d.set_enabled(0, False)
    first = d.draft()
    goal(d, _change(_group(d._document, "reds")))
    assert d.undo_button.toolTip() == "Undo Goal: Dark reds to dark blue"
    after_first = d.draft()
    goal(d, _change(keep_light=False))
    assert d.undo_button.toolTip() == "Undo Goal: Dark reds to blue"

    assert d.undo_fill()
    assert d.draft() == after_first
    assert d.undo_button.toolTip() == "Undo Goal: Dark reds to dark blue"
    assert d.undo_fill()
    # The new region gone, the unticked step back as it was.
    assert d.draft() == first
    assert d.undo_button.isHidden()
    d.reject()


def test_goal_reopens_filled_in_and_replaces_rather_than_adds(window, goal):
    d = _wizard(window)
    picked = (40, 90, 200)
    goal(d, _change(_group(d._document, "reds"), rgb=picked, keep_light=True))
    record = d._regions[1].goal.goal
    assert record.target.kind == COLOUR and record.keep_light and not record.keep_vividness

    def check_filled(dialog):
        assert dialog.make is None
        reopened = dialog.goal()
        assert reopened == record
        assert dialog.target.currentData().kind == COLOUR
        assert dialog.keep_light.isChecked() and not dialog.keep_vividness.isChecked()

    goal(d, check_filled)
    assert len(goal.seen) == 2 and len(d._regions) == 2
    d.reject()


@pytest.mark.parametrize("edit", ["moved", "unticked", "removed"])
def test_a_changed_goal_replaces_its_step_wherever_the_user_put_it(window, goal, edit):
    d = _wizard(window)
    goal(d, _change(_group(d._document, "reds"), verb=SHADE))
    d.add_step("invert", edit=False)
    row = d._regions[1]
    goal_row = row.goal_row
    if edit == "moved":
        d.step_list.setCurrentRow(0)
        d.move_selected(1)
    elif edit == "unticked":
        d.set_enabled(0, False)
    else:
        d.step_list.setCurrentRow(0)
        d.remove_selected()
    assert d._regions[1].goal_edited()
    assert EDITED_SINCE in d.region_list.item(1).text()
    goal(d, _change(verb=TINT))
    rows = d._regions[1].rows
    assert [s.operation for s, _ in rows] == ["tint", "invert"]
    assert rows[0][1] and rows[0] is not goal_row
    assert not any(r is goal_row for r in rows)
    assert not d._regions[1].goal_edited()
    d.reject()


def test_a_hand_edit_marks_the_row_and_the_dialog_warns_before_overwriting(window, goal):
    d = _wizard(window)
    goal(d, _change(_group(d._document, "reds")))
    solved = d._regions[1].criterion.quick
    assert EDITED_SINCE not in d.region_list.item(1).text()
    d.region_panel._quick_edit("lightness", solved.lightness + 20)
    d._refresh()
    assert EDITED_SINCE in d.region_list.item(1).text()

    warned = []
    goal(d, lambda dialog: warned.append(
        not dialog.warning.isHidden() and dialog.warning.text() == EDITED_WARNING))
    assert warned == [True]
    assert d._regions[1].criterion.quick == solved
    assert EDITED_SINCE not in d.region_list.item(1).text()
    d.reject()


def test_the_record_follows_its_region_and_is_gone_after_load_recipe(window, goal, monkeypatch):
    from PyQt5.QtWidgets import QInputDialog

    d = _wizard(window)
    goal(d, _change(_group(d._document, "reds"), verb=SHADE))
    record = d._regions[1].goal
    d.move_region(-1)
    assert d._regions[0].goal is record and d._regions[1].goal is None
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Cape", True))
    d.rename_region()
    assert d._regions[0].goal is record
    assert d.draft().extras[0].goal == record and d.draft().extras[0].goal_step == 0

    d.load_recipe(d.recipe())
    assert all(r.goal is None for r in d._regions)
    assert "Goal:" not in d.region_list.item(0).text()
    d.reject()


def test_goals_survive_ok_and_reopening_the_wizard(window, tmp_path, goal, monkeypatch):
    from daubed.io import png_doc

    path = tmp_path / "a.png"
    png_doc.save(_doc(), path)
    assert window.load_path(path)
    doc = window._docset.active.document
    reds = _group(doc, "reds")

    def first(d):
        goal(d, _change(reds, verb=SHADE))

    seen = []

    def again(d):
        seen.append(d)

    for script in (first, again):
        monkeypatch.setattr(RecolourWizardDialog, "exec_",
                            lambda self, s=script: (s(self), QDialog.Accepted)[1])
        window.open_recolour_wizard()
    row = seen[0]._regions[1]
    assert row.goal is not None and row.goal_row is row.rows[0]
    assert not row.goal_edited()


def test_a_saved_recipe_carries_no_goal(window, goal):
    d = _wizard(window)
    goal(d, _change(_group(d._document, "reds"), verb=SHADE))
    saved = json.dumps(d.recipe().to_json_ready(), sort_keys=True)
    assert "goal" not in saved.lower()
    # Region itself gained nothing: the goal lives beside it.
    assert "goal" not in {f.name for f in fields(Region)}
    d.reject()


def test_make_from_this_image_adds_the_region_above_everything_else(window, goal, monkeypatch):
    from daubed.ui.recolour_region_picker import RegionPicker

    d = _wizard(window, Region(KIND_COLOUR, name="Mine"), Region(KIND_REST))

    def choose(picker):
        item = next(i for i in picker._items() if i.text(0) == "Reds")
        picker.tree.setCurrentItem(item)
        return QDialog.Accepted

    monkeypatch.setattr(RegionPicker, "exec_", choose)

    def script(dialog):
        assert dialog.choose_group()
        assert dialog.make.region.name == "Reds"
        _to(dialog, "blues")

    assert goal(d, script)
    assert [r.criterion.kind for r in d._regions] == [KIND_COLOUR, KIND_COLOUR, KIND_REST]
    assert _names(d)[1] == "Dark reds to dark blue"
    d.reject()


def test_a_grey_target_greys_the_keep_ticks_and_strength_follows_the_verb(window, goal):
    d = _wizard(window)
    states = []

    def script(dialog):
        dialog.set_make(_group(d._document, "reds"))
        _to(dialog, "greys", "black")
        states.append((dialog.keep_light.isEnabled(), dialog.strength.isEnabled()))
        dialog.verb.setCurrentText(MIDTONES_DARKER)
        states.append((dialog.keep_light.isEnabled(), dialog.strength.isEnabled()))
        _to(dialog, "blues")
        dialog.verb.setCurrentText(CHANGE_COLOUR)
        states.append((dialog.keep_light.isEnabled(), dialog.strength.isEnabled()))

    goal(d, script, QDialog.Rejected)
    assert states == [(False, False), (False, True), (True, False)]
    d.reject()


def test_a_region_with_nothing_to_aim_greys_ok(window, goal):
    from daubed.ui.recolour_wizard_dialog import AIM_OFF

    d = _wizard(window, replace(Region(KIND_COLOUR), enabled=False))
    shown = []

    def script(dialog):
        from PyQt5.QtWidgets import QDialogButtonBox

        shown.append((dialog.figures.text(), dialog.buttons.button(QDialogButtonBox.Ok)
                      .isEnabled()))

    assert not goal(d, script)
    assert shown == [(AIM_OFF, False)]
    assert d._regions[0].goal is None
    d.reject()


def test_undo_goal_over_a_hand_edit_asks_first(window, goal, monkeypatch):
    asked = []
    monkeypatch.setattr(prompts, "confirm_undo_over_edits",
                        lambda _parent, action: asked.append(action) or False)
    d = _wizard(window)
    goal(d, _change(_group(d._document, "reds")))
    d.region_panel._quick_edit("contrast", 15)
    d._refresh()
    assert not d.undo_fill()
    assert asked == ["Goal: Dark reds to dark blue"]
    d.reject()


def test_preview_shows_the_goal_and_cancel_puts_the_wizards_run_back(window, goal):
    from daubed.core.preview import state_preview

    d = _wizard(window, Region(KIND_COLOUR, name="Mine"), Region(KIND_REST))
    own = window.canvas.preview
    shown = []

    def script(dialog):
        dialog.set_make(_group(d._document, "reds"))
        dialog._show_preview()
        shown.append(window.canvas.preview)

    assert not goal(d, script, QDialog.Rejected)
    assert shown[0] is not None and shown[0] != own
    # The trial added a region above Everything else; the wizard's own run is back.
    assert len(d._runner.results) == len(d._regions) == 2
    assert window.canvas.preview == own
    d._show_preview()
    assert window.canvas.preview == own
    expected = state_preview(d._runner.final()) if d._has_steps() else None
    assert own == expected
    d.reject()


def test_whole_image_keeps_its_name_and_the_sets_up_line_says_so(window, goal):
    from daubed.core.recolour_goals import DARKER

    d = _wizard(window)
    lines = []

    def script(dialog):
        dialog.verb.setCurrentText(DARKER)
        lines.append(dialog.sets_up.text())

    assert goal(d, script)
    assert lines[0].startswith("Sets up in the wizard: the whole image region and Quick adjust")
    assert d._regions[0].criterion.name == "" and d._regions[0].goal is not None
    assert d.undo_button.toolTip() == "Undo Goal: Whole image"

    lines.clear()
    d.add_region(KIND_COLOUR)

    def named(dialog):
        _to(dialog, "blues")
        lines.append(dialog.sets_up.text())

    goal(d, named, QDialog.Rejected)
    assert lines[0].startswith('Sets up in the wizard: the colour range region, named "')
    assert lines[0].count("renamed") == 0
    d.reject()


def test_a_keep_tick_the_user_set_survives_a_change_of_to(window, goal):
    d = _wizard(window)
    states = []

    def script(dialog):
        dialog.set_make(_group(d._document, "reds"))
        assert dialog.keep_vividness.isChecked()
        dialog.keep_vividness.click()
        _to(dialog, "blues", "dark")
        states.append((dialog.keep_light.isChecked(), dialog.keep_vividness.isChecked()))

    goal(d, script, QDialog.Rejected)
    # Once the user clicked a tick, To no longer resets either: "dark blue" would untick Light.
    assert states == [(True, False)]
    d.reject()
