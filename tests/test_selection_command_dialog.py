"""Edit > Invert Selection, Select by Colour and Select Palette Range: the
menu commands, their dialog's live outline, and what they record.

The region masks are tested in `test_region.py` and the macro steps in
`test_macro_regions.py`; this file is the window's half.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialog

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.selection import Selection
from daubed.io import png_doc
from daubed.ops.macro import MacroCommandStep
from daubed.ops.macro_commands import MACRO_COMMANDS, PALETTE_RANGE_NEEDS_INDEXED
from daubed.ui import command_registry
from daubed.ui.selection_command_dialog import (
    NOTHING_WOULD_BE_SELECTED,
    SelectionCommandDialog,
    pixels_text,
)
from tests.test_main_window import _indexed_document

RED = (200, 10, 10, 255)
BLUE = (10, 10, 200, 255)


def _truecolour_document() -> Document:
    pixels = np.empty((16, 16, 4), dtype=np.uint8)
    pixels[:] = BLUE
    pixels[2:5, 3:7] = RED
    return Document(
        size=Size(16, 16), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


@pytest.fixture
def truecolour_png(tmp_path):
    path = tmp_path / "truecolour.png"
    png_doc.save(_truecolour_document(), path)
    return path


@pytest.fixture
def indexed_png(tmp_path):
    path = tmp_path / "indexed.png"
    png_doc.save(_indexed_document(), path)
    return path


class _Answer:
    """Stands in for `SelectionCommandDialog.exec_`: applies `edits`, then
    accepts, or rejects when `accept` is False or OK is greyed. Keeps each
    dialog it saw."""

    def __init__(self):
        self.edits: dict = {}
        self.accept = True
        self.seen: list[SelectionCommandDialog] = []
        self.opened_with: list[dict] = []

    def __call__(self, dialog) -> int:
        self.seen.append(dialog)
        self.opened_with.append(dialog.values())
        for name, value in self.edits.items():
            dialog._edited(name, value)
        dialog.recompute()
        ok = self.accept and dialog.ok_button.isEnabled()
        result = QDialog.Accepted if ok else QDialog.Rejected
        # What a real exec_ ends with, whichever button closed it.
        dialog.done(result)
        return result


@pytest.fixture
def answer(monkeypatch):
    recorder = _Answer()
    monkeypatch.setattr(SelectionCommandDialog, "exec_", lambda self: recorder(self))
    return recorder


def _red_mask():
    mask = np.zeros((16, 16), dtype=bool)
    mask[2:5, 3:7] = True
    return mask


def test_invert_selection_defaults_to_ctrl_i_unclashed_and_the_other_two_are_unbound(window):
    assert window._actions["edit-invert-selection"].shortcut().toString() == "Ctrl+I"
    for command_id in ("edit-select-colour", "edit-select-palette-range"):
        assert window._actions[command_id].shortcut().isEmpty()
    rows = command_registry.by_id()
    clashes = [c.id for c in rows.values() if c.default == "Ctrl+I"]
    assert clashes == ["edit-invert-selection"]


def test_palette_range_is_greyed_on_truecolour_with_the_reason(window, truecolour_png, indexed_png):
    action = window._actions["edit-select-palette-range"]
    window.load_path(truecolour_png)
    assert not action.isEnabled()
    assert action.statusTip() == PALETTE_RANGE_NEEDS_INDEXED
    window.load_path(indexed_png)
    assert action.isEnabled()
    assert window._actions["edit-select-colour"].isEnabled()
    assert window._actions["edit-invert-selection"].isEnabled()


def test_select_by_colour_selects_the_colour_and_records_full_values(
    window, truecolour_png, answer
):
    window.load_path(truecolour_png)
    window.colours_panel.set_primary(RED)
    window._macro_recorder.start()
    window._select_colour_command()
    np.testing.assert_array_equal(window.document.selection.to_mask(Size(16, 16)), _red_mask())
    steps = window._macro_recorder.stop()
    assert len(steps) == 1 and steps[0].command == "edit-select-colour"
    schema = {option.name for option in MACRO_COMMANDS["edit-select-colour"].options}
    assert set(steps[0].values) == schema
    assert tuple(steps[0].values["colour"]) == RED


def test_a_first_open_takes_the_primary_colour_and_the_wand_s_settings(
    window, truecolour_png, answer
):
    window.load_path(truecolour_png)
    window.colours_panel.set_primary(RED)
    window.select_tool("wand")
    wand = window._tools["wand"]
    wand.set_option("tolerance", 23)
    wand.set_option("alpha_mode", "straight")
    window._select_colour_command()
    opened = answer.opened_with[0]
    assert tuple(opened["colour"]) == RED
    assert opened["tolerance"] == 23 and opened["alpha_mode"] == "straight"
    # A second open takes this session's last values, not the wand's.
    wand.set_option("tolerance", 5)
    window._select_colour_command()
    assert answer.opened_with[1]["tolerance"] == 23


def test_a_cancelled_dialog_records_nothing_and_clears_the_outline(
    window, truecolour_png, answer
):
    window.load_path(truecolour_png)
    answer.accept = False
    window._macro_recorder.start()
    window._select_colour_command()
    assert window._macro_recorder.stop() == ()
    assert window.document.selection is None
    assert window.canvas._item._selection_preview is None  # noqa: SLF001


def test_the_outline_previews_live_and_clears_on_ok(window, truecolour_png, answer):
    window.load_path(truecolour_png)
    window.colours_panel.set_primary(RED)
    seen = []
    original = window._on_selection_preview

    def spy(selection, **kwargs):
        seen.append(selection)
        original(selection, **kwargs)

    window._on_selection_preview = spy
    window._select_colour_command()
    assert any(s is not None and s.pixel_count == 12 for s in seen)
    assert seen[-1] is None
    assert answer.seen[0].readout.text() == pixels_text(12)


def test_ok_greys_when_nothing_would_be_selected(window, truecolour_png, answer):
    window.load_path(truecolour_png)
    window.colours_panel.set_primary((0, 255, 0, 255))
    window._macro_recorder.start()
    window._select_colour_command()
    dialog = answer.seen[0]
    assert dialog.readout.text() == NOTHING_WOULD_BE_SELECTED
    assert not dialog.ok_button.isEnabled()
    assert window._macro_recorder.stop() == ()


def test_the_channel_limits_grey_unless_per_channel_is_ticked(window, truecolour_png, answer):
    window.load_path(truecolour_png)
    answer.accept = False
    window._select_colour_command()
    dialog = answer.seen[0]
    assert dialog.fields["tolerance"].isEnabled()
    assert not dialog.fields["hue_tolerance"].isEnabled()
    dialog._edited("per_channel", True)
    assert not dialog.fields["tolerance"].isEnabled()
    assert dialog.fields["hue_tolerance"].isEnabled()


def test_palette_range_selects_the_range_and_records_it(window, indexed_png, answer):
    window.load_path(indexed_png)
    answer.edits = {"first": 1, "last": 1}
    window._macro_recorder.start()
    window._select_palette_range_command()
    pixels = window.document.layers[window.document.active_index].pixels
    np.testing.assert_array_equal(
        window.document.selection.to_mask(window.document.size), pixels == 1
    )
    (step,) = window._macro_recorder.stop()
    assert step.command == "edit-select-palette-range"
    assert step.values["first"] == 1 and step.values["last"] == 1


def test_invert_selection_inverts_and_records(window, truecolour_png):
    window.load_path(truecolour_png)
    commands.set_selection(window.document, Selection.from_rect(Rect(0, 0, 8, 16)))
    window._macro_recorder.start()
    window._actions["edit-invert-selection"].trigger()
    assert window.document.selection == Selection.from_rect(Rect(8, 0, 8, 16))
    assert window._macro_recorder.stop() == (MacroCommandStep("edit-invert-selection"),)


def test_inverting_everything_says_why_and_records_nothing(window, truecolour_png):
    window.load_path(truecolour_png)
    window.select_all()
    window._macro_recorder.start()
    window._actions["edit-invert-selection"].trigger()
    assert window._macro_recorder.stop() == ()
    assert window.document.selection == Selection.all_of(Size(16, 16))
    assert "Invert Selection left nothing selected" in window.status_message


def test_feather_selection_records_its_radius(window, truecolour_png, monkeypatch):
    monkeypatch.setattr(
        SelectionCommandDialog,
        "exec_",
        lambda self: self.done(QDialog.Accepted) or QDialog.Accepted,
    )
    window.load_path(truecolour_png)
    commands.set_selection(window.document, Selection.from_rect(Rect(4, 4, 6, 6)))
    window._after_selection_change()
    window._macro_recorder.start()
    window.feather_selection()
    (step,) = window._macro_recorder.stop()
    assert step == MacroCommandStep("edit-feather-selection", {"radius": 4})
    assert window.document.selection.coverage is not None


def test_select_all_and_deselect_called_from_code_record_nothing(window, truecolour_png):
    # Escape on the canvas reaches deselect(); only the menu slots record.
    window.load_path(truecolour_png)
    window._macro_recorder.start()
    window.select_all()
    window.deselect()
    assert window._macro_recorder.stop() == ()


def test_a_region_command_that_changes_nothing_still_records(window, truecolour_png, answer):
    # On another image the same step may be what sets the region; dropping it
    # would let the steps after it reach the whole layer.
    window.load_path(truecolour_png)
    window.colours_panel.set_primary(RED)
    window._select_colour_command()
    before = window.document.selection
    window._macro_recorder.start()
    window._select_colour_command()
    assert window.document.selection == before
    (step,) = window._macro_recorder.stop()
    assert step.command == "edit-select-colour"


def test_the_preview_hides_the_committed_outline_in_every_combine_mode(
    window, truecolour_png, answer
):
    window.load_path(truecolour_png)
    window.colours_panel.set_primary(RED)
    commands.set_selection(window.document, Selection.from_rect(Rect(0, 0, 8, 8)))
    window._after_selection_change()
    hidden = []
    original = window._on_selection_preview

    def spy(selection, *, hide_existing=False):
        if selection is not None:
            hidden.append(hide_existing)
        original(selection, hide_existing=hide_existing)

    window._on_selection_preview = spy
    answer.accept = False
    for mode in ("replace", "union", "subtract", "intersect"):
        window._region_values["edit-select-colour"] = {
            **window.region_command_values("edit-select-colour"), "combine": mode
        }
        count = len(hidden)
        window._select_colour_command()
        assert len(hidden) > count and all(hidden), mode


class _CountingPreview:
    def __init__(self):
        self.calls = 0

    def __call__(self, selection, **kwargs) -> None:
        self.calls += 1


def test_restore_defaults_puts_select_by_colour_back_to_its_opening_values(
    window, truecolour_png
):
    """The window's fresh values, primary colour included, not the schema's
    black at 0%; every field shows them and the region is recomputed once."""
    window.load_path(truecolour_png)
    window.colours_panel.set_primary(RED)
    command_id = "edit-select-colour"
    defaults = window.region_command_defaults(command_id)
    assert tuple(defaults["colour"]) == RED
    moved = {**defaults, "colour": BLUE, "tolerance": 77, "combine": "union", "per_channel": True}
    preview = _CountingPreview()
    dialog = SelectionCommandDialog(
        command_id, window.document, moved, preview, defaults=defaults
    )
    before = preview.calls

    dialog.restore_button.click()

    assert dialog.values() == defaults
    assert preview.calls == before + 1
    assert tuple(dialog.fields["colour"]._value) == RED
    assert dialog.fields["tolerance"].value() == defaults["tolerance"]
    assert dialog.fields["tolerance"].isEnabled() == (not defaults["per_channel"])
    assert dialog.readout.text() == pixels_text(12)
    dialog.done(QDialog.Rejected)
    dialog.deleteLater()


def test_restore_defaults_without_defaults_falls_back_to_the_schema(window, indexed_png):
    window.load_path(indexed_png)
    command_id = "edit-select-palette-range"
    schema = {o.name: o.default for o in MACRO_COMMANDS[command_id].options}
    dialog = SelectionCommandDialog(
        command_id, window.document, {**schema, "first": 3, "last": 9}, _CountingPreview()
    )
    dialog.restore_button.click()
    assert dialog.values() == schema
    assert dialog.fields["first"].value() == schema["first"]
    dialog.done(QDialog.Rejected)
    dialog.deleteLater()


@pytest.mark.parametrize(
    "command_id", ["edit-select-colour", "edit-select-palette-range", "edit-feather-selection"]
)
def test_every_selection_command_dialog_has_help_naming_each_option(window, command_id):
    from daubed.ui.dialog_help import HELP_BUTTON_TEXT

    document = _truecolour_document()
    document.selection = Selection.from_rect(Rect(2, 2, 6, 6))
    command = MACRO_COMMANDS[command_id]
    values = {o.name: o.default for o in command.options}
    dialog = SelectionCommandDialog(command_id, document, values, _CountingPreview())
    assert dialog.help_button.text() == HELP_BUTTON_TEXT
    assert dialog.restore_button is not None
    labels = [entry.label for entry in dialog._help_entries()]
    assert labels == [o.label for o in command.options]
    dialog.done(QDialog.Rejected)
    dialog.deleteLater()


def test_the_menu_s_restore_defaults_brings_back_the_primary_colour(
    window, truecolour_png, monkeypatch
):
    """Through the window, so dropping its `defaults=` turns this red."""
    window.load_path(truecolour_png)
    window.colours_panel.set_primary(RED)
    window._region_values["edit-select-colour"] = {
        **window.region_command_defaults("edit-select-colour"), "colour": BLUE, "tolerance": 40
    }
    restored = []

    def exec_(dialog):
        dialog.restore_button.click()
        restored.append(dialog.values())
        dialog.done(QDialog.Rejected)
        return QDialog.Rejected

    monkeypatch.setattr(SelectionCommandDialog, "exec_", exec_)
    window._select_colour_command()
    assert tuple(restored[0]["colour"]) == RED
    assert (
        restored[0]["tolerance"]
        == window.region_command_defaults("edit-select-colour")["tolerance"]
    )
