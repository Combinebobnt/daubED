"""Apply Colormap's dialog and window wiring: seeding from the Palette
Preview dock, the held table, loading and Recent, the dock's Light, the
refusals, one undo and the status-bar count.

The fixture palette is transparent at index 5, not 0.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialog, QDialogButtonBox

from daubed import macro_store
from daubed.ops.apply_colormap import COMPUTED_ROW_REFUSAL, ApplyColormapOperation
from daubed.ops.macro import Macro, MacroStep
from daubed.ui.apply_colormap_dialog import (
    LIGHT_BAKES_NOTE,
    LIGHT_NOTE,
    NO_FILE,
    NO_TABLE,
    ApplyColormapDialog,
)
from daubed.ui.custom_dialogs import dialog_for
from daubed.ui.macro_editor_dialog import MacroEditorDialog
from tests.test_apply_colormap import TRANSPARENT, doc, grey_palette, remap_sending
from tests.test_palette_io import _build_wad

ROWS = 34


def shifted_rows(rows: int = ROWS) -> np.ndarray:
    """Row r sends index i to i + r, wrapping: every row is different."""
    return ((np.arange(256)[None, :] + np.arange(rows)[:, None]) % 256).astype(np.uint8)


def write_lump(folder, name="COLORMAP.lmp", rows=ROWS):
    path = folder / name
    path.write_bytes(shifted_rows(rows).tobytes())
    return path


def row_of(row: int, rows: int = ROWS) -> tuple[int, ...]:
    return tuple(int(i) for i in shifted_rows(rows)[row])


def ok(dialog):
    return dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok)


def adopt(window, document):
    window._adopt_document(document, None, append=True)
    assert window._document is document
    return document


def held_text(dialog) -> str:
    return dialog._resettable["remap"][1].text()


@pytest.fixture
def capture(monkeypatch):
    """Patch the dialog's `exec_` with `answer(dialog) -> result`, recording
    each dialog it was asked to run."""
    seen = []

    def install(answer):
        def run(dialog):
            seen.append(dialog)
            return answer(dialog)

        monkeypatch.setattr(ApplyColormapDialog, "exec_", run)
        return seen

    return install


def reject(dialog):
    dialog.reject()
    return QDialog.Rejected


def accept(dialog):
    dialog.accept()
    return dialog.result()


# Seeding


# Control: reverted by seeding on every open (dropping `applies and fresh`);
# the macro-step test below goes red.
def test_a_menu_open_starts_on_the_docks_live_table_and_row(window, tmp_path, capture):
    document = adopt(window, doc())
    window._operation("apply_colormap").set_option("row", 3)
    dock = window.palette_preview_dock
    assert dock.load_source(write_lump(tmp_path))
    dock.set_light_row(7)
    seen = capture(reject)
    window.run_operation("apply_colormap")
    (dialog,) = seen
    values = dialog.values()
    assert values["source"] == "loaded" and values["row"] == 7
    assert values["remap"] == row_of(7)
    assert dialog.table_combo.currentText() == "COLORMAP.lmp"
    assert dialog.table_combo.isEnabled()
    assert held_text(dialog) == "COLORMAP.lmp row 7, from COLORMAP.lmp"
    assert dialog.file_name.text() == "COLORMAP.lmp"
    assert not document.history.undo_items()


def test_a_menu_open_on_a_computed_dock_takes_its_row_and_fade(window, capture):
    adopt(window, doc())
    dock = window.palette_preview_dock
    dock.set_fade((40, 0, 90))
    dock.set_light_row(12)
    seen = capture(reject)
    window.run_operation("apply_colormap")
    values = seen[0].values()
    assert (values["source"], values["row"], values["fade"]) == ("computed", 12, (40, 0, 90, 255))
    assert seen[0].table_combo.count() == 0 and not seen[0].table_combo.isEnabled()


def test_editing_a_macro_step_shows_the_steps_values_not_the_dock(
    window, tmp_path, macro_dir, capture,
):
    adopt(window, doc())
    dock = window.palette_preview_dock
    assert dock.load_source(write_lump(tmp_path))
    dock.set_light_row(7)
    step = {"source": "loaded", "row": 12, "remap": list(row_of(20))}
    macro_store.save(Macro("m", "Bake", (MacroStep("apply_colormap", step),)), macro_dir)
    window.reload_macros()
    seen = capture(reject)
    editor = MacroEditorDialog(window, window._macro("m"))
    try:
        assert not editor.edit_row(0)
    finally:
        editor.close()
        editor.deleteLater()
    values = seen[0].values()
    assert values["source"] == "loaded" and values["row"] == 12
    assert values["remap"] == row_of(20)
    assert held_text(seen[0]) == "Held row 12 (no file loaded)"


# The held table and loading


def _held_dialog(preview=None):
    op = ApplyColormapOperation()
    op.set_option("source", "loaded")
    op.set_option("row", 12)
    op.set_option("remap", remap_sending(i10=11, i40=TRANSPARENT))
    return ApplyColormapDialog(op, doc(), preview=preview)


def test_a_held_table_with_no_file_applies_as_held(qapp):
    specs = []
    dialog = _held_dialog(specs.append)
    assert held_text(dialog) == "Held row 12 (no file loaded)"
    assert dialog.file_name.text() == NO_FILE
    assert not dialog._resettable["row"][1].isEnabled()
    assert not dialog.table_combo.isEnabled()
    assert ok(dialog).isEnabled()
    assert dialog.landings.text() == (
        "1 pixel would change transparency and take the nearest same-alpha colour."
    )
    np.testing.assert_array_equal(
        specs[-1].render(dialog._document.rect), [[5, 11, 4, 200], [255, 5, 128, 0]],
    )
    assert dialog.values()["remap"] == remap_sending(i10=11, i40=TRANSPARENT)


def test_loading_a_file_replaces_the_held_table_and_a_row_choice_follows(qapp, tmp_path):
    dialog = _held_dialog()
    dialog.load_path(str(write_lump(tmp_path)))
    assert dialog.values()["remap"] == row_of(12)
    assert held_text(dialog) == "COLORMAP.lmp row 12, from COLORMAP.lmp"
    row = dialog._resettable["row"][1]
    assert row.isEnabled() and row.slider.maximum() == ROWS - 1
    assert dialog.row_label.text() == "12"
    row.setValue(32)
    assert dialog.values()["remap"] == row_of(32)
    assert dialog.row_label.text() == "32 - invulnerability"


def test_a_preset_brings_its_own_held_table_even_with_a_file_loaded(qapp, tmp_path):
    dialog = _held_dialog()
    dialog.load_path(str(write_lump(tmp_path)))
    held = remap_sending(i200=201)
    dialog._apply_preset({"source": "loaded", "row": 3, "remap": held})
    assert dialog.values()["remap"] == held
    assert held_text(dialog) == "Held row 3"
    dialog.table_combo.setCurrentIndex(0)  # Unchanged index: no choice made.
    assert dialog.values()["remap"] == held
    dialog._resettable["row"][1].setValue(4)
    assert dialog.values()["remap"] == row_of(4)


# Control: reverted by not resetting `remap` on a failed load; this goes red.
def test_a_failed_reload_clears_the_held_table(qapp, tmp_path):
    dialog = _held_dialog()
    good = write_lump(tmp_path)
    dialog.load_path(str(good))
    assert dialog.values()["remap"] == row_of(12)
    good.write_bytes(b"\x00" * 100)  # Not whole rows any more.
    dialog.load_path(str(good))
    assert dialog.values()["remap"] == tuple(range(256))
    assert dialog.load_error.isVisibleTo(dialog)
    assert "Could not load this file." in dialog.load_error.text()
    assert dialog.refusal.text() == NO_TABLE
    assert not ok(dialog).isEnabled()
    dialog.accept()
    assert dialog.result() != QDialog.Accepted
    assert held_text(dialog) == NO_FILE


def test_a_mismatched_playpal_warns_while_the_loaded_table_is_the_source(qapp, tmp_path):
    other = grey_palette(reverse=True).to_rgb_bytes()
    path = tmp_path / "other.wad"
    path.write_bytes(_build_wad({"PLAYPAL": other, "COLORMAP": shifted_rows().tobytes()}))
    dialog = _held_dialog()
    dialog.load_path(str(path))
    assert dialog.mismatch.isVisibleTo(dialog)
    assert "other.wad has its own PLAYPAL" in dialog.mismatch.text()
    dialog._resettable["source"][1].show_value("computed")
    dialog._set_value("source", "computed")
    assert not dialog.mismatch.isVisibleTo(dialog)


# Refusals


def test_a_computed_row_past_31_shows_the_refusal_and_blocks_ok(qapp, tmp_path):
    dialog = _held_dialog()
    dialog.load_path(str(write_lump(tmp_path)))
    dialog._resettable["row"][1].setValue(32)
    dialog._set_value("source", "computed")
    assert dialog.values()["row"] == 32, "kept, so the refusal is seen"
    assert dialog.refusal.text() == COMPUTED_ROW_REFUSAL
    assert not ok(dialog).isEnabled()
    dialog._resettable["row"][1].setValue(31)
    assert ok(dialog).isEnabled() and dialog._resettable["row"][1].slider.maximum() == 31


def test_loaded_with_nothing_held_asks_for_a_file(qapp):
    dialog = ApplyColormapDialog(ApplyColormapOperation(), doc())
    dialog._set_value("source", "loaded")
    assert dialog.refusal.text() == NO_TABLE and not ok(dialog).isEnabled()
    assert held_text(dialog) == NO_FILE


def test_the_registry_opens_this_dialog_on_truecolour_with_the_refusal(qapp):
    from daubed.core.document import Document
    from daubed.core.geometry import Size
    from daubed.core.layer import Layer, PixelKind

    rgba = Document(size=Size(1, 1), kind=PixelKind.RGBA8,
                    layers=[Layer(np.zeros((1, 1, 4), dtype=np.uint8))])
    dialog = dialog_for("apply_colormap")(ApplyColormapOperation(), rgba)
    assert isinstance(dialog, ApplyColormapDialog)
    assert "Convert the image to indexed first." in dialog.refusal.text()
    assert not ok(dialog).isEnabled()


# The dock's Light


# Control: reverted by restoring Light on every close in `done`; the OK
# case goes red. Reverted by never turning it off; the open case goes red.
@pytest.mark.parametrize("answer, light_after", [(reject, True), (accept, False)])
def test_light_is_off_while_open_restored_on_cancel_and_left_off_after_ok(
    window, capture, answer, light_after,
):
    document = adopt(window, doc())
    light = window.palette_preview_dock.light_action
    light.setChecked(True)
    assert window.canvas.display_remap is not None
    seen_open = []

    def check(dialog):
        seen_open.append((light.isChecked(), window.canvas.display_remap, dialog.light_note.text()))
        return answer(dialog)

    capture(check)
    window.run_operation("apply_colormap")
    assert seen_open == [(False, None, LIGHT_BAKES_NOTE)]
    assert light.isChecked() is light_after
    assert bool(document.history.undo_items()) is not light_after


def test_a_macro_step_edit_puts_light_back_even_after_ok(window, macro_dir, capture):
    adopt(window, doc())
    light = window.palette_preview_dock.light_action
    light.setChecked(True)
    macro_store.save(Macro("m", "Bake", (MacroStep("apply_colormap", {"row": 4}),)), macro_dir)
    window.reload_macros()
    notes = []
    seen = capture(lambda dialog: notes.append(dialog.light_note.text()) or accept(dialog))
    editor = MacroEditorDialog(window, window._macro("m"))
    try:
        assert editor.edit_row(0)
    finally:
        editor.close()
        editor.deleteLater()
    assert seen and light.isChecked()
    assert notes == [LIGHT_NOTE]


# Window: one undo, the status bar, Recent


def test_ok_applies_one_undo_step_and_reports_the_landing_count(window, tmp_path, capture):
    pixels = np.array([[5, 10, 40, 200], [255, 5, 128, 0]], dtype=np.uint8)
    document = adopt(window, doc(pixels))
    path = write_lump(tmp_path)

    def load_and_accept(dialog):
        dialog.load_path(str(path))
        dialog._resettable["row"][1].setValue(1)
        return accept(dialog)

    capture(load_and_accept)
    window.run_operation("apply_colormap")
    # Row 1 sends 4 onto 5 (no 4 here) and 255 onto 0, both opaque: no landing.
    np.testing.assert_array_equal(document.layers[0].pixels, [[5, 11, 41, 201], [0, 5, 129, 1]])
    assert [item.description for item in document.history.undo_items()] == ["Apply Colormap"]
    assert window.status_message == "No pixel changed its transparency."
    assert window._colormap_recent == [str(path)]

    window._operation("apply_colormap").set_option("onto_transparent", "leave")

    def recent_and_accept(dialog):
        dialog.recent_menu.actions()[0].trigger()
        dialog._resettable["row"][1].setValue(250)  # Held to the table's last row.
        return accept(dialog)

    seen = capture(recent_and_accept)
    window.run_operation("apply_colormap")
    assert len(seen) == 2
    dialog = seen[-1]
    assert [action.data() for action in dialog.recent_menu.actions()] == [str(path)]
    assert dialog.values()["row"] == ROWS - 1
    # Row 33 adds 33; it would send 228 onto 5, but no pixel holds 228.
    np.testing.assert_array_equal(document.layers[0].pixels, [[5, 44, 74, 234], [33, 5, 162, 34]])
    assert window.status_message == "No pixel changed its transparency."
    assert len(document.history.undo_items()) == 2


def test_the_status_bar_counts_a_landing_after_ok(window, capture):
    pixels = np.array([[5, 10, 40, 200], [255, 5, 128, 0]], dtype=np.uint8)
    document = adopt(window, doc(pixels))
    op = window._operation("apply_colormap")
    op.set_option("source", "loaded")
    op.set_option("remap", remap_sending(i10=TRANSPARENT, i255=TRANSPARENT))

    def held_accept(dialog):
        # A fresh open seeds from the dock; take the stored step back.
        dialog._apply_preset({"source": "loaded", "remap": op.option("remap")})
        return accept(dialog)

    capture(held_accept)
    window.run_operation("apply_colormap")
    assert window.status_message == (
        "2 pixels would have changed transparency and took the nearest same-alpha colour."
    )
    # Both land on grey 5, whose nearest opaque grey is 4.
    np.testing.assert_array_equal(document.layers[0].pixels, [[5, 4, 40, 200], [4, 5, 128, 0]])


def test_a_selected_layers_run_reports_the_count_over_every_layer(window):
    mixed = np.array([[10, 10, 20], [10, 20, 20]], np.uint8)
    document = adopt(window, doc(mixed, np.full((2, 3), 10, np.uint8), mixed.copy(), active=2))
    values = {
        "source": "loaded", "remap": remap_sending(i10=TRANSPARENT, i20=21),
        "onto_transparent": "leave",
    }
    assert window._apply_operation_over_layers("apply_colormap", values, [2, 0])
    # Three 10s on each selected layer; the middle layer's six are not counted.
    assert window.status_message == (
        "Apply Colormap applied to 2 layers. "
        "6 pixels would have changed transparency and were left unchanged."
    )
    for index in (0, 2):
        np.testing.assert_array_equal(document.layers[index].pixels, [[10, 10, 21], [10, 21, 21]])
    np.testing.assert_array_equal(document.layers[1].pixels, 10)
    assert len(document.history.undo_items()) == 1


# Control: reverted by dropping `_held_row` (showing the current row); both go red.
def test_a_computed_detour_keeps_the_held_rows_own_number(qapp):
    dialog = _held_dialog()
    dialog._set_value("source", "computed")
    dialog._resettable["row"][1].setValue(5)
    dialog._set_value("source", "loaded")
    assert held_text(dialog) == "Held row 12 (no file loaded)"
    assert dialog.values()["row"] == 12
    assert dialog.values()["remap"] == remap_sending(i10=11, i40=TRANSPARENT)


def test_a_stale_remap_behind_a_computed_seed_is_not_offered(window, capture):
    adopt(window, doc())
    op = window._operation("apply_colormap")
    op.set_option("source", "computed")
    op.set_option("remap", remap_sending(i10=11))  # Left by some earlier loaded run.
    window.palette_preview_dock.set_light_row(7)

    def switch(dialog):
        dialog._set_value("source", "loaded")
        return reject(dialog)

    seen = capture(switch)
    window.run_operation("apply_colormap")
    assert seen[0].refusal.text() == NO_TABLE and not ok(seen[0]).isEnabled()
    assert held_text(seen[0]) == NO_FILE


def test_a_menu_open_keeps_a_stored_held_rows_number_behind_a_computed_seed(window, capture):
    adopt(window, doc())
    op = window._operation("apply_colormap")
    op.set_option("source", "loaded")
    op.set_option("row", 12)
    op.set_option("remap", remap_sending(i10=11))
    window.palette_preview_dock.set_light_row(7)

    def switch(dialog):
        assert dialog.values()["source"] == "computed" and dialog.values()["row"] == 7
        dialog._set_value("source", "loaded")
        return reject(dialog)

    seen = capture(switch)
    window.run_operation("apply_colormap")
    assert held_text(seen[0]) == "Held row 12 (no file loaded)"
    assert seen[0].values()["row"] == 12


# Control: reverted by passing `fresh=True` on a reopen; this goes red.
def test_reopen_last_effect_shows_the_last_values_not_the_dock(window, tmp_path, capture):
    document = adopt(window, doc())
    path = write_lump(tmp_path)

    def load_row_9(dialog):
        dialog.load_path(str(path))
        dialog._resettable["row"][1].setValue(9)
        return accept(dialog)

    capture(load_row_9)
    window.run_operation("apply_colormap")
    assert len(document.history.undo_items()) == 1
    window.palette_preview_dock.set_light_row(3)  # The dock is on Computed.
    seen = capture(reject)
    window.repeat_last_effect(reopen=True)
    values = seen[-1].values()
    assert (values["source"], values["row"], values["remap"]) == ("loaded", 9, row_of(9))
    assert held_text(seen[-1]) == "Held row 9 (no file loaded)"
