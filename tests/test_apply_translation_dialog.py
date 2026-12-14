"""Apply Translation's dialog and window wiring: the live parse error and
OK, the engine switch, the landing count, the dock's Light and Cycle, one
undo and the status-bar count.

The fixture palette is transparent at index 5, not 0.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialog, QDialogButtonBox, QMessageBox

from daubed import macro_store
from daubed.ops.apply_translation import ApplyTranslationOperation
from daubed.ops.macro import Macro, MacroStep
from daubed.ui.apply_translation_dialog import (
    MODES_NOTE,
    ApplyTranslationDialog,
    TranslationBox,
)
from daubed.ui.custom_dialogs import dialog_for
from daubed.ui.macro_editor_dialog import MacroEditorDialog
from tests.test_apply_colormap import doc
from tests.test_apply_translation import COLOURISE, ZANDRONUM_REFUSAL, short_palette

#: Index ranges round apart here: UZDoom sends 7 to 5 (round 4.5 up), and
#: Zandronum to 4 (its integer part). 8 goes to 5 under both. 5 is transparent.
ROUNDS_APART = "6:8=4:5"


def ok(dialog):
    return dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok)


def box(dialog) -> TranslationBox:
    return dialog._resettable["translation"][1]


def engine_combo(dialog):
    return dialog._resettable["engine"][1]


def choose_engine(dialog, key: str) -> None:
    combo = engine_combo(dialog)
    combo.setCurrentIndex(combo.findData(key))


def adopt(window, document):
    window._adopt_document(document, None, append=True)
    assert window._document is document
    return document


@pytest.fixture(autouse=True)
def no_message_box(monkeypatch):
    """Any message box this wiring reaches would abort the run under offscreen."""
    shown = []
    for name in ("warning", "critical", "information", "question"):
        monkeypatch.setattr(
            QMessageBox, name, staticmethod(lambda *args, n=name: shown.append(n) or 0),
        )
    yield
    assert shown == []


@pytest.fixture
def capture(monkeypatch):
    """Patch the dialog's `exec_` with `answer(dialog) -> result`, recording
    each dialog it was asked to run."""
    seen = []

    def install(answer):
        def run(dialog):
            seen.append(dialog)
            return answer(dialog)

        monkeypatch.setattr(ApplyTranslationDialog, "exec_", run)
        return seen

    return install


def reject(dialog):
    dialog.reject()
    return QDialog.Rejected


def accept(dialog):
    dialog.accept()
    return dialog.result()


def typing(text: str):
    def answer(dialog):
        box(dialog).setPlainText(text)
        return accept(dialog)

    return answer


# The text box, the parse error and the engine


def test_the_engine_combo_offers_both_engines_zandronum_first(qapp):
    dialog = ApplyTranslationDialog(ApplyTranslationOperation(), doc())
    combo = engine_combo(dialog)
    assert [combo.itemText(i) for i in range(combo.count())] == ["Zandronum", "UZDoom"]
    assert combo.currentData() == "zandronum"
    assert isinstance(box(dialog), TranslationBox)
    assert box(dialog).tabChangesFocus()


def test_an_empty_box_says_what_to_type_and_blocks_ok(qapp):
    dialog = ApplyTranslationDialog(ApplyTranslationOperation(), doc())
    assert dialog.error.text() == (
        "The translation: type at least one clause, such as 112:127=96:111"
    )
    assert not dialog.error.isHidden() and not ok(dialog).isEnabled()
    assert dialog.landings.isHidden()


# Control: reverted by dropping `_refresh_readouts` from `_settle`; the error
# never appears and OK stays as it opened.
def test_a_parse_error_names_the_clause_and_disables_ok_until_fixed(qapp):
    specs = []
    dialog = ApplyTranslationDialog(ApplyTranslationOperation(), doc(), preview=specs.append)
    box(dialog).setPlainText('"10:10=11:11", "5:6=oops"')
    assert dialog.error.text().startswith("Clause 2 (5:6=oops): ")
    assert not ok(dialog).isEnabled()
    assert specs[-1] is None
    dialog.accept()
    assert dialog.result() != QDialog.Accepted
    box(dialog).setPlainText('"10:10=11:11", "5:6=7:8"')
    assert dialog.error.isHidden() and ok(dialog).isEnabled()
    assert specs[-1] is not None
    assert dialog.values()["translation"] == '"10:10=11:11", "5:6=7:8"'


# Control: reverted by parsing under a fixed "uzdoom" in `requested_table`;
# the Zandronum error never shows.
def test_a_colourisation_is_a_zandronum_error_and_fine_under_uzdoom(qapp):
    dialog = ApplyTranslationDialog(ApplyTranslationOperation(), doc())
    box(dialog).setPlainText(COLOURISE)
    assert dialog.error.text() == ZANDRONUM_REFUSAL
    assert not ok(dialog).isEnabled()
    choose_engine(dialog, "uzdoom")
    assert dialog.error.isHidden() and ok(dialog).isEnabled()
    assert dialog.values()["engine"] == "uzdoom"
    choose_engine(dialog, "zandronum")
    assert dialog.error.text() == ZANDRONUM_REFUSAL


def test_switching_the_engine_recounts_the_landings(qapp):
    pixels = np.array([[7, 7, 8, 40]], dtype=np.uint8)
    dialog = ApplyTranslationDialog(ApplyTranslationOperation(), doc(pixels))
    box(dialog).setPlainText(ROUNDS_APART)
    assert dialog.landings.text() == (
        "1 pixel would change transparency and take the nearest same-alpha colour."
    )
    choose_engine(dialog, "uzdoom")
    assert dialog.landings.text() == (
        "3 pixels would change transparency and take the nearest same-alpha colour."
    )
    dialog._set_value("onto_transparent", "leave")
    assert dialog.landings.text() == "3 pixels would change transparency and stay unchanged."


def test_with_no_document_only_the_texts_own_faults_show(qapp):
    dialog = ApplyTranslationDialog(ApplyTranslationOperation(), None)
    box(dialog).setPlainText(COLOURISE)
    assert dialog.error.text() == ZANDRONUM_REFUSAL
    box(dialog).setPlainText("0:300=1:2")
    assert "300 is out of range" in dialog.error.text()
    box(dialog).setPlainText("0:11=1:2")
    assert dialog.error.isHidden() and ok(dialog).isEnabled()
    assert dialog.landings.isHidden()


def test_a_short_palette_names_the_index_past_its_end(qapp):
    dialog = ApplyTranslationDialog(ApplyTranslationOperation(), doc(palette=short_palette()))
    box(dialog).setPlainText("0:1=11:12")
    assert dialog.error.text() == (
        "Clause 1 (0:1=11:12): target index 12 is outside this palette's 0 to 11"
    )
    box(dialog).setPlainText("0:1=11:10")
    assert dialog.error.isHidden() and ok(dialog).isEnabled()


def test_the_registry_opens_this_dialog_on_truecolour_with_the_refusal(qapp):
    from daubed.core.document import Document
    from daubed.core.geometry import Size
    from daubed.core.layer import Layer, PixelKind

    rgba = Document(size=Size(1, 1), kind=PixelKind.RGBA8,
                    layers=[Layer(np.zeros((1, 1, 4), dtype=np.uint8))])
    dialog = dialog_for("apply_translation")(ApplyTranslationOperation(), rgba)
    assert isinstance(dialog, ApplyTranslationDialog)
    assert dialog.error.text() == (
        "Apply Translation remaps palette indices. Convert the image to indexed first."
    )
    assert not ok(dialog).isEnabled()


def test_a_preset_shows_its_text_in_the_box(qapp):
    dialog = ApplyTranslationDialog(ApplyTranslationOperation(), doc())
    dialog._apply_preset({"translation": "10:10=11:11", "engine": "uzdoom"})
    assert box(dialog).toPlainText() == "10:10=11:11"
    assert engine_combo(dialog).currentData() == "uzdoom"
    assert dialog.error.isHidden() and ok(dialog).isEnabled()


def test_the_tooltips_explain_the_text_and_the_engine(qapp):
    dialog = ApplyTranslationDialog(ApplyTranslationOperation(), doc())
    assert "DECORATE Translation value" in box(dialog).statusTip()
    assert "only UZDoom reads #" in engine_combo(dialog).statusTip()
    guard = dialog._resettable["onto_transparent"][1]
    assert "the translation would change its transparency" in guard.statusTip()


# The dock's Light and Cycle


def _modes_on(window):
    dock = window.palette_preview_dock
    dock.light_action.setChecked(True)
    dock.cycle_action.setChecked(True)
    assert window.canvas.display_remap is not None
    return dock.light_action, dock.cycle_action


# Control: reverted by passing only `light` to `ModesHeldOff`; Cycle stays on
# while open and the open case goes red. Reverted by passing `bakes=True` to
# `ModesHeldOff`; the OK case goes red.
@pytest.mark.parametrize("answer, applied", [(reject, False), (typing("40:40=41:41"), True)])
def test_light_and_cycle_are_off_while_open_and_back_after_cancel_or_ok(
    window, capture, answer, applied,
):
    document = adopt(window, doc())
    light, cycle = _modes_on(window)
    seen_open = []

    def check(dialog):
        seen_open.append((
            light.isChecked(), cycle.isChecked(), window.canvas.display_remap,
            dialog.modes_note.text(), dialog.modes_note.isHidden(),
        ))
        return answer(dialog)

    capture(check)
    window.run_operation("apply_translation")
    assert seen_open == [(False, False, None, MODES_NOTE, False)]
    assert light.isChecked() and cycle.isChecked()
    assert bool(document.history.undo_items()) is applied


def test_only_the_modes_that_were_on_come_back(window, capture):
    adopt(window, doc())
    dock = window.palette_preview_dock
    dock.cycle_action.setChecked(True)
    capture(reject)
    window.run_operation("apply_translation")
    assert not dock.light_action.isChecked() and dock.cycle_action.isChecked()


def test_a_macro_step_edit_puts_light_and_cycle_back_even_after_ok(window, macro_dir, capture):
    adopt(window, doc())
    light, cycle = _modes_on(window)
    step = {"translation": "40:40=41:41"}
    macro_store.save(Macro("m", "Tr", (MacroStep("apply_translation", step),)), macro_dir)
    window.reload_macros()
    seen = capture(accept)
    editor = MacroEditorDialog(window, window._macro("m"))
    try:
        assert editor.edit_row(0)
    finally:
        editor.close()
        editor.deleteLater()
    assert seen and box(seen[0]).toPlainText() == "40:40=41:41"
    assert light.isChecked() and cycle.isChecked()


# Window: one undo, the status bar


def test_ok_applies_one_undo_step_and_reports_the_landing_count(window, capture):
    pixels = np.array([[5, 10, 40, 200], [255, 5, 128, 0]], dtype=np.uint8)
    document = adopt(window, doc(pixels))
    capture(typing('"10:10=5:5", "255:255=5:5", "40:40=41:41"'))
    window.run_operation("apply_translation")
    # 10 and 255 land on grey 5, whose nearest opaque grey is 4.
    np.testing.assert_array_equal(document.layers[0].pixels, [[5, 4, 41, 200], [4, 5, 128, 0]])
    assert [item.description for item in document.history.undo_items()] == ["Apply Translation"]
    assert window.status_message == (
        "2 pixels would have changed transparency and took the nearest same-alpha colour."
    )
    assert window._operation("apply_translation").option("translation") == (
        '"10:10=5:5", "255:255=5:5", "40:40=41:41"'
    )
    assert document.history.undo(document)
    np.testing.assert_array_equal(document.layers[0].pixels, pixels)


def test_a_selected_layers_run_reports_the_count_over_every_layer(window):
    mixed = np.array([[10, 10, 20], [10, 20, 20]], np.uint8)
    document = adopt(window, doc(mixed, np.full((2, 3), 10, np.uint8), mixed.copy(), active=2))
    values = {"translation": '"10:10=5:5", "20:20=21:21"', "onto_transparent": "leave"}
    assert window._apply_operation_over_layers("apply_translation", values, [2, 0])
    assert window.status_message == (
        "Apply Translation applied to 2 layers. "
        "6 pixels would have changed transparency and were left unchanged."
    )
    for index in (0, 2):
        np.testing.assert_array_equal(document.layers[index].pixels, [[10, 10, 21], [10, 21, 21]])
    np.testing.assert_array_equal(document.layers[1].pixels, 10)
    assert len(document.history.undo_items()) == 1


def test_a_short_palette_runs_from_the_menu(window, capture):
    pixels = np.array([[0, 1, 2, 3]], dtype=np.uint8)
    document = adopt(window, doc(pixels, palette=short_palette()))
    capture(typing("0:2=11:9"))
    window.run_operation("apply_translation")
    np.testing.assert_array_equal(document.layers[0].pixels, [[11, 10, 9, 3]])
    assert window.status_message == "No pixel changed its transparency."
