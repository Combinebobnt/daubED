"""Copy Sprite Offsets and Apply Sprite Offsets: the Image menu pair, the
offset editor's buttons that trigger them, and Apply over a strip selection."""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest

from daubed.core.document import Document
from daubed.core.geometry import Point, Size
from daubed.core.layer import Layer, PixelKind
from daubed.io import png_doc
from daubed.ui.offsets_dialog import COPIED_TEXT, NOTHING_COPIED_TEXT


def _doc(offsets: Point | None) -> Document:
    pixels = np.zeros((4, 6, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    return Document(
        size=Size(6, 4),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="L0")],
        offsets=offsets,
    )


def _open(window, tmp_path, **stems):
    """One PNG per stem with its offsets; the last opened is active."""
    entries = {}
    for stem, offsets in stems.items():
        path = tmp_path / f"{stem}.png"
        png_doc.save(_doc(offsets), path)
        assert window.load_path(path)
        entries[stem] = window._docset.active
    return entries


def _select(window, *entries) -> None:
    window.activate_document(window._docset.index_of(entries[0]))
    window._on_strip_select_requested([entry.uid for entry in entries], "range")


def _copy(window):
    return window._actions["image-offsets-copy"]


def _apply(window):
    return window._actions["image-offsets-apply"]


def _labels(document) -> list[str]:
    return [item.description for item in document.history.undo_items()]


def test_copy_is_greyed_on_an_image_with_no_origin_and_live_on_one(window, tmp_path):
    e = _open(window, tmp_path, bare=None, set=Point(24, 44))
    assert _copy(window).isEnabled()
    window.activate_document(window._docset.index_of(e["bare"]))
    assert not _copy(window).isEnabled()
    assert not _apply(window).isEnabled(), "nothing copied yet"


def test_the_copied_value_survives_a_switch_and_closing_the_editor(window, tmp_path):
    e = _open(window, tmp_path, bare=None, set=Point(24, 44))
    window.show_offsets_editor()
    _copy(window).trigger()
    assert window.copied_offsets == Point(24, 44)
    assert window.status_message == "Copied sprite offsets 24, 44."
    window._offsets_dialog.close()
    window.activate_document(window._docset.index_of(e["bare"]))
    assert window.copied_offsets == Point(24, 44)
    assert _apply(window).isEnabled()


def test_apply_alone_records_one_item_and_undo_takes_the_origin_away(
    window, tmp_path
):
    """No origin to an origin and back: undo restores None, not (0, 0)."""
    e = _open(window, tmp_path, src=Point(24, 44), bare=None)
    window.activate_document(window._docset.index_of(e["src"]))
    _copy(window).trigger()
    window.activate_document(window._docset.index_of(e["bare"]))
    document = e["bare"].document
    before = len(document.history.undo_items())

    _apply(window).trigger()

    assert document.offsets == Point(24, 44)
    assert len(document.history.undo_items()) == before + 1
    assert _labels(document)[-1] == "Apply Offsets"
    window._actions["edit-undo"].trigger()
    assert document.offsets is None


def test_apply_on_an_image_already_there_records_nothing_and_says_so(
    window, tmp_path
):
    e = _open(window, tmp_path, a=Point(24, 44), b=Point(24, 44))
    _copy(window).trigger()
    window.activate_document(window._docset.index_of(e["a"]))
    before = len(e["a"].document.history.undo_items())
    _apply(window).trigger()
    assert len(e["a"].document.history.undo_items()) == before
    assert window.status_message == "Already at 24, 44."


def test_apply_over_three_selected_images_sets_each_and_undoes_across(
    window, tmp_path, selection_run_prompt
):
    """Named control: making the step write only the active image under All
    Selected leaves b and c unset."""
    e = _open(window, tmp_path, src=Point(7, 9), a=None, b=Point(1, 1), c=None)
    window.activate_document(window._docset.index_of(e["src"]))
    _copy(window).trigger()
    _select(window, e["a"], e["b"], e["c"])
    selection_run_prompt.answer = "all"

    _apply(window).trigger()

    for stem in "abc":
        assert e[stem].document.offsets == Point(7, 9), stem
        assert _labels(e[stem].document)[-1] == "Apply Offsets"
    undo = window._actions["edit-undo-across"]
    assert undo.isEnabled()
    undo.trigger()
    assert e["a"].document.offsets is None
    assert e["b"].document.offsets == Point(1, 1)
    assert e["c"].document.offsets is None


def test_apply_this_image_only_leaves_the_rest_of_the_selection(
    window, tmp_path, selection_run_prompt
):
    e = _open(window, tmp_path, src=Point(7, 9), a=None, b=None, c=None)
    window.activate_document(window._docset.index_of(e["src"]))
    _copy(window).trigger()
    _select(window, e["a"], e["b"], e["c"])
    selection_run_prompt.answer = "one"

    _apply(window).trigger()

    assert e["a"].document.offsets == Point(7, 9)
    assert e["b"].document.offsets is None
    assert e["c"].document.offsets is None


def test_the_editor_buttons_trigger_the_menu_actions_and_follow_their_state(
    window, tmp_path
):
    e = _open(window, tmp_path, bare=None, set=Point(24, 44))
    window.show_offsets_editor()
    dialog = window._offsets_dialog
    assert dialog.copy_button.isEnabled()
    assert not dialog.apply_button.isEnabled()
    assert dialog.copied_label.text() == NOTHING_COPIED_TEXT

    QTest.mouseClick(dialog.copy_button, Qt.LeftButton)

    assert window.copied_offsets == Point(24, 44)
    assert dialog.apply_button.isEnabled()
    assert dialog.copied_label.text() == COPIED_TEXT.format(x=24, y=44)

    window.activate_document(window._docset.index_of(e["bare"]))
    assert not dialog.copy_button.isEnabled(), "follows the greyed action"
    QTest.mouseClick(dialog.apply_button, Qt.LeftButton)
    assert e["bare"].document.offsets == Point(24, 44)
    assert dialog.x_box.value() == 24
    dialog.close()


def test_the_editor_buttons_tooltips_drop_the_reason_once_it_no_longer_holds(
    window, tmp_path
):
    """Opened with nothing copied, Apply's tip is the reason; after Copy it
    must be the plain tip again, not the reason copied once at build."""
    _open(window, tmp_path, a=Point(3, 4))
    window.show_offsets_editor()
    dialog = window._offsets_dialog
    reason = _apply(window).statusTip()
    plain = window._command_tips["image-offsets-apply"]
    assert reason != plain
    assert dialog.apply_button.toolTip().startswith(reason)

    QTest.mouseClick(dialog.copy_button, Qt.LeftButton)

    assert dialog.apply_button.isEnabled()
    assert dialog.apply_button.toolTip().startswith(plain)
    assert reason not in dialog.apply_button.toolTip()
    dialog.close()


def test_enter_in_a_box_records_one_set_and_fires_neither_button(window, tmp_path):
    """An autoDefault button would take the Enter the spin box passes up."""
    e = _open(window, tmp_path, a=Point(3, 4))
    _copy(window).trigger()
    window.show_offsets_editor()
    dialog = window._offsets_dialog
    QTest.qWaitForWindowExposed(dialog)
    document = e["a"].document
    before = len(document.history.undo_items())
    dialog.x_box.setFocus()
    dialog.x_box.lineEdit().selectAll()
    QTest.keyClicks(dialog.x_box, "12")
    QTest.keyClick(dialog.x_box, Qt.Key_Return)

    assert document.offsets == Point(12, 4)
    assert _labels(document)[before:] == ["Set Offsets"]
    assert window.copied_offsets == Point(3, 4), "Copy did not fire"
    # Enter reaches the button box's Close, as it did before this row existed.
    assert not dialog.copy_button.autoDefault()
    assert not dialog.apply_button.autoDefault()
    dialog.close()
