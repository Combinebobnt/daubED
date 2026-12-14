"""Image > Animation Properties: the loop count, edited as one undo step.

The dialog itself is `exec_`-patched in every window test here: an unpatched
modal dialog would block the offscreen run.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialog

from daubed.core.document import Document
from daubed.core.frames import MAX_LOOP_COUNT
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import formats
from daubed.ui.animation_dialog import FOREVER_TEXT, AnimationPropertiesDialog


def indexed_frames(layers: int = 2, loop_count: int | None = None) -> Document:
    """An indexed stack whose frames differ, so every animated codec keeps all
    of them rather than folding identical ones together."""
    entries = np.zeros((4, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[0, 3] = 0
    entries[1] = (255, 0, 0, 255)
    entries[2] = (0, 0, 255, 255)
    entries[3] = (0, 160, 0, 255)
    return Document(
        size=Size(4, 3),
        kind=PixelKind.INDEX8,
        layers=[
            Layer(pixels=np.full((3, 4), 1 + n % 3, dtype=np.uint8), name=f"F{n}")
            for n in range(layers)
        ],
        palette=Palette(entries=entries, trns_length=1),
        loop_count=loop_count,
    )


@pytest.fixture
def answer(monkeypatch):
    """Stand in for the dialog's `exec_`: record the count it opened on, then
    type `value` (None leaves the spin untouched) and press OK or Cancel."""
    state = SimpleNamespace(seen=[], value=None, accept=True)

    def fake_exec(dialog):
        state.seen.append(dialog.loop_count())
        if state.value is not None:
            dialog.loop_spin.setValue(state.value)
        return QDialog.Accepted if state.accept else QDialog.Rejected

    monkeypatch.setattr(AnimationPropertiesDialog, "exec_", fake_exec)
    return state


def open_in(window, document):
    window._adopt_document(document, None)
    return document


# ----------------------------------------------------------------------
# The dialog
# ----------------------------------------------------------------------


def test_the_spin_covers_every_count_a_16_bit_field_holds(qapp):
    dialog = AnimationPropertiesDialog(5)
    try:
        assert dialog.loop_spin.minimum() == 0
        assert dialog.loop_spin.maximum() == MAX_LOOP_COUNT == 65535
        assert dialog.loop_count() == 5
    finally:
        dialog.deleteLater()


def test_an_unstated_count_opens_on_forever(qapp):
    """0 is what every animated save writes for a count never stated."""
    dialog = AnimationPropertiesDialog(None)
    try:
        assert dialog.loop_count() == 0
        assert dialog.loop_spin.text() == FOREVER_TEXT
    finally:
        dialog.deleteLater()


# ----------------------------------------------------------------------
# The command
# ----------------------------------------------------------------------


def test_accepting_a_new_count_is_one_undo_step_and_undo_restores_the_old(window, answer):
    """Revert: have `show_animation_properties` return before calling
    `commands.set_loop_count`. Nothing is recorded and the count stays 4."""
    document = open_in(window, indexed_frames(loop_count=4))
    answer.value = 9

    window._actions["image-animation-properties"].trigger()

    assert answer.seen == [4]
    assert document.loop_count == 9
    (item,) = document.history.undo_items()
    assert document.history.undo_description == "Loop Count"
    window.undo()
    assert document.loop_count == 4
    assert not document.history.can_undo


def test_accepting_an_unstated_count_unchanged_records_nothing(window, answer):
    """Guard for the no-change rule: OK on the 0 an unstated count opens on
    must leave it unstated, or a plain layer stack becomes an animation.

    Revert: drop the unchanged-value check from `show_animation_properties`.
    """
    from daubed.core.frames import is_animation

    document = open_in(window, indexed_frames())
    assert is_animation(document) is False

    window._actions["image-animation-properties"].trigger()

    assert answer.seen == [0]
    assert document.loop_count is None
    assert is_animation(document) is False
    assert not document.history.can_undo


def test_a_new_count_puts_the_modified_marker_on_the_title(window, answer):
    """Revert: drop `_after_history_change()` from `show_animation_properties`;
    the count is recorded but the title keeps reading as saved."""
    open_in(window, indexed_frames(loop_count=4))
    assert not window.windowTitle().startswith("*")
    answer.value = 9

    window._actions["image-animation-properties"].trigger()

    assert window.windowTitle().startswith("*")


def test_an_unchanged_ok_leaves_the_title_unmarked(window, answer):
    """An unstated count opens on 0. Revert: drop the unchanged-value check,
    and OK records an explicit 0."""
    open_in(window, indexed_frames())

    window._actions["image-animation-properties"].trigger()

    assert answer.seen == [0]
    assert not window.windowTitle().startswith("*")


def test_accepting_a_count_beyond_the_spins_range_unchanged_keeps_it(window, answer):
    """An APNG's play count is a 32-bit field, so a document can arrive with a
    count the spin clamps to 65535. OK without a change must leave it alone.

    Revert: compare against `document.loop_count` rather than what the dialog
    opened on.
    """
    document = open_in(window, indexed_frames(loop_count=70000))

    window._actions["image-animation-properties"].trigger()

    assert answer.seen == [MAX_LOOP_COUNT]
    assert document.loop_count == 70000
    assert not document.history.can_undo


def test_cancel_records_nothing(window, answer):
    document = open_in(window, indexed_frames(loop_count=2))
    answer.value, answer.accept = 30, False
    window._actions["image-animation-properties"].trigger()
    assert document.loop_count == 2
    assert not document.history.can_undo


# ----------------------------------------------------------------------
# Greyed on a still
# ----------------------------------------------------------------------


def test_the_command_is_greyed_with_nothing_open(window):
    assert not window._actions["image-animation-properties"].isEnabled()


def test_a_single_frame_greys_the_command_and_says_why(window):
    """Two frames means two visible layers, the frame row's own rule: a stack
    with one of its two layers hidden is still one frame.

    Revert: drop the gating block from `_update_document_actions`.
    """
    from daubed.core.frames import TOO_FEW_FRAMES_REASON

    action = window._actions["image-animation-properties"]
    open_in(window, indexed_frames(layers=1))
    assert not action.isEnabled()
    assert action.statusTip() == TOO_FEW_FRAMES_REASON

    open_in(window, indexed_frames(layers=2))
    assert action.isEnabled()
    assert action.statusTip() != TOO_FEW_FRAMES_REASON

    window._actions["layer-visibility"].trigger()
    assert not action.isEnabled()
    window.undo()
    assert action.isEnabled()


def test_a_hidden_second_layer_gives_the_too_few_frames_tip(window):
    """Revert: key the tip on the layer count rather than on the frames."""
    from daubed.core.frames import TOO_FEW_FRAMES_REASON

    action = window._actions["image-animation-properties"]
    open_in(window, indexed_frames(layers=2))
    window._actions["layer-visibility"].trigger()

    assert not action.isEnabled()
    assert action.statusTip() == TOO_FEW_FRAMES_REASON


def _mnemonic(text: str) -> str | None:
    """The letter after a single `&`, lowercased; `&&` is a literal ampersand."""
    stripped = text.replace("&&", "")
    at = stripped.find("&")
    return stripped[at + 1].lower() if 0 <= at < len(stripped) - 1 else None


def test_alt_i_then_n_reaches_animation_properties_alone(window):
    """Qt cycles between items sharing a mnemonic instead of triggering one,
    so both letters must be unique at their level."""
    tops = [a for a in window.menuBar().actions() if _mnemonic(a.text()) == "i"]
    assert [a.text() for a in tops] == ["&Image"]

    rows = [
        a for a in tops[0].menu().actions()
        if not a.isSeparator() and _mnemonic(a.text()) == "n"
    ]
    assert rows == [window._actions["image-animation-properties"]]


def test_a_still_is_refused_even_past_the_greyed_item(window, answer):
    """A shortcut reaches the handler whatever the menu shows, and a count on
    one frame would save a still as an animation.

    Revert: drop the frame check from `show_animation_properties`.
    """
    document = open_in(window, indexed_frames(layers=1))
    answer.value = 3
    window.show_animation_properties()
    assert answer.seen == []
    assert document.loop_count is None


# ----------------------------------------------------------------------
# The count reaches the file
# ----------------------------------------------------------------------


@pytest.mark.parametrize("extension", [".daub", ".gif", ".apng", ".webp"])
def test_the_edited_count_survives_a_save(window, answer, tmp_path, extension):
    """Through the real command, then the format's own save and load.

    Revert: have `show_animation_properties` return before calling
    `commands.set_loop_count`. Every leg reads back no count or 0, not 7.
    """
    document = open_in(window, indexed_frames())
    answer.value = 7
    window._actions["image-animation-properties"].trigger()
    assert document.loop_count == 7

    path = tmp_path / f"loop{extension}"
    formats.save_any(document, path)
    reloaded = formats.load_any(path)
    assert len(reloaded.layers) == 2
    assert reloaded.loop_count == 7

