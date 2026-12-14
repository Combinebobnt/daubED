"""Undo and Redo Across Images in the window: what records a run over several
images, what each command acts on, and when it is greyed and why."""

from __future__ import annotations

import textwrap

import numpy as np
import pytest

from daubed import macro_store
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.selection import Selection
from daubed.io import png_doc
from daubed.ops.macro import Macro, MacroStep
from daubed.ui.main_window import (
    ACROSS_BUSY,
    ACROSS_HELD_BY_PIECE,
    MACRO_SCOPE_ALL,
    MACRO_SCOPE_OTHERS,
    MACRO_SCOPE_SELECTED,
    NOTHING_TO_REDO_ACROSS,
    NOTHING_TO_UNDO_ACROSS,
    REDO_ACROSS_TEXT,
    REDO_ACROSS_TIP,
    UNDO_ACROSS_TEXT,
    UNDO_ACROSS_TIP,
)
from tests.ops_fixtures import indexed_doc


def _rgba(shade: int) -> Document:
    pixels = np.zeros((4, 6, 4), dtype=np.uint8)
    pixels[:, :, 0] = np.arange(6, dtype=np.uint8) * 30 + shade
    pixels[:, :, 1] = shade
    pixels[:, :, 2] = 200
    pixels[:, :, 3] = 255
    return Document(size=Size(6, 4), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


def _open(window, tmp_path, *stems, indexed=()):
    """Open one PNG per stem, in order; the last one ends up active."""
    entries = {}
    for i, stem in enumerate(stems):
        path = tmp_path / f"{stem}.png"
        png_doc.save(indexed_doc() if stem in indexed else _rgba(20 * i), path)
        assert window.load_path(path)
        entries[stem] = window._docset.active
    return entries


def _pixels(entry) -> bytes:
    return b"".join(layer.pixels.tobytes() for layer in entry.document.layers)


def _snapshot(entries) -> dict:
    return {stem: _pixels(entry) for stem, entry in entries.items()}


def _activate(window, entry) -> None:
    window.activate_document(window._docset.index_of(entry))


def _select(window, *entries) -> None:
    """Make `entries` the selection, the first one active, through the window."""
    _activate(window, entries[0])
    window._on_strip_select_requested([entry.uid for entry in entries], "range")


def _undo_action(window):
    return window._actions["edit-undo-across"]


def _redo_action(window):
    return window._actions["edit-redo-across"]


def _invert_selected(window, selection_run_prompt, *entries) -> None:
    _select(window, *entries)
    selection_run_prompt.answer = "all"
    window.run_operation("invert")


def _select_region(window) -> None:
    """A selection on the active image: an undo item of its own, so a test
    wanting the run's item on top selects before the run."""
    commands.set_selection(window._document, Selection.from_rect(Rect(1, 1, 2, 2)))
    window._after_selection_change()


def _float_a_piece(window) -> None:
    """A genuinely floating Move piece, lifted from the active image's
    selection and dragged one pixel right. Lifting records nothing."""
    window.select_tool("move")
    context = window.canvas.tool_context()
    tool = window.canvas.tool
    window.canvas._stroking = True
    tool.on_press(context, 1, 1)
    tool.on_move(context, 2, 1)
    window.canvas._stroking = False
    tool.on_release(context, 2, 1)
    window._update_document_actions()
    assert window.canvas.tool_is_live


# ----------------------------------------------------------------------
# One run, both ways
# ----------------------------------------------------------------------


def test_an_operation_over_three_images_undoes_and_redoes_on_all_three(
    window, tmp_path, selection_run_prompt,
):
    """Named control: without the `_record_across` call in `_replay_over`
    nothing is recorded, so the command stays greyed."""
    e = _open(window, tmp_path, "a", "b", "c")
    before = _snapshot(e)
    _invert_selected(window, selection_run_prompt, e["a"], e["b"], e["c"])
    after = _snapshot(e)
    assert all(after[stem] != before[stem] for stem in e)
    undo = _undo_action(window)
    assert undo.isEnabled()
    assert undo.text() == "Undo Invert Colours on 3 Images"
    assert undo.statusTip() == UNDO_ACROSS_TIP
    assert not _redo_action(window).isEnabled()

    undo.trigger()

    assert _snapshot(e) == before
    assert window._docset.active is e["a"]
    assert window._docset.selection() == [e["a"], e["b"], e["c"]]
    assert window.status_message == "Undo across images: Invert Colours (3 images)"
    assert undo.text() == UNDO_ACROSS_TEXT and not undo.isEnabled()
    redo = _redo_action(window)
    assert redo.isEnabled()
    assert redo.text() == "Redo Invert Colours on 3 Images"
    assert redo.statusTip() == REDO_ACROSS_TIP

    redo.trigger()

    assert _snapshot(e) == after
    assert window.status_message == "Redo across images: Invert Colours (3 images)"
    assert redo.text() == REDO_ACROSS_TEXT and not redo.isEnabled()
    assert undo.text() == "Undo Invert Colours on 3 Images"


def test_a_run_on_one_image_records_nothing(window, tmp_path, selection_run_prompt):
    e = _open(window, tmp_path, "a", "b", "c")
    window.run_operation("invert")
    _select(window, e["a"], e["b"])
    selection_run_prompt.answer = "one"
    window.run_operation("invert")
    undo = _undo_action(window)
    assert not undo.isEnabled()
    assert undo.text() == UNDO_ACROSS_TEXT
    assert undo.statusTip() == NOTHING_TO_UNDO_ACROSS
    assert _redo_action(window).statusTip() == NOTHING_TO_REDO_ACROSS
    before = _snapshot(e)
    window.undo_across()
    assert _snapshot(e) == before
    assert window.status_message == NOTHING_TO_UNDO_ACROSS


def test_an_image_undone_by_hand_is_left_alone_and_the_other_two_follow(
    window, tmp_path, selection_run_prompt,
):
    e = _open(window, tmp_path, "a", "b", "c")
    before = _snapshot(e)
    _invert_selected(window, selection_run_prompt, e["a"], e["b"], e["c"])
    _activate(window, e["b"])
    window.undo()
    assert _pixels(e["b"]) == before["b"]
    assert _undo_action(window).text() == "Undo Invert Colours on 2 Images"
    _undo_action(window).trigger()
    assert _snapshot(e) == before
    assert e["b"].document.history.can_redo
    assert _redo_action(window).text() == "Redo Invert Colours on 3 Images"


def test_an_image_rewound_past_the_run_is_left_alone(window, tmp_path, selection_run_prompt):
    """Named control: treating a member deeper in the redo list as blocking
    undo greys the command, though that image is already undone."""
    e = _open(window, tmp_path, "a", "b", "c")
    _activate(window, e["b"])
    window._apply_operation("invert", {})
    window._apply_operation("invert", {})
    start = {stem: len(entry.document.history.undo_items()) for stem, entry in e.items()}
    before = _snapshot(e)
    _invert_selected(window, selection_run_prompt, e["a"], e["b"], e["c"])
    _activate(window, e["b"])
    window.rewind_to(start["b"] - 1)
    rewound = _pixels(e["b"])
    undo = _undo_action(window)
    assert undo.isEnabled()
    assert undo.text() == "Undo Invert Colours on 2 Images"
    undo.trigger()
    assert _pixels(e["a"]) == before["a"] and _pixels(e["c"]) == before["c"]
    assert _pixels(e["b"]) == rewound
    assert len(e["b"].document.history.undo_items()) == start["b"] - 1


def test_an_edit_since_on_one_image_greys_undo_naming_it_until_undone(
    window, tmp_path, selection_run_prompt,
):
    """Named control: treating a member under a newer edit as on top undoes
    that newer edit instead, and leaves the command enabled here."""
    e = _open(window, tmp_path, "a", "b", "c")
    _invert_selected(window, selection_run_prompt, e["a"], e["b"], e["c"])
    _activate(window, e["b"])
    window._apply_operation("invert", {})
    undo = _undo_action(window)
    assert not undo.isEnabled()
    assert undo.text() == UNDO_ACROSS_TEXT
    assert undo.statusTip() == '"b.png" has been edited since Invert Colours. Undo that first.'
    edited = _snapshot(e)
    window.undo_across()
    assert _snapshot(e) == edited
    window.undo()
    assert undo.isEnabled()
    assert undo.text() == "Undo Invert Colours on 3 Images"


def test_a_floating_piece_landed_by_the_sandwich_is_not_a_member(
    window, tmp_path, macro_dir,
):
    """Named control: taking the mark before `_with_entry_active` counts the
    landed piece as the run's item on the image that refused the run, so the
    run reads as three images and its undo takes back the piece.

    The piece's image comes first in the strip: run any later, the switch
    away from it to the first image lands the piece before its turn."""
    e = _open(window, tmp_path, "pal", "b", "c", indexed=("pal",))
    macro_store.save(Macro("blur", "Blur", (MacroStep("blur", {}),)), macro_dir)
    window.reload_macros()
    _select(window, e["pal"], e["b"], e["c"])
    _select_region(window)
    _float_a_piece(window)
    marks = len(e["pal"].document.history.undo_items())
    before = _snapshot(e)
    results = window.run_macro("blur", MACRO_SCOPE_SELECTED)
    outcomes = {entry.uid: outcome for entry, outcome in results}
    assert not outcomes[e["pal"].uid].completed, "Blur refuses an indexed image"
    landed = e["pal"].document.history.undo_items()
    assert len(landed) == marks + 1, "the sandwich landed the piece"
    pal_after = _pixels(e["pal"])
    undo = _undo_action(window)
    assert undo.text() == "Undo Blur on 2 Images"
    undo.trigger()
    assert _pixels(e["b"]) == before["b"] and _pixels(e["c"]) == before["c"]
    assert e["pal"].document.history.undo_items() == landed
    assert _pixels(e["pal"]) == pal_after


# ----------------------------------------------------------------------
# The tool tier
# ----------------------------------------------------------------------


def test_a_live_floating_piece_greys_both_and_a_press_does_nothing(
    window, tmp_path, selection_run_prompt,
):
    e = _open(window, tmp_path, "a", "b", "c")
    _select(window, e["a"], e["b"], e["c"])
    _select_region(window)
    _invert_selected(window, selection_run_prompt, e["a"], e["b"], e["c"])
    _undo_action(window).trigger()
    _redo_action(window).trigger()
    _float_a_piece(window)
    undo = _undo_action(window)
    assert not undo.isEnabled()
    assert undo.statusTip() == ACROSS_HELD_BY_PIECE
    assert not _redo_action(window).isEnabled()
    assert _redo_action(window).statusTip() == NOTHING_TO_REDO_ACROSS
    items = {stem: entry.document.history.undo_items() for stem, entry in e.items()}
    window.undo_across()
    assert window.canvas.tool_is_live
    assert {stem: entry.document.history.undo_items() for stem, entry in e.items()} == items
    assert window.status_message == ACROSS_HELD_BY_PIECE


def test_move_selection_at_rest_does_not_grey_undo_across(
    window, tmp_path, selection_run_prompt,
):
    # Move Selection is live whenever a selection exists, with nothing to land.
    e = _open(window, tmp_path, "a", "b", "c")
    _select(window, e["a"], e["b"], e["c"])
    _select_region(window)
    before = _snapshot(e)
    _invert_selected(window, selection_run_prompt, e["a"], e["b"], e["c"])
    window.select_tool("bounds")
    window._update_document_actions()
    assert window.canvas.tool_is_live
    assert not window.canvas.tool_has_uncommitted_change
    undo = _undo_action(window)
    assert undo.isEnabled(), undo.statusTip()
    undo.trigger()
    assert _snapshot(e) == before


def test_a_stroke_open_on_the_canvas_is_cancelled_before_the_walk(
    window, tmp_path, selection_run_prompt,
):
    e = _open(window, tmp_path, "a", "b", "c")
    before = _snapshot(e)
    _invert_selected(window, selection_run_prompt, e["a"], e["b"], e["c"])
    window.select_tool("pencil")
    context = window.canvas.tool_context()
    tool = window.canvas.tool
    window.canvas._stroking = True
    tool.on_press(context, 1, 1)
    tool.on_move(context, 3, 1)
    window.undo_across()
    assert not window.canvas.stroke_in_progress
    assert _snapshot(e) == before
    assert all(not entry.document.history.can_undo for entry in e.values())


def test_an_image_that_fails_is_reported_and_the_rest_still_undo(
    window, tmp_path, selection_run_prompt, monkeypatch,
):
    e = _open(window, tmp_path, "a", "b", "c")
    before = _snapshot(e)
    _invert_selected(window, selection_run_prompt, e["a"], e["b"], e["c"])
    after = _snapshot(e)

    history = e["a"].document.history
    real_undo, calls = history.undo, []

    def refuse_once(document):
        calls.append(document)
        if len(calls) == 1:
            raise RuntimeError("disk on fire")
        return real_undo(document)

    monkeypatch.setattr(history, "undo", refuse_once)
    window.undo_across()
    assert _snapshot(e) == {"a": after["a"], "b": before["b"], "c": before["c"]}
    assert "disk on fire" in window.status_message
    assert _undo_action(window).text() == "Undo Invert Colours on 1 Image"
    window.undo_across()
    assert _snapshot(e) == before


def test_a_held_tool_step_does_not_grey_redo_across(window, tmp_path, selection_run_prompt):
    e = _open(window, tmp_path, "a", "b", "c")
    _select(window, e["a"], e["b"], e["c"])
    _select_region(window)
    before = _snapshot(e)
    _invert_selected(window, selection_run_prompt, e["a"], e["b"], e["c"])
    after = _snapshot(e)
    _undo_action(window).trigger()
    _float_a_piece(window)
    window.undo()
    window.undo()
    assert not window.canvas.tool_is_live
    assert window.canvas.tool_can_step_forward, "a step is held for a Redo"
    assert _snapshot(e) == before
    redo = _redo_action(window)
    assert redo.isEnabled()
    redo.trigger()
    assert _snapshot(e) == after
    assert not window.canvas.tool_can_step_forward


# ----------------------------------------------------------------------
# Several runs, closed images, the clean pointer, reentry
# ----------------------------------------------------------------------


def test_two_runs_undo_newest_first_and_redo_in_reverse(
    window, tmp_path, selection_run_prompt,
):
    e = _open(window, tmp_path, "a", "b", "c")
    start = _snapshot(e)
    _invert_selected(window, selection_run_prompt, e["a"], e["b"], e["c"])
    inverted = _snapshot(e)
    window.flip_horizontal()
    flipped = _snapshot(e)
    undo, redo = _undo_action(window), _redo_action(window)
    assert undo.text() == "Undo Flip Horizontal on 3 Images"
    undo.trigger()
    assert _snapshot(e) == inverted
    assert undo.text() == "Undo Invert Colours on 3 Images"
    undo.trigger()
    assert _snapshot(e) == start
    assert redo.text() == "Redo Invert Colours on 3 Images"
    redo.trigger()
    assert _snapshot(e) == inverted
    assert redo.text() == "Redo Flip Horizontal on 3 Images"
    redo.trigger()
    assert _snapshot(e) == flipped


def test_closing_members_down_to_two_still_works_and_to_one_drops_the_run(
    window, tmp_path, selection_run_prompt,
):
    e = _open(window, tmp_path, "a", "b", "c", "d")
    before = _snapshot(e)
    _invert_selected(window, selection_run_prompt, e["a"], e["b"], e["c"])
    window.close_document(window._docset.index_of(e["c"]))
    undo = _undo_action(window)
    assert undo.text() == "Undo Invert Colours on 2 Images"
    undo.trigger()
    assert _pixels(e["a"]) == before["a"] and _pixels(e["b"]) == before["b"]
    _redo_action(window).trigger()
    window.close_document(window._docset.index_of(e["b"]))
    assert not undo.isEnabled()
    assert undo.statusTip() == NOTHING_TO_UNDO_ACROSS
    assert window._across.records() == ()


def test_undo_across_leaves_every_image_dirty_and_redo_across_clean_again(
    window, tmp_path, selection_run_prompt,
):
    e = _open(window, tmp_path, "a", "b", "c")
    _invert_selected(window, selection_run_prompt, e["a"], e["b"], e["c"])
    for entry in e.values():
        assert window._with_entry_active(entry, window.save_file)
    assert all(entry.document.history.is_clean for entry in e.values())
    _undo_action(window).trigger()
    assert not any(entry.document.history.is_clean for entry in e.values())
    _redo_action(window).trigger()
    assert all(entry.document.history.is_clean for entry in e.values())


def test_a_second_press_during_the_walk_is_ignored(
    window, tmp_path, selection_run_prompt, monkeypatch,
):
    e = _open(window, tmp_path, "a", "b", "c")
    _invert_selected(window, selection_run_prompt, e["a"], e["b"], e["c"])
    depth = {stem: len(entry.document.history.undo_items()) for stem, entry in e.items()}
    original = window._with_entry_active
    nested = []

    def press_again(entry, fn):
        window.undo_across()
        nested.append(window.status_message)
        return original(entry, fn)

    monkeypatch.setattr(window, "_with_entry_active", press_again)
    window.undo_across()
    assert nested == [ACROSS_BUSY] * 3
    for stem, entry in e.items():
        assert len(entry.document.history.undo_items()) == depth[stem] - 1
    assert not window._operation_running


# ----------------------------------------------------------------------
# Every kind of run records
# ----------------------------------------------------------------------


def _write_script(script_dir, name: str, source: str) -> None:
    script_dir.mkdir(parents=True, exist_ok=True)
    (script_dir / f"{name}.py").write_text(textwrap.dedent(source), encoding="utf-8")


def _flip(window, e, **_fixtures) -> str:
    _select(window, e["a"], e["b"], e["c"])
    _fixtures["selection_run_prompt"].answer = "all"
    # Horizontal: these fixtures' rows are all alike, so a vertical flip is a no-op.
    window.flip_horizontal()
    return "Flip Horizontal"


def _macro_all(window, e, macro_dir, **_fixtures) -> str:
    macro_store.save(Macro("inv", "Inverter", (MacroStep("invert", {}),)), macro_dir)
    window.reload_macros()
    window.run_macro("inv", MACRO_SCOPE_ALL)
    return "Inverter"


def _transfer(window, e, **_fixtures) -> str:
    source = window._docset.active
    window.transfer_steps((MacroStep("invert", {}),), MACRO_SCOPE_OTHERS, source=source)
    return f'Transfer from "{window._docset.display_name(source)}"'


def _script(window, e, script_dir, script_consent_prompt, **_fixtures) -> str:
    _write_script(
        script_dir,
        "T",
        """
        for document in daub.documents:
            daub.run_operation("invert", document)
        """,
    )
    window.reload_scripts()
    script_consent_prompt.answer = True
    window.run_script("T")
    return 'Script "T"'


@pytest.mark.parametrize("run", [_flip, _macro_all, _transfer, _script])
def test_each_kind_of_run_over_several_images_records(
    window, tmp_path, macro_dir, script_dir, script_consent_prompt, selection_run_prompt, run,
):
    e = _open(window, tmp_path, "a", "b", "c", "d")
    before = _snapshot(e)
    title = run(
        window,
        e,
        macro_dir=macro_dir,
        script_dir=script_dir,
        script_consent_prompt=script_consent_prompt,
        selection_run_prompt=selection_run_prompt,
    )
    changed = {stem for stem in e if _pixels(e[stem]) != before[stem]}
    assert len(changed) >= 3
    undo = _undo_action(window)
    assert undo.text() == f"Undo {title} on {len(changed)} Images"
    undo.trigger()
    assert _snapshot(e) == before
