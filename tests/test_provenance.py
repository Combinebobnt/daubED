"""Which operation produced each history item, and reading an image's applied
steps back out of its history for transfer to another image.

Headless except where the window's own operation path is the thing tested.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.history.group import GroupItem
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.progress import CancelAfter, Cancelled
from daubed.core.selection import Selection
from daubed.io import png_doc
from daubed.ops import OPERATIONS, provenance
from daubed.ops.base import MENU_EFFECTS, Operation
from daubed.ops.brightness_contrast import BRIGHTNESS_RANGE, CONTRAST_RANGE
from daubed.ops.macro import Macro, MacroError, MacroStep, replay
from daubed.ops.provenance import (
    StepProvenance,
    apply_tagged,
    extract,
    provenance_for,
)
from daubed.scripting import ScriptContext, ScriptEntry, run_script
from daubed.ui.main_window import (
    MACRO_SCOPE_ALL,
    MACRO_SCOPE_ENTRY,
    MACRO_SCOPE_GROUP,
    MACRO_SCOPE_OTHERS,
    STOP_RECORDING_FIRST,
    TRANSFER_NEEDS_ANOTHER_IMAGE,
)
from tests.ops_fixtures import RowFillOperation, rgba_doc


def _gradient_rgba() -> Document:
    pixels = np.zeros((6, 8, 4), dtype=np.uint8)
    pixels[:, :, 0] = np.arange(8, dtype=np.uint8) * 30 + 10
    pixels[:, :, 1] = (np.arange(6, dtype=np.uint8) * 40 + 5)[:, None]
    pixels[:, :, 2] = 200
    pixels[:, :, 3] = 255
    return Document(size=Size(8, 6), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


def _open(window, tmp_path, stem="a"):
    path = tmp_path / f"{stem}.png"
    png_doc.save(_gradient_rgba(), path)
    window.load_path(path)
    return window.document


def _pencil(document, description="Pencil"):
    """A recorded pixel edit no operation produced: a stand-in for a stroke."""
    layer = document.layers[document.active_index]
    before = layer.clone_content()
    layer.pixels[0, 0] = (1, 2, 3, 255)
    layer.touch()
    commands.record_snapshot(document, before, document.active_index, description=description)


def _rows(steps):
    return [
        (s.description, None if s.provenance is None else s.provenance.step) for s in steps
    ]


class _TwoItemOperation(Operation):
    """Pushes two history items for one run, as a frame operation might."""

    name = "two_items"
    title = "Two Items"
    menu = MENU_EFFECTS
    status_tip = "Pushes two items."

    def apply(self, document, values) -> bool:
        _pencil(document, "first half")
        _pencil(document, "second half")
        return True


class _PushThenRaiseOperation(Operation):
    name = "push_then_raise"
    title = "Push Then Raise"
    menu = MENU_EFFECTS
    status_tip = "Pushes an item, then raises."

    def apply(self, document, values) -> bool:
        _pencil(document, "half done")
        raise RuntimeError("broke halfway")


# Extraction through the window's own operation path.


# Control: reverted by dropping `apply_tagged` from `_apply_operation`; this goes red.
def test_extract_reads_back_applied_steps_in_order_with_their_values(window, tmp_path):
    document = _open(window, tmp_path)
    assert window._apply_operation("brightness_contrast", {"brightness": 30, "contrast": -20})
    _pencil(document)
    assert window._apply_operation("invert", {})
    commands.set_selection(document, Selection.from_rect(Rect(0, 0, 4, 3)))
    assert window._apply_operation("blur", {})

    steps = extract(document.history)

    blur_values = OPERATIONS["blur"]().options
    assert _rows(steps) == [
        (
            "Brightness / Contrast",
            MacroStep(
                "brightness_contrast",
                {"method": "per_channel", "brightness": 30, "contrast": -20},
            ),
        ),
        ("Pencil", None),
        (steps[2].description, MacroStep("invert", {})),
        ("Select", None),
        (steps[4].description, MacroStep("blur", blur_values)),
    ]
    assert [s.transferable for s in steps] == [True, False, True, False, True]
    assert steps[2].provenance.in_selection is False
    assert steps[4].provenance.in_selection is True


def test_an_out_of_range_value_is_tagged_clamped_as_the_recorder_records_it(window, tmp_path):
    document = _open(window, tmp_path)
    window.start_macro_recording()
    window._apply_operation("brightness_contrast", {"brightness": 500, "contrast": -900})
    [recorded] = window.macro_recorder.steps
    window.macro_recorder.stop()

    [step] = extract(document.history)
    assert step.provenance.step == recorded
    assert step.provenance.step.values == {
        "method": "per_channel",
        "brightness": BRIGHTNESS_RANGE[1],
        "contrast": CONTRAST_RANGE[0],
    }


def test_a_value_no_step_can_hold_leaves_the_operation_applied_and_untagged(
    window, tmp_path, monkeypatch
):
    document = _open(window, tmp_path)
    before = document.layers[0].pixels.copy()

    def refuse(*_args, **_kwargs):
        raise MacroError("forced")

    monkeypatch.setattr(provenance, "MacroStep", refuse)
    assert window._apply_operation("invert", {}) is True

    assert not np.array_equal(document.layers[0].pixels, before)
    [step] = extract(document.history)
    assert step.provenance is None


# The tagging seam, headless.


def test_every_builtin_at_its_defaults_builds_a_step():
    """A builtin whose defaults a step cannot hold would silently become
    untransferable everywhere."""
    document = rgba_doc()
    failing = [
        name
        for name, cls in OPERATIONS.items()
        if provenance_for(name, cls().options, document) is None
    ]
    assert failing == []


def test_several_items_from_one_run_read_back_as_one_step():
    document = rgba_doc()
    apply_tagged(_TwoItemOperation(), document, {})

    [first, second] = document.history.undo_items()
    assert first.provenance is second.provenance
    [step] = extract(document.history)
    assert step.provenance.step == MacroStep("two_items", {})
    assert step.description == "first half"


def test_two_runs_with_equal_values_stay_two_steps():
    document = rgba_doc()
    operation = OPERATIONS["invert"]()
    apply_tagged(operation, document, operation.options)
    apply_tagged(operation, document, operation.options)
    assert len(extract(document.history)) == 2


def test_a_no_op_tags_nothing_and_adds_no_row():
    document = rgba_doc()
    _pencil(document)
    operation = OPERATIONS["brightness_contrast"]()
    assert apply_tagged(operation, document, operation.options) is False
    assert _rows(extract(document.history)) == [("Pencil", None)]


def test_a_cancel_tags_nothing_and_adds_no_row():
    document = rgba_doc()
    _pencil(document)
    with pytest.raises(Cancelled):
        apply_tagged(RowFillOperation(), document, {}, CancelAfter(1))
    assert _rows(extract(document.history)) == [("Pencil", None)]


def test_an_exception_after_a_push_leaves_that_item_untagged():
    document = rgba_doc()
    with pytest.raises(RuntimeError):
        apply_tagged(_PushThenRaiseOperation(), document, {})
    assert _rows(extract(document.history)) == [("half done", None)]


def test_a_refused_replay_leaves_no_row():
    document = rgba_doc()
    macro = Macro("m", "M", (MacroStep("invert", {}), MacroStep("no_such_operation", {})))
    assert not replay(macro, document).completed
    assert extract(document.history) == []


def test_tagging_is_by_identity_when_the_stack_is_full():
    document = rgba_doc()
    document.history._max_items = 3
    for _ in range(3):
        _pencil(document)
    operation = OPERATIONS["invert"]()
    apply_tagged(operation, document, operation.options)
    rows = _rows(extract(document.history))
    assert rows == [("Pencil", None), ("Pencil", None), (rows[2][0], MacroStep("invert", {}))]


# Undo and redo.


def test_an_undone_step_drops_out_and_returns_with_its_tag_on_redo():
    document = rgba_doc()
    operation = OPERATIONS["invert"]()
    apply_tagged(operation, document, operation.options)
    tag = document.history.undo_items()[-1].provenance
    assert isinstance(tag, StepProvenance)

    document.history.undo(document)
    assert extract(document.history) == []
    document.history.redo(document)
    [step] = extract(document.history)
    assert step.provenance is tag


# Folded runs expand into their steps.


def test_a_replayed_macros_entry_expands_into_its_steps():
    document = rgba_doc()
    macro = Macro(
        "m",
        "M",
        (MacroStep("invert", {}), MacroStep("brightness_contrast", {"brightness": 10})),
    )
    assert replay(macro, document).completed
    [group] = document.history.undo_items()
    assert isinstance(group, GroupItem)

    steps = extract(document.history)
    assert [s.provenance.step for s in steps] == [
        MacroStep("invert", {}),
        MacroStep(
            "brightness_contrast", {"method": "per_channel", "brightness": 10, "contrast": 0}
        ),
    ]


def test_a_script_runs_entry_expands_into_its_steps_and_its_other_edits():
    document = rgba_doc()
    source = textwrap.dedent(
        """
        daub.run_operation("invert")
        with daub.edit_pixels() as pixels:
            pixels[0, 0] = (9, 9, 9, 255)
        daub.run_operation("brightness_contrast", brightness=12)
        """
    ).encode("utf-8")
    outcome = run_script(
        ScriptEntry("t", "Tidy", Path("t.py")), source, ScriptContext([document], document)
    )
    assert outcome.ok
    [group] = document.history.undo_items()
    assert isinstance(group, GroupItem)

    steps = extract(document.history)
    assert [s.provenance.step if s.provenance else None for s in steps] == [
        MacroStep("invert", {}),
        None,
        MacroStep(
            "brightness_contrast", {"method": "per_channel", "brightness": 12, "contrast": 0}
        ),
    ]


def test_a_folded_entry_with_no_tagged_item_stays_one_row():
    document = rgba_doc()
    mark = None
    _pencil(document)
    _pencil(document)
    document.history.group_since(mark, "Strokes")
    assert _rows(extract(document.history)) == [("Strokes", None)]


def test_a_replay_folds_under_the_description_it_is_given():
    document = rgba_doc()
    macro = Macro("transfer", "Steps", (MacroStep("invert", {}),))
    replay(macro, document, description='Transfer from "a.png"')
    assert document.history.undo_description == 'Transfer from "a.png"'
    replay(macro, document)
    assert document.history.undo_description == 'Macro "Steps"'


# Transferring to other open images, through the window.


TRANSPARENT = 5


def _indexed_doc() -> Document:
    """Transparent index 5, not 0, so a blank written as zeros shows."""
    entries = np.zeros((16, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(16) * 16
    entries[:, 1] = 255 - np.arange(16) * 16
    entries[:, 2] = (np.arange(16) * 37) % 256
    entries[:, 3] = 255
    entries[TRANSPARENT, 3] = 0
    pixels = (np.arange(48).reshape(6, 8) % 16).astype(np.uint8)
    return Document(
        size=Size(8, 6),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=Palette(entries=entries, trns_length=TRANSPARENT + 1),
    )


def _state(document):
    palette = document.palette
    return (
        tuple(layer.pixels.tobytes() for layer in document.layers),
        None if palette is None else palette.entries.tobytes(),
    )


def _open_set(window, tmp_path, indexed=()):
    """Open `src`, `b`, `c` (and `indexed` stems as indexed images), then
    make `src` active. Returns the entries by stem."""
    stems = ["src", "b", "c", *indexed]
    for stem in stems:
        path = tmp_path / f"{stem}.png"
        png_doc.save(_indexed_doc() if stem in indexed else _gradient_rgba(), path)
        window.load_path(path)
    entries = {entry.path.stem: entry for entry in window._docset}
    window.activate_document(window._docset.index_of(entries["src"]))
    return entries


def _source_state(entry):
    history = entry.document.history
    return (
        tuple(id(item) for item in history.undo_items()),
        _state(entry.document),
        history.is_clean,
    )


# Control: reverted by dropping `exclude` from `_macro_targets`; this goes red.
def test_a_transfer_never_touches_its_source_in_any_scope(window, tmp_path):
    entries = _open_set(window, tmp_path)
    source = entries["src"]
    window._apply_operation("invert", {})
    window.document_groups.add("Imps", paths=[source.path, entries["b"].path])
    steps = [s.provenance.step for s in extract(source.document.history)]
    before = _source_state(source)

    results = window.transfer_steps(steps, MACRO_SCOPE_OTHERS)
    assert sorted(entry.path.stem for entry, _ in results) == ["b", "c"]
    assert _source_state(source) == before
    assert window._docset.active is source

    results = window.transfer_steps(steps, MACRO_SCOPE_GROUP, "Imps")
    assert [entry.path.stem for entry, _ in results] == ["b"]
    assert _source_state(source) == before
    assert window.status_message.startswith('Transfer from "src.png" ran on 1 of 1 group')

    assert window.transfer_steps(steps, MACRO_SCOPE_ENTRY, source.uid) is None
    assert window.transfer_steps(steps, MACRO_SCOPE_ALL) is not None
    assert _source_state(source) == before


def test_with_only_the_source_open_a_transfer_says_why_it_cannot_run(window, tmp_path):
    _open(window, tmp_path, "src")
    window._apply_operation("invert", {})
    steps = [s.provenance.step for s in extract(window.document.history)]
    assert window.transfer_steps(steps) is None
    assert window.status_message == TRANSFER_NEEDS_ANOTHER_IMAGE


# Control: reverted by dropping the `description` pass-through in
# `_replay_on_active`; this goes red.
def test_each_target_gains_one_undo_row_that_one_undo_backs_out_exactly(window, tmp_path):
    entries = _open_set(window, tmp_path, indexed=("idx",))
    window._apply_operation("invert", {})
    window._apply_operation("brightness_contrast", {"brightness": 25})
    steps = [s.provenance.step for s in extract(entries["src"].document.history)]
    target = entries["idx"]
    before = _state(target.document)
    rows = len(target.document.history.undo_items())

    window.transfer_steps(steps, MACRO_SCOPE_ENTRY, target.uid)

    items = target.document.history.undo_items()
    assert len(items) == rows + 1
    assert items[-1].description == 'Transfer from "src.png"'
    assert _state(target.document) != before
    window.activate_document(window._docset.index_of(target))
    window.undo()
    assert _state(target.document) == before


def test_a_target_that_refuses_a_step_is_left_untouched_and_named(window, tmp_path):
    entries = _open_set(window, tmp_path, indexed=("idx",))
    window._apply_operation("invert", {})
    window._apply_operation("blur", {})
    steps = [s.provenance.step for s in extract(entries["src"].document.history)]
    before = {stem: _state(entry.document) for stem, entry in entries.items()}

    results = dict(
        (entry.path.stem, outcome) for entry, outcome in window.transfer_steps(steps)
    )

    assert not results["idx"].completed and results["idx"].refused_at == 1
    assert _state(entries["idx"].document) == before["idx"]
    assert results["b"].completed and _state(entries["b"].document) != before["b"]
    assert any(line.startswith("idx.png: refused") for line in window.last_macro_summary)


def test_a_transfer_is_refused_while_a_macro_records(window, tmp_path):
    entries = _open_set(window, tmp_path)
    window._apply_operation("invert", {})
    steps = [s.provenance.step for s in extract(entries["src"].document.history)]
    before = _state(entries["b"].document)
    window.start_macro_recording()

    assert window.transfer_steps(steps) is None
    assert window.status_message == STOP_RECORDING_FIRST
    assert _state(entries["b"].document) == before
    window.macro_recorder.stop()


def test_saving_transferred_steps_writes_a_macro_that_reads_back_equal(
    window, tmp_path, macro_dir, macro_title_prompt
):
    from daubed import macro_store

    _open(window, tmp_path, "src")
    window._apply_operation("brightness_contrast", {"brightness": 40, "contrast": 10})
    window._apply_operation("invert", {})
    steps = tuple(s.provenance.step for s in extract(window.document.history))
    macro_title_prompt.answer = "From history"

    path = window.save_steps_as_macro(steps)

    loaded, failures = macro_store.load_all(macro_dir)
    assert failures == [] and [m.steps for m in loaded] == [steps]
    assert path.stem == loaded[0].name
    assert macro_title_prompt.counts == [2]
    assert [m.title for m in window.macros] == ["From history"]
